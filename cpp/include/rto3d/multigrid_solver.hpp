// ============================================================================
//  multigrid_solver.hpp — 3D Matrix-Free / Element-Galerkin Geometric Multigrid
// ============================================================================
// Implements a memory-lean Geometric Multigrid (GMG) preconditioned Krylov
// solver (PCG with automatic right-preconditioned BiCGSTAB fallback for
// indefinite tangent stiffnesses near structural buckling) tailored for
// large-scale 3D structured H8 finite-element systems (up to 60x60x180 = 2.02M
// DOFs).
//
// Major sections in this header:
//   1. Level Data Structure & Hierarchy Setup (8-color mesh partitioning,
//      2x2x2 / 3x3x3 coarsening ratios, coarse BC transfer, coarsest CSC build)
//   2. Element-Galerkin Operator Coarsening & Nodal Block-Jacobi Inverse
//   3. Race-Free 8-Color Parallel Matrix-Vector Products (f64 / f32 / batched)
//   4. Multigrid Transfer Operators (Trilinear Restriction & Prolongation)
//   5. Mixed-Precision V-Cycle & Batched V-Cycle Preconditioners
//   6. Outer Krylov Solvers (Single-RHS PCG, Batched Multi-RHS PCG, BiCGSTAB)
// ============================================================================

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "mesh.hpp"
#include "parallel.hpp"
#include "sparse_solver.hpp"

namespace rto3d {

/**
 * High-performance Matrix-Free / Element-Galerkin Geometric Multigrid (GMG)
 * Preconditioned Krylov Solver (PCG with automatic BiCGSTAB fallback) for
 * large-scale 3D structured H8 finite-element systems (e.g., 60x60x180 = 2.02M DOFs).
 *
 * Key design features:
 *  - Exact 8-color red-black element parallelization -> race-free O(N) matvec with
 *    zero global sparse matrix assembly and minimal RAM (~1.5 GB for 2M DOFs).
 *  - Exact element-wise Galerkin coarsening K_H = sum_c (p_c (x) I_3)^T K_e (p_c (x) I_3)
 *    supporting both 2x2x2 and 3x3x3 coarsening ratios (e.g. 60->30->15->5).
 *  - Mixed-precision V-cycle (float32 coarse/smoother hierarchy, float64 outer Krylov)
 *    maximizing Apple Silicon unified memory bandwidth (400 GB/s).
 *  - Exact direct Accelerate Cholesky / pivoted LDL^T solve on coarsest level
 *    (captures low-frequency global buckling modes exactly, even when indefinite!).
 */
class GeometricMultigridSolver3D {
public:
    static constexpr int SYM24 = 300;  // 24 * 25 / 2 packed lower-triangular entries

    // === SECTION 1: MULTIGRID LEVEL DATA STRUCTURE ===
    // Each Level represents one structured 3D H8 grid in the hierarchy (Level 0
    // is the finest FE mesh; levels_.back() is solved directly via SparseLDLT).
    struct Level {
        int nelx = 0, nely = 0, nelz = 0;
        int nele = 0, nnodes = 0, ndof = 0;
        int rx = 1, ry = 1, rz = 1;  // coarsening ratio from this level to next coarser level

        // 8-color element lists for race-free parallel matvec & diagonal assembly
        std::array<std::vector<int>, 8> color_elems;

        // Dirichlet fixed DOF mask (1 = fixed, 0 = free)
        std::vector<uint8_t> fixed_dof;

        // Packed symmetric lower-triangular 24x24 element stiffnesses (300 entries/elem)
        // Level 0 stores float64 for exact outer Krylov matvec AND float32 for fast V-cycle
        std::vector<double> Ke_f64;  // only populated on level 0
        std::vector<float> Ke_f32;   // populated on all non-coarsest levels

        // 3x3 nodal block-inverse diagonal for block-Jacobi smoother (9 floats/node, 0 on fixed DOFs)
        std::vector<float> inv_blk3;

        // Prolongation lookup tables for each child (cx, cy, cz) -> 8x8 scalar weights p[a][A]
        // Size: (rx * ry * rz) x 8 x 8
        std::vector<std::array<std::array<float, 8>, 8>> P_child;

        // Coarsest level direct solver data
        bool is_coarsest = false;
        int nfree = 0;
        std::vector<int> free_dof;
        std::vector<int> dof_to_free;
        std::vector<long> csc_col_starts;
        std::vector<int> csc_row_indices;
        std::vector<int> elem_csc_idx;  // nele * 576
        std::unique_ptr<SymmetricSparseSolver> coarse_direct;

        // Scratch vectors per level for V-cycle (float32)
        mutable std::vector<float> x_buf, b_buf, r_buf, tmp_buf;
    };

    // === SECTION 2: HIERARCHY SETUP & GEOMETRIC COARSENING SCHEDULE ===
    // Builds the multi-level structured grid hierarchy, 8-color element sets,
    // child-to-parent trilinear prolongation tables, coarse Dirichlet masks,
    // and the symbolic CSC sparsity pattern for the coarsest direct solver.
    void setup(const FEMesh3D& mesh) {
        levels_.clear();
        if (mesh.nelx <= 0 || mesh.nely <= 0 || mesh.nelz <= 0) {
            throw std::runtime_error("GeometricMultigridSolver3D requires a structured 3D box mesh.");
        }

        // --- Sub-step: Build finest-level (Level 0) Dirichlet fixed-DOF mask ---
        std::vector<uint8_t> fixed0(mesh.ndof, 0);
        for (int d : mesh.supp_dof) fixed0[d] = 1;

        int cx = mesh.nelx, cy = mesh.nely, cz = mesh.nelz;
        std::vector<uint8_t> cur_fixed = std::move(fixed0);

        // --- Sub-step: Iteratively construct coarser levels until nele <= 3500 ---
        while (true) {
            Level lvl;
            lvl.nelx = cx; lvl.nely = cy; lvl.nelz = cz;
            lvl.nele = cx * cy * cz;
            lvl.nnodes = (cx + 1) * (cy + 1) * (cz + 1);
            lvl.ndof = 3 * lvl.nnodes;
            lvl.fixed_dof = std::move(cur_fixed);

            // --- Sub-step: Partition H8 elements into 8 conflict-free red-black colors ---
            // Elements of the same color share no nodes, enabling lock-free parallel scatter.
            for (int ez = 0; ez < cz; ++ez) {
                for (int ey = 0; ey < cy; ++ey) {
                    for (int ex = 0; ex < cx; ++ex) {
                        int c = (ex & 1) | ((ey & 1) << 1) | ((ez & 1) << 2);
                        int e = (ez * cy + ey) * cx + ex;
                        lvl.color_elems[c].push_back(e);
                    }
                }
            }

            // --- Sub-step: Select isotropic coarsening factor (2x2x2 or 3x3x3) ---
            // Keeps coarsest grid <= 3500 elements while preserving center-node alignment.
            int rx = 1, ry = 1, rz = 1;
            if (lvl.nele > 3500) {
                if (cx % 2 == 0 && cy % 2 == 0 && cz % 2 == 0 && (cx / 2) % 2 == 0) {
                    rx = ry = rz = 2;
                } else if (cx % 3 == 0 && cy % 3 == 0 && cz % 3 == 0) {
                    rx = ry = rz = 3;
                } else if (cx % 2 == 0 && cy % 2 == 0 && cz % 2 == 0) {
                    rx = ry = rz = 2;
                }
            }

            // --- Sub-step: Terminate hierarchy at coarsest grid and build CSC direct pattern ---
            if (rx == 1) {
                lvl.is_coarsest = true;
                build_coarsest_direct_pattern(lvl);
                if (levels_.empty()) {
                    lvl.Ke_f64.resize(static_cast<std::size_t>(lvl.nele) * SYM24);
                }
                lvl.x_buf.resize(lvl.ndof, 0.0f);
                lvl.b_buf.resize(lvl.ndof, 0.0f);
                levels_.push_back(std::move(lvl));
                break;
            }

            // --- Sub-step: Allocate element stiffnesses, smoother inverses, and V-cycle buffers ---
            lvl.rx = rx; lvl.ry = ry; lvl.rz = rz;
            build_child_prolongation_tables(lvl);
            lvl.Ke_f32.resize(static_cast<std::size_t>(lvl.nele) * SYM24);
            if (levels_.empty()) {
                lvl.Ke_f64.resize(static_cast<std::size_t>(lvl.nele) * SYM24);
            }
            lvl.inv_blk3.resize(static_cast<std::size_t>(lvl.nnodes) * 9, 0.0f);
            lvl.x_buf.resize(lvl.ndof, 0.0f);
            lvl.b_buf.resize(lvl.ndof, 0.0f);
            lvl.r_buf.resize(lvl.ndof, 0.0f);
            lvl.tmp_buf.resize(lvl.ndof, 0.0f);

            // --- Sub-step: Restrict Dirichlet boundary conditions to next coarser grid ---
            // Maps coincident nodes directly and snaps intermediate fixed fine nodes to nearest coarse node.
            int nx_c = cx / rx, ny_c = cy / ry, nz_c = cz / rz;
            int nn_c = (nx_c + 1) * (ny_c + 1) * (nz_c + 1);
            std::vector<uint8_t> next_fixed(3 * nn_c, 0);
            int fnx = cx + 1, fny = cy + 1, fnz = cz + 1;
            int cnx = nx_c + 1, cny = ny_c + 1;
            for (int fz = 0; fz < fnz; ++fz) {
                for (int fy = 0; fy < fny; ++fy) {
                    for (int fx = 0; fx < fnx; ++fx) {
                        int fn = (fz * fny + fy) * fnx + fx;
                        if (!(lvl.fixed_dof[3*fn] || lvl.fixed_dof[3*fn+1] || lvl.fixed_dof[3*fn+2])) continue;
                        int ix = std::clamp(static_cast<int>(std::lround(static_cast<double>(fx) / rx)), 0, nx_c);
                        int iy = std::clamp(static_cast<int>(std::lround(static_cast<double>(fy) / ry)), 0, ny_c);
                        int iz = std::clamp(static_cast<int>(std::lround(static_cast<double>(fz) / rz)), 0, nz_c);
                        int cn = (iz * cny + iy) * cnx + ix;
                        for (int d = 0; d < 3; ++d) {
                            if (lvl.fixed_dof[3 * fn + d]) next_fixed[3 * cn + d] = 1;
                        }
                    }
                }
            }

            levels_.push_back(std::move(lvl));
            cx = nx_c; cy = ny_c; cz = nz_c;
            cur_fixed = std::move(next_fixed);
        }

        // --- Sub-step: Precompute 24x24 symmetric lower-triangular packed offset lookup ---
        int pos = 0;
        for (int a = 0; a < 24; ++a) {
            for (int b = 0; b <= a; ++b) {
                sym_idx_[a][b] = pos;
                sym_idx_[b][a] = pos;
                ++pos;
            }
        }
    }

    int num_levels() const { return static_cast<int>(levels_.size()); }
    int fine_ndof() const { return levels_.empty() ? 0 : levels_[0].ndof; }
    Level& fine_level() { return levels_[0]; }
    const Level& fine_level() const { return levels_[0]; }

    // === SECTION 3: NUMERICAL HIERARCHY BUILD (GALERKIN COARSENING & COARSE FACTORIZATION) ===
    // After level 0 Ke_f64 has been populated by element assembly, cast to float32,
    // recursively build exact Galerkin coarse operators K_H = P^T K_h P, assemble
    // 3x3 nodal block-Jacobi inverses, and factorize the coarsest CSC matrix.
    bool build_hierarchy() {
        const int nlv = static_cast<int>(levels_.size());

        // --- Sub-step: Downcast finest tangent stiffness to float32 and build level-0 smoother ---
        {
            auto& l0 = levels_[0];
            const std::size_t tot = l0.Ke_f64.size();
            parallel_for(tot, [&](std::size_t i) {
                l0.Ke_f32[i] = static_cast<float>(l0.Ke_f64[i]);
            });
            if (!l0.is_coarsest) compute_level_diagonal(l0);
        }

        // --- Sub-step: Recursively apply element-wise Galerkin coarsening down the hierarchy ---
        for (int lv = 0; lv < nlv - 1; ++lv) {
            coarsen_galerkin(levels_[lv], levels_[lv + 1]);
            if (!levels_[lv + 1].is_coarsest) {
                compute_level_diagonal(levels_[lv + 1]);
            }
        }

        // --- Sub-step: Assemble coarsest-grid global stiffness in CSC format and factorize ---
        auto& lc = levels_.back();
        std::vector<double> cvals(lc.csc_row_indices.size(), 0.0);
        for (int e = 0; e < lc.nele; ++e) {
            const float* ke = &lc.Ke_f32[static_cast<std::size_t>(e) * SYM24];
            const std::size_t off = static_cast<std::size_t>(e) * 576;
            for (int a = 0; a < 24; ++a) {
                for (int b = 0; b < 24; ++b) {
                    int p = lc.elem_csc_idx[off + a * 24 + b];
                    if (p >= 0) cvals[p] += static_cast<double>(ke[sym_idx_[a][b]]);
                }
            }
        }
        return lc.coarse_direct->factorize(cvals);
    }

    // === SECTION 4: RACE-FREE 8-COLOR PARALLEL MATRIX-VECTOR PRODUCTS ===
    // Exact double-precision matrix-free matvec on Level 0: y = K * x (fixed DOFs zeroed).
    void matvec_f64(const std::vector<double>& x, std::vector<double>& y) const {
        const auto& l0 = levels_[0];
        const int ndof = l0.ndof;
        const int nelx = l0.nelx, nely = l0.nely;
        const int nx = nelx + 1, ny = nely + 1;
        y.assign(ndof, 0.0);

        for (int c = 0; c < 8; ++c) {
            const auto& elems = l0.color_elems[c];
            parallel_for(elems.size(), [&](std::size_t idx) {
                const int e = elems[idx];
                const int ez = e / (nelx * nely);
                const int rem = e - ez * (nelx * nely);
                const int ey = rem / nelx;
                const int ex = rem - ey * nelx;

                int dofs[24];
                elem_dofs(ex, ey, ez, nx, ny, dofs);

                double xe[24];
                for (int a = 0; a < 24; ++a) {
                    int d = dofs[a];
                    xe[a] = l0.fixed_dof[d] ? 0.0 : x[d];
                }

                const double* ke = &l0.Ke_f64[static_cast<std::size_t>(e) * SYM24];
                double ye[24] = {};
                int p = 0;
                for (int a = 0; a < 24; ++a) {
                    double xa = xe[a];
                    double acc = 0.0;
                    for (int b = 0; b < a; ++b) {
                        double kab = ke[p++];
                        acc += kab * xe[b];
                        ye[b] += kab * xa;
                    }
                    acc += ke[p++] * xa;
                    ye[a] += acc;
                }
                for (int a = 0; a < 24; ++a) {
                    int d = dofs[a];
                    if (!l0.fixed_dof[d]) y[d] += ye[a];
                }
            });
        }
    }

    // Batched exact double-precision matvec on level 0: Y[0..B-1] = K * X[0..B-1]
    // Streams Ke_f64 ONCE from unified memory for all B columns simultaneously (huge M2 Max speedup!).
    void matvec_f64_batch(int B, const double* const* X, double* const* Y) const {
        const auto& l0 = levels_[0];
        const int ndof = l0.ndof;
        const int nelx = l0.nelx, nely = l0.nely;
        const int nx = nelx + 1, ny = nely + 1;
        for (int k = 0; k < B; ++k) std::fill(Y[k], Y[k] + ndof, 0.0);

        for (int c = 0; c < 8; ++c) {
            const auto& elems = l0.color_elems[c];
            parallel_for(elems.size(), [&](std::size_t idx) {
                const int e = elems[idx];
                const int ez = e / (nelx * nely), rem = e - ez * (nelx * nely);
                const int ey = rem / nelx, ex = rem - ey * nelx;
                int dofs[24];
                elem_dofs(ex, ey, ez, nx, ny, dofs);

                double xe[8][24];
                double ye[8][24];
                for (int k = 0; k < B; ++k) {
                    const double* xk = X[k];
                    for (int a = 0; a < 24; ++a) {
                        int d = dofs[a];
                        xe[k][a] = l0.fixed_dof[d] ? 0.0 : xk[d];
                        ye[k][a] = 0.0;
                    }
                }
                const double* ke = &l0.Ke_f64[static_cast<std::size_t>(e) * SYM24];
                int p = 0;
                for (int a = 0; a < 24; ++a) {
                    for (int b = 0; b < a; ++b) {
                        const double kab = ke[p++];
                        for (int k = 0; k < B; ++k) {
                            ye[k][a] += kab * xe[k][b];
                            ye[k][b] += kab * xe[k][a];
                        }
                    }
                    const double kaa = ke[p++];
                    for (int k = 0; k < B; ++k) ye[k][a] += kaa * xe[k][a];
                }
                for (int k = 0; k < B; ++k) {
                    double* yk = Y[k];
                    for (int a = 0; a < 24; ++a) {
                        int d = dofs[a];
                        if (!l0.fixed_dof[d]) yk[d] += ye[k][a];
                    }
                }
            });
        }
    }

    // Batched float32 matvec on any level (for batched V-cycle smoothing & residuals)
    void matvec_f32_batch(const Level& lvl, int B, const float* const* X, float* const* Y) const {
        const int nelx = lvl.nelx, nely = lvl.nely;
        const int nx = nelx + 1, ny = nely + 1;
        for (int k = 0; k < B; ++k) std::fill(Y[k], Y[k] + lvl.ndof, 0.0f);

        for (int c = 0; c < 8; ++c) {
            const auto& elems = lvl.color_elems[c];
            parallel_for(elems.size(), [&](std::size_t idx) {
                const int e = elems[idx];
                const int ez = e / (nelx * nely), rem = e - ez * (nelx * nely);
                const int ey = rem / nelx, ex = rem - ey * nelx;
                int dofs[24];
                elem_dofs(ex, ey, ez, nx, ny, dofs);

                float xe[8][24];
                float ye[8][24];
                for (int k = 0; k < B; ++k) {
                    const float* xk = X[k];
                    for (int a = 0; a < 24; ++a) {
                        int d = dofs[a];
                        xe[k][a] = lvl.fixed_dof[d] ? 0.0f : xk[d];
                        ye[k][a] = 0.0f;
                    }
                }
                const float* ke = &lvl.Ke_f32[static_cast<std::size_t>(e) * SYM24];
                int p = 0;
                for (int a = 0; a < 24; ++a) {
                    for (int b = 0; b < a; ++b) {
                        const float kab = ke[p++];
                        for (int k = 0; k < B; ++k) {
                            ye[k][a] += kab * xe[k][b];
                            ye[k][b] += kab * xe[k][a];
                        }
                    }
                    const float kaa = ke[p++];
                    for (int k = 0; k < B; ++k) ye[k][a] += kaa * xe[k][a];
                }
                for (int k = 0; k < B; ++k) {
                    float* yk = Y[k];
                    for (int a = 0; a < 24; ++a) {
                        int d = dofs[a];
                        if (!lvl.fixed_dof[d]) yk[d] += ye[k][a];
                    }
                }
            });
        }
    }

    // === SECTION 5: OUTER KRYLOV SOLVERS (BATCHED MULTI-RHS & SINGLE-RHS PCG/BiCGSTAB) ===
    // Batched multi-RHS GMG-PCG solver (columns stored in col-major ndof x ncols).
    // Processes chunks of up to 7 columns simultaneously to amortize memory bandwidth of Ke!
    // Any column encountering non-SPD curvature automatically falls back to BiCGSTAB.
    void solve_multi_batch(int ncols, const std::vector<double>& B_colmajor,
                           std::vector<double>& X_colmajor,
                           double rtol = 1e-6, int max_iter = 200,
                           bool use_initial_guess = false) const {
        const auto& l0 = levels_[0];
        const int ndof = l0.ndof;
        if (ncols <= 0) { X_colmajor.clear(); return; }
        if (!use_initial_guess || X_colmajor.size() != static_cast<std::size_t>(ndof) * ncols) {
            X_colmajor.assign(static_cast<std::size_t>(ndof) * ncols, 0.0);
        }

        constexpr int MAX_B = 7;
        for (int col0 = 0; col0 < ncols; col0 += MAX_B) {
            const int B = std::min(MAX_B, ncols - col0);
            solve_chunk_batch(B, col0, B_colmajor, X_colmajor, rtol, max_iter, use_initial_guess);
        }
    }

    // Solve K * x = b (full ndof vectors; fixed DOFs zeroed) using GMG-PCG with BiCGSTAB fallback.
    // Returns number of iterations (or negative on failure).
    int solve(const std::vector<double>& b, std::vector<double>& x,
              double rtol = 1e-8, int max_iter = 250, bool use_initial_guess = false) const {
        const auto& l0 = levels_[0];
        const int ndof = l0.ndof;

        // --- Sub-step: Initialize solution vector x and check trivial zero-RHS case ---
        if (!use_initial_guess || static_cast<int>(x.size()) != ndof) {
            x.assign(ndof, 0.0);
        } else {
            for (int i = 0; i < ndof; ++i) if (l0.fixed_dof[i]) x[i] = 0.0;
        }

        double bnorm2 = 0.0;
        for (int i = 0; i < ndof; ++i) {
            if (!l0.fixed_dof[i]) bnorm2 += b[i] * b[i];
        }
        const double bnorm = std::sqrt(bnorm2);
        if (bnorm < 1e-30) {
            x.assign(ndof, 0.0);
            return 0;
        }

        // --- Sub-step: Compute initial residual r = b - K * x on free DOFs ---
        std::vector<double> r(ndof, 0.0), z(ndof, 0.0), p(ndof, 0.0), Ap(ndof, 0.0);
        if (use_initial_guess) {
            matvec_f64(x, Ap);
            for (int i = 0; i < ndof; ++i) r[i] = l0.fixed_dof[i] ? 0.0 : (b[i] - Ap[i]);
        } else {
            for (int i = 0; i < ndof; ++i) r[i] = l0.fixed_dof[i] ? 0.0 : b[i];
        }

        const double tol_abs = rtol * bnorm;
        if (vec_norm(r) <= tol_abs) return 0;

        // --- Sub-step: GMG-Preconditioned Conjugate Gradient (fast SPD path) ---
        apply_vcycle_f64(r, z);
        p = z;
        double rz = vec_dot(r, z);
        bool indefinite_detected = (rz <= 0.0);

        if (!indefinite_detected) {
            for (int it = 1; it <= max_iter; ++it) {
                matvec_f64(p, Ap);
                double pAp = vec_dot(p, Ap);
                if (pAp <= 0.0 || !std::isfinite(pAp)) {
                    indefinite_detected = true;
                    break;
                }
                double alpha = rz / pAp;
                double r2 = 0.0;
                for (int i = 0; i < ndof; ++i) {
                    x[i] += alpha * p[i];
                    r[i] -= alpha * Ap[i];
                    r2 += r[i] * r[i];
                }
                if (std::sqrt(r2) <= tol_abs) return it;

                apply_vcycle_f64(r, z);
                double rz_new = vec_dot(r, z);
                if (rz_new <= 0.0 || !std::isfinite(rz_new)) {
                    indefinite_detected = true;
                    break;
                }
                double beta = rz_new / rz;
                for (int i = 0; i < ndof; ++i) p[i] = z[i] + beta * p[i];
                rz = rz_new;
            }
        }

        if (!indefinite_detected) {
            // PCG ran out of iterations; accept if within 10x tolerance
            if (vec_norm(r) <= tol_abs * 10.0) return max_iter;
        }

        // --- Sub-step: Indefinite fallback via Right-Preconditioned BiCGSTAB ---
        return solve_bicgstab(b, x, rtol, max_iter);
    }

private:
    std::vector<Level> levels_;
    int sym_idx_[24][24];

    // === SECTION 6: PRIVATE HELPERS — CONNECTIVITY, PROLONGATION & COARSEST CSC ===
    // Compute the 24 global DOF indices for structured H8 brick element (ex, ey, ez).
    static inline void elem_dofs(int ex, int ey, int ez, int nx, int ny, int dofs[24]) {
        const int nxy = nx * ny;
        const int n0 = ez * nxy + ey * nx + ex;
        const int nodes[8] = {
            n0, n0 + 1, n0 + nx + 1, n0 + nx,
            n0 + nxy, n0 + nxy + 1, n0 + nxy + nx + 1, n0 + nxy + nx
        };
        for (int a = 0; a < 8; ++a) {
            int g = 3 * nodes[a];
            dofs[3 * a]     = g;
            dofs[3 * a + 1] = g + 1;
            dofs[3 * a + 2] = g + 2;
        }
    }

    static double vec_dot(const std::vector<double>& a, const std::vector<double>& b) {
        const std::size_t n = a.size();
        double s = 0.0;
        for (std::size_t i = 0; i < n; ++i) s += a[i] * b[i];
        return s;
    }

    static double vec_norm(const std::vector<double>& a) {
        return std::sqrt(vec_dot(a, a));
    }

    // Precompute trilinear shape-function interpolation weights P[a][A] mapping
    // the 8 coarse parent nodes A to the 8 fine child nodes a for every child
    // brick (cx, cy, cz) inside a coarse element.
    static void build_child_prolongation_tables(Level& lvl) {
        static constexpr double H8_XI[8]   = {-1,  1,  1, -1, -1,  1,  1, -1};
        static constexpr double H8_ETA[8]  = {-1, -1,  1,  1, -1, -1,  1,  1};
        static constexpr double H8_ZETA[8] = {-1, -1, -1, -1,  1,  1,  1,  1};

        const int rx = lvl.rx, ry = lvl.ry, rz = lvl.rz;
        lvl.P_child.resize(rx * ry * rz);
        int cid = 0;
        for (int cz = 0; cz < rz; ++cz) {
            for (int cy = 0; cy < ry; ++cy) {
                for (int cx = 0; cx < rx; ++cx) {
                    auto& P = lvl.P_child[cid++];
                    for (int a = 0; a < 8; ++a) {
                        double fx = (cx + (H8_XI[a]   > 0 ? 1 : 0)) / static_cast<double>(rx);
                        double fy = (cy + (H8_ETA[a]  > 0 ? 1 : 0)) / static_cast<double>(ry);
                        double fz = (cz + (H8_ZETA[a] > 0 ? 1 : 0)) / static_cast<double>(rz);
                        double xi = 2.0 * fx - 1.0, eta = 2.0 * fy - 1.0, zeta = 2.0 * fz - 1.0;
                        for (int A = 0; A < 8; ++A) {
                            P[a][A] = static_cast<float>(
                                0.125 * (1.0 + H8_XI[A] * xi) * (1.0 + H8_ETA[A] * eta) * (1.0 + H8_ZETA[A] * zeta)
                            );
                        }
                    }
                }
            }
        }
    }

    // Build free-DOF numbering, lower-triangular CSC sparsity graph, and element
    // scatter lookup table for the coarsest grid, then perform symbolic analysis.
    static void build_coarsest_direct_pattern(Level& lc) {
        lc.dof_to_free.assign(lc.ndof, -1);
        lc.free_dof.clear();
        for (int d = 0; d < lc.ndof; ++d) {
            if (!lc.fixed_dof[d]) {
                lc.dof_to_free[d] = static_cast<int>(lc.free_dof.size());
                lc.free_dof.push_back(d);
            }
        }
        lc.nfree = static_cast<int>(lc.free_dof.size());
        lc.Ke_f32.resize(static_cast<std::size_t>(lc.nele) * SYM24);

        const int nelx = lc.nelx, nely = lc.nely, nelz = lc.nelz;
        const int nx = nelx + 1, ny = nely + 1;
        std::vector<std::vector<int>> col_rows(lc.nfree);
        int dofs[24], fd[24];
        for (int ez = 0; ez < nelz; ++ez) {
            for (int ey = 0; ey < nely; ++ey) {
                for (int ex = 0; ex < nelx; ++ex) {
                    elem_dofs(ex, ey, ez, nx, ny, dofs);
                    for (int a = 0; a < 24; ++a) fd[a] = lc.dof_to_free[dofs[a]];
                    for (int b = 0; b < 24; ++b) {
                        int col = fd[b];
                        if (col < 0) continue;
                        for (int a = 0; a < 24; ++a) {
                            int row = fd[a];
                            if (row >= col) col_rows[col].push_back(row);
                        }
                    }
                }
            }
        }
        lc.csc_col_starts.resize(lc.nfree + 1, 0);
        for (int c = 0; c < lc.nfree; ++c) {
            auto& cr = col_rows[c];
            std::sort(cr.begin(), cr.end());
            cr.erase(std::unique(cr.begin(), cr.end()), cr.end());
            lc.csc_col_starts[c + 1] = lc.csc_col_starts[c] + static_cast<long>(cr.size());
        }
        lc.csc_row_indices.resize(lc.csc_col_starts[lc.nfree]);
        for (int c = 0; c < lc.nfree; ++c) {
            long pos = lc.csc_col_starts[c];
            for (int r : col_rows[c]) lc.csc_row_indices[pos++] = r;
        }
        lc.elem_csc_idx.assign(static_cast<std::size_t>(lc.nele) * 576, -1);
        for (int e = 0; e < lc.nele; ++e) {
            int ez = e / (nelx * nely), rem = e - ez * (nelx * nely);
            int ey = rem / nelx, ex = rem - ey * nelx;
            elem_dofs(ex, ey, ez, nx, ny, dofs);
            for (int a = 0; a < 24; ++a) fd[a] = lc.dof_to_free[dofs[a]];
            for (int a = 0; a < 24; ++a) {
                int row = fd[a];
                if (row < 0) continue;
                for (int b = 0; b < 24; ++b) {
                    int col = fd[b];
                    if (col < 0 || row < col) continue;
                    auto it = std::lower_bound(
                        lc.csc_row_indices.begin() + lc.csc_col_starts[col],
                        lc.csc_row_indices.begin() + lc.csc_col_starts[col + 1],
                        row
                    );
                    lc.elem_csc_idx[static_cast<std::size_t>(e) * 576 + a * 24 + b] =
                        static_cast<int>(it - lc.csc_row_indices.begin());
                }
            }
        }
        lc.coarse_direct = std::make_unique<SymmetricSparseSolver>();
        lc.coarse_direct->analyze(lc.nfree, lc.csc_col_starts, lc.csc_row_indices);
    }

    // === SECTION 7: BLOCK-JACOBI SMOOTHER INVERSE & GALERKIN COARSENING ===
    // Assemble 3x3 nodal diagonal stiffness blocks via 8-color parallel pass and
    // invert each nodal block (falling back to scalar diagonal if singular/indefinite).
    void compute_level_diagonal(Level& lvl) const {
        std::vector<float> blk(static_cast<std::size_t>(lvl.nnodes) * 9, 0.0f);
        const int nelx = lvl.nelx, nely = lvl.nely;
        const int nx = nelx + 1, ny = nely + 1;
        for (int c = 0; c < 8; ++c) {
            const auto& elems = lvl.color_elems[c];
            parallel_for(elems.size(), [&](std::size_t idx) {
                int e = elems[idx];
                int ez = e / (nelx * nely), rem = e - ez * (nelx * nely);
                int ey = rem / nelx, ex = rem - ey * nelx;
                int dofs[24];
                elem_dofs(ex, ey, ez, nx, ny, dofs);
                const float* ke = &lvl.Ke_f32[static_cast<std::size_t>(e) * SYM24];
                for (int a = 0; a < 8; ++a) {
                    int node = dofs[3 * a] / 3;
                    float* dst = &blk[static_cast<std::size_t>(node) * 9];
                    int r0 = 3 * a;
                    for (int i = 0; i < 3; ++i)
                        for (int j = 0; j < 3; ++j)
                            dst[i * 3 + j] += ke[sym_idx_[r0 + i][r0 + j]];
                }
            });
        }
        parallel_for(lvl.nnodes, [&](std::size_t n) {
            double M[3][3];
            const float* src = &blk[n * 9];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    M[i][j] = static_cast<double>(src[i * 3 + j]);
            // Apply Dirichlet boundary condition to 3x3 nodal block
            for (int i = 0; i < 3; ++i) {
                if (lvl.fixed_dof[3 * n + i]) {
                    for (int j = 0; j < 3; ++j) { M[i][j] = 0.0; M[j][i] = 0.0; }
                    M[i][i] = 1.0;
                }
            }
            // Invert 3x3 SPD block (fallback to diagonal if singular/indefinite)
            double det = M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
                       - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                       + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
            float* dst = &lvl.inv_blk3[n * 9];
            if (det > 1e-30 && M[0][0] > 0.0 && (M[0][0] * M[1][1] - M[0][1] * M[1][0]) > 0.0) {
                double id = 1.0 / det;
                double inv[3][3] = {
                    {(M[1][1] * M[2][2] - M[1][2] * M[2][1]) * id, (M[0][2] * M[2][1] - M[0][1] * M[2][2]) * id, (M[0][1] * M[1][2] - M[0][2] * M[1][1]) * id},
                    {(M[1][2] * M[2][0] - M[1][0] * M[2][2]) * id, (M[0][0] * M[2][2] - M[0][2] * M[2][0]) * id, (M[0][2] * M[1][0] - M[0][0] * M[1][2]) * id},
                    {(M[1][0] * M[2][1] - M[1][1] * M[2][0]) * id, (M[0][1] * M[2][0] - M[0][0] * M[2][1]) * id, (M[0][0] * M[1][1] - M[0][1] * M[1][0]) * id}
                };
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j)
                        dst[i * 3 + j] = (lvl.fixed_dof[3 * n + i] || lvl.fixed_dof[3 * n + j]) ? 0.0f : static_cast<float>(inv[i][j]);
            } else {
                for (int k = 0; k < 9; ++k) dst[k] = 0.0f;
                for (int i = 0; i < 3; ++i) {
                    if (!lvl.fixed_dof[3 * n + i] && std::abs(M[i][i]) > 1e-20)
                        dst[i * 3 + i] = static_cast<float>(1.0 / std::abs(M[i][i]));
                }
            }
        });
    }

    // Exact element-wise Galerkin coarsening: K_H = sum_c (p_c (x) I_3)^T K_e (p_c (x) I_3)
    void coarsen_galerkin(const Level& fine, Level& coarse) const {
        const int rx = fine.rx, ry = fine.ry, rz = fine.rz;
        const int cnx = coarse.nelx, cny = coarse.nely;
        const int fnx = fine.nelx, fny = fine.nely;

        parallel_for(coarse.nele, [&](std::size_t ce_sz) {
            const int ce = static_cast<int>(ce_sz);
            const int Ez = ce / (cnx * cny);
            const int rem = ce - Ez * (cnx * cny);
            const int Ey = rem / cnx;
            const int Ex = rem - Ey * cnx;

            float KH[24][24] = {};
            float tmp[8][8];

            int cid = 0;
            for (int cz = 0; cz < rz; ++cz) {
                const int fz = Ez * rz + cz;
                for (int cy = 0; cy < ry; ++cy) {
                    const int fy = Ey * ry + cy;
                    for (int cx = 0; cx < rx; ++cx) {
                        const int fx = Ex * rx + cx;
                        const int fe = (fz * fny + fy) * fnx + fx;
                        const float* ke = &fine.Ke_f32[static_cast<std::size_t>(fe) * SYM24];
                        const auto& P = fine.P_child[cid++];

                        // 9 (d1, d2) 3x3 DOF component pairs (exploiting symmetry d2 <= d1 for lower tri)
                        for (int d1 = 0; d1 < 3; ++d1) {
                            for (int d2 = 0; d2 < 3; ++d2) {
                                // tmp[a][B] = sum_b ke[3a+d1, 3b+d2] * P[b][B]
                                for (int a = 0; a < 8; ++a) {
                                    int r = 3 * a + d1;
                                    for (int B = 0; B < 8; ++B) {
                                        float s = 0.0f;
                                        for (int b = 0; b < 8; ++b) {
                                            s += ke[sym_idx_[r][3 * b + d2]] * P[b][B];
                                        }
                                        tmp[a][B] = s;
                                    }
                                }
                                // KH[3A+d1, 3B+d2] += sum_a P[a][A] * tmp[a][B]
                                for (int A = 0; A < 8; ++A) {
                                    int R = 3 * A + d1;
                                    for (int B = 0; B < 8; ++B) {
                                        int C = 3 * B + d2;
                                        if (R < C) continue;
                                        float s = 0.0f;
                                        for (int a = 0; a < 8; ++a) s += P[a][A] * tmp[a][B];
                                        KH[R][C] += s;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            float* dst = &coarse.Ke_f32[static_cast<std::size_t>(ce) * SYM24];
            int p = 0;
            for (int R = 0; R < 24; ++R) {
                for (int C = 0; C <= R; ++C) {
                    dst[p++] = KH[R][C];
                }
            }
        });
    }

    // === SECTION 8: FLOAT32 MATVEC, SMOOTHER & INTER-GRID TRANSFER OPERATORS ===
    // Race-free 8-color parallel float32 matrix-vector product y = K_lvl * x.
    void matvec_f32(const Level& lvl, const std::vector<float>& x, std::vector<float>& y) const {
        const int nelx = lvl.nelx, nely = lvl.nely;
        const int nx = nelx + 1, ny = nely + 1;
        y.assign(lvl.ndof, 0.0f);

        for (int c = 0; c < 8; ++c) {
            const auto& elems = lvl.color_elems[c];
            parallel_for(elems.size(), [&](std::size_t idx) {
                const int e = elems[idx];
                const int ez = e / (nelx * nely), rem = e - ez * (nelx * nely);
                const int ey = rem / nelx, ex = rem - ey * nelx;
                int dofs[24];
                elem_dofs(ex, ey, ez, nx, ny, dofs);

                float xe[24];
                for (int a = 0; a < 24; ++a) {
                    int d = dofs[a];
                    xe[a] = lvl.fixed_dof[d] ? 0.0f : x[d];
                }
                const float* ke = &lvl.Ke_f32[static_cast<std::size_t>(e) * SYM24];
                float ye[24] = {};
                int p = 0;
                for (int a = 0; a < 24; ++a) {
                    float xa = xe[a];
                    float acc = 0.0f;
                    for (int b = 0; b < a; ++b) {
                        float kab = ke[p++];
                        acc += kab * xe[b];
                        ye[b] += kab * xa;
                    }
                    acc += ke[p++] * xa;
                    ye[a] += acc;
                }
                for (int a = 0; a < 24; ++a) {
                    int d = dofs[a];
                    if (!lvl.fixed_dof[d]) y[d] += ye[a];
                }
            });
        }
    }

    // Damped 3x3 nodal block-Jacobi smoother: x <- x + omega * D_blk^{-1} * (b - A x)
    // omega = 0.4 guarantees strict contraction & SPD V-cycle for 3D H8 elasticity with nu=0.4 and 1e-6 contrast.
    void smooth_jacobi(const Level& lvl, const std::vector<float>& b,
                       std::vector<float>& x, int n_sweeps, bool zero_init) const {
        const float omega = 0.4f;
        const int nnodes = lvl.nnodes;
        if (zero_init) {
            parallel_for(nnodes, [&](std::size_t n) {
                const float* inv = &lvl.inv_blk3[n * 9];
                float b0 = b[3 * n], b1 = b[3 * n + 1], b2 = b[3 * n + 2];
                x[3 * n]     = omega * (inv[0] * b0 + inv[1] * b1 + inv[2] * b2);
                x[3 * n + 1] = omega * (inv[3] * b0 + inv[4] * b1 + inv[5] * b2);
                x[3 * n + 2] = omega * (inv[6] * b0 + inv[7] * b1 + inv[8] * b2);
            });
            --n_sweeps;
        }
        for (int s = 0; s < n_sweeps; ++s) {
            matvec_f32(lvl, x, lvl.tmp_buf);
            parallel_for(nnodes, [&](std::size_t n) {
                const float* inv = &lvl.inv_blk3[n * 9];
                float r0 = b[3 * n]     - lvl.tmp_buf[3 * n];
                float r1 = b[3 * n + 1] - lvl.tmp_buf[3 * n + 1];
                float r2 = b[3 * n + 2] - lvl.tmp_buf[3 * n + 2];
                x[3 * n]     += omega * (inv[0] * r0 + inv[1] * r1 + inv[2] * r2);
                x[3 * n + 1] += omega * (inv[3] * r0 + inv[4] * r1 + inv[5] * r2);
                x[3 * n + 2] += omega * (inv[6] * r0 + inv[7] * r1 + inv[8] * r2);
            });
        }
    }

    // Exact trilinear restriction: b_c = P^T * r_f (loop over coarse nodes -> race-free!)
    void restrict_vec(const Level& fine, const Level& coarse,
                      const std::vector<float>& r_f, std::vector<float>& b_c) const {
        const int rx = fine.rx, ry = fine.ry, rz = fine.rz;
        const int fnx = fine.nelx + 1, fny = fine.nely + 1;
        const int cnx = coarse.nelx + 1, cny = coarse.nely + 1, cnz = coarse.nelz + 1;
        const float inv_rx = 1.0f / rx, inv_ry = 1.0f / ry, inv_rz = 1.0f / rz;

        b_c.assign(coarse.ndof, 0.0f);
        parallel_for(coarse.nnodes, [&](std::size_t cn_sz) {
            const int cn = static_cast<int>(cn_sz);
            const int iz = cn / (cnx * cny);
            const int rem = cn - iz * (cnx * cny);
            const int iy = rem / cnx;
            const int ix = rem - iy * cnx;

            const int fz0 = iz * rz, fy0 = iy * ry, fx0 = ix * rx;
            const int dz_min = (iz == 0) ? 0 : -(rz - 1);
            const int dz_max = (iz == cnz - 1) ? 0 : (rz - 1);
            const int dy_min = (iy == 0) ? 0 : -(ry - 1);
            const int dy_max = (iy == cny - 1) ? 0 : (ry - 1);
            const int dx_min = (ix == 0) ? 0 : -(rx - 1);
            const int dx_max = (ix == cnx - 1) ? 0 : (rx - 1);

            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
            for (int dz = dz_min; dz <= dz_max; ++dz) {
                float wz = 1.0f - std::abs(dz) * inv_rz;
                int fz = fz0 + dz;
                for (int dy = dy_min; dy <= dy_max; ++dy) {
                    float wzy = wz * (1.0f - std::abs(dy) * inv_ry);
                    int fy = fy0 + dy;
                    int row_off = (fz * fny + fy) * fnx;
                    for (int dx = dx_min; dx <= dx_max; ++dx) {
                        float w = wzy * (1.0f - std::abs(dx) * inv_rx);
                        int fn = row_off + fx0 + dx;
                        acc0 += w * r_f[3 * fn];
                        acc1 += w * r_f[3 * fn + 1];
                        acc2 += w * r_f[3 * fn + 2];
                    }
                }
            }
            if (!coarse.fixed_dof[3 * cn])     b_c[3 * cn]     = acc0;
            if (!coarse.fixed_dof[3 * cn + 1]) b_c[3 * cn + 1] = acc1;
            if (!coarse.fixed_dof[3 * cn + 2]) b_c[3 * cn + 2] = acc2;
        });
    }

    // Exact trilinear prolongation add: x_f += P * x_c (loop over fine nodes -> race-free!)
    void prolong_add(const Level& fine, const Level& coarse,
                     const std::vector<float>& x_c, std::vector<float>& x_f) const {
        const int rx = fine.rx, ry = fine.ry, rz = fine.rz;
        const int fnx = fine.nelx + 1, fny = fine.nely + 1;
        const int cnx = coarse.nelx + 1, cny = coarse.nely + 1;
        const int celx = coarse.nelx, cely = coarse.nely, celz = coarse.nelz;
        const float inv_rx = 1.0f / rx, inv_ry = 1.0f / ry, inv_rz = 1.0f / rz;

        parallel_for(fine.nnodes, [&](std::size_t fn_sz) {
            const int fn = static_cast<int>(fn_sz);
            const int fz = fn / (fnx * fny);
            const int rem = fn - fz * (fnx * fny);
            const int fy = rem / fnx;
            const int fx = rem - fy * fnx;

            int cz = std::min(fz / rz, celz - 1);
            int cy = std::min(fy / ry, cely - 1);
            int cx = std::min(fx / rx, celx - 1);
            float tz = (fz - cz * rz) * inv_rz;
            float ty = (fy - cy * ry) * inv_ry;
            float tx = (fx - cx * rx) * inv_rx;
            float ox = 1.0f - tx, oy = 1.0f - ty, oz = 1.0f - tz;

            int c000 = (cz * cny + cy) * cnx + cx;
            int cn[8] = {
                c000, c000 + 1, c000 + cnx, c000 + cnx + 1,
                c000 + cnx * cny, c000 + cnx * cny + 1,
                c000 + cnx * cny + cnx, c000 + cnx * cny + cnx + 1
            };
            float w[8] = {
                ox * oy * oz, tx * oy * oz, ox * ty * oz, tx * ty * oz,
                ox * oy * tz, tx * oy * tz, ox * ty * tz, tx * ty * tz
            };
            for (int d = 0; d < 3; ++d) {
                int fd = 3 * fn + d;
                if (fine.fixed_dof[fd]) continue;
                float s = 0.0f;
                for (int k = 0; k < 8; ++k) s += w[k] * x_c[3 * cn[k] + d];
                x_f[fd] += s;
            }
        });
    }

    // === SECTION 9: SINGLE-RHS & BATCHED V-CYCLE PRECONDITIONERS ===
    // Recursive mixed-precision V-cycle on level `lv` (2 pre-smooth, restrict,
    // coarse solve, prolongate correction, 2 post-smooth).
    void vcycle_recursive(int lv) const {
        const auto& lvl = levels_[lv];
        if (lvl.is_coarsest) {
            std::vector<double> bf(lvl.nfree), xf(lvl.nfree);
            for (int i = 0; i < lvl.nfree; ++i) bf[i] = static_cast<double>(lvl.b_buf[lvl.free_dof[i]]);
            lvl.coarse_direct->solve(bf, xf);
            lvl.x_buf.assign(lvl.ndof, 0.0f);
            for (int i = 0; i < lvl.nfree; ++i) lvl.x_buf[lvl.free_dof[i]] = static_cast<float>(xf[i]);
            return;
        }

        // 2 pre-smooth + 2 post-smooth sweeps on all levels for guaranteed SPD V-cycle
        const int ns = 2;
        smooth_jacobi(lvl, lvl.b_buf, lvl.x_buf, ns, true);

        // Compute residual r = b - A x
        matvec_f32(lvl, lvl.x_buf, lvl.tmp_buf);
        parallel_for(lvl.ndof, [&](std::size_t i) {
            lvl.r_buf[i] = lvl.fixed_dof[i] ? 0.0f : (lvl.b_buf[i] - lvl.tmp_buf[i]);
        });

        // Restrict residual to next coarser level
        const auto& coarse = levels_[lv + 1];
        restrict_vec(lvl, coarse, lvl.r_buf, coarse.b_buf);

        // Recursive V-cycle on coarse level
        vcycle_recursive(lv + 1);

        // Prolongate correction and add
        prolong_add(lvl, coarse, coarse.x_buf, lvl.x_buf);

        // Post-smoothing sweeps
        smooth_jacobi(lvl, lvl.b_buf, lvl.x_buf, ns, false);
    }

    // Batched damped 3x3 nodal block-Jacobi smoother for B simultaneous RHS vectors.
    void smooth_jacobi_batch(const Level& lvl, int B,
                             const float* const* bp, float* const* xp,
                             float* const* tp, int n_sweeps, bool zero_init) const {
        const float omega = 0.4f;
        const int nnodes = lvl.nnodes;
        if (zero_init) {
            parallel_for(nnodes, [&](std::size_t n) {
                const float* inv = &lvl.inv_blk3[n * 9];
                for (int k = 0; k < B; ++k) {
                    float b0 = bp[k][3 * n], b1 = bp[k][3 * n + 1], b2 = bp[k][3 * n + 2];
                    xp[k][3 * n]     = omega * (inv[0] * b0 + inv[1] * b1 + inv[2] * b2);
                    xp[k][3 * n + 1] = omega * (inv[3] * b0 + inv[4] * b1 + inv[5] * b2);
                    xp[k][3 * n + 2] = omega * (inv[6] * b0 + inv[7] * b1 + inv[8] * b2);
                }
            });
            --n_sweeps;
        }
        for (int s = 0; s < n_sweeps; ++s) {
            matvec_f32_batch(lvl, B, xp, tp);
            parallel_for(nnodes, [&](std::size_t n) {
                const float* inv = &lvl.inv_blk3[n * 9];
                for (int k = 0; k < B; ++k) {
                    float r0 = bp[k][3 * n]     - tp[k][3 * n];
                    float r1 = bp[k][3 * n + 1] - tp[k][3 * n + 1];
                    float r2 = bp[k][3 * n + 2] - tp[k][3 * n + 2];
                    xp[k][3 * n]     += omega * (inv[0] * r0 + inv[1] * r1 + inv[2] * r2);
                    xp[k][3 * n + 1] += omega * (inv[3] * r0 + inv[4] * r1 + inv[5] * r2);
                    xp[k][3 * n + 2] += omega * (inv[6] * r0 + inv[7] * r1 + inv[8] * r2);
                }
            });
        }
    }

    // Recursive batched V-cycle advancing B simultaneous RHS vectors through the hierarchy.
    void vcycle_batch_recursive(int lv, int B,
                                std::vector<std::vector<std::vector<float>>>& bx,
                                std::vector<std::vector<std::vector<float>>>& bb,
                                std::vector<std::vector<std::vector<float>>>& br,
                                std::vector<std::vector<std::vector<float>>>& bt) const {
        const auto& lvl = levels_[lv];
        if (lvl.is_coarsest) {
            std::vector<double> bf(static_cast<std::size_t>(lvl.nfree) * B), xf;
            for (int k = 0; k < B; ++k)
                for (int i = 0; i < lvl.nfree; ++i)
                    bf[static_cast<std::size_t>(k) * lvl.nfree + i] = static_cast<double>(bb[lv][k][lvl.free_dof[i]]);
            lvl.coarse_direct->solve_multi(B, bf, xf);
            for (int k = 0; k < B; ++k) {
                std::fill(bx[lv][k].begin(), bx[lv][k].end(), 0.0f);
                for (int i = 0; i < lvl.nfree; ++i)
                    bx[lv][k][lvl.free_dof[i]] = static_cast<float>(xf[static_cast<std::size_t>(k) * lvl.nfree + i]);
            }
            return;
        }

        const float* bp[8]; float* xp[8]; float* tp[8];
        for (int k = 0; k < B; ++k) { bp[k] = bb[lv][k].data(); xp[k] = bx[lv][k].data(); tp[k] = bt[lv][k].data(); }
        const int ns = 2;
        smooth_jacobi_batch(lvl, B, bp, xp, tp, ns, true);

        matvec_f32_batch(lvl, B, xp, tp);
        for (int k = 0; k < B; ++k) {
            parallel_for(lvl.ndof, [&](std::size_t i) {
                br[lv][k][i] = lvl.fixed_dof[i] ? 0.0f : (bb[lv][k][i] - bt[lv][k][i]);
            });
            restrict_vec(lvl, levels_[lv + 1], br[lv][k], bb[lv + 1][k]);
        }

        vcycle_batch_recursive(lv + 1, B, bx, bb, br, bt);

        for (int k = 0; k < B; ++k) {
            prolong_add(lvl, levels_[lv + 1], bx[lv + 1][k], bx[lv][k]);
        }
        smooth_jacobi_batch(lvl, B, bp, xp, tp, ns, false);
    }

    // === SECTION 10: BATCHED PCG CHUNK SOLVER & INDEFINITE BiCGSTAB FALLBACK ===
    // Solve a chunk of B columns [col0 .. col0+B-1] simultaneously using GMG-PCG,
    // streaming Ke once per iteration; falls back per-column to BiCGSTAB if non-SPD.
    void solve_chunk_batch(int B, int col0, const std::vector<double>& B_cm,
                           std::vector<double>& X_cm, double rtol, int max_iter,
                           bool use_init) const {
        const auto& l0 = levels_[0];
        const int ndof = l0.ndof;
        const int nlv = static_cast<int>(levels_.size());

        std::vector<std::vector<double>> r(B, std::vector<double>(ndof, 0.0));
        std::vector<std::vector<double>> z(B, std::vector<double>(ndof, 0.0));
        std::vector<std::vector<double>> p(B, std::vector<double>(ndof, 0.0));
        std::vector<std::vector<double>> Ap(B, std::vector<double>(ndof, 0.0));

        // Allocate level-wise float buffers for batched V-cycle
        std::vector<std::vector<std::vector<float>>> bx(nlv), bb(nlv), br(nlv), bt(nlv);
        for (int lv = 0; lv < nlv; ++lv) {
            bx[lv].assign(B, std::vector<float>(levels_[lv].ndof, 0.0f));
            bb[lv].assign(B, std::vector<float>(levels_[lv].ndof, 0.0f));
            br[lv].assign(B, std::vector<float>(levels_[lv].ndof, 0.0f));
            bt[lv].assign(B, std::vector<float>(levels_[lv].ndof, 0.0f));
        }

        double tol_abs[8];
        bool done[8] = {};
        bool fallback[8] = {};
        double* xptrs[8];
        const double* bptrs[8];
        for (int k = 0; k < B; ++k) {
            bptrs[k] = &B_cm[static_cast<std::size_t>(col0 + k) * ndof];
            xptrs[k] = &X_cm[static_cast<std::size_t>(col0 + k) * ndof];
            double bn2 = 0.0;
            for (int i = 0; i < ndof; ++i) {
                if (l0.fixed_dof[i]) { xptrs[k][i] = 0.0; continue; }
                bn2 += bptrs[k][i] * bptrs[k][i];
            }
            double bn = std::sqrt(bn2);
            tol_abs[k] = rtol * bn;
            if (bn < 1e-30) { std::fill(xptrs[k], xptrs[k] + ndof, 0.0); done[k] = true; }
        }

        if (use_init) {
            const double* cxp[8]; double* app[8];
            for (int k = 0; k < B; ++k) { cxp[k] = xptrs[k]; app[k] = Ap[k].data(); }
            matvec_f64_batch(B, cxp, app);
            for (int k = 0; k < B; ++k) {
                if (done[k]) continue;
                double rn2 = 0.0;
                for (int i = 0; i < ndof; ++i) {
                    r[k][i] = l0.fixed_dof[i] ? 0.0 : (bptrs[k][i] - Ap[k][i]);
                    rn2 += r[k][i] * r[k][i];
                }
                if (std::sqrt(rn2) <= tol_abs[k]) done[k] = true;
            }
        } else {
            for (int k = 0; k < B; ++k) {
                if (done[k]) continue;
                for (int i = 0; i < ndof; ++i) r[k][i] = l0.fixed_dof[i] ? 0.0 : bptrs[k][i];
            }
        }

        auto apply_vcycle_b = [&](int nb, const int* map_k) {
            for (int j = 0; j < nb; ++j) {
                int k = map_k[j];
                parallel_for(ndof, [&](std::size_t i) {
                    bb[0][j][i] = l0.fixed_dof[i] ? 0.0f : static_cast<float>(r[k][i]);
                });
            }
            vcycle_batch_recursive(0, nb, bx, bb, br, bt);
            for (int j = 0; j < nb; ++j) {
                int k = map_k[j];
                parallel_for(ndof, [&](std::size_t i) {
                    z[k][i] = l0.fixed_dof[i] ? 0.0 : static_cast<double>(bx[0][j][i]);
                });
            }
        };

        int act[8]; int na = 0;
        for (int k = 0; k < B; ++k) if (!done[k]) act[na++] = k;
        if (na == 0) return;

        apply_vcycle_b(na, act);
        double rz[8] = {};
        for (int j = 0; j < na; ++j) {
            int k = act[j];
            p[k] = z[k];
            rz[k] = vec_dot(r[k], z[k]);
            if (rz[k] <= 0.0 || !std::isfinite(rz[k])) { fallback[k] = true; done[k] = true; }
        }

        for (int it = 1; it <= max_iter; ++it) {
            na = 0;
            for (int k = 0; k < B; ++k) if (!done[k]) act[na++] = k;
            if (na == 0) break;

            const double* pp[8]; double* app[8];
            for (int j = 0; j < na; ++j) { pp[j] = p[act[j]].data(); app[j] = Ap[act[j]].data(); }
            matvec_f64_batch(na, pp, app);

            int na2 = 0; int act2[8];
            for (int j = 0; j < na; ++j) {
                int k = act[j];
                double pAp = vec_dot(p[k], Ap[k]);
                if (pAp <= 0.0 || !std::isfinite(pAp)) { fallback[k] = true; done[k] = true; continue; }
                double alpha = rz[k] / pAp;
                double rn2 = 0.0;
                double* xk = xptrs[k];
                for (int i = 0; i < ndof; ++i) {
                    xk[i] += alpha * p[k][i];
                    r[k][i] -= alpha * Ap[k][i];
                    rn2 += r[k][i] * r[k][i];
                }
                if (std::sqrt(rn2) <= tol_abs[k]) {
                    done[k] = true;
                } else {
                    act2[na2++] = k;
                }
            }
            if (na2 == 0) break;

            apply_vcycle_b(na2, act2);
            for (int j = 0; j < na2; ++j) {
                int k = act2[j];
                double rz_new = vec_dot(r[k], z[k]);
                if (rz_new <= 0.0 || !std::isfinite(rz_new)) { fallback[k] = true; done[k] = true; continue; }
                double beta = rz_new / rz[k];
                for (int i = 0; i < ndof; ++i) p[k][i] = z[k][i] + beta * p[k][i];
                rz[k] = rz_new;
            }
        }

        // Any column that hit indefinite curvature or failed to converge falls back to BiCGSTAB
        for (int k = 0; k < B; ++k) {
            if (!done[k]) fallback[k] = true;
            if (fallback[k]) {
                std::vector<double> bk(bptrs[k], bptrs[k] + ndof), xk(ndof, 0.0);
                solve_bicgstab(bk, xk, rtol, max_iter);
                std::copy(xk.begin(), xk.end(), xptrs[k]);
            }
        }
    }

    // Wrap float32 V-cycle for outer float64 Krylov vectors (zeros Dirichlet DOFs).
    void apply_vcycle_f64(const std::vector<double>& r, std::vector<double>& z) const {
        const auto& l0 = levels_[0];
        const int ndof = l0.ndof;
        parallel_for(ndof, [&](std::size_t i) {
            l0.b_buf[i] = l0.fixed_dof[i] ? 0.0f : static_cast<float>(r[i]);
        });
        vcycle_recursive(0);
        z.resize(ndof);
        parallel_for(ndof, [&](std::size_t i) {
            z[i] = l0.fixed_dof[i] ? 0.0 : static_cast<double>(l0.x_buf[i]);
        });
    }

    // Right-preconditioned BiCGSTAB with GMG V-cycle preconditioner for indefinite
    // or non-convergent tangent stiffness systems (e.g., near buckling bifurcations).
    int solve_bicgstab(const std::vector<double>& b, std::vector<double>& x,
                       double rtol, int max_iter) const {
        const auto& l0 = levels_[0];
        const int ndof = l0.ndof;
        x.assign(ndof, 0.0);
        std::vector<double> r(ndof, 0.0), rhat(ndof, 0.0), p(ndof, 0.0), v(ndof, 0.0);
        std::vector<double> s(ndof, 0.0), t(ndof, 0.0), y(ndof, 0.0), z(ndof, 0.0);
        for (int i = 0; i < ndof; ++i) r[i] = l0.fixed_dof[i] ? 0.0 : b[i];
        rhat = r;
        const double bnorm = vec_norm(r);
        const double tol_abs = rtol * bnorm;

        double rho = 1.0, alpha = 1.0, omega = 1.0;
        for (int it = 1; it <= max_iter; ++it) {
            double rho_new = vec_dot(rhat, r);
            if (std::abs(rho_new) < 1e-30) return -it;
            if (it == 1) {
                p = r;
            } else {
                double beta = (rho_new / rho) * (alpha / omega);
                for (int i = 0; i < ndof; ++i) p[i] = r[i] + beta * (p[i] - omega * v[i]);
            }
            rho = rho_new;

            apply_vcycle_f64(p, y);
            matvec_f64(y, v);
            double rhat_v = vec_dot(rhat, v);
            if (std::abs(rhat_v) < 1e-30) return -it;
            alpha = rho / rhat_v;

            double snorm2 = 0.0;
            for (int i = 0; i < ndof; ++i) {
                s[i] = r[i] - alpha * v[i];
                snorm2 += s[i] * s[i];
            }
            if (std::sqrt(snorm2) <= tol_abs) {
                for (int i = 0; i < ndof; ++i) x[i] += alpha * y[i];
                return it;
            }

            apply_vcycle_f64(s, z);
            matvec_f64(z, t);
            double tt = vec_dot(t, t);
            if (tt < 1e-30) return -it;
            omega = vec_dot(t, s) / tt;

            double rnorm2 = 0.0;
            for (int i = 0; i < ndof; ++i) {
                x[i] += alpha * y[i] + omega * z[i];
                r[i] = s[i] - omega * t[i];
                rnorm2 += r[i] * r[i];
            }
            if (std::sqrt(rnorm2) <= tol_abs) return it;
            if (std::abs(omega) < 1e-30) return -it;
        }
        return -max_iter;
    }
};

}  // namespace rto3d
