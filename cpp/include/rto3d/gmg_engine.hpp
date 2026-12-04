// ============================================================================
//  gmg_engine.hpp — Memory-Lean 3D GMG Assembly, Nonlinear FEA, UQ & Adjoints
// ============================================================================
// Mirrors `nonlinear_solver.hpp` and `uq_sensitivity.hpp` for ultra-large 3D
// structured H8 grids (40x40x120 up to 60x60x180 = 2.02M DOFs) solved via the
// Matrix-Free / Element-Galerkin Geometric Multigrid (GMG) engine.
//
// Key memory-saving optimizations relative to the direct CSC path:
//   - Skips global CSC matrix and full element connectivity storage (~4.5 GB saved)
//   - Recomputes 9x9 Gauss-point tangent A4 on the fly instead of storing `eleA`
//   - Uses 8-color red-black element scatter directly into global RHS arrays
//   - Reuses warm-start Krylov caches (`GMGWarmCache3D`) across MMA iterations
//   - Scales a single `base_mu` adjoint vector instead of storing `mukl` (ndof x n_pairs)
//
// Major sections in this header:
//   1. Warm-Start Cache & Lightweight Structured Pinned-Column Mesh Builder
//   2. 8-Color Matrix-Free Element Assembly directly into GMG Level-0 Ke_f64
//   3. GMG Incremental Nonlinear FEA Solver (Warm-Start + Adaptive Stepping + LEI)
//   4. On-the-Fly Deterministic Adjoint Sensitivity & Evaluation
//   5. Memory-Lean Robust UQ + Coupled Adjoint Evaluation (Batched GMG-PCG)
//   6. Streaming Binary Archive Writer for Structured GMG Meshes
// ============================================================================

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "config.hpp"
#include "constitutive.hpp"
#include "element.hpp"
#include "filters.hpp"
#include "io_xdmf.hpp"
#include "logger.hpp"
#include "mesh.hpp"
#include "mma.hpp"
#include "multigrid_solver.hpp"
#include "nonlinear_solver.hpp"
#include "parallel.hpp"
#include "random_field.hpp"
#include "uq_sensitivity.hpp"

namespace rto3d {

// === SECTION 1: GMG WARM-START CACHE & STRUCTURED MESH UTILITIES ===

// Persistent Krylov initial-guess cache reused between consecutive MMA iterations
// to dramatically cut GMG-PCG iterations for both nonlinear FEA and UQ/adjoints.
struct GMGWarmCache3D {
    std::vector<double> u;          // Previous nominal displacement field (ndof)
    std::vector<double> du_dxi;     // Previous 1st-order UQ states (ndof x m)
    std::vector<double> d2u_dxi2;   // Previous 2nd-order UQ states (ndof x n_pairs)
    std::vector<double> base_mu;    // Previous unit-load adjoint K_T^{-1}(-F_ext) (ndof)
    std::vector<double> lambdak;    // Previous 1st-order adjoint states (ndof x m)
    std::vector<double> lambda0;    // Previous nominal adjoint state (ndof)
};

// Compute the 24 global DOF indices for structured H8 element `e` on the fly
// (avoids storing an explicit nele x 8 connectivity table).
inline void structured_elem_dofs(int e, int nelx, int nely, int dofs[24]) {
    const int nx = nelx + 1, ny = nely + 1;
    const int nxy = nx * ny;
    const int ez = e / (nelx * nely);
    const int rem = e - ez * (nelx * nely);
    const int ey = rem / nelx;
    const int ex = rem - ey * nelx;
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

// Lightweight structured 3D pinned column mesh builder (skips CSC build for GMG -> saves ~4.5 GB on 60x60x180)
inline FEMesh3D build_pinned_column_mesh_3d_gmg(
    int nelx, int nely, int nelz,
    double Lx = 1200.0, double Ly = 1200.0, double Lz = 3600.0,
    double total_fz = -8500.0, double pad_hw = 120.0) {
    FEMesh3D m;
    m.nelx = nelx; m.nely = nely; m.nelz = nelz;
    const int nx = nelx + 1, ny = nely + 1, nz = nelz + 1;
    const double dx = Lx / nelx, dy = Ly / nely, dz = Lz / nelz;
    auto nid = [&](int ix, int iy, int iz) { return (iz * ny + iy) * nx + ix; };

    m.nnodes = nx * ny * nz;
    m.nele = nelx * nely * nelz;
    m.ndof = 3 * m.nnodes;

    m.coords.resize(m.nnodes);
    parallel_for(nz, [&](std::size_t iz) {
        for (int iy = 0; iy < ny; ++iy)
            for (int ix = 0; ix < nx; ++ix)
                m.coords[nid(ix, iy, static_cast<int>(iz))] = {ix * dx, iy * dy, static_cast<double>(iz) * dz};
    });

    m.centroids.resize(m.nele);
    parallel_for(nelz, [&](std::size_t ez) {
        for (int ey = 0; ey < nely; ++ey)
            for (int ex = 0; ex < nelx; ++ex)
                m.centroids[(static_cast<int>(ez) * nely + ey) * nelx + ex] = {
                    (ex + 0.5) * dx, (ey + 0.5) * dy, (static_cast<double>(ez) + 0.5) * dz
                };
    });

    // Store conn[0] for uniform H8 element data precomputation
    m.conn.resize(1);
    m.conn[0] = {nid(0,0,0), nid(1,0,0), nid(1,1,0), nid(0,1,0),
                 nid(0,0,1), nid(1,0,1), nid(1,1,1), nid(0,1,1)};

    int ixc = nelx / 2, iyc = nely / 2;
    int off_x = std::max(1, static_cast<int>(std::lround(pad_hw / dx)));
    int off_y = std::max(1, static_cast<int>(std::lround(pad_hw / dy)));
    int bot_c = nid(ixc, iyc, 0);
    int top_c = nid(ixc, iyc, nelz);
    m.supp_x = {bot_c, nid(ixc, iyc - off_y, 0), nid(ixc, iyc + off_y, 0), top_c};
    m.supp_y = {bot_c, nid(ixc - off_x, iyc, 0), nid(ixc + off_x, iyc, 0), top_c};
    m.supp_z = {bot_c};

    std::vector<char> is_fixed(m.ndof, 0);
    for (int n : m.supp_x) is_fixed[3 * n] = 1;
    for (int n : m.supp_y) is_fixed[3 * n + 1] = 1;
    for (int n : m.supp_z) is_fixed[3 * n + 2] = 1;
    m.dof_to_free.assign(m.ndof, -1);
    for (int d = 0; d < m.ndof; ++d) {
        if (is_fixed[d]) {
            m.supp_dof.push_back(d);
        } else {
            m.dof_to_free[d] = static_cast<int>(m.free_dof.size());
            m.free_dof.push_back(d);
        }
    }
    m.nfree = static_cast<int>(m.free_dof.size());

    std::vector<int> loaded;
    for (int iy = 0; iy < ny; ++iy) {
        if (std::abs(iy * dy - 0.5 * Ly) <= pad_hw + 1e-6) {
            for (int ix = 0; ix < nx; ++ix) {
                if (std::abs(ix * dx - 0.5 * Lx) <= pad_hw + 1e-6) loaded.push_back(nid(ix, iy, nelz));
            }
        }
    }
    double fz_n = total_fz / static_cast<double>(loaded.size());
    for (int n : loaded) m.nodal_loads.push_back({n, 0.0, 0.0, fz_n});
    m.rebuild_load_vector();
    return m;
}

// === SECTION 2: 8-COLOR PARALLEL MATRIX-FREE ASSEMBLY INTO GMG LEVEL 0 ===
// Evaluates finite-strain Neo-Hookean + LEI internal forces and 24x24 symmetric
// element tangent stiffnesses, writes lower-tri Ke directly into GMG level 0,
// scatters F_int lock-free by color, and rebuilds the Galerkin MG hierarchy.
// Skips global CSC & eleA storage to keep peak RAM minimal on 2M-DOF meshes.
inline bool assemble_gmg_3d(
    const std::vector<double>& u,
    const FEMesh3D& mesh,
    const ElementBank3D& elem_bank,
    GeometricMultigridSolver3D& gmg,
    const std::vector<double>& xPhys,
    const std::vector<double>& c_vec,
    const std::vector<double>& E0_vec,
    const MaterialConfig3D& mat,
    double pE,
    double pEL,
    std::vector<double>& F_int,
    std::vector<double>& eleF,
    std::vector<double>& eleP,
    std::vector<double>& eleEnergy) {
    const int nele = mesh.nele;
    const int nelx = mesh.nelx, nely = mesh.nely;
    const double E_min = mat.E_min();
    const double dminL = mat.dminL;
    const double nu = mat.nu;
    const bool interp = mat.interp_flag;
    const double beta0 = mat.beta0;
    const double tolj = mat.tolj_gauss;

    eleF.resize(static_cast<std::size_t>(nele) * 8 * 9);
    eleP.resize(static_cast<std::size_t>(nele) * 8 * 9);
    eleEnergy.resize(nele);
    F_int.assign(mesh.ndof, 0.0);

    auto& Ke0 = gmg.fine_level().Ke_f64;
    std::atomic<int> any_bad{0};

    for (int col = 0; col < 8; ++col) {
        const auto& elems = gmg.fine_level().color_elems[col];
        parallel_for(elems.size(), [&](std::size_t idx) {
            if (any_bad.load(std::memory_order_relaxed)) return;
            const std::size_t e = static_cast<std::size_t>(elems[idx]);
            const auto& elem = elem_bank.at(e);

            const double xf = xPhys[e];
            const double E0 = E0_vec[e];
            const double E_simped = pow_d0(xf, pE) * (E0 - E_min) + E_min;
            const double E_minL = dminL * E0;
            const double E_simpedL = pow_d0(xf, pEL) * (E0 - E_minL) + E_minL;

            double gamma = 1.0, dg = 0.0, d2g = 0.0, d3g = 0.0;
            if (interp) heaviside_gamma_derivs(xf, c_vec[e], beta0, gamma, dg, d2g, d3g);
            const double g2 = gamma * gamma;
            const double om_g2 = 1.0 - g2;

            int dofs[24];
            structured_elem_dofs(static_cast<int>(e), nelx, nely, dofs);
            double ue[24];
            for (int a = 0; a < 24; ++a) ue[a] = u[dofs[a]];

            double p_nl[24] = {};
            double kt_nl[24][24] = {};
            double e_eng = 0.0;
            double Fv[9], Pt[9], At[9][9], tmp[9][24];

            for (int ipt = 0; ipt < 8; ++ipt) {
                const auto& B = elem.Bm[ipt];
                for (int r = 0; r < 9; ++r) {
                    double s = (r == 0 || r == 4 || r == 8) ? 1.0 : 0.0;
                    for (int a = 0; a < 24; ++a) s += gamma * B[r][a] * ue[a];
                    Fv[r] = s;
                }
                const double detF =
                    Fv[0] * (Fv[4] * Fv[8] - Fv[7] * Fv[5]) -
                    Fv[3] * (Fv[1] * Fv[8] - Fv[7] * Fv[2]) +
                    Fv[6] * (Fv[1] * Fv[5] - Fv[4] * Fv[2]);
                if (detF <= tolj || std::isnan(detF) || std::isinf(detF)) {
                    any_bad.store(1, std::memory_order_relaxed);
                    return;
                }

                const double psi = neo_hookean_P_A4_3d(Fv, E_simped, nu, Pt, At);
                const double dv = elem.dvol[ipt];
                e_eng += psi * dv;

                const std::size_t gp_off = (e * 8 + ipt) * 9;
                for (int r = 0; r < 9; ++r) {
                    eleF[gp_off + r] = Fv[r];
                    eleP[gp_off + r] = Pt[r];
                }

                for (int a = 0; a < 24; ++a) {
                    double acc = 0.0;
                    for (int r = 0; r < 9; ++r) acc += B[r][a] * Pt[r];
                    p_nl[a] += dv * acc;
                }
                for (int r = 0; r < 9; ++r) {
                    for (int b = 0; b < 24; ++b) {
                        double acc = 0.0;
                        for (int s = 0; s < 9; ++s) acc += At[r][s] * B[s][b];
                        tmp[r][b] = acc;
                    }
                }
                for (int a = 0; a < 24; ++a) {
                    for (int b = 0; b <= a; ++b) {
                        double acc = 0.0;
                        for (int r = 0; r < 9; ++r) acc += B[r][a] * tmp[r][b];
                        kt_nl[a][b] += dv * acc;
                    }
                }
            }

            double* ke_dst = &Ke0[e * GeometricMultigridSolver3D::SYM24];
            int pos = 0;
            double e_lin = 0.0;
            for (int a = 0; a < 24; ++a) {
                double pe_a = 0.0;
                for (int b = 0; b < 24; ++b) {
                    pe_a += (E_simpedL * elem.Ktl_ele[a][b]) * ue[b];
                }
                for (int b = 0; b <= a; ++b) {
                    ke_dst[pos++] = g2 * kt_nl[a][b] + om_g2 * (E_simpedL * elem.Ktl_ele[a][b]);
                }
                F_int[dofs[a]] += gamma * p_nl[a] + om_g2 * pe_a;
                e_lin += 0.5 * ue[a] * pe_a;
            }
            eleEnergy[e] = e_eng + om_g2 * e_lin;
        });
        if (any_bad.load()) return false;
    }

    return gmg.build_hierarchy();
}

// === SECTION 3: GMG INCREMENTAL NONLINEAR FEA SOLVER (WARM-START + ADAPTIVE + LEI) ===
// Solves static finite-strain equilibrium F_int(u) = F_ext using GMG-PCG/BiCGSTAB
// as the linear tangent solver. Attempts a single full-load warm-start step first,
// then falls back to zero-start adaptive load-stepping with LEI c-updates.
inline FEASolution3D solve_nonlinear_fea_gmg_3d(
    const FEMesh3D& mesh,
    const ElementBank3D& elem,
    GeometricMultigridSolver3D& gmg,
    const std::vector<double>& xPhys,
    const std::vector<double>& E0_vec,
    const MaterialConfig3D& mat,
    const NonlinearSolverConfig3D& solver_cfg,
    double pE,
    double pEL,
    double c_start,
    double gmg_nr_tol,
    const std::function<void(const std::string&)>& log_fn = nullptr,
    const std::vector<double>* u_init = nullptr) {
    const auto t0 = std::chrono::steady_clock::now();
    const int ndof = mesh.ndof;
    const auto& fixed_dof = gmg.fine_level().fixed_dof;
    const double c_init = std::max(mat.c0, c_start);
    std::vector<double> c_vec(mesh.nele, c_init);
    const int max_c_updates = mat.interp_flag ? solver_cfg.max_c_updates : 0;

    std::vector<double> P_full(ndof, 0.0);
    for (const auto& ld : mesh.nodal_loads) {
        P_full[3 * ld.node]     += ld.fx;
        P_full[3 * ld.node + 1] += ld.fy;
        P_full[3 * ld.node + 2] += ld.fz;
    }

    int total_nr_iters = 0;
    std::vector<double> F_int, eleF, eleP, eleEnergy;
    std::vector<double> R(ndof, 0.0), du(ndof, 0.0);

    auto nr_step = [&](const std::vector<double>& u_prev, double lf,
                       std::vector<double>& u_cur, bool& distorted,
                       int& n_it, double& tol_out, std::vector<NRIterRecord3D>& nr_recs) -> bool {
        u_cur = u_prev;
        distorted = false;
        n_it = 0;
        tol_out = std::numeric_limits<double>::infinity();
        nr_recs.clear();

        if (!assemble_gmg_3d(u_cur, mesh, elem, gmg, xPhys, c_vec, E0_vec, mat, pE, pEL,
                             F_int, eleF, eleP, eleEnergy)) {
            distorted = true;
            return false;
        }

        double fext_n2 = 0.0, r0_n2 = 0.0;
        for (int i = 0; i < ndof; ++i) {
            if (fixed_dof[i]) { R[i] = 0.0; continue; }
            double fe = P_full[i] * lf;
            double ri = F_int[i] - fe;
            R[i] = -ri;
            fext_n2 += fe * fe;
            r0_n2 += ri * ri;
        }
        if (fext_n2 > 0.0 && std::sqrt(r0_n2 / fext_n2) < 1e-10) {
            tol_out = 0.0;
            return true;
        }

        for (int it = 1; it <= solver_cfg.max_iter; ++it) {
            n_it = it;
            int git = gmg.solve(R, du, gmg_nr_tol, 400, false);
            if (git < 0) {
                nr_recs.push_back({it, std::numeric_limits<double>::infinity(),
                                   std::numeric_limits<double>::infinity(),
                                   std::numeric_limits<double>::infinity(),
                                   std::numeric_limits<double>::infinity()});
                return false;
            }

            double du_n2 = 0.0;
            bool finite = true;
            for (int i = 0; i < ndof; ++i) {
                if (fixed_dof[i]) continue;
                if (!std::isfinite(du[i])) { finite = false; break; }
                du_n2 += du[i] * du[i];
                u_cur[i] += du[i];
            }
            if (!finite) return false;
            const double du_norm = std::sqrt(du_n2);

            if (!assemble_gmg_3d(u_cur, mesh, elem, gmg, xPhys, c_vec, E0_vec, mat, pE, pEL,
                                 F_int, eleF, eleP, eleEnergy)) {
                distorted = true;
                nr_recs.push_back({it, std::numeric_limits<double>::infinity(),
                                   std::numeric_limits<double>::infinity(), du_norm,
                                   std::numeric_limits<double>::infinity()});
                return false;
            }

            double en = 0.0, fn2 = 0.0;
            for (int i = 0; i < ndof; ++i) {
                if (fixed_dof[i]) { R[i] = 0.0; continue; }
                double ri = F_int[i] - P_full[i] * lf;
                R[i] = -ri;
                en += du[i] * ri;
                fn2 += ri * ri;
            }
            const double energy_norm = std::abs(en);
            const double force_norm = std::sqrt(fn2);
            tol_out = solver_cfg.tol_rforce ? force_norm : energy_norm;
            nr_recs.push_back({it, energy_norm, force_norm, du_norm, tol_out});
            if (tol_out < solver_cfg.tol_cr) return true;
        }
        return false;
    };

    // Warm-start fast path from previous optimization iteration
    if (u_init != nullptr && static_cast<int>(u_init->size()) == ndof) {
        std::vector<double> u_new(ndof, 0.0);
        bool dist = false; int n_it = 0; double tol = 0.0;
        std::vector<NRIterRecord3D> recs;
        if (nr_step(*u_init, 1.0, u_new, dist, n_it, tol, recs)) {
            total_nr_iters += n_it;
            LoadStepRecord3D sr{c_vec[0], 1, 1.0, 1.0, true, false, std::move(recs), tol, "GMG Warm-start"};
            emit_step_nr_table(log_fn, sr);
            FEASolution3D sol;
            sol.u = std::move(u_new);
            sol.F_ext = std::move(P_full);
            sol.F_int = std::move(F_int);
            sol.eleF = std::move(eleF);
            sol.eleP = std::move(eleP);
            sol.eleEnergy = std::move(eleEnergy);
            sol.c_vec = std::move(c_vec);
            sol.num_c_updates = mat.interp_flag
                ? static_cast<int>(std::llround((sol.c_vec[0] - mat.c0) / std::max(mat.dc, 1e-12))) : 0;
            sol.num_load_steps = 1;
            sol.total_nr_iters = total_nr_iters;
            sol.solve_time = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            sol.step_history.push_back(std::move(sr));
            return sol;
        }
        total_nr_iters += n_it;
    }

    // Standard zero-start adaptive load-stepping with LEI c-updates
    for (int c_iter = 0; c_iter <= max_c_updates; ++c_iter) {
        std::vector<double> u_prev(ndof, 0.0), u_new(ndof, 0.0);
        double load_ratio = 0.0;
        int step_count = 0;
        bool converged_all = false;
        std::vector<LoadStepRecord3D> step_history;
        double incr = solver_cfg.ini_incr;

        while (true) {
            double lf = std::min(1.0, load_ratio + incr);
            double dlf = lf - load_ratio;
            bool dist = false; int n_it = 0; double tol = 0.0;
            std::vector<NRIterRecord3D> recs;
            bool ok = nr_step(u_prev, lf, u_new, dist, n_it, tol, recs);
            total_nr_iters += n_it;
            if (ok) {
                u_prev.swap(u_new);
                load_ratio = lf;
                ++step_count;
                LoadStepRecord3D sr{c_vec[0], step_count, lf, dlf, true, false, std::move(recs), tol, ""};
                emit_step_nr_table(log_fn, sr);
                step_history.push_back(std::move(sr));
                if (load_ratio >= 1.0 - 1e-14) { converged_all = true; break; }
                if (n_it > solver_cfg.iter_d + solver_cfg.iter_buffer) {
                    incr *= std::sqrt(static_cast<double>(solver_cfg.iter_d) / n_it);
                } else {
                    incr = std::min(incr * solver_cfg.incr_factor, solver_cfg.max_incr);
                }
                incr = std::max(incr, solver_cfg.min_incr);
            } else {
                const double eff_min = (!mat.interp_flag || c_vec[0] >= 1.0)
                    ? solver_cfg.min_incr : std::max(solver_cfg.min_incr, 0.05);
                if (incr > eff_min * (1.0 + 1e-9)) {
                    double next_incr = std::max(0.5 * incr, eff_min);
                    LoadStepRecord3D sr{c_vec[0], step_count + 1, lf, dlf, false, dist, std::move(recs), tol, "Cutback"};
                    emit_step_nr_table(log_fn, sr);
                    step_history.push_back(std::move(sr));
                    incr = next_incr;
                } else {
                    converged_all = false;
                    break;
                }
            }
        }

        if (converged_all) {
            FEASolution3D sol;
            sol.u = std::move(u_prev);
            sol.F_ext = std::move(P_full);
            sol.F_int = std::move(F_int);
            sol.eleF = std::move(eleF);
            sol.eleP = std::move(eleP);
            sol.eleEnergy = std::move(eleEnergy);
            sol.c_vec = std::move(c_vec);
            sol.num_c_updates = mat.interp_flag
                ? static_cast<int>(std::llround((sol.c_vec[0] - mat.c0) / std::max(mat.dc, 1e-12))) : 0;
            sol.num_load_steps = step_count;
            sol.total_nr_iters = total_nr_iters;
            sol.solve_time = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            sol.step_history = std::move(step_history);
            return sol;
        }
        if (!mat.interp_flag || c_iter >= max_c_updates) {
            throw std::runtime_error("3D GMG nonlinear FEA failed after max c-updates.");
        }
        for (double& cv : c_vec) cv += mat.dc;
        if (c_vec[0] > mat.c_max) throw std::runtime_error("Heaviside cutoff c exceeded c_max.");
    }
    throw std::runtime_error("3D GMG nonlinear FEA failed.");
}

// === SECTION 4: DETERMINISTIC SENSITIVITY & EVALUATION (GMG PATH) ===
// Memory-lean deterministic sensitivity: recomputes Gauss-point tangent At on the
// fly from cached eleF so the large `eleA` array never needs to be allocated.
inline std::vector<double> compute_det_sensitivity_gmg_3d(
    const std::vector<double>& u,
    const std::vector<double>& lam,
    const FEMesh3D& mesh,
    const ElementBank3D& elem_bank,
    const std::vector<double>& xPhys,
    const std::vector<double>& c_vec,
    const std::vector<double>& E0_vec,
    const MaterialConfig3D& mat,
    double pE,
    double pEL,
    const std::vector<double>& eleF,
    const std::vector<double>& eleP) {
    const int nele = mesh.nele, nelx = mesh.nelx, nely = mesh.nely;
    const double E_min = mat.E_min(), dminL = mat.dminL;
    std::vector<double> sens(nele, 0.0);

    parallel_for(nele, [&](std::size_t e) {
        const auto& elem = elem_bank.at(e);
        const double xf = xPhys[e], E0 = E0_vec[e];
        const double E_simped = pow_d0(xf, pE) * (E0 - E_min) + E_min;
        const double dE_dxf = (E0 - E_min) * pow_d1(xf, pE);
        const double E_minL = dminL * E0;
        const double E_simpedL = pow_d0(xf, pEL) * (E0 - E_minL) + E_minL;
        const double dEL_dxf = (E0 - E_minL) * pow_d1(xf, pEL);

        double gamma = 1.0, dg = 0.0, d2g = 0.0, d3g = 0.0;
        if (mat.interp_flag) heaviside_gamma_derivs(xf, c_vec[e], mat.beta0, gamma, dg, d2g, d3g);

        int dofs[24];
        structured_elem_dofs(static_cast<int>(e), nelx, nely, dofs);
        double ue[24], le[24];
        for (int a = 0; a < 24; ++a) { ue[a] = u[dofs[a]]; le[a] = lam[dofs[a]]; }

        const double c_lin = -2.0 * gamma * dg * E_simpedL + (1.0 - gamma * gamma) * dEL_dxf;
        double lin_quad = 0.0;
        for (int a = 0; a < 24; ++a) {
            double acc = 0.0;
            for (int b = 0; b < 24; ++b) acc += elem.Ktl_ele[a][b] * ue[b];
            lin_quad += le[a] * acc;
        }
        double val = c_lin * lin_quad;

        const double coef_P = dg + gamma * dE_dxf / E_simped;
        const double coef_A = gamma * dg;
        double Bue[9], Ble[9], Pt_tmp[9], At[9][9];
        for (int ipt = 0; ipt < 8; ++ipt) {
            const auto& B = elem.Bm[ipt];
            const double dv = elem.dvol[ipt];
            const double* Fgp = &eleF[(e * 8 + ipt) * 9];
            const double* Pt  = &eleP[(e * 8 + ipt) * 9];
            neo_hookean_P_A4_3d(Fgp, E_simped, mat.nu, Pt_tmp, At);
            for (int r = 0; r < 9; ++r) {
                double s1 = 0.0, s2 = 0.0;
                for (int a = 0; a < 24; ++a) { s1 += B[r][a] * ue[a]; s2 += B[r][a] * le[a]; }
                Bue[r] = s1; Ble[r] = s2;
            }
            double dot_v = 0.0;
            for (int r = 0; r < 9; ++r) {
                double ab = 0.0;
                for (int s = 0; s < 9; ++s) ab += At[r][s] * Bue[s];
                dot_v += Ble[r] * (coef_P * Pt[r] + coef_A * ab);
            }
            val += dv * dot_v;
        }
        sens[e] = val;
    });
    return sens;
}

// Runs GMG nonlinear FEA, solves warm-started adjoint K_T * lambda0 = -F_ext,
// and computes deterministic compliance f0 and elemental sensitivity df0/dxPhys.
inline EvaluationResult3D evaluate_deterministic_gmg_3d(
    const std::vector<double>& xPhys,
    const FEMesh3D& mesh,
    const ElementBank3D& elem,
    GeometricMultigridSolver3D& gmg,
    const MaterialConfig3D& mat,
    const NonlinearSolverConfig3D& solver_cfg,
    double pE, double pEL, double c_start,
    double gmg_nr_tol, double gmg_uq_tol,
    GMGWarmCache3D& cache,
    const std::function<void(const std::string&)>& log_fn = nullptr) {
    std::vector<double> E0_vec(mesh.nele, mat.E);
    EvaluationResult3D res;
    const auto* u_warm = cache.u.empty() ? nullptr : &cache.u;
    res.fea = solve_nonlinear_fea_gmg_3d(
        mesh, elem, gmg, xPhys, E0_vec, mat, solver_cfg, pE, pEL, c_start, gmg_nr_tol, log_fn, u_warm
    );
    cache.u = res.fea.u;
    res.fea_time = res.fea.solve_time;

    const auto ta0 = std::chrono::steady_clock::now();
    const int ndof = mesh.ndof;
    const auto& fixed = gmg.fine_level().fixed_dof;
    double f0 = 0.0;
    std::vector<double> neg_P(ndof, 0.0);
    for (int i = 0; i < ndof; ++i) {
        if (!fixed[i]) {
            f0 += res.fea.F_ext[i] * res.fea.u[i];
            neg_P[i] = -res.fea.F_ext[i];
        }
    }
    bool warm_lam = (static_cast<int>(cache.lambda0.size()) == ndof);
    if (!warm_lam) cache.lambda0.assign(ndof, 0.0);
    gmg.solve(neg_P, cache.lambda0, gmg_uq_tol, 250, warm_lam);

    res.df0_dxPhys = compute_det_sensitivity_gmg_3d(
        res.fea.u, cache.lambda0, mesh, elem, xPhys, res.fea.c_vec, E0_vec, mat, pE, pEL, res.fea.eleF, res.fea.eleP
    );
    res.objective = res.mean_f = res.f0_nominal = f0;
    res.std_f = 0.0;
    res.uq_adj_time = std::chrono::duration<double>(std::chrono::steady_clock::now() - ta0).count();
    return res;
}

// === SECTION 5: ROBUST UQ & COUPLED ADJOINT EVALUATION (BATCHED GMG-PCG PATH) ===
// Memory-lean 8-color 3D Robust UQ + Coupled Adjoint using batched GMG-PCG (runs 60x60x180 in <6 GB RAM!)
// Stages:
//   1. Nominal nonlinear FEA via GMG
//   2. UQ1: 8-color scatter of -g_int1 + g_ext1 -> batched GMG solve for du/dxi (ndof x m)
//   3. UQ2: 8-color scatter of -g_int2 (with A6 contractions) -> batched GMG solve for d2u/dxi2
//   4. 2nd-order Taylor compliance statistics: E[f0], Std[f0], J = E[f0] + alpha*Std[f0]
//   5. Adjoint Level 1: single GMG solve for base_mu; implicit scaling mukl[:,p] = mu_coef[p]*base_mu
//   6. Adjoint Level 2: 8-color scatter of d(mukl.Rkl)/d(u0, du_k, xPhys) -> batched solve for lambdak
//   7. Adjoint Level 3: 8-color scatter of d(lambdak.Rk)/d(u0, xPhys) -> solve lambda0 & total dJ/dxPhys
inline EvaluationResult3D evaluate_robust_gmg_3d(
    const std::vector<double>& xPhys,
    const std::vector<double>& xopt,
    double beta_proj,
    bool proj_active,
    const FEMesh3D& mesh,
    const ElementBank3D& elem_bank,
    GeometricMultigridSolver3D& gmg,
    const MaterialConfig3D& mat,
    const UQConfig3D& uq_cfg,
    const UQData3D& uq_data,
    const NonlinearSolverConfig3D& solver_cfg,
    double pE, double pEL, double c_start,
    double gmg_nr_tol, double gmg_uq_tol,
    GMGWarmCache3D& cache,
    const std::function<void(const std::string&)>& log_fn = nullptr) {
    const int nele = mesh.nele, ndof = mesh.ndof;
    const int nelx = mesh.nelx, nely = mesh.nely;
    const int m = uq_data.m;
    const int n_pairs = (m * (m + 1)) / 2;
    const auto& fixed = gmg.fine_level().fixed_dof;

    EvaluationResult3D res;
    const auto* u_warm = cache.u.empty() ? nullptr : &cache.u;
    res.fea = solve_nonlinear_fea_gmg_3d(
        mesh, elem_bank, gmg, xPhys, uq_data.E0, mat, solver_cfg, pE, pEL, c_start, gmg_nr_tol, log_fn, u_warm
    );
    cache.u = res.fea.u;
    res.fea_time = res.fea.solve_time;

    const auto tu0 = std::chrono::steady_clock::now();
    const auto& u0 = res.fea.u;
    const auto& F_ext = res.fea.F_ext;
    const auto& eleF = res.fea.eleF;
    const auto& eleP = res.fea.eleP;
    const auto& c_vec = res.fea.c_vec;

    // --- 1. UQ1: 8-color direct scatter into rhs1 (ndof x m) ---
    std::vector<double> rhs1(static_cast<std::size_t>(ndof) * m, 0.0);
    for (int k = 0; k < m; ++k) {
        const std::size_t col = static_cast<std::size_t>(k) * ndof;
        for (int i = 0; i < ndof; ++i) {
            if (!fixed[i]) rhs1[col + i] = uq_data.g_ext1[col + i];
        }
    }
    for (int col_c = 0; col_c < 8; ++col_c) {
        const auto& elems = gmg.fine_level().color_elems[col_c];
        parallel_for(elems.size(), [&](std::size_t idx) {
            const int e = elems[idx];
            const auto& elem = elem_bank.at(e);
            auto d = compute_elem_scalar_derivs(e, xPhys[e], xopt[e], c_vec[e], uq_data.E0[e],
                                                mat, pE, pEL, uq_data, proj_active, beta_proj);
            int dofs[24];
            structured_elem_dofs(e, nelx, nely, dofs);
            double ue[24], kl_u[24], p_vec[24] = {}, k1_u[24] = {};
            for (int a = 0; a < 24; ++a) ue[a] = u0[dofs[a]];
            for (int a = 0; a < 24; ++a) {
                double acc = 0.0;
                for (int b = 0; b < 24; ++b) acc += elem.Ktl_ele[a][b] * ue[b];
                kl_u[a] = acc;
            }
            double Bue[9], At_Bue[9], Pt_tmp[9], At[9][9];
            for (int ipt = 0; ipt < 8; ++ipt) {
                const auto& B = elem.Bm[ipt];
                const double dv = elem.dvol[ipt];
                const double* Fgp = &eleF[(static_cast<std::size_t>(e) * 8 + ipt) * 9];
                const double* Pt  = &eleP[(static_cast<std::size_t>(e) * 8 + ipt) * 9];
                neo_hookean_P_A4_3d(Fgp, d.E_simped, mat.nu, Pt_tmp, At);
                for (int r = 0; r < 9; ++r) {
                    double s1 = 0.0;
                    for (int a = 0; a < 24; ++a) s1 += B[r][a] * ue[a];
                    Bue[r] = s1;
                }
                for (int r = 0; r < 9; ++r) {
                    double s1 = 0.0;
                    for (int s = 0; s < 9; ++s) s1 += At[r][s] * Bue[s];
                    At_Bue[r] = s1;
                }
                for (int a = 0; a < 24; ++a) {
                    double sp = 0.0, sk = 0.0;
                    for (int r = 0; r < 9; ++r) { sp += B[r][a] * Pt[r]; sk += B[r][a] * At_Bue[r]; }
                    p_vec[a] += dv * sp;
                    k1_u[a] += dv * sk;
                }
            }
            const double inv_Es = 1.0 / d.E_simped;
            const double om_g2 = 1.0 - d.gamma * d.gamma;
            for (int k = 0; k < m; ++k) {
                const double dxk = d.dxf_dxi[k], dEk = d.dE_dxi[k], dELk = d.dEL_dxi[k];
                if (dxk == 0.0 && dEk == 0.0 && dELk == 0.0) continue;
                const double ck_lin = -2.0 * d.gamma * d.dg * dxk * d.E_simpedL + om_g2 * dELk;
                const double ak_nl = d.dg * dxk + d.gamma * dEk * inv_Es;
                const double bk_nl = d.gamma * d.dg * dxk;
                const std::size_t off = static_cast<std::size_t>(k) * ndof;
                for (int a = 0; a < 24; ++a) {
                    int gd = dofs[a];
                    if (!fixed[gd]) rhs1[off + gd] -= (ck_lin * kl_u[a] + ak_nl * p_vec[a] + bk_nl * k1_u[a]);
                }
            }
        });
    }
    const bool warm1 = (cache.du_dxi.size() == static_cast<std::size_t>(ndof) * m);
    gmg.solve_multi_batch(m, rhs1, cache.du_dxi, gmg_uq_tol, 350, warm1);
    const auto& du_dxi = cache.du_dxi;
    rhs1.clear(); rhs1.shrink_to_fit();

    // --- 2. UQ2: 8-color direct scatter into rhs2 (ndof x n_pairs) ---
    std::vector<double> rhs2(static_cast<std::size_t>(ndof) * n_pairs, 0.0);
    for (int col_c = 0; col_c < 8; ++col_c) {
        const auto& elems = gmg.fine_level().color_elems[col_c];
        parallel_for(elems.size(), [&](std::size_t idx) {
            const int e = elems[idx];
            const auto& elem = elem_bank.at(e);
            auto d = compute_elem_scalar_derivs(e, xPhys[e], xopt[e], c_vec[e], uq_data.E0[e],
                                                mat, pE, pEL, uq_data, proj_active, beta_proj);
            int dofs[24];
            structured_elem_dofs(e, nelx, nely, dofs);
            double ue[24];
            std::vector<double> due(24 * m);
            for (int a = 0; a < 24; ++a) {
                int gd = dofs[a];
                ue[a] = u0[gd];
                for (int k = 0; k < m; ++k) due[k * 24 + a] = du_dxi[static_cast<std::size_t>(k) * ndof + gd];
            }
            double kl_u0[24];
            std::vector<double> kl_u1(24 * m, 0.0);
            for (int a = 0; a < 24; ++a) {
                double s0 = 0.0;
                for (int b = 0; b < 24; ++b) s0 += elem.Ktl_ele[a][b] * ue[b];
                kl_u0[a] = s0;
                for (int k = 0; k < m; ++k) {
                    double sk = 0.0;
                    for (int b = 0; b < 24; ++b) sk += elem.Ktl_ele[a][b] * due[k * 24 + b];
                    kl_u1[k * 24 + a] = sk;
                }
            }
            const double h0 = 1.0 - d.gamma * d.gamma;
            const double h1 = -2.0 * d.gamma * d.dg;
            const double h2 = -2.0 * (d.dg * d.dg + d.gamma * d.d2g);
            std::vector<double> c_k(m);
            for (int k = 0; k < m; ++k) c_k[k] = d.dEL_dxi[k] * h0 + d.E_simpedL * h1 * d.dxf_dxi[k];

            double Bue_gp[8][9], At_gp[8][9][9], Pt_tmp[9];
            std::vector<double> Bdu_gp(8 * m * 9), dF_gp(8 * m * 9);
            for (int ipt = 0; ipt < 8; ++ipt) {
                const auto& B = elem.Bm[ipt];
                const double* Fgp = &eleF[(static_cast<std::size_t>(e) * 8 + ipt) * 9];
                neo_hookean_P_A4_3d(Fgp, d.E_simped, mat.nu, Pt_tmp, At_gp[ipt]);
                for (int r = 0; r < 9; ++r) {
                    double s0 = 0.0;
                    for (int a = 0; a < 24; ++a) s0 += B[r][a] * ue[a];
                    Bue_gp[ipt][r] = s0;
                }
                for (int k = 0; k < m; ++k) {
                    const double dg_dxk = d.dg * d.dxf_dxi[k];
                    for (int r = 0; r < 9; ++r) {
                        double s1 = 0.0;
                        for (int a = 0; a < 24; ++a) s1 += B[r][a] * due[k * 24 + a];
                        const int bi = (ipt * m + k) * 9 + r;
                        Bdu_gp[bi] = s1;
                        dF_gp[bi] = dg_dxk * Bue_gp[ipt][r] + d.gamma * s1;
                    }
                }
            }

            const double inv_Es = 1.0 / d.E_simped;
            double vec_A[9], a6_kl[9], S_kl[9], g_tot[24];
            int pair = 0;
            for (int k = 0; k < m; ++k) {
                const double dxk = d.dxf_dxi[k], dEk = d.dE_dxi[k], ck_val = c_k[k];
                for (int l = k; l < m; ++l) {
                    const double dxl = d.dxf_dxi[l], dEl = d.dE_dxi[l], cl_val = c_k[l];
                    const double dxkl = d.d2xf_dxi2[k * m + l], dEkl = d.d2E_dxi2[k * m + l];
                    const double h_kl = h2 * dxk * dxl + h1 * dxkl;
                    const double c_kl = d.d2EL_dxi2[k * m + l] * h0 + d.dEL_dxi[k] * h1 * dxl
                                      + d.dEL_dxi[l] * h1 * dxk + d.E_simpedL * h_kl;

                    for (int a = 0; a < 24; ++a)
                        g_tot[a] = c_kl * kl_u0[a] + ck_val * kl_u1[l * 24 + a] + cl_val * kl_u1[k * 24 + a];

                    const double a_kl_s = (d.d2g * dxk * dxl + d.dg * dxkl)
                                        + (d.dg * dxk * dEl + d.dg * dxl * dEk + d.gamma * dEkl) * inv_Es;
                    const double a_k_s = d.dg * dxk + d.gamma * dEk * inv_Es;
                    const double a_l_s = d.dg * dxl + d.gamma * dEl * inv_Es;
                    const double vkl_u0 = d.d2g * dxk * dxl + d.dg * dxkl;
                    const double vkl_ul = d.dg * dxk, vkl_uk = d.dg * dxl;

                    for (int ipt = 0; ipt < 8; ++ipt) {
                        const auto& B = elem.Bm[ipt];
                        const double dv = elem.dvol[ipt];
                        const double* Fgp = &eleF[(static_cast<std::size_t>(e) * 8 + ipt) * 9];
                        const double* Pt  = &eleP[(static_cast<std::size_t>(e) * 8 + ipt) * 9];
                        const double* dFk = &dF_gp[(ipt * m + k) * 9];
                        const double* dFl = &dF_gp[(ipt * m + l) * 9];
                        const double* bduk = &Bdu_gp[(ipt * m + k) * 9];
                        const double* bdul = &Bdu_gp[(ipt * m + l) * 9];

                        for (int r = 0; r < 9; ++r) {
                            double bvkl = vkl_u0 * Bue_gp[ipt][r] + vkl_ul * bdul[r] + vkl_uk * bduk[r];
                            vec_A[r] = a_k_s * dFl[r] + a_l_s * dFk[r] + d.gamma * bvkl;
                        }
                        contract_A6_3d(Fgp, d.E_simped, mat.nu, dFk, dFl, a6_kl);
                        for (int r = 0; r < 9; ++r) {
                            double at_v = 0.0;
                            for (int s = 0; s < 9; ++s) at_v += At_gp[ipt][r][s] * vec_A[s];
                            S_kl[r] = a_kl_s * Pt[r] + at_v + d.gamma * a6_kl[r];
                        }
                        for (int a = 0; a < 24; ++a) {
                            double acc = 0.0;
                            for (int r = 0; r < 9; ++r) acc += B[r][a] * S_kl[r];
                            g_tot[a] += dv * acc;
                        }
                    }
                    const std::size_t poff = static_cast<std::size_t>(pair) * ndof;
                    for (int a = 0; a < 24; ++a) {
                        int gd = dofs[a];
                        if (!fixed[gd]) rhs2[poff + gd] -= g_tot[a];
                    }
                    ++pair;
                }
            }
        });
    }
    const bool warm2 = (cache.d2u_dxi2.size() == static_cast<std::size_t>(ndof) * n_pairs);
    gmg.solve_multi_batch(n_pairs, rhs2, cache.d2u_dxi2, gmg_uq_tol, 350, warm2);
    const auto& d2u_dxi2 = cache.d2u_dxi2;
    rhs2.clear(); rhs2.shrink_to_fit();

    // --- 3. Compliance Taylor Expansion & UQ Statistics ---
    auto dot_ndof = [&](const double* a, const double* b) {
        double s = 0.0;
        for (int i = 0; i < ndof; ++i) s += a[i] * b[i];
        return s;
    };
    const double f0_nom = dot_ndof(F_ext.data(), u0.data());
    std::vector<double> df_dxi(m, 0.0), d2f_dxi2(m * m, 0.0);
    for (int i = 0; i < m; ++i) {
        df_dxi[i] = dot_ndof(&uq_data.g_ext1[static_cast<std::size_t>(i) * ndof], u0.data())
                  + dot_ndof(F_ext.data(), &du_dxi[static_cast<std::size_t>(i) * ndof]);
    }
    int pair = 0;
    for (int i = 0; i < m; ++i) {
        for (int j = i; j < m; ++j) {
            double val = dot_ndof(&uq_data.g_ext1[static_cast<std::size_t>(i) * ndof],
                                  &du_dxi[static_cast<std::size_t>(j) * ndof])
                       + dot_ndof(&uq_data.g_ext1[static_cast<std::size_t>(j) * ndof],
                                  &du_dxi[static_cast<std::size_t>(i) * ndof])
                       + dot_ndof(F_ext.data(), &d2u_dxi2[static_cast<std::size_t>(pair) * ndof]);
            d2f_dxi2[i * m + j] = d2f_dxi2[j * m + i] = val;
            ++pair;
        }
    }
    double tr_d2 = 0.0, var_f = 0.0;
    for (int i = 0; i < m; ++i) {
        tr_d2 += d2f_dxi2[i * m + i];
        var_f += df_dxi[i] * df_dxi[i];
        for (int j = 0; j < m; ++j) var_f += 0.5 * d2f_dxi2[i * m + j] * d2f_dxi2[i * m + j];
    }
    const double mean_f = f0_nom + 0.5 * tr_d2;
    const double std_f = std::sqrt(std::max(var_f, 0.0));
    const double alpha = uq_cfg.alpha;
    const double obj = mean_f + alpha * std_f;
    const double alpha_over_std = (std_f > 1e-30) ? (alpha / std_f) : 0.0;

    // --- 4. Coupled Adjoint System (base_mu -> scalar-scaled mukl -> lambdak -> lambda0) ---
    std::vector<double> neg_P(ndof, 0.0);
    for (int i = 0; i < ndof; ++i) if (!fixed[i]) neg_P[i] = -F_ext[i];
    const bool warm_mu = (static_cast<int>(cache.base_mu.size()) == ndof);
    if (!warm_mu) cache.base_mu.assign(ndof, 0.0);
    gmg.solve(neg_P, cache.base_mu, gmg_uq_tol, 200, warm_mu);

    // Note: mukl[:, p] = mu_coef[p] * base_mu -> NO need to store mukl(ndof * 21) (saves 340 MB!)
    std::vector<double> mu_coef(n_pairs, 0.0);
    pair = 0;
    for (int i = 0; i < m; ++i) {
        for (int j = i; j < m; ++j) {
            mu_coef[pair++] = (i == j) ? (0.5 + 0.5 * alpha_over_std * d2f_dxi2[i * m + j])
                                       : (alpha_over_std * d2f_dxi2[i * m + j]);
        }
    }

    // Adjoint UQ1: 8-color direct scatter into rhs_lamk (ndof x m), dRkl_du0 (ndof), dRkl_dxf (nele)
    std::vector<double> rhs_lamk(static_cast<std::size_t>(ndof) * m, 0.0);
    for (int i = 0; i < m; ++i) {
        double* rcol = &rhs_lamk[static_cast<std::size_t>(i) * ndof];
        for (int dof = 0; dof < ndof; ++dof) {
            if (fixed[dof]) continue;
            double a_vec = 0.0;
            for (int k = 0; k < m; ++k)
                a_vec += uq_data.g_ext1[static_cast<std::size_t>(k) * ndof + dof] * d2f_dxi2[i * m + k];
            double db0_dui_i = uq_data.g_ext1[static_cast<std::size_t>(i) * ndof + dof]
                             + alpha_over_std * (df_dxi[i] * F_ext[dof] + a_vec);
            rcol[dof] = -db0_dui_i;
        }
    }
    std::vector<double> rhs_lam0(ndof, 0.0);
    for (int dof = 0; dof < ndof; ++dof) {
        if (fixed[dof]) continue;
        double sum_g = 0.0;
        for (int k = 0; k < m; ++k)
            sum_g += df_dxi[k] * uq_data.g_ext1[static_cast<std::size_t>(k) * ndof + dof];
        rhs_lam0[dof] = -(F_ext[dof] + alpha_over_std * sum_g);
    }
    std::vector<double> dRkl_dxf(nele, 0.0);

    for (int col_c = 0; col_c < 8; ++col_c) {
        const auto& elems = gmg.fine_level().color_elems[col_c];
        parallel_for(elems.size(), [&](std::size_t idx) {
            const int e = elems[idx];
            const auto& elem = elem_bank.at(e);
            auto d = compute_elem_scalar_derivs(e, xPhys[e], xopt[e], c_vec[e], uq_data.E0[e],
                                                mat, pE, pEL, uq_data, proj_active, beta_proj);
            int dofs[24];
            structured_elem_dofs(e, nelx, nely, dofs);
            double ue[24], bmu_e[24];
            std::vector<double> due(24 * m), d2ue(24 * n_pairs);
            for (int a = 0; a < 24; ++a) {
                int gd = dofs[a];
                ue[a] = u0[gd];
                bmu_e[a] = cache.base_mu[gd];
                for (int k = 0; k < m; ++k) due[k * 24 + a] = du_dxi[static_cast<std::size_t>(k) * ndof + gd];
                for (int p = 0; p < n_pairs; ++p) d2ue[p * 24 + a] = d2u_dxi2[static_cast<std::size_t>(p) * ndof + gd];
            }

            double kl_u0[24], kl_bmu[24];
            std::vector<double> kl_u1(24 * m), kl_u2(24 * n_pairs);
            for (int a = 0; a < 24; ++a) {
                double s0 = 0.0, sm = 0.0;
                for (int b = 0; b < 24; ++b) {
                    s0 += elem.Ktl_ele[a][b] * ue[b];
                    sm += elem.Ktl_ele[a][b] * bmu_e[b];
                }
                kl_u0[a] = s0; kl_bmu[a] = sm;
                for (int k = 0; k < m; ++k) {
                    double sk = 0.0;
                    for (int b = 0; b < 24; ++b) sk += elem.Ktl_ele[a][b] * due[k * 24 + b];
                    kl_u1[k * 24 + a] = sk;
                }
                for (int p = 0; p < n_pairs; ++p) {
                    double s2 = 0.0;
                    for (int b = 0; b < 24; ++b) s2 += elem.Ktl_ele[a][b] * d2ue[p * 24 + b];
                    kl_u2[p * 24 + a] = s2;
                }
            }

            const double h0 = 1.0 - d.gamma * d.gamma;
            const double h1 = -2.0 * d.gamma * d.dg;
            const double h2 = -2.0 * (d.dg * d.dg + d.gamma * d.d2g);
            const double h3 = -2.0 * (3.0 * d.dg * d.d2g + d.gamma * d.d3g);
            const double c_rho = d.dEL_dxf * h0 + d.E_simpedL * h1;
            const double inv_Es = 1.0 / d.E_simped;
            const double a_rho_s = d.dg + d.gamma * d.dE_dxf * inv_Es;

            std::vector<double> c_k(m), c_krho(m), a_k_s(m), a_krho_s(m), b_k_s(m);
            for (int k = 0; k < m; ++k) {
                const double dxk = d.dxf_dxi[k], dxkr = d.d2xf_dxidxf[k];
                const double hk = h1 * dxk, hkr = h2 * dxk + h1 * dxkr;
                c_k[k] = d.dEL_dxi[k] * h0 + d.E_simpedL * hk;
                c_krho[k] = d.d2EL_dxidxf[k] * h0 + d.dEL_dxi[k] * h1 + d.dEL_dxf * hk + d.E_simpedL * hkr;
                const double gk = d.dg * dxk, gkr = d.d2g * dxk + d.dg * dxkr;
                a_k_s[k] = gk + d.gamma * d.dE_dxi[k] * inv_Es;
                a_krho_s[k] = gkr + (d.dg * d.dE_dxi[k] + gk * d.dE_dxf + d.gamma * d.d2E_dxidxf[k]) * inv_Es;
                b_k_s[k] = d.gamma * gk;
            }

            double Bue_gp[8][9], Bbmu_gp[8][9], At_Bbmu_gp[8][9], At_gp[8][9][9], Pt_tmp[9];
            std::vector<double> Bdu_gp(8 * m * 9), dF_gp(8 * m * 9), Bd2u_gp(8 * n_pairs * 9);
            for (int ipt = 0; ipt < 8; ++ipt) {
                const auto& B = elem.Bm[ipt];
                const double* Fgp = &eleF[(static_cast<std::size_t>(e) * 8 + ipt) * 9];
                neo_hookean_P_A4_3d(Fgp, d.E_simped, mat.nu, Pt_tmp, At_gp[ipt]);
                for (int r = 0; r < 9; ++r) {
                    double s0 = 0.0, sm = 0.0;
                    for (int a = 0; a < 24; ++a) { s0 += B[r][a] * ue[a]; sm += B[r][a] * bmu_e[a]; }
                    Bue_gp[ipt][r] = s0;
                    Bbmu_gp[ipt][r] = sm;
                }
                for (int s = 0; s < 9; ++s) {
                    double acc = 0.0;
                    for (int r = 0; r < 9; ++r) acc += Bbmu_gp[ipt][r] * At_gp[ipt][r][s];
                    At_Bbmu_gp[ipt][s] = acc;
                }
                for (int k = 0; k < m; ++k) {
                    const double gk = d.dg * d.dxf_dxi[k];
                    for (int r = 0; r < 9; ++r) {
                        double s1 = 0.0;
                        for (int a = 0; a < 24; ++a) s1 += B[r][a] * due[k * 24 + a];
                        const int bi = (ipt * m + k) * 9 + r;
                        Bdu_gp[bi] = s1;
                        dF_gp[bi] = gk * Bue_gp[ipt][r] + d.gamma * s1;
                    }
                }
                for (int p = 0; p < n_pairs; ++p) {
                    for (int r = 0; r < 9; ++r) {
                        double s2 = 0.0;
                        for (int a = 0; a < 24; ++a) s2 += B[r][a] * d2ue[p * 24 + a];
                        Bd2u_gp[(ipt * n_pairs + p) * 9 + r] = s2;
                    }
                }
            }

            double acc_du0[24] = {};
            std::vector<double> acc_dui(24 * m, 0.0);
            double acc_dxf = 0.0;
            const double g2 = d.gamma * d.gamma;
            double vkl[9], vkr[9], vlr[9], vklr[9], m6_vl[9], m6_vk[9], m6_vkl[9], w8[9];
            double rhs_du0[9], rhs_uk[9], rhs_ul[9];

            int p = 0;
            for (int k = 0; k < m; ++k) {
                const double dxk = d.dxf_dxi[k], dxkr = d.d2xf_dxidxf[k];
                const double gk = d.dg * dxk, gkr = d.d2g * dxk + d.dg * dxkr;
                const double ak = a_k_s[k], akr = a_krho_s[k], bk = b_k_s[k];
                const double ck = c_k[k], ckr = c_krho[k];
                const double hk = h1 * dxk, hkr = h2 * dxk + h1 * dxkr;

                for (int l = k; l < m; ++l) {
                    const double mc = mu_coef[p];
                    const double dxl = d.dxf_dxi[l], dxlr = d.d2xf_dxidxf[l];
                    const double dxkl = d.d2xf_dxi2[k * m + l], dxklr = d.d3xf_dxi2dxf[k * m + l];
                    const double gl = d.dg * dxl, glr = d.d2g * dxl + d.dg * dxlr;
                    const double gkl = d.d2g * dxk * dxl + d.dg * dxkl;
                    const double gklr = d.d3g * dxk * dxl + d.d2g * (dxkr * dxl + dxk * dxlr + dxkl) + d.dg * dxklr;

                    const double al = a_k_s[l], alr = a_krho_s[l], bl = b_k_s[l];
                    const double cl = c_k[l], clr = c_krho[l];
                    const double hl = h1 * dxl, hlr = h2 * dxl + h1 * dxlr;
                    const double hkl = h2 * dxk * dxl + h1 * dxkl;
                    const double hklr = h3 * dxk * dxl + h2 * (dxkr * dxl + dxk * dxlr + dxkl) + h1 * dxklr;

                    const double c_kl = d.d2EL_dxi2[k * m + l] * h0 + d.dEL_dxi[k] * hl
                                      + d.dEL_dxi[l] * hk + d.E_simpedL * hkl;
                    const double c_klr = d.d3EL_dxi2dxf[k * m + l] * h0 + d.d2EL_dxi2[k * m + l] * h1
                                       + d.d2EL_dxidxf[k] * hl + d.dEL_dxi[k] * hlr
                                       + d.d2EL_dxidxf[l] * hk + d.dEL_dxi[l] * hkr
                                       + d.dEL_dxf * hkl + d.E_simpedL * hklr;

                    const double a_kl_s = gkl + (gk * d.dE_dxi[l] + gl * d.dE_dxi[k] + d.gamma * d.d2E_dxi2[k * m + l]) * inv_Es;
                    const double b_kl_s = d.gamma * gkl;
                    const double a_klr_s = gklr + (
                        gkl * d.dE_dxf + gkr * d.dE_dxi[l] + gk * d.d2E_dxidxf[l]
                        + glr * d.dE_dxi[k] + gl * d.d2E_dxidxf[k]
                        + d.dg * d.d2E_dxi2[k * m + l] + d.gamma * d.d3E_dxi2dxf[k * m + l]
                    ) * inv_Es;

                    for (int a = 0; a < 24; ++a) {
                        const double mu_a = mc * bmu_e[a];
                        acc_dxf += mu_a * (c_klr * kl_u0[a] + ckr * kl_u1[l * 24 + a]
                                         + clr * kl_u1[k * 24 + a] + c_rho * kl_u2[p * 24 + a]);
                        const double km = mc * kl_bmu[a];
                        acc_du0[a] += c_kl * km;
                        acc_dui[k * 24 + a] += cl * km;
                        acc_dui[l * 24 + a] += ck * km;
                    }

                    const double coef_k1_du0 = a_kl_s * d.gamma + ak * gl + al * gk + b_kl_s;
                    const double coef_k1_uk  = al * d.gamma + bl;
                    const double coef_k1_ul  = ak * d.gamma + bk;

                    for (int ipt = 0; ipt < 8; ++ipt) {
                        const auto& B = elem.Bm[ipt];
                        const double dv = elem.dvol[ipt];
                        const double* Fgp = &eleF[(static_cast<std::size_t>(e) * 8 + ipt) * 9];
                        const double* Pt  = &eleP[(static_cast<std::size_t>(e) * 8 + ipt) * 9];
                        const double* Bue  = Bue_gp[ipt];
                        const double* Bduk = &Bdu_gp[(ipt * m + k) * 9];
                        const double* Bdul = &Bdu_gp[(ipt * m + l) * 9];
                        const double* Bd2u = &Bd2u_gp[(ipt * n_pairs + p) * 9];
                        const double* Bbmu = Bbmu_gp[ipt];
                        const double* At_Bbmu = At_Bbmu_gp[ipt];
                        const double* vk   = &dF_gp[(ipt * m + k) * 9];
                        const double* vl   = &dF_gp[(ipt * m + l) * 9];

                        for (int r = 0; r < 9; ++r) {
                            vkl[r]  = gkl * Bue[r] + gk * Bdul[r] + gl * Bduk[r] + d.gamma * Bd2u[r];
                            vkr[r]  = gkr * Bue[r] + d.dg * Bduk[r];
                            vlr[r]  = glr * Bue[r] + d.dg * Bdul[r];
                            vklr[r] = gklr * Bue[r] + gkr * Bdul[r] + glr * Bduk[r] + d.dg * Bd2u[r];
                        }

                        contract_A6_3d(Fgp, d.E_simped, mat.nu, Bbmu, vl, m6_vl);
                        contract_A6_3d(Fgp, d.E_simped, mat.nu, Bbmu, vk, m6_vk);
                        contract_A6_3d(Fgp, d.E_simped, mat.nu, Bbmu, vkl, m6_vkl);
                        contract_A8_3d(Fgp, d.E_simped, mat.nu, Bbmu, vk, vl, w8);

                        double dxf_gp = 0.0;
                        for (int r = 0; r < 9; ++r) {
                            double v_lin = a_kl_s * d.dg * Bue[r] + akr * vl[r] + ak * vlr[r]
                                         + alr * vk[r] + al * vkr[r] + a_rho_s * vkl[r] + d.gamma * vklr[r];
                            double m6_term = m6_vl[r] * (ak * d.dg * Bue[r] + a_rho_s * vk[r] + d.gamma * vkr[r])
                                           + m6_vk[r] * (al * d.dg * Bue[r] + d.gamma * vlr[r])
                                           + m6_vkl[r] * (d.gamma * d.dg * Bue[r]);
                            dxf_gp += a_klr_s * Bbmu[r] * Pt[r] + d.gamma * d.dg * w8[r] * Bue[r]
                                    + At_Bbmu[r] * v_lin + m6_term;

                            double m6_v = coef_k1_ul * m6_vl[r] + coef_k1_uk * m6_vk[r] + g2 * m6_vkl[r];
                            rhs_du0[r] = mc * (coef_k1_du0 * At_Bbmu[r] + m6_v + g2 * w8[r]);
                            rhs_uk[r]  = mc * (coef_k1_uk  * At_Bbmu[r] + g2 * m6_vl[r]);
                            rhs_ul[r]  = mc * (coef_k1_ul  * At_Bbmu[r] + g2 * m6_vk[r]);
                        }
                        acc_dxf += dv * mc * dxf_gp;

                        for (int a = 0; a < 24; ++a) {
                            double s0 = 0.0, ska = 0.0, sla = 0.0;
                            for (int t = 0; t < 9; ++t) {
                                double bt = B[t][a];
                                s0 += bt * rhs_du0[t];
                                ska += bt * rhs_uk[t];
                                sla += bt * rhs_ul[t];
                            }
                            acc_du0[a] += dv * s0;
                            acc_dui[k * 24 + a] += dv * ska;
                            acc_dui[l * 24 + a] += dv * sla;
                        }
                    }
                    ++p;
                }
            }

            for (int a = 0; a < 24; ++a) {
                int gd = dofs[a];
                if (!fixed[gd]) {
                    rhs_lam0[gd] -= acc_du0[a];
                    for (int k = 0; k < m; ++k)
                        rhs_lamk[static_cast<std::size_t>(k) * ndof + gd] -= acc_dui[k * 24 + a];
                }
            }
            dRkl_dxf[e] = acc_dxf;
        });
    }

    // --- Sub-step 5.6: Solve lambdak (ndof x m) via batched warm-started GMG-PCG ---
    const bool warm_lk = (cache.lambdak.size() == static_cast<std::size_t>(ndof) * m);
    gmg.solve_multi_batch(m, rhs_lamk, cache.lambdak, gmg_uq_tol, 350, warm_lk);
    const auto& lambdak = cache.lambdak;
    rhs_lamk.clear(); rhs_lamk.shrink_to_fit();

    // --- Sub-step 5.7 (Adjoint UQ2): 8-color scatter of d(lambdak.Rk)/d(u0, xPhys) ---
    std::vector<double> dRk_dxf(nele, 0.0);
    for (int col_c = 0; col_c < 8; ++col_c) {
        const auto& elems = gmg.fine_level().color_elems[col_c];
        parallel_for(elems.size(), [&](std::size_t idx) {
            const int e = elems[idx];
            const auto& elem = elem_bank.at(e);
            auto d = compute_elem_scalar_derivs(e, xPhys[e], xopt[e], c_vec[e], uq_data.E0[e],
                                                mat, pE, pEL, uq_data, proj_active, beta_proj);
            int dofs[24];
            structured_elem_dofs(e, nelx, nely, dofs);
            double ue[24];
            std::vector<double> due(24 * m), lke(24 * m);
            for (int a = 0; a < 24; ++a) {
                int gd = dofs[a];
                ue[a] = u0[gd];
                for (int k = 0; k < m; ++k) {
                    due[k * 24 + a] = du_dxi[static_cast<std::size_t>(k) * ndof + gd];
                    lke[k * 24 + a] = lambdak[static_cast<std::size_t>(k) * ndof + gd];
                }
            }
            double kl_u0[24];
            std::vector<double> kl_u1(24 * m), kl_lk(24 * m);
            for (int a = 0; a < 24; ++a) {
                double s0 = 0.0;
                for (int b = 0; b < 24; ++b) s0 += elem.Ktl_ele[a][b] * ue[b];
                kl_u0[a] = s0;
                for (int k = 0; k < m; ++k) {
                    double s1 = 0.0, sl = 0.0;
                    for (int b = 0; b < 24; ++b) {
                        s1 += elem.Ktl_ele[a][b] * due[k * 24 + b];
                        sl += elem.Ktl_ele[a][b] * lke[k * 24 + b];
                    }
                    kl_u1[k * 24 + a] = s1;
                    kl_lk[k * 24 + a] = sl;
                }
            }

            const double h0 = 1.0 - d.gamma * d.gamma;
            const double h1 = -2.0 * d.gamma * d.dg;
            const double h2 = -2.0 * (d.dg * d.dg + d.gamma * d.d2g);
            const double c_rho = d.dEL_dxf * h0 + d.E_simpedL * h1;
            const double inv_Es = 1.0 / d.E_simped;
            const double a_rho_s = d.dg + d.gamma * d.dE_dxf * inv_Es;
            const double g2 = d.gamma * d.gamma;

            double acc_du0[24] = {};
            double acc_dxf = 0.0;
            double Bue_gp[8][9], At_gp[8][9][9], Pt_tmp[9];
            for (int ipt = 0; ipt < 8; ++ipt) {
                const auto& B = elem.Bm[ipt];
                const double* Fgp = &eleF[(static_cast<std::size_t>(e) * 8 + ipt) * 9];
                neo_hookean_P_A4_3d(Fgp, d.E_simped, mat.nu, Pt_tmp, At_gp[ipt]);
                for (int r = 0; r < 9; ++r) {
                    double s0 = 0.0;
                    for (int a = 0; a < 24; ++a) s0 += B[r][a] * ue[a];
                    Bue_gp[ipt][r] = s0;
                }
            }

            double Bduk[9], Blk[9], vk[9], vkr[9], At_Blk[9], m6_vk[9], rhs_v[9];
            for (int k = 0; k < m; ++k) {
                const double dxk = d.dxf_dxi[k], dxkr = d.d2xf_dxidxf[k];
                const double hk = h1 * dxk, hkr = h2 * dxk + h1 * dxkr;
                const double ck = d.dEL_dxi[k] * h0 + d.E_simpedL * hk;
                const double ckr = d.d2EL_dxidxf[k] * h0 + d.dEL_dxi[k] * h1 + d.dEL_dxf * hk + d.E_simpedL * hkr;
                const double gk = d.dg * dxk, gkr = d.d2g * dxk + d.dg * dxkr;
                const double ak = gk + d.gamma * d.dE_dxi[k] * inv_Es;
                const double akr = gkr + (d.dg * d.dE_dxi[k] + gk * d.dE_dxf + d.gamma * d.d2E_dxidxf[k]) * inv_Es;
                const double bk = d.gamma * gk;

                for (int a = 0; a < 24; ++a) {
                    acc_dxf += lke[k * 24 + a] * (ckr * kl_u0[a] + c_rho * kl_u1[k * 24 + a]);
                    acc_du0[a] += ck * kl_lk[k * 24 + a];
                }
                const double coef_k1 = ak * d.gamma + bk;
                for (int ipt = 0; ipt < 8; ++ipt) {
                    const auto& B = elem.Bm[ipt];
                    const double dv = elem.dvol[ipt];
                    const double* Fgp = &eleF[(static_cast<std::size_t>(e) * 8 + ipt) * 9];
                    const double* Pt  = &eleP[(static_cast<std::size_t>(e) * 8 + ipt) * 9];
                    const double* Bue = Bue_gp[ipt];
                    for (int r = 0; r < 9; ++r) {
                        double s1 = 0.0, sl = 0.0;
                        for (int a = 0; a < 24; ++a) { s1 += B[r][a] * due[k * 24 + a]; sl += B[r][a] * lke[k * 24 + a]; }
                        Bduk[r] = s1; Blk[r] = sl;
                        vk[r] = gk * Bue[r] + d.gamma * s1;
                        vkr[r] = gkr * Bue[r] + d.dg * s1;
                    }
                    for (int s = 0; s < 9; ++s) {
                        double acc = 0.0;
                        for (int r = 0; r < 9; ++r) acc += Blk[r] * At_gp[ipt][r][s];
                        At_Blk[s] = acc;
                    }
                    contract_A6_3d(Fgp, d.E_simped, mat.nu, Blk, vk, m6_vk);
                    double dxf_gp = 0.0;
                    for (int r = 0; r < 9; ++r) {
                        dxf_gp += akr * Blk[r] * Pt[r]
                                + At_Blk[r] * (ak * d.dg * Bue[r] + a_rho_s * vk[r] + d.gamma * vkr[r])
                                + m6_vk[r] * (d.gamma * d.dg * Bue[r]);
                        rhs_v[r] = coef_k1 * At_Blk[r] + g2 * m6_vk[r];
                    }
                    acc_dxf += dv * dxf_gp;
                    for (int a = 0; a < 24; ++a) {
                        double acc = 0.0;
                        for (int t = 0; t < 9; ++t) acc += B[t][a] * rhs_v[t];
                        acc_du0[a] += dv * acc;
                    }
                }
            }
            for (int a = 0; a < 24; ++a) {
                int gd = dofs[a];
                if (!fixed[gd]) rhs_lam0[gd] -= acc_du0[a];
            }
            dRk_dxf[e] = acc_dxf;
        });
    }

    // --- Sub-step 5.8: Solve nominal adjoint lambda0 and assemble total gradient dJ/dxPhys ---
    const bool warm_l0 = (static_cast<int>(cache.lambda0.size()) == ndof);
    if (!warm_l0) cache.lambda0.assign(ndof, 0.0);
    gmg.solve(rhs_lam0, cache.lambda0, gmg_uq_tol, 200, warm_l0);

    auto dR0_dxf = compute_det_sensitivity_gmg_3d(
        u0, cache.lambda0, mesh, elem_bank, xPhys, c_vec, uq_data.E0, mat, pE, pEL, eleF, eleP
    );
    res.df0_dxPhys.resize(nele);
    for (int e = 0; e < nele; ++e) {
        res.df0_dxPhys[e] = dR0_dxf[e] + dRk_dxf[e] + dRkl_dxf[e];
    }
    res.objective = obj;
    res.mean_f = mean_f;
    res.std_f = std_f;
    res.f0_nominal = f0_nom;
    res.uq_adj_time = std::chrono::duration<double>(std::chrono::steady_clock::now() - tu0).count();
    return res;
}

// === SECTION 6: MEMORY-LEAN BINARY WRITER FOR STRUCTURED GMG MESHES ===
// Streams the exact RTO3DB01 binary archive format while generating H8 element
// connectivity on the fly (avoids holding a nele x 8 connectivity table in RAM).
inline void save_binary_results_structured_3d(
    const std::string& bin_path,
    const FEMesh3D& mesh,
    const std::vector<HistoryRecord3D>& history,
    const std::vector<Snapshot3D>& snapshots,
    const Snapshot3D& final_snap) {
    std::filesystem::path p(bin_path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());

    std::ofstream ofs(bin_path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Cannot open binary output file: " + bin_path);

    auto write_i32 = [&](std::int32_t v) { ofs.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    auto write_f64 = [&](double v) { ofs.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    auto write_vec = [&](const std::vector<double>& v) {
        ofs.write(reinterpret_cast<const char*>(v.data()),
                  static_cast<std::streamsize>(v.size() * sizeof(double)));
    };

    const char magic[8] = {'R', 'T', 'O', '3', 'D', 'B', '0', '1'};
    ofs.write(magic, 8);
    write_i32(mesh.nnodes);
    write_i32(mesh.nele);
    write_i32(mesh.nelx);
    write_i32(mesh.nely);
    write_i32(mesh.nelz);
    write_i32(static_cast<std::int32_t>(history.size()));
    write_i32(static_cast<std::int32_t>(snapshots.size()));

    for (int i = 0; i < mesh.nnodes; ++i) {
        write_f64(mesh.coords[i][0]);
        write_f64(mesh.coords[i][1]);
        write_f64(mesh.coords[i][2]);
    }
    const int nx = mesh.nelx + 1, ny = mesh.nely + 1, nxy = nx * ny;
    for (int ez = 0; ez < mesh.nelz; ++ez) {
        for (int ey = 0; ey < mesh.nely; ++ey) {
            for (int ex = 0; ex < mesh.nelx; ++ex) {
                int n0 = ez * nxy + ey * nx + ex;
                std::int32_t c8[8] = {
                    n0, n0 + 1, n0 + nx + 1, n0 + nx,
                    n0 + nxy, n0 + nxy + 1, n0 + nxy + nx + 1, n0 + nxy + nx
                };
                ofs.write(reinterpret_cast<const char*>(c8), sizeof(c8));
            }
        }
    }

    for (const auto& h : history) {
        write_f64(static_cast<double>(h.iter));
        write_f64(h.f0); write_f64(h.mean_f); write_f64(h.std_f);
        write_f64(h.vol); write_f64(h.dx); write_f64(h.df);
        write_f64(h.pE); write_f64(h.pL); write_f64(h.beta);
        write_f64(h.c_final); write_f64(static_cast<double>(h.c_updates));
        write_f64(static_cast<double>(h.fea_steps)); write_f64(static_cast<double>(h.fea_nr));
        write_f64(h.fea_time); write_f64(h.uq_adj_time); write_f64(h.total_time);
    }

    for (const auto& s : snapshots) {
        write_i32(s.iter);
        write_vec(s.xPhys); write_vec(s.u); write_vec(s.eleEnergy);
    }
    write_i32(final_snap.iter);
    write_vec(final_snap.xPhys); write_vec(final_snap.u); write_vec(final_snap.eleEnergy);
    ofs.flush();
}

}  // namespace rto3d
