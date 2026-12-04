// ============================================================================
//  nonlinear_solver.hpp — 3D Finite-Strain Nonlinear FEA Assembly & NR Solver
// ============================================================================
// Provides the direct-solver finite-element assembly and incremental
// Newton-Raphson (NR) driver for 3D finite-strain Neo-Hookean hyperelasticity
// with Wang et al. (2014) Linear-Elastic Energy Interpolation (LEI) in soft
// void elements.
//
// Major sections in this header:
//   1. Diagnostics & Solution Data Structures (NRIterRecord3D, LoadStepRecord3D,
//      FEASolution3D)
//   2. Parallel 3D H8 Element Assembly (Deformation gradient F, Jacobian check,
//      Neo-Hookean stress/tangent, LEI blending, scatter into CSC stiffness)
//   3. Formatted Per-Step NR Convergence Table Logger
//   4. Incremental Nonlinear FEA Solver (Warm-start fast path, fixed/adaptive
//      load stepping, cutbacks, and adaptive LEI Heaviside cutoff c-updates)
// ============================================================================

#pragma once

#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "config.hpp"
#include "constitutive.hpp"
#include "element.hpp"
#include "mesh.hpp"
#include "parallel.hpp"
#include "sparse_solver.hpp"

namespace rto3d {

// === SECTION 1: CONVERGENCE RECORDS & FEA SOLUTION CONTAINERS ===

// Diagnostic metrics recorded at each Newton-Raphson equilibrium iteration.
struct NRIterRecord3D {
    int iteration = 0;
    double energy_norm = 0.0;  // Incremental work norm |du . R|
    double force_norm = 0.0;   // Euclidean residual force norm ||R||_2
    double du_norm = 0.0;      // Euclidean displacement increment norm ||du||_2
    double tol = 0.0;          // Active convergence measure (energy or force norm)
};

// Diagnostic summary for a single incremental load step (converged or failed).
struct LoadStepRecord3D {
    double c_value = 0.0;      // Active LEI Heaviside threshold c during this step
    int step_index = 0;        // 1-based load step counter
    double load_ratio = 0.0;   // Cumulative applied load fraction lambda in (0, 1]
    double delta_lambda = 0.0; // Load increment attempted in this step
    bool converged = false;    // True if NR converged within max_iter
    bool distorted = false;    // True if any Gauss point inverted (det(F) <= tolj_gauss)
    std::vector<NRIterRecord3D> nr_iters;
    double final_tol = 0.0;    // Final convergence measure at termination
    std::string message;       // Status note (e.g., "Warm-start", cutback info)
};

// Complete converged 3D nonlinear FEA state passed to UQ and adjoint sensitivity modules.
struct FEASolution3D {
    std::vector<double> u;           // Converged global nodal displacements (ndof)
    std::vector<double> F_ext;       // Full external nodal load vector (ndof)
    std::vector<double> F_int;       // Converged internal nodal force vector (ndof)
    // Gauss point states (8 Gauss points per H8 brick, 9-component F/P, 9x9 tangent A4):
    //   eleF[(e*8+ipt)*9+r], eleP[(e*8+ipt)*9+r], eleA[((e*8+ipt)*9+r)*9+s]
    std::vector<double> eleF;
    std::vector<double> eleP;
    std::vector<double> eleA;
    std::vector<double> eleEnergy;   // Element total strain energy (nele)
    std::vector<double> c_vec;       // Final per-element LEI threshold c (nele)
    int num_c_updates = 0;           // Number of adaptive LEI c-shifts performed
    int num_load_steps = 0;          // Number of converged load steps
    int total_nr_iters = 0;          // Total NR iterations across all attempts
    double solve_time = 0.0;         // Wall-clock solve duration [s]
    std::vector<LoadStepRecord3D> step_history;
};

// === SECTION 2: PARALLEL 3D H8 ELEMENT ASSEMBLY (DIRECT CSC PATH) ===
// Computes deformation gradient F = I + gamma * grad(u), verifies positive
// Jacobian (det F > tolj_gauss), evaluates Neo-Hookean 1st Piola-Kirchhoff
// stress P and 4th-order tangent A4, blends with linear elasticity via LEI
// factor gamma(xPhys; c, beta0), and scatters into global F_int and lower-tri CSC Kff.
// Returns false immediately if any Gauss point exhibits element inversion.
inline bool assemble_global_3d(
    const std::vector<double>& u,
    const FEMesh3D& mesh,
    const ElementBank3D& elem_bank,
    const std::vector<double>& xPhys,
    const std::vector<double>& c_vec,
    const std::vector<double>& E0_vec,
    const MaterialConfig3D& mat,
    double pE,
    double pEL,
    std::vector<double>& F_int,
    std::vector<double>& K_csc_vals,
    std::vector<double>& eleF,
    std::vector<double>& eleP,
    std::vector<double>& eleA,
    std::vector<double>& eleEnergy) {
    const int nele = mesh.nele;
    const double E_min = mat.E_min();
    const double dminL = mat.dminL;
    const double nu = mat.nu;
    const bool interp = mat.interp_flag;
    const double beta0 = mat.beta0;
    const double tolj = mat.tolj_gauss;

    eleF.resize(static_cast<std::size_t>(nele) * 8 * 9);
    eleP.resize(static_cast<std::size_t>(nele) * 8 * 9);
    eleA.resize(static_cast<std::size_t>(nele) * 8 * 81);
    eleEnergy.resize(nele);

    std::vector<double> Fint_ele(static_cast<std::size_t>(nele) * 24, 0.0);
    std::vector<double> K_ele(static_cast<std::size_t>(nele) * 576, 0.0);
    std::atomic<int> any_bad{0};

    // --- Sub-step: Parallel element loop (constitutive evaluation & local K_e, F_int_e) ---
    parallel_for(nele, [&](std::size_t e) {
        if (any_bad.load(std::memory_order_relaxed)) return;
        const auto& elem = elem_bank.at(e);

        // Compute SIMP-penalized nonlinear (E_simped) and linear-LEI (E_simpedL) moduli
        const double xf = xPhys[e];
        const double E0 = E0_vec[e];
        const double E_simped = pow_d0(xf, pE) * (E0 - E_min) + E_min;
        const double E_minL = dminL * E0;
        const double E_simpedL = pow_d0(xf, pEL) * (E0 - E_minL) + E_minL;

        // Evaluate LEI energy interpolation weight gamma(xf) in [0, 1]
        double gamma = 1.0, dg = 0.0, d2g = 0.0, d3g = 0.0;
        if (interp) heaviside_gamma_derivs(xf, c_vec[e], beta0, gamma, dg, d2g, d3g);
        const double g2 = gamma * gamma;
        const double om_g2 = 1.0 - g2;

        // Gather element nodal displacement vector ue (24 DOFs)
        double ue[24];
        const auto& lme = mesh.lm[e];
        for (int a = 0; a < 24; ++a) ue[a] = u[lme[a]];

        double p_nl[24] = {};
        double kt_nl[24][24] = {};
        double e_eng = 0.0;
        double Fv[9], Pt[9], At[9][9], tmp[9][24];

        // 2x2x2 Gauss quadrature over H8 element for hyperelastic stress & tangent
        for (int ipt = 0; ipt < 8; ++ipt) {
            const auto& B = elem.Bm[ipt];
            // Scaled deformation gradient F = I + gamma * (B * ue)
            for (int r = 0; r < 9; ++r) {
                double s = (r == 0 || r == 4 || r == 8) ? 1.0 : 0.0;
                for (int a = 0; a < 24; ++a) s += gamma * B[r][a] * ue[a];
                Fv[r] = s;
            }
            // Jacobian determinant det(F); abort assembly if element inverts
            const double detF =
                Fv[0] * (Fv[4] * Fv[8] - Fv[7] * Fv[5]) -
                Fv[3] * (Fv[1] * Fv[8] - Fv[7] * Fv[2]) +
                Fv[6] * (Fv[1] * Fv[5] - Fv[4] * Fv[2]);
            if (detF <= tolj || std::isnan(detF) || std::isinf(detF)) {
                any_bad.store(1, std::memory_order_relaxed);
                return;
            }

            // Compressible Neo-Hookean strain energy density psi, 1st PK stress P, tangent A4
            const double psi = neo_hookean_P_A4_3d(Fv, E_simped, nu, Pt, At);
            const double dv = elem.dvol[ipt];
            e_eng += psi * dv;

            // Cache Gauss-point tensors for subsequent UQ & adjoint sensitivity passes
            const std::size_t gp_off = (e * 8 + ipt) * 9;
            const std::size_t a_off = (e * 8 + ipt) * 81;
            for (int r = 0; r < 9; ++r) {
                eleF[gp_off + r] = Fv[r];
                eleP[gp_off + r] = Pt[r];
                for (int s = 0; s < 9; ++s) eleA[a_off + r * 9 + s] = At[r][s];
            }

            // Integrate hyperelastic internal force p_nl += B^T * P * dV
            for (int a = 0; a < 24; ++a) {
                double acc = 0.0;
                for (int r = 0; r < 9; ++r) acc += B[r][a] * Pt[r];
                p_nl[a] += dv * acc;
            }

            // Integrate hyperelastic tangent stiffness kt_nl += B^T * A4 * B * dV (lower tri)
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

        // Mirror lower triangle into upper triangle of symmetric kt_nl
        for (int a = 0; a < 24; ++a)
            for (int b = a + 1; b < 24; ++b)
                kt_nl[a][b] = kt_nl[b][a];

        // Blend nonlinear hyperelastic and small-strain linear terms via LEI (gamma^2, 1-gamma^2)
        double e_lin = 0.0;
        const std::size_t f_off = e * 24;
        const std::size_t k_off = e * 576;
        for (int a = 0; a < 24; ++a) {
            double pe_a = 0.0;
            for (int b = 0; b < 24; ++b) {
                const double kl_ab = E_simpedL * elem.Ktl_ele[a][b];
                pe_a += kl_ab * ue[b];
                K_ele[k_off + a * 24 + b] = g2 * kt_nl[a][b] + om_g2 * kl_ab;
            }
            Fint_ele[f_off + a] = gamma * p_nl[a] + om_g2 * pe_a;
            e_lin += 0.5 * ue[a] * pe_a;
        }
        eleEnergy[e] = e_eng + om_g2 * e_lin;
    });

    if (any_bad.load()) return false;

    // --- Sub-step: Scatter element vectors & matrices into global F_int and CSC Kff ---
    F_int.assign(mesh.ndof, 0.0);
    K_csc_vals.assign(mesh.csc_nnz, 0.0);
    for (int e = 0; e < nele; ++e) {
        const auto& lme = mesh.lm[e];
        const std::size_t f_off = static_cast<std::size_t>(e) * 24;
        const std::size_t k_off = static_cast<std::size_t>(e) * 576;
        for (int a = 0; a < 24; ++a) F_int[lme[a]] += Fint_ele[f_off + a];
        for (int idx = 0; idx < 576; ++idx) {
            int pos = mesh.elem_csc_idx[k_off + idx];
            if (pos >= 0) K_csc_vals[pos] += K_ele[k_off + idx];
        }
    }
    return true;
}

// === SECTION 3: PER-STEP NEWTON-RAPHSON DIAGNOSTIC TABLE ===
// Emits a formatted convergence table for one load step to the optimization log.
inline void emit_step_nr_table(const std::function<void(const std::string&)>& log_fn,
                               const LoadStepRecord3D& rec) {
    if (!log_fn) return;
    std::ostringstream ss;
    ss << "  [FEM Step " << std::setw(3) << rec.step_index
       << " | Load Ratio = " << std::fixed << std::setprecision(5) << std::setw(7) << rec.load_ratio
       << " | dLambda = " << std::setw(7) << rec.delta_lambda
       << " | c = " << std::setprecision(3) << rec.c_value << "]";
    log_fn(ss.str());
    if (!rec.nr_iters.empty()) {
        log_fn("    NR Iter    Energy Norm |du.R|    Force Norm ||R||_2    Disp Incr ||du||_2");
        for (const auto& nr : rec.nr_iters) {
            std::ostringstream rs;
            rs << "    " << std::setw(7) << nr.iteration << "  "
               << std::scientific << std::setprecision(6)
               << std::setw(20) << nr.energy_norm << "  "
               << std::setw(20) << nr.force_norm << "  "
               << std::setw(20) << nr.du_norm;
            log_fn(rs.str());
        }
    }
    std::ostringstream fs;
    if (rec.converged) {
        fs << "    --> CONVERGED in " << rec.nr_iters.size()
           << " NR iters (Final Tol = " << std::scientific << std::setprecision(4) << rec.final_tol << ")";
    } else {
        fs << "    --> FAILED (" << (rec.distorted ? "element inversion (det F <= tolj)" : "no convergence")
           << ") after " << rec.nr_iters.size() << " NR iters (Last Tol = "
           << std::scientific << std::setprecision(4) << rec.final_tol << ")";
        if (!rec.message.empty()) fs << " | " << rec.message;
    }
    log_fn(fs.str());
}

// === SECTION 4: INCREMENTAL NONLINEAR FEA SOLVER (DIRECT SPARSE LDL^T) ===
// Solves static finite-strain equilibrium F_int(u) = F_ext using:
//   (a) Optional single-step warm-start NR from previous optimization iteration u_init
//   (b) Fixed-step (scheme_type == 1) or adaptive variable-step (scheme_type == 2)
//       incremental Newton-Raphson with automatic step-size cutbacks
//   (c) Outer adaptive LEI cutoff shift (c += dc) if soft elements invert
// Leaves `solver` factorized at the converged tangent K_T(u) for UQ/adjoint reuse.
inline FEASolution3D solve_nonlinear_fea_3d(
    const FEMesh3D& mesh,
    const ElementBank3D& elem,
    SymmetricSparseSolver& solver,
    const std::vector<double>& xPhys,
    const std::vector<double>& E0_vec,
    const MaterialConfig3D& mat,
    const NonlinearSolverConfig3D& solver_cfg,
    double pE,
    double pEL,
    double c_start,
    const std::function<void(const std::string&)>& log_fn = nullptr,
    const std::vector<double>* u_init = nullptr) {
    const auto t0 = std::chrono::steady_clock::now();
    const int nfree = mesh.nfree;
    const int ndof = mesh.ndof;
    const double c_init = std::max(mat.c0, c_start);
    std::vector<double> c_vec(mesh.nele, c_init);
    const int max_c_updates = mat.interp_flag ? solver_cfg.max_c_updates : 0;

    int total_nr_iters = 0;
    std::vector<double> F_int, K_vals, eleF, eleP, eleA, eleEnergy;
    std::vector<double> Rf(nfree), duf(nfree);

    // --- Sub-step: Inner Newton-Raphson equilibrium solver for load fraction `lf` ---
    auto nr_step = [&](const std::vector<double>& u_prev, double lf,
                       std::vector<double>& u_cur, bool& distorted,
                       int& n_it, double& tol_out, std::vector<NRIterRecord3D>& nr_recs) -> bool {
        u_cur = u_prev;
        distorted = false;
        n_it = 0;
        tol_out = std::numeric_limits<double>::infinity();
        nr_recs.clear();

        if (!assemble_global_3d(u_cur, mesh, elem, xPhys, c_vec, E0_vec, mat, pE, pEL,
                                F_int, K_vals, eleF, eleP, eleA, eleEnergy)) {
            distorted = true;
            return false;
        }

        double fext_n2 = 0.0, r0_n2 = 0.0;
        for (int i = 0; i < nfree; ++i) {
            double fe = mesh.Pf[i] * lf;
            double ri = F_int[mesh.free_dof[i]] - fe;
            Rf[i] = ri;
            fext_n2 += fe * fe;
            r0_n2 += ri * ri;
        }
        if (fext_n2 > 0.0 && std::sqrt(r0_n2 / fext_n2) < 1e-12) {
            tol_out = 0.0;
            return true;
        }

        for (int it = 1; it <= solver_cfg.max_iter; ++it) {
            n_it = it;
            if (!solver.factorize(K_vals)) {
                nr_recs.push_back({it, std::numeric_limits<double>::infinity(),
                                   std::numeric_limits<double>::infinity(),
                                   std::numeric_limits<double>::infinity(),
                                   std::numeric_limits<double>::infinity()});
                return false;
            }
            // Solve Kff * duf = -Rf
            for (int i = 0; i < nfree; ++i) Rf[i] = -Rf[i];
            solver.solve(Rf, duf);

            double du_n2 = 0.0;
            bool finite = true;
            for (int i = 0; i < nfree; ++i) {
                if (!std::isfinite(duf[i])) { finite = false; break; }
                du_n2 += duf[i] * duf[i];
                u_cur[mesh.free_dof[i]] += duf[i];
            }
            if (!finite) {
                nr_recs.push_back({it, std::numeric_limits<double>::infinity(),
                                   std::numeric_limits<double>::infinity(),
                                   std::numeric_limits<double>::infinity(),
                                   std::numeric_limits<double>::infinity()});
                return false;
            }
            const double du_norm = std::sqrt(du_n2);

            if (!assemble_global_3d(u_cur, mesh, elem, xPhys, c_vec, E0_vec, mat, pE, pEL,
                                    F_int, K_vals, eleF, eleP, eleA, eleEnergy)) {
                distorted = true;
                nr_recs.push_back({it, std::numeric_limits<double>::infinity(),
                                   std::numeric_limits<double>::infinity(), du_norm,
                                   std::numeric_limits<double>::infinity()});
                return false;
            }

            double en = 0.0, fn2 = 0.0;
            for (int i = 0; i < nfree; ++i) {
                double ri = F_int[mesh.free_dof[i]] - mesh.Pf[i] * lf;
                Rf[i] = ri;
                en += duf[i] * ri;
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

    // --- Sub-step: Warm-start fast path (single full-load NR solve from previous u_init) ---
    // Falls back immediately to exact zero-start adaptive load-stepping if non-convergent or distorted.
    if (u_init != nullptr && static_cast<int>(u_init->size()) == ndof) {
        std::vector<double> u_new(ndof, 0.0);
        bool dist = false; int n_it = 0; double tol = 0.0;
        std::vector<NRIterRecord3D> recs;
        bool ok = nr_step(*u_init, 1.0, u_new, dist, n_it, tol, recs);
        total_nr_iters += n_it;
        if (ok) {
            LoadStepRecord3D sr{c_vec[0], 1, 1.0, 1.0, true, false, std::move(recs), tol, "Warm-start"};
            emit_step_nr_table(log_fn, sr);
            if (!solver.factorize(K_vals)) {
                throw std::runtime_error("Final tangent stiffness factorization failed.");
            }
            FEASolution3D sol;
            sol.u = std::move(u_new);
            sol.F_ext.assign(ndof, 0.0);
            for (int i = 0; i < nfree; ++i) sol.F_ext[mesh.free_dof[i]] = mesh.Pf[i];
            sol.F_int = std::move(F_int);
            sol.eleF = std::move(eleF);
            sol.eleP = std::move(eleP);
            sol.eleA = std::move(eleA);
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
    }

    // --- Sub-step: Outer adaptive LEI loop (increments Heaviside cutoff c += dc on failure) ---
    for (int c_iter = 0; c_iter <= max_c_updates; ++c_iter) {
        std::vector<double> u_prev(ndof, 0.0), u_new(ndof, 0.0);
        double load_ratio = 0.0;
        int step_count = 0;
        bool converged_all = false;
        std::vector<LoadStepRecord3D> step_history;

        if (solver_cfg.scheme_type == 1) {
            // Fixed equal load increments: lf = 1/N, 2/N, ..., 1.0
            const int nsteps = solver_cfg.num_fixed_steps;
            bool ok = true;
            for (int s = 1; s <= nsteps; ++s) {
                double lf = static_cast<double>(s) / nsteps;
                bool dist = false; int n_it = 0; double tol = 0.0;
                std::vector<NRIterRecord3D> recs;
                ok = nr_step(u_prev, lf, u_new, dist, n_it, tol, recs);
                total_nr_iters += n_it;
                LoadStepRecord3D sr{c_vec[0], s, lf, 1.0 / nsteps, ok, dist, std::move(recs), tol, ""};
                emit_step_nr_table(log_fn, sr);
                step_history.push_back(std::move(sr));
                if (!ok) break;
                u_prev.swap(u_new);
                step_count = s;
            }
            converged_all = ok;
        } else {
            // Adaptive variable load-stepping with growth/shrink and 0.5x cutbacks on failure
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
                        std::ostringstream ms;
                        ms << "Reducing step size: dLambda -> " << std::fixed << std::setprecision(5) << next_incr;
                        LoadStepRecord3D sr{c_vec[0], step_count + 1, lf, dlf, false, dist, std::move(recs), tol, ms.str()};
                        emit_step_nr_table(log_fn, sr);
                        step_history.push_back(std::move(sr));
                        incr = next_incr;
                    } else {
                        LoadStepRecord3D sr{c_vec[0], step_count + 1, lf, dlf, false, dist, std::move(recs), tol, "Minimum step size reached"};
                        emit_step_nr_table(log_fn, sr);
                        step_history.push_back(std::move(sr));
                        converged_all = false;
                        break;
                    }
                }
            }
        }

        if (converged_all) {
            // Factorize converged tangent stiffness at u_prev once for reuse in UQ & adjoint solves
            if (!solver.factorize(K_vals)) {
                throw std::runtime_error("Final tangent stiffness factorization failed.");
            }
            FEASolution3D sol;
            sol.u = std::move(u_prev);
            sol.F_ext.assign(ndof, 0.0);
            for (int i = 0; i < nfree; ++i) sol.F_ext[mesh.free_dof[i]] = mesh.Pf[i];
            sol.F_int = std::move(F_int);
            sol.eleF = std::move(eleF);
            sol.eleP = std::move(eleP);
            sol.eleA = std::move(eleA);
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
            throw std::runtime_error("3D C++ nonlinear FEA failed after max c-updates.");
        }
        const double c_old = c_vec[0];
        for (double& cv : c_vec) cv += mat.dc;
        if (c_vec[0] > mat.c_max) {
            throw std::runtime_error("Heaviside cutoff c exceeded c_max.");
        }
        if (log_fn) {
            std::ostringstream ms;
            ms << "  [Adaptive LEI] Updating Heaviside cutoff c: " << std::fixed << std::setprecision(3)
               << c_old << " -> " << c_vec[0] << " (attempt " << (c_iter + 1) << "/" << max_c_updates << ")";
            log_fn(ms.str());
        }
    }
    throw std::runtime_error("3D C++ nonlinear FEA failed.");
}

}  // namespace rto3d
