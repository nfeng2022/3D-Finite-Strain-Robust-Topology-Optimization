// ============================================================================
//  optimizer.hpp — 3D Finite-Strain Robust Topology Optimization Driver
// ============================================================================
// Top-level orchestrator mirroring the original MATLAB OPTIMIZATION_*.m loop.
// Combines finite-element precomputation, linear solver setup (Direct SparseLDLT
// or Matrix-Free GMG), 3D density filtering, Heaviside projection continuation,
// geometric symmetry reduction, KL random-field UQ initialization, MMA design
// updates, and live checkpointing / logging.
//
// Major sections in this header:
//   1. Optimization Result Container
//   2. Continuation & Heaviside Projection Schedule Builders (SIMP pE/pL, beta)
//   3. TopologyOptimizer3D Constructor (Mesh/Element/Solver/Filter/Symm/UQ setup)
//   4. Main Optimization Loop:
//        - Iteration 1 initial uniform evaluation & objective scaling
//        - Chain-rule sensitivity projection & density-filter transpose
//        - Symmetry reduction & active-DOF MMA update
//        - Continuation / projection stepping & nonlinear FEA + UQ/Adjoint solve
//        - Live atomic checkpointing, convergence checks & final export
// ============================================================================

#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "config.hpp"
#include "element.hpp"
#include "filters.hpp"
#include "gmg_engine.hpp"
#include "io_xdmf.hpp"
#include "logger.hpp"
#include "mesh.hpp"
#include "mma.hpp"
#include "multigrid_solver.hpp"
#include "parallel.hpp"
#include "random_field.hpp"
#include "sparse_solver.hpp"
#include "uq_sensitivity.hpp"

namespace rto3d {

// === SECTION 1: OPTIMIZATION RESULT CONTAINER ===
struct OptimizationResult3D {
    std::vector<double> xPhys;           // Final physical (filtered & projected) element densities
    std::vector<double> u;               // Final converged nodal displacement vector (ndof)
    std::vector<double> eleEnergy;       // Final per-element strain energy (nele)
    std::vector<HistoryRecord3D> history;// Per-iteration objective, volume, continuation & timing log
    std::vector<Snapshot3D> snapshots;   // Periodic topology/displacement snapshots for animation
    double final_objective = 0.0;        // Final objective value (f0 or E[f0] + alpha*Std[f0])
    double final_mean = 0.0;             // Final mean compliance E[f0]
    double final_std = 0.0;              // Final compliance standard deviation Std[f0]
    double final_vol = 0.0;              // Final physical material volume fraction
    double total_time = 0.0;             // Total optimization wall-clock duration [s]
};

// === SECTION 2: CONTINUATION & HEAVISIDE PROJECTION SCHEDULES ===

// Builds a piecewise-constant staircase schedule stepping from v_ini to v_final
// by increment dv every lp_step iterations (clamped at v_final).
inline std::vector<double> build_continuation_schedule_3d(
    double v_ini, double v_final, double dv, int lp_step, int max_loop) {
    std::vector<double> sched(max_loop, v_final);
    if (lp_step <= 0 || dv <= 0.0 || v_final <= v_ini) return sched;
    double cur = v_ini;
    for (int i = 0; i < max_loop; ++i) {
        if (i > 0 && (i % lp_step == 0)) {
            cur = std::min(cur + dv, v_final);
        }
        sched[i] = cur;
    }
    return sched;
}

// Returns total number of iterations required for a continuation schedule to
// reach v_final (used to delay Heaviside projection when projection_after_continuation=true).
inline int continuation_duration_3d(double v_ini, double v_final, double dv, int lp_step) {
    if (lp_step <= 0 || dv <= 0.0 || v_final <= v_ini) return 0;
    const int n_steps = static_cast<int>(std::floor((v_final - v_ini) / dv + 1e-9)) + 1;
    return n_steps * lp_step;
}

// Per-iteration Heaviside projection activation mask and sharpness beta schedule.
struct ProjectionSchedule3D {
    std::vector<char> active;          // 1 if projection is active on iteration i, 0 otherwise
    std::vector<double> beta;          // Heaviside sharpness parameter beta at iteration i
    int start_iter = 0;                // 1-based iteration where projection activates (0 if disabled)
    bool overridden_by_geo_uq = false; // True if delayed projection was forced OFF due to geo UQ
};

// Constructs the projection schedule, automatically overriding delayed projection
// to false whenever geometric UQ is active (since eta models geometric uncertainty from iter 1).
inline ProjectionSchedule3D build_projection_schedule_3d(
    const OptimizationConfig3D& opt,
    const MaterialConfig3D& mat,
    bool geo_uq_active,
    int max_loop) {
    ProjectionSchedule3D out;
    out.active.assign(max_loop, 0);
    out.beta.assign(max_loop, 0.0);
    if (!opt.projection_enabled) return out;

    out.overridden_by_geo_uq = (opt.projection_after_continuation && geo_uq_active);
    const bool delay_proj =
        opt.projection_after_continuation && opt.continuation_enabled && !geo_uq_active;

    int start_idx = 0;
    if (delay_proj) {
        start_idx = std::max(
            continuation_duration_3d(opt.pE_ini, mat.p_simp, opt.del_pE, opt.lp_conti),
            continuation_duration_3d(opt.pL_ini, mat.p_simpL, opt.del_pL, opt.lp_conti)
        );
    }
    out.start_iter = start_idx + 1;
    if (start_idx < max_loop) {
        const int rem = max_loop - start_idx;
        std::vector<double> tail = build_continuation_schedule_3d(
            opt.beta_ini, opt.beta_final, opt.del_beta, opt.lp_proj, rem
        );
        for (int i = 0; i < rem; ++i) {
            out.active[start_idx + i] = 1;
            out.beta[start_idx + i] = tail[i];
        }
    }
    return out;
}

// === SECTION 3: TOPOLOGY OPTIMIZER CLASS (SETUP & MAIN MMA LOOP) ===
class TopologyOptimizer3D {
public:
    // --- Sub-step: Constructor — precompute H8 elements, solid masks, solver, filter, symmetry, UQ ---
    TopologyOptimizer3D(FEMesh3D mesh, ProblemConfig3D cfg)
        : mesh_(std::move(mesh)), cfg_(std::move(cfg)) {
        // Precompute Gauss-point B-matrices, volumes, and unit-E linear stiffnesses for H8 elements
        elem_bank_ = build_element_bank_3d(
            mesh_.coords, mesh_.conn, mesh_.nele, cfg_.material.nu, mesh_.is_uniform
        );
        elem_ = elem_bank_.items[0];

        // Identify passive solid elements (e.g., pinned-column top/bottom load-transfer end caps)
        if (cfg_.opt.solid_end_caps && cfg_.opt.solid_elements.empty()) {
            cfg_.opt.solid_elements = get_end_cap_solid_elements(
                mesh_, cfg_.opt.solid_half_width, cfg_.opt.solid_height);
        }
        solid_mask_.assign(mesh_.nele, 0);
        for (int e : cfg_.opt.solid_elements) {
            if (e >= 0 && e < mesh_.nele) solid_mask_[e] = 1;
        }

        // Apply nominal mean load if loading UQ is enabled (later refined in prepare_uq_data_3d)
        if (cfg_.uq.enabled && cfg_.uq.loading.enabled && !mesh_.nodal_loads.empty()) {
            const double nload = static_cast<double>(mesh_.nodal_loads.size());
            mesh_.set_uniform_nodal_load(
                cfg_.uq.loading.mu[0] / nload,
                cfg_.uq.loading.mu[1] / nload,
                cfg_.uq.loading.mu[2] / nload
            );
        }

        // Initialize linear solver backend: GMG hierarchy vs. Direct SparseLDLT symbolic analysis
        use_gmg_ = (cfg_.solver.solver_type == "gmg");
        if (use_gmg_) {
            gmg_.setup(mesh_);
        } else {
            // One-time symbolic factorization for the entire 3D optimization
            solver_.analyze(mesh_.nfree, mesh_.csc_col_starts, mesh_.csc_row_indices);
        }

        // Build O(N) spatial-hashed 3D conical density filter matrix H
        if (cfg_.opt.filter_enabled && cfg_.opt.filter_radius > 0.0) {
            filter_ = build_density_filter_3d(
                mesh_.centroids, cfg_.opt.filter_radius, solid_mask_, cfg_.opt.filter_include_solid
            );
            use_filter_ = true;
        }

        // Build geometric symmetry reduction operator (maps full grid <-> reduced MMA variables)
        if (cfg_.opt.symmetry_enabled && cfg_.opt.symmetry_type != 0) {
            symm_ = SymmetryOperator3D::create(mesh_.nelx, mesh_.nely, mesh_.nelz, cfg_.opt.symmetry_type);
            use_symm_ = true;
        } else {
            symm_ = SymmetryOperator3D::create(mesh_.nelx, mesh_.nely, mesh_.nelz, 0);
            use_symm_ = false;
        }

        // Compute separable 3D Karhunen-Loeve expansions for material / geometric / loading UQ
        if (cfg_.uq.any_active()) {
            uq_data_ = prepare_uq_data_3d(mesh_, cfg_.material, cfg_.uq);
            has_uq_ = true;
        }
    }

    // === SECTION 4: MAIN TOPOLOGY OPTIMIZATION LOOP ===
    OptimizationResult3D run(bool echo_console = false) {
        const auto t_start = std::chrono::steady_clock::now();
        const int nele = mesh_.nele;
        const auto& opt = cfg_.opt;
        const auto& mat = cfg_.material;
        const int max_loop = opt.max_loop;

        // --- Sub-step 4.1: Open log file and build SIMP / Heaviside continuation schedules ---
        std::string log_path = cfg_.output_prefix.empty() ? "" : (cfg_.output_prefix + ".log");
        OptimizationLogger3D logger(log_path, echo_console);
        logger.write_header(cfg_, mesh_, has_uq_ ? &uq_data_ : nullptr, get_num_threads());

        // Exact continuation schedules matching Python/MATLAB implementations
        std::vector<double> pE_sched = opt.continuation_enabled
            ? build_continuation_schedule_3d(opt.pE_ini, mat.p_simp, opt.del_pE, opt.lp_conti, max_loop)
            : std::vector<double>(max_loop, mat.p_simp);
        std::vector<double> pL_sched = opt.continuation_enabled
            ? build_continuation_schedule_3d(opt.pL_ini, mat.p_simpL, opt.del_pL, opt.lp_conti, max_loop)
            : std::vector<double>(max_loop, mat.p_simpL);
        const bool geo_uq_active = (has_uq_ && uq_data_.flg_geometric);
        const ProjectionSchedule3D proj_sched =
            build_projection_schedule_3d(opt, mat, geo_uq_active, max_loop);
        if (proj_sched.overridden_by_geo_uq) {
            const std::string msg =
                "  [Projection] projection_after_continuation=true overridden to false "
                "because geometric uncertainty uses the projection cutoff eta from iteration 1.";
            std::cout << msg << std::endl;
            logger.write_line(msg);
        } else if (opt.projection_enabled && proj_sched.start_iter > 1) {
            std::ostringstream ss;
            ss << "  [Projection] Delayed until continuation completes (activates at iter "
               << proj_sched.start_iter << ": beta " << std::fixed << std::setprecision(2)
               << opt.beta_ini << " -> " << opt.beta_final << ").";
            std::cout << ss.str() << std::endl;
            logger.write_line(ss.str());
        }
        const double eta_eff = geo_uq_active ? 0.5 * (uq_data_.geo_lb + uq_data_.geo_ub) : opt.eta;

        // --- Sub-step 4.2: Initialize uniform design field x, passive solid bounds & MMA history ---
        std::vector<double> x(nele, opt.volfrac);
        std::vector<double> xmin(nele, 0.0), xmax(nele, 1.0);
        for (int e = 0; e < nele; ++e) {
            if (solid_mask_[e]) {
                x[e] = 1.0; xmin[e] = 1.0; xmax[e] = 1.0;
            }
        }
        if (use_symm_) x = symm_.symmetrize(x);
        std::vector<double> xold1 = x, xold2 = x;
        std::vector<double> low = xmin, upp = xmax;

        // Helper mapping raw design x -> density-filtered x_filt -> Heaviside-projected x_phys
        auto apply_filter_proj = [&](const std::vector<double>& x_in, bool proj_on, double beta_v,
                                     std::vector<double>& x_filt, std::vector<double>& x_phys,
                                     std::vector<double>& dx_proj) {
            if (use_filter_) filter_.apply(x_in, x_filt);
            else x_filt = x_in;
            if (!opt.filter_include_solid) {
                for (int e = 0; e < nele; ++e) if (solid_mask_[e]) x_filt[e] = 1.0;
            }
            if (proj_on && beta_v > 0.0) {
                heaviside_project(x_filt, beta_v, eta_eff, x_phys, dx_proj);
            } else {
                x_phys = x_filt;
                dx_proj.assign(nele, 1.0);
            }
            for (int e = 0; e < nele; ++e) {
                if (solid_mask_[e]) { x_phys[e] = 1.0; dx_proj[e] = 0.0; }
            }
        };

        OptimizationResult3D result;
        std::vector<double> x_filt, x_phys, dx_proj;

        // --- Sub-step 4.3 (Iteration 1): Evaluate initial uniform density & set objective scale ---
        const auto t_it1 = std::chrono::steady_clock::now();
        double pE = pE_sched[0], pEL = pL_sched[0];
        bool proj_active = (proj_sched.active[0] != 0);
        double beta_cur = proj_active ? proj_sched.beta[0] : 0.0;
        apply_filter_proj(x, proj_active, beta_cur, x_filt, x_phys, dx_proj);

        bool log_fea_1 = (opt.log_fea_every > 0);
        logger.write_iteration_header(1, pE, pEL, beta_cur, mat.c0);
        std::function<void(const std::string&)> log_fn_1 = nullptr;
        if (log_fea_1) log_fn_1 = [&](const std::string& s) { logger.write_line(s); };

        GMGWarmCache3D gmg_cache;
        EvaluationResult3D ev;
        if (use_gmg_) {
            ev = has_uq_
                ? evaluate_robust_gmg_3d(x_phys, x_filt, beta_cur, proj_active, mesh_, elem_bank_, gmg_,
                                         mat, cfg_.uq, uq_data_, cfg_.solver, pE, pEL, mat.c0,
                                         cfg_.solver.gmg_nr_tol, cfg_.solver.gmg_uq_tol, gmg_cache, log_fn_1)
                : evaluate_deterministic_gmg_3d(x_phys, mesh_, elem_bank_, gmg_, mat, cfg_.solver, pE, pEL, mat.c0,
                                                cfg_.solver.gmg_nr_tol, cfg_.solver.gmg_uq_tol, gmg_cache, log_fn_1);
        } else {
            ev = has_uq_
                ? evaluate_robust_3d(x_phys, x_filt, beta_cur, proj_active, mesh_, elem_bank_, solver_,
                                     mat, cfg_.uq, uq_data_, cfg_.solver, pE, pEL, mat.c0, log_fn_1)
                : evaluate_deterministic_3d(x_phys, mesh_, elem_bank_, solver_, mat, cfg_.solver, pE, pEL, mat.c0, log_fn_1);
        }

        auto compute_vol_frac = [&](const std::vector<double>& xp) {
            double acc = 0.0;
            for (int e = 0; e < nele; ++e) acc += elem_bank_.vol(e) * xp[e];
            return acc / elem_bank_.total_vol;
        };

        double f0 = ev.objective;
        const double f0_scale = 1.0 / std::max(std::abs(f0), 1e-12);
        double f0_scaled_prev = f0_scale * f0;
        double c_prev_used = ev.fea.c_vec[0];
        double vol_cur = compute_vol_frac(x_phys);
        double dt_it1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_it1).count();

        auto record_iter = [&](int it_num, const EvaluationResult3D& ev_r, double vol_v,
                               double dx_v, double df_v, double pE_v, double pL_v,
                               double beta_v, double dt_v) {
            HistoryRecord3D rec;
            rec.iter = it_num;
            rec.f0 = ev_r.objective;
            rec.mean_f = ev_r.mean_f;
            rec.std_f = ev_r.std_f;
            rec.vol = vol_v;
            rec.dx = dx_v;
            rec.df = df_v;
            rec.pE = pE_v;
            rec.pL = pL_v;
            rec.beta = beta_v;
            rec.c_final = ev_r.fea.c_vec[0];
            rec.c_updates = ev_r.fea.num_c_updates;
            rec.fea_steps = ev_r.fea.num_load_steps;
            rec.fea_nr = ev_r.fea.total_nr_iters;
            rec.fea_time = ev_r.fea_time;
            rec.uq_adj_time = ev_r.uq_adj_time;
            rec.total_time = dt_v;
            result.history.push_back(rec);

            double max_u = 0.0;
            for (double ui : ev_r.fea.u) max_u = std::max(max_u, std::abs(ui));
            logger.write_iteration_summary(
                it_num, ev_r.objective, ev_r.mean_f, ev_r.std_f, vol_v, dx_v, df_v,
                pE_v, pL_v, beta_v, ev_r.fea.c_vec[0], ev_r.fea.num_c_updates,
                ev_r.fea.num_load_steps, ev_r.fea.total_nr_iters, max_u,
                ev_r.fea_time, ev_r.uq_adj_time, dt_v
            );

            if (opt.print_every > 0 && (it_num == 1 || it_num % opt.print_every == 0 || it_num == max_loop)) {
                std::cout << "  It:" << std::setw(4) << it_num
                          << " | f0:" << std::fixed << std::setprecision(4) << std::setw(12) << ev_r.objective
                          << " (E:" << std::setw(12) << ev_r.mean_f
                          << ", S:" << std::setw(10) << ev_r.std_f << ")"
                          << " | vol:" << std::setprecision(4) << vol_v
                          << " | pE:" << std::setprecision(1) << pE_v
                          << " beta:" << beta_v
                          << " | dx:" << std::scientific << std::setprecision(2) << dx_v
                          << " | c_upd:" << ev_r.fea.num_c_updates
                          << " | " << std::fixed << std::setprecision(2) << dt_v << "s"
                          << std::endl;
            }
            if (opt.save_interval > 0 && (it_num == 1 || it_num % opt.save_interval == 0 || it_num == max_loop)) {
                result.snapshots.push_back({it_num, x_phys, ev_r.fea.u, ev_r.fea.eleEnergy});
                if (!cfg_.output_prefix.empty()) {
                    // Atomically flush latest checkpoint + CSV so live topology visualization can update anytime
                    const std::string live_tmp = cfg_.output_prefix + "_live.rto3d.bin.tmp";
                    const std::string live_bin = cfg_.output_prefix + "_live.rto3d.bin";
                    std::vector<Snapshot3D> empty_snaps;
                    if (static_cast<int>(mesh_.conn.size()) == mesh_.nele) {
                        save_binary_results_3d(live_tmp, mesh_, result.history, empty_snaps, result.snapshots.back());
                    } else {
                        save_binary_results_structured_3d(live_tmp, mesh_, result.history, empty_snaps, result.snapshots.back());
                    }
                    std::filesystem::rename(live_tmp, live_bin);
                    save_history_csv_3d(cfg_.output_prefix + "_history.csv", result.history);
                }
            }
        };

        record_iter(1, ev, vol_cur, 1.0, 1.0, pE, pEL, beta_cur, dt_it1);

        double change_x = 1.0, change_f = 1.0;
        const double inv_vol_target = 1.0 / (elem_bank_.total_vol * opt.volfrac);

        // --- Sub-step 4.4 (Iterations 2..max_loop): MMA Design Update + FEA/UQ/Adjoint Loop ---
        for (int loop = 2; loop <= max_loop; ++loop) {
            if (change_f <= opt.tol_f && change_x <= opt.tol_x) {
                logger.write_line("Converged: tol_f and tol_x satisfied.");
                break;
            }
            const auto t_it = std::chrono::steady_clock::now();

            // Chain rule through Heaviside projection and density filter transpose (H^T)
            double f0_scaled = f0_scale * f0;
            double fval = vol_cur / opt.volfrac - 1.0;

            std::vector<double> df0_xf(nele), dfi_xf(nele);
            for (int e = 0; e < nele; ++e) {
                df0_xf[e] = f0_scale * ev.df0_dxPhys[e] * dx_proj[e];
                dfi_xf[e] = (elem_bank_.vol(e) * inv_vol_target) * dx_proj[e];
            }
            std::vector<double> df0_full, dfi_full;
            if (use_filter_) {
                filter_.apply_transpose(df0_xf, df0_full);
                filter_.apply_transpose(dfi_xf, dfi_full);
            } else {
                df0_full = df0_xf;
                dfi_full = dfi_xf;
            }
            for (int e = 0; e < nele; ++e) {
                if (solid_mask_[e]) { df0_full[e] = 0.0; dfi_full[e] = 0.0; }
            }

            // Reduce design & gradients by symmetry and extract active (non-solid) MMA variables
            std::vector<double> x_s = use_symm_ ? symm_.forward_vars(x) : x;
            std::vector<double> xmin_s = use_symm_ ? symm_.forward_vars(xmin) : xmin;
            std::vector<double> xmax_s = use_symm_ ? symm_.forward_vars(xmax) : xmax;
            std::vector<double> xold1_s = use_symm_ ? symm_.forward_vars(xold1) : xold1;
            std::vector<double> xold2_s = use_symm_ ? symm_.forward_vars(xold2) : xold2;
            std::vector<double> low_s = use_symm_ ? symm_.forward_vars(low) : low;
            std::vector<double> upp_s = use_symm_ ? symm_.forward_vars(upp) : upp;
            std::vector<double> df0_s = use_symm_ ? symm_.forward_grads(df0_full) : df0_full;
            std::vector<double> dfi_s = use_symm_ ? symm_.forward_grads(dfi_full) : dfi_full;

            std::vector<int> active_idx;
            active_idx.reserve(x_s.size());
            for (std::size_t j = 0; j < x_s.size(); ++j) {
                if (xmax_s[j] - xmin_s[j] > 1e-12) active_idx.push_back(static_cast<int>(j));
            }
            const int na = static_cast<int>(active_idx.size());
            std::vector<double> xa(na), xma(na), xMa(na), xo1a(na), xo2a(na), d0a(na), dia(na), la(na), ua(na);
            for (int k = 0; k < na; ++k) {
                int j = active_idx[k];
                xa[k] = x_s[j]; xma[k] = xmin_s[j]; xMa[k] = xmax_s[j];
                xo1a[k] = xold1_s[j]; xo2a[k] = xold2_s[j];
                d0a[k] = df0_s[j]; dia[k] = dfi_s[j];
                la[k] = low_s[j]; ua[k] = upp_s[j];
            }
            std::vector<double> xmma_a;
            if (na > 0) {
                mmasub_m1(na, loop, xa, xma, xMa, xo1a, xo2a, f0_scaled, d0a, fval, dia,
                          la, ua, xmma_a, opt.mma_c, opt.mma_move);
                for (int k = 0; k < na; ++k) {
                    int j = active_idx[k];
                    x_s[j] = xmma_a[k];
                    low_s[j] = la[k];
                    upp_s[j] = ua[k];
                }
            }

            // Expand updated reduced variables back to full 3D mesh and shift MMA history
            std::vector<double> xmma = use_symm_ ? symm_.backward_vars(x_s) : x_s;
            low = use_symm_ ? symm_.backward_vars(low_s) : low_s;
            upp = use_symm_ ? symm_.backward_vars(upp_s) : upp_s;
            for (int e = 0; e < nele; ++e) if (solid_mask_[e]) xmma[e] = 1.0;

            xold2.swap(xold1);
            xold1.swap(x);
            x.swap(xmma);

            // Advance continuation (pE, pEL) and Heaviside projection (beta) schedules
            pE = pE_sched[loop - 1];
            pEL = pL_sched[loop - 1];
            proj_active = (proj_sched.active[loop - 1] != 0);
            beta_cur = proj_active ? proj_sched.beta[loop - 1] : 0.0;
            if (proj_active && proj_sched.start_iter > 1 && loop == proj_sched.start_iter) {
                std::ostringstream ss;
                ss << "  [Projection] Iter " << loop
                   << ": SIMP continuation complete -> activating Heaviside projection (eta="
                   << std::fixed << std::setprecision(3) << eta_eff
                   << ", beta=" << std::setprecision(2) << beta_cur << " -> " << opt.beta_final << ")";
                std::cout << ss.str() << std::endl;
                logger.write_line(ss.str());
            }
            apply_filter_proj(x, proj_active, beta_cur, x_filt, x_phys, dx_proj);

            // Evaluate nonlinear FEA + deterministic or robust UQ/adjoint sensitivities
            // Relax previous LEI cutoff c slightly (c_prev - 0.10) to avoid getting stuck high
            bool log_fea = (opt.log_fea_every > 0) && (loop == max_loop || loop % opt.log_fea_every == 0);
            double c_try = mat.interp_flag ? std::max(mat.c0, c_prev_used - 0.10) : mat.c0;
            logger.write_iteration_header(loop, pE, pEL, beta_cur, c_try);
            std::function<void(const std::string&)> log_fn = nullptr;
            if (log_fea) log_fn = [&](const std::string& s) { logger.write_line(s); };

            if (use_gmg_) {
                ev = has_uq_
                    ? evaluate_robust_gmg_3d(x_phys, x_filt, beta_cur, proj_active, mesh_, elem_bank_, gmg_,
                                             mat, cfg_.uq, uq_data_, cfg_.solver, pE, pEL, c_try,
                                             cfg_.solver.gmg_nr_tol, cfg_.solver.gmg_uq_tol, gmg_cache, log_fn)
                    : evaluate_deterministic_gmg_3d(x_phys, mesh_, elem_bank_, gmg_, mat, cfg_.solver, pE, pEL, c_try,
                                                    cfg_.solver.gmg_nr_tol, cfg_.solver.gmg_uq_tol, gmg_cache, log_fn);
            } else {
                const std::vector<double>* u_warm = ev.fea.u.empty() ? nullptr : &ev.fea.u;
                ev = has_uq_
                    ? evaluate_robust_3d(x_phys, x_filt, beta_cur, proj_active, mesh_, elem_bank_, solver_,
                                         mat, cfg_.uq, uq_data_, cfg_.solver, pE, pEL, c_try, log_fn, u_warm)
                    : evaluate_deterministic_3d(x_phys, mesh_, elem_bank_, solver_, mat, cfg_.solver, pE, pEL, c_try, log_fn, u_warm);
            }
            c_prev_used = ev.fea.c_vec[0];

            f0 = ev.objective;
            change_x = 0.0;
            for (int e = 0; e < nele; ++e) change_x = std::max(change_x, std::abs(x[e] - xold1[e]));
            change_f = std::abs(f0_scale * f0 - f0_scaled_prev);
            f0_scaled_prev = f0_scale * f0;
            vol_cur = compute_vol_frac(x_phys);
            double dt_it = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_it).count();

            record_iter(loop, ev, vol_cur, change_x, change_f, pE, pEL, beta_cur, dt_it);
        }

        // --- Sub-step 4.5: Finalize summary, write final binary archive (.rto3d.bin) & CSV ---
        const double total_time = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        result.xPhys = x_phys;
        result.u = ev.fea.u;
        result.eleEnergy = ev.fea.eleEnergy;
        result.final_objective = ev.objective;
        result.final_mean = ev.mean_f;
        result.final_std = ev.std_f;
        result.final_vol = vol_cur;
        result.total_time = total_time;

        logger.write_footer(
            static_cast<int>(result.history.size()),
            result.final_objective, result.final_mean, result.final_std,
            result.final_vol, total_time
        );

        if (!cfg_.output_prefix.empty()) {
            Snapshot3D final_snap{
                result.history.empty() ? 0 : result.history.back().iter,
                result.xPhys, result.u, result.eleEnergy
            };
            if (static_cast<int>(mesh_.conn.size()) == mesh_.nele) {
                save_binary_results_3d(cfg_.output_prefix + ".rto3d.bin", mesh_, result.history, result.snapshots, final_snap);
            } else {
                save_binary_results_structured_3d(cfg_.output_prefix + ".rto3d.bin", mesh_, result.history, result.snapshots, final_snap);
            }
            save_history_csv_3d(cfg_.output_prefix + "_history.csv", result.history);
        }

        return result;
    }

    const FEMesh3D& mesh() const { return mesh_; }
    const ElementData3D& elem() const { return elem_; }
    const ElementBank3D& elem_bank() const { return elem_bank_; }
    const UQData3D& uq_data() const { return uq_data_; }
    SymmetricSparseSolver& solver() { return solver_; }

private:
    FEMesh3D mesh_;
    ProblemConfig3D cfg_;
    ElementData3D elem_;
    ElementBank3D elem_bank_;
    SymmetricSparseSolver solver_;
    GeometricMultigridSolver3D gmg_;
    DensityFilter3D filter_;
    SymmetryOperator3D symm_;
    UQData3D uq_data_;
    std::vector<char> solid_mask_;
    bool use_gmg_ = false;
    bool use_filter_ = false;
    bool use_symm_ = false;
    bool has_uq_ = false;
};

}  // namespace rto3d
