// ============================================================================
//  logger.hpp — Structured Text Log Writer for 3D Topology Optimization
// ============================================================================
// Manages the human-readable `.log` file (with optional console echoing) that
// records problem setup, mesh/material/UQ/projection summaries, per-iteration
// Newton-Raphson convergence tables, iteration summaries, and final statistics.
// ============================================================================

#pragma once

#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

#include "config.hpp"
#include "mesh.hpp"
#include "random_field.hpp"

namespace rto3d {

// === SECTION 1: OPTIMIZATION TEXT LOGGER CLASS ===
class OptimizationLogger3D {
public:
    // --- Sub-step: Open/truncate log file (creating parent directories if needed) ---
    OptimizationLogger3D(const std::string& log_path, bool echo_console = false)
        : log_path_(log_path), echo_console_(echo_console) {
        if (!log_path_.empty()) {
            std::filesystem::path p(log_path_);
            if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
            ofs_.open(log_path_, std::ios::out | std::ios::trunc);
        }
    }

    ~OptimizationLogger3D() { close(); }

    void close() {
        if (ofs_.is_open()) {
            ofs_.flush();
            ofs_.close();
        }
    }

    void write_line(const std::string& line) {
        if (ofs_.is_open()) {
            ofs_ << line << '\n';
            ofs_.flush();
        }
        if (echo_console_) {
            std::cout << line << '\n' << std::flush;
        }
    }

    // --- Sub-step: Write run banner & full configuration summary (Mesh, Mat, Opt, Proj, UQ) ---
    void write_header(const ProblemConfig3D& cfg, const FEMesh3D& mesh,
                      const UQData3D* uq_data, int n_threads) {
        auto now = std::chrono::system_clock::now();
        std::time_t t = std::chrono::system_clock::to_time_t(now);
        char tbuf[64];
        std::strftime(tbuf, sizeof(tbuf), "%Y-%m-%d %H:%M:%S", std::localtime(&t));

        write_line(std::string(84, '='));
        write_line("3D FINITE-STRAIN ROBUST TOPOLOGY OPTIMIZATION LOG (C++17)");
        write_line(std::string(84, '='));
        write_line("Timestamp   : " + std::string(tbuf));
        write_line("Problem     : " + cfg.name);
        write_line("Log file    : " + log_path_);
        write_line("Backend     : C++17 + " + std::string(
#ifdef RTO3D_USE_EIGEN
            "Eigen SimplicialLDLT"
#else
            "Apple Accelerate SparseLDLT"
#endif
        ) + " (" + std::to_string(n_threads) + " threads)");
        write_line(std::string(84, '-'));
        {
            std::ostringstream ss;
            ss << "Mesh        : 3D H8 (" << mesh.nelx << " x " << mesh.nely << " x " << mesh.nelz
               << ") | " << mesh.nele << " elems, " << mesh.nnodes << " nodes, "
               << mesh.ndof << " DOFs (" << mesh.nfree << " free), CSC lower nnz=" << mesh.csc_nnz;
            write_line(ss.str());
        }
        {
            std::ostringstream ss;
            ss << "Material    : E=" << cfg.material.E << ", nu=" << cfg.material.nu
               << ", E_min_ratio=" << std::scientific << std::setprecision(1) << cfg.material.E_min_ratio
               << std::fixed << std::setprecision(2)
               << ", p_simp=" << cfg.material.p_simp << ", p_simpL=" << cfg.material.p_simpL
               << ", LEI=" << (cfg.material.interp_flag ? "ON" : "OFF")
               << " (c0=" << cfg.material.c0 << ", dc=" << cfg.material.dc
               << ", beta0=" << std::setprecision(1) << cfg.material.beta0 << ")";
            write_line(ss.str());
        }
        {
            std::ostringstream ss;
            ss << "Optimization: volfrac=" << cfg.opt.volfrac
               << ", filter_r=" << cfg.opt.filter_radius
               << ", symm=" << (cfg.opt.symmetry_enabled ? std::to_string(cfg.opt.symmetry_type) : "OFF")
               << ", max_loop=" << cfg.opt.max_loop
               << ", mma_move=" << cfg.opt.mma_move
               << ", mma_c=" << cfg.opt.mma_c
               << ", solid_elems=" << cfg.opt.solid_elements.size();
            write_line(ss.str());
        }
        {
            const bool geo_on = (cfg.uq.any_active() && uq_data != nullptr && uq_data->flg_geometric);
            const double eta_used = geo_on ? 0.5 * (uq_data->geo_lb + uq_data->geo_ub) : cfg.opt.eta;
            const bool eff_delay = cfg.opt.projection_after_continuation && cfg.opt.continuation_enabled && !geo_on;
            std::ostringstream ss;
            ss << "Projection  : enabled=" << (cfg.opt.projection_enabled ? "ON" : "OFF")
               << ", eta=" << std::fixed << std::setprecision(3) << eta_used
               << ", after_conti=" << (cfg.opt.projection_after_continuation ? "ON" : "OFF")
               << " (effective=" << (eff_delay ? "ON" : "OFF") << ")"
               << ", lp=" << cfg.opt.lp_proj
               << ", beta=" << std::setprecision(2) << cfg.opt.beta_ini << "->" << cfg.opt.beta_final
               << " (+" << cfg.opt.del_beta << ")";
            write_line(ss.str());
        }
        if (cfg.uq.any_active() && uq_data != nullptr) {
            std::ostringstream ss;
            ss << "Robust UQ   : ENABLED | alpha=" << cfg.uq.alpha
               << " | total_modes m=" << uq_data->m
               << " (load=" << uq_data->m1 << ", mat=" << uq_data->m2 << ", geo=" << uq_data->m3 << ")";
            write_line(ss.str());
            if (cfg.uq.material.enabled) {
                std::ostringstream ms;
                ms << "  Material  : mean=" << cfg.uq.material.field_mean
                   << ", var=" << cfg.uq.material.field_var
                   << ", lc=(" << cfg.uq.material.lc[0] << ", " << cfg.uq.material.lc[1]
                   << ", " << cfg.uq.material.lc[2] << "), kl_thr=" << cfg.uq.material.kl_threshold;
                write_line(ms.str());
            }
            if (cfg.uq.loading.enabled) {
                std::ostringstream ls;
                ls << "  Loading   : mu=(" << cfg.uq.loading.mu[0] << ", " << cfg.uq.loading.mu[1]
                   << ", " << cfg.uq.loading.mu[2] << "), std=(" << cfg.uq.loading.std_dev[0]
                   << ", " << cfg.uq.loading.std_dev[1] << ", " << cfg.uq.loading.std_dev[2] << ")";
                write_line(ls.str());
            }
        } else {
            write_line("Robust UQ   : DISABLED (Deterministic)");
        }
        write_line(std::string(84, '='));
    }

    // --- Sub-step: Write divider & active continuation/LEI parameters for one iteration ---
    void write_iteration_header(int loop, double pE, double pL, double beta_proj, double c_start) {
        std::ostringstream ss;
        ss << "\n" << std::string(84, '-') << "\n"
           << "OPT ITERATION " << std::setw(4) << loop
           << " | pE=" << std::fixed << std::setprecision(2) << pE
           << " | pL=" << pL << " | beta=" << beta_proj
           << " | c_start=" << std::setprecision(3) << c_start;
        write_line(ss.str());
    }

    // --- Sub-step: Write single-line post-iteration telemetry summary ---
    void write_iteration_summary(
        int loop, double f0, double mean_f, double std_f, double vol,
        double dx, double df, double pE, double pL, double beta_proj,
        double c_final, int n_c_upd, int n_steps, int n_nr,
        double max_u, double t_fea, double t_uq, double t_tot) {
        std::ostringstream ss;
        ss << "  [OPT Summary It " << std::setw(4) << loop << "] "
           << "f0=" << std::fixed << std::setprecision(4) << f0
           << " (E=" << mean_f << ", Std=" << std_f << ") | "
           << "vol=" << std::setprecision(5) << vol
           << " | pE=" << std::setprecision(2) << pE
           << ", pL=" << pL << ", beta=" << beta_proj
           << " | dx=" << std::scientific << std::setprecision(3) << dx
           << " | df=" << df
           << " | c=" << std::fixed << std::setprecision(3) << c_final
           << " (upd=" << n_c_upd << ")"
           << " | steps=" << n_steps << ", NR=" << n_nr
           << " | max|u|=" << std::setprecision(3) << max_u
           << " | t=" << std::setprecision(2) << t_tot
           << "s (FEA=" << t_fea << "s, UQ/Adj=" << t_uq << "s)";
        write_line(ss.str());
    }

    // --- Sub-step: Write completion banner with final objective, volume, and runtime ---
    void write_footer(int total_iters, double final_obj, double final_mean,
                      double final_std, double final_vol, double total_time) {
        write_line("\n" + std::string(84, '='));
        write_line("3D OPTIMIZATION COMPLETED (C++17)");
        std::ostringstream ss;
        ss << "Iterations  : " << total_iters << "\n"
           << "Final f0    : " << std::fixed << std::setprecision(6) << final_obj
           << " (E[f0]=" << final_mean << ", Std[f0]=" << final_std << ")\n"
           << "Final Vol   : " << final_vol << "\n"
           << "Total Time  : " << std::setprecision(2) << total_time << " s ("
           << (total_time / 60.0) << " min)";
        write_line(ss.str());
        write_line(std::string(84, '='));
    }

private:
    std::string log_path_;
    bool echo_console_ = false;
    std::ofstream ofs_;
};

}  // namespace rto3d
