// ============================================================================
//  main.cpp — Command-Line Entry Point for 3D Robust Topology Optimization
// ============================================================================
// Reads a user-defined `.cfg` property card, applies optional CLI overrides
// (`--max-loop`, `--output-prefix`, `--save-interval`, `--print-every`,
// `--threads`), loads or generates the 3D H8 finite-element mesh, runs the
// C++17 `TopologyOptimizer3D` engine, and reports final results and output paths.
// ============================================================================

#include <iostream>
#include <string>

// === SECTION 1: POSIX CRASH BACKTRACE SIGNAL HANDLER ===
#if defined(__APPLE__) || defined(__linux__)
#include <csignal>
#include <cstdlib>
#include <execinfo.h>
#include <unistd.h>
// Prints a stack trace to stderr on fatal memory/abort signals before exiting.
static void crash_signal_handler(int sig) {
    const char msg[] = "\n[FATAL] Caught signal, stack trace:\n";
    (void)::write(STDERR_FILENO, msg, sizeof(msg) - 1);
    void* frames[48];
    int n = backtrace(frames, 48);
    backtrace_symbols_fd(frames, n, STDERR_FILENO);
    std::_Exit(128 + sig);
}
#endif

#include "rto3d/config.hpp"
#include "rto3d/mesh.hpp"
#include "rto3d/optimizer.hpp"

// === SECTION 2: MAIN CLI DRIVER ===
int main(int argc, char** argv) {
    // --- Sub-step: Register crash handlers & validate CLI argument count ---
#if defined(__APPLE__) || defined(__linux__)
    std::signal(SIGBUS, crash_signal_handler);
    std::signal(SIGSEGV, crash_signal_handler);
    std::signal(SIGILL, crash_signal_handler);
    std::signal(SIGABRT, crash_signal_handler);
#endif
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0]
                  << " <config.cfg> [--max-loop N] [--output-prefix PATH] [--threads T]\n";
        return 1;
    }

    try {
        // --- Sub-step: Parse `.cfg` property card and apply optional CLI overrides ---
        std::string cfg_path = argv[1];
        rto3d::ProblemConfig3D cfg = rto3d::load_config_file(cfg_path);

        for (int i = 2; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--max-loop" && i + 1 < argc) {
                cfg.opt.max_loop = std::stoi(argv[++i]);
            } else if (arg == "--output-prefix" && i + 1 < argc) {
                cfg.output_prefix = argv[++i];
            } else if (arg == "--save-interval" && i + 1 < argc) {
                cfg.opt.save_interval = std::stoi(argv[++i]);
            } else if (arg == "--print-every" && i + 1 < argc) {
                cfg.opt.print_every = std::stoi(argv[++i]);
            } else if (arg == "--threads" && i + 1 < argc) {
                rto3d::set_num_threads(std::stoi(argv[++i]));
            }
        }

        if (cfg.mesh_file.empty() && cfg.mesh_grid[0] <= 0) {
            throw std::runtime_error("Either mesh_file or mesh_grid must be specified in config file.");
        }

        // --- Sub-step: Print run header banner ---
        std::cout << "====================================================================\n";
        std::cout << "  3D Finite-Strain Robust Topology Optimization (C++17 Engine)\n";
        std::cout << "  Problem : " << cfg.name << "\n";
        std::cout << "  Solver  : " << cfg.solver.solver_type << "\n";
        if (cfg.mesh_grid[0] > 0) {
            std::cout << "  Grid    : " << cfg.mesh_grid[0] << "x" << cfg.mesh_grid[1]
                      << "x" << cfg.mesh_grid[2] << " (built-in structured 3D H8)\n";
        } else {
            std::cout << "  Mesh    : " << cfg.mesh_file << "\n";
        }
        std::cout << "  Threads : " << rto3d::get_num_threads() << "\n";
        std::cout << "====================================================================\n" << std::flush;

        // --- Sub-step: Build structured GMG mesh or parse FEAP mesh file ---
        rto3d::FEMesh3D mesh = (cfg.mesh_grid[0] > 0 && cfg.solver.solver_type == "gmg")
            ? rto3d::build_pinned_column_mesh_3d_gmg(
                cfg.mesh_grid[0], cfg.mesh_grid[1], cfg.mesh_grid[2],
                cfg.mesh_dims[0], cfg.mesh_dims[1], cfg.mesh_dims[2],
                cfg.total_fz, cfg.load_pad_hw)
            : rto3d::parse_feap_mesh_3d(cfg.mesh_file);
        std::cout << "Loaded 3D mesh: " << mesh.nelx << "x" << mesh.nely << "x" << mesh.nelz
                  << " (" << mesh.nele << " H8 elems, " << mesh.nnodes << " nodes, "
                  << mesh.ndof << " DOFs, " << mesh.nfree << " free)\n" << std::flush;

        // --- Sub-step: Construct optimizer, execute MMA loop & print final summary ---
        rto3d::TopologyOptimizer3D opt(std::move(mesh), cfg);
        auto res = opt.run(false);

        std::cout << "\nDone! Final f0=" << res.final_objective
                  << " (E=" << res.final_mean << ", Std=" << res.final_std
                  << "), vol=" << res.final_vol
                  << ", total_time=" << res.total_time << "s\n";
        if (!cfg.output_prefix.empty()) {
            std::cout << "Saved: " << cfg.output_prefix << ".rto3d.bin, "
                      << cfg.output_prefix << "_history.csv, "
                      << cfg.output_prefix << ".log\n";
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "ERROR: " << ex.what() << std::endl;
        return 2;
    }
}
