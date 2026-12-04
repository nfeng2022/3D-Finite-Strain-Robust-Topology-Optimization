// ============================================================================
//  io_xdmf.hpp — Binary Result Archive (.rto3d.bin) & CSV History Export
// ============================================================================
// Defines the lightweight result-archiving data structures and writers used by
// the C++17 optimization engine:
//   1. HistoryRecord3D & Snapshot3D containers
//   2. Self-describing binary archive writer (`RTO3DB01` format) storing mesh
//      geometry, convergence history, periodic snapshots, and final state
//      (convertible to HDF5 + ParaView XDMF via `scripts/bin_to_h5.py`)
//   3. Comma-separated convergence history CSV writer for live plotting
// ============================================================================

#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

#include "mesh.hpp"

namespace rto3d {

// === SECTION 1: HISTORY & SNAPSHOT DATA STRUCTURES ===

// Per-iteration optimization, continuation, and FEA performance telemetry.
struct HistoryRecord3D {
    int iter = 0;           // 1-based outer optimization iteration number
    double f0 = 0.0;        // Objective value: f0 (det) or E[f0] + alpha*Std[f0] (robust)
    double mean_f = 0.0;    // Expected compliance E[f0]
    double std_f = 0.0;     // Compliance standard deviation Std[f0] (0 if deterministic)
    double vol = 0.0;       // Current physical material volume fraction
    double dx = 0.0;        // Max absolute design variable change ||x_k - x_{k-1}||_inf
    double df = 0.0;        // Scaled objective change |f0_s(k) - f0_s(k-1)|
    double pE = 0.0;        // Active SIMP penalty exponent for nonlinear modulus
    double pL = 0.0;        // Active SIMP penalty exponent for linear LEI modulus
    double beta = 0.0;      // Active Heaviside projection sharpness (0 if inactive)
    double c_final = 0.0;   // Converged LEI Heaviside cutoff c used in FEA
    int c_updates = 0;      // Number of adaptive LEI c-shifts during FEA
    int fea_steps = 0;      // Number of converged incremental load steps
    int fea_nr = 0;         // Total Newton-Raphson iterations across all steps
    double fea_time = 0.0;  // Nonlinear FEA solve wall-clock time [s]
    double uq_adj_time = 0.0;// UQ perturbation + coupled adjoint solve time [s]
    double total_time = 0.0;// Total wall-clock time for this optimization iteration [s]
};

// Full 3D field snapshot saved periodically (every `save_interval` iters) for ParaView/animation.
struct Snapshot3D {
    int iter = 0;                   // Iteration number at which snapshot was captured
    std::vector<double> xPhys;      // Physical element densities (nele)
    std::vector<double> u;          // Converged nodal displacements (ndof = 3 * nnodes)
    std::vector<double> eleEnergy;  // Element total strain energy (nele)
};

// === SECTION 2: BINARY ARCHIVE WRITER (RTO3DB01 FORMAT) ===
// Writes a self-describing binary archive (.rto3d.bin) containing header metadata,
// nodal coordinates, H8 connectivity, history table, periodic snapshots, and final state.
// Use `scripts/bin_to_h5.py` to convert .rto3d.bin into compressed .h5 + .xmf for ParaView.
inline void save_binary_results_3d(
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

    // --- Sub-step: Write 8-byte format magic header & mesh/record dimensions ---
    const char magic[8] = {'R', 'T', 'O', '3', 'D', 'B', '0', '1'};
    ofs.write(magic, 8);
    write_i32(mesh.nnodes);
    write_i32(mesh.nele);
    write_i32(mesh.nelx);
    write_i32(mesh.nely);
    write_i32(mesh.nelz);
    write_i32(static_cast<std::int32_t>(history.size()));
    write_i32(static_cast<std::int32_t>(snapshots.size()));

    // Coordinates (nnodes * 3) float64
    for (int i = 0; i < mesh.nnodes; ++i) {
        write_f64(mesh.coords[i][0]);
        write_f64(mesh.coords[i][1]);
        write_f64(mesh.coords[i][2]);
    }
    // Connectivity (nele * 8) int32
    for (int e = 0; e < mesh.nele; ++e) {
        for (int a = 0; a < 8; ++a) write_i32(mesh.conn[e][a]);
    }

    // History rows (17 float64 per row)
    for (const auto& h : history) {
        write_f64(static_cast<double>(h.iter));
        write_f64(h.f0);
        write_f64(h.mean_f);
        write_f64(h.std_f);
        write_f64(h.vol);
        write_f64(h.dx);
        write_f64(h.df);
        write_f64(h.pE);
        write_f64(h.pL);
        write_f64(h.beta);
        write_f64(h.c_final);
        write_f64(static_cast<double>(h.c_updates));
        write_f64(static_cast<double>(h.fea_steps));
        write_f64(static_cast<double>(h.fea_nr));
        write_f64(h.fea_time);
        write_f64(h.uq_adj_time);
        write_f64(h.total_time);
    }

    // Snapshots
    for (const auto& s : snapshots) {
        write_i32(s.iter);
        write_vec(s.xPhys);
        write_vec(s.u);
        write_vec(s.eleEnergy);
    }

    // Final snapshot
    write_i32(final_snap.iter);
    write_vec(final_snap.xPhys);
    write_vec(final_snap.u);
    write_vec(final_snap.eleEnergy);
    ofs.flush();
}

// === SECTION 3: CONVERGENCE HISTORY CSV WRITER ===
// Exports the 17-column iteration history table to CSV for spreadsheets and live plots.
inline void save_history_csv_3d(const std::string& csv_path,
                                const std::vector<HistoryRecord3D>& history) {
    std::filesystem::path p(csv_path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    std::ofstream ofs(csv_path, std::ios::out | std::ios::trunc);
    ofs << "iter,f0,mean_f,std_f,vol,dx,df,pE,pL,beta,c_final,c_updates,fea_steps,fea_nr,fea_time,uq_adj_time,total_time\n";
    ofs << std::setprecision(10);
    for (const auto& h : history) {
        ofs << h.iter << ',' << h.f0 << ',' << h.mean_f << ',' << h.std_f << ','
            << h.vol << ',' << h.dx << ',' << h.df << ',' << h.pE << ',' << h.pL << ','
            << h.beta << ',' << h.c_final << ',' << h.c_updates << ',' << h.fea_steps << ','
            << h.fea_nr << ',' << h.fea_time << ',' << h.uq_adj_time << ',' << h.total_time << '\n';
    }
}

}  // namespace rto3d
