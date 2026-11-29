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

struct HistoryRecord3D {
    int iter = 0;
    double f0 = 0.0;
    double mean_f = 0.0;
    double std_f = 0.0;
    double vol = 0.0;
    double dx = 0.0;
    double df = 0.0;
    double pE = 0.0;
    double pL = 0.0;
    double beta = 0.0;
    double c_final = 0.0;
    int c_updates = 0;
    int fea_steps = 0;
    int fea_nr = 0;
    double fea_time = 0.0;
    double uq_adj_time = 0.0;
    double total_time = 0.0;
};

struct Snapshot3D {
    int iter = 0;
    std::vector<double> xPhys;      // (nele)
    std::vector<double> u;          // (ndof)
    std::vector<double> eleEnergy;  // (nele)
};

// Self-describing binary archive (.rto3d.bin) + CSV history + direct ParaView XDMF
// scripts/bin_to_h5.py converts .rto3d.bin into exact compressed .h5 + .xmf matching Python.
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
