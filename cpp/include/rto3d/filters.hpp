#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "parallel.hpp"

namespace rto3d {

struct DensityFilter3D {
    int nele = 0;
    std::vector<int> row_ptr;
    std::vector<int> col_idx;
    std::vector<double> vals;

    // y = H * x
    void apply(const std::vector<double>& x, std::vector<double>& y) const {
        y.resize(nele);
        parallel_for(nele, [&](std::size_t i) {
            double acc = 0.0;
            for (int p = row_ptr[i]; p < row_ptr[i + 1]; ++p) {
                acc += vals[p] * x[col_idx[p]];
            }
            y[i] = acc;
        });
    }

    // y = H^T * x
    void apply_transpose(const std::vector<double>& x, std::vector<double>& y) const {
        y.assign(nele, 0.0);
        for (int i = 0; i < nele; ++i) {
            const double xi = x[i];
            for (int p = row_ptr[i]; p < row_ptr[i + 1]; ++p) {
                y[col_idx[p]] += vals[p] * xi;
            }
        }
    }
};

inline DensityFilter3D build_density_filter_3d(
    const std::vector<std::array<double, 3>>& centroids,
    double radius,
    const std::vector<char>& solid_mask,
    bool include_solid) {
    DensityFilter3D H;
    H.nele = static_cast<int>(centroids.size());
    H.row_ptr.resize(H.nele + 1, 0);

    if (radius <= 0.0) {
        H.col_idx.resize(H.nele);
        H.vals.assign(H.nele, 1.0);
        for (int i = 0; i < H.nele; ++i) { H.row_ptr[i + 1] = i + 1; H.col_idx[i] = i; }
        return H;
    }

    // O(N) 3D spatial hash grid with cell width = radius
    const double inv_r = 1.0 / radius;
    const double r2 = radius * radius;
    auto cell_key = [&](int gx, int gy, int gz) -> std::int64_t {
        return (static_cast<std::int64_t>(gx + 100000) << 40) |
               (static_cast<std::int64_t>(gy + 100000) << 20) |
                static_cast<std::int64_t>(gz + 100000);
    };

    std::unordered_map<std::int64_t, std::vector<int>> grid;
    grid.reserve(H.nele);
    for (int i = 0; i < H.nele; ++i) {
        if (!include_solid && solid_mask[i]) continue;
        int gx = static_cast<int>(std::floor(centroids[i][0] * inv_r));
        int gy = static_cast<int>(std::floor(centroids[i][1] * inv_r));
        int gz = static_cast<int>(std::floor(centroids[i][2] * inv_r));
        grid[cell_key(gx, gy, gz)].push_back(i);
    }

    std::vector<std::vector<std::pair<int, double>>> rows(H.nele);
    parallel_for(H.nele, [&](std::size_t i) {
        if (!include_solid && solid_mask[i]) {
            rows[i].push_back({static_cast<int>(i), 1.0});
            return;
        }
        const auto& ci = centroids[i];
        int gx = static_cast<int>(std::floor(ci[0] * inv_r));
        int gy = static_cast<int>(std::floor(ci[1] * inv_r));
        int gz = static_cast<int>(std::floor(ci[2] * inv_r));

        double wsum = 0.0;
        auto& ri = rows[i];
        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    auto it = grid.find(cell_key(gx + dx, gy + dy, gz + dz));
                    if (it == grid.end()) continue;
                    for (int j : it->second) {
                        double rx = centroids[j][0] - ci[0];
                        double ry = centroids[j][1] - ci[1];
                        double rz = centroids[j][2] - ci[2];
                        double d2 = rx * rx + ry * ry + rz * rz;
                        if (d2 < r2) {
                            double w = radius - std::sqrt(d2);
                            ri.push_back({j, w});
                            wsum += w;
                        }
                    }
                }
            }
        }
        if (wsum > 0.0) {
            const double inv_w = 1.0 / wsum;
            for (auto& kv : ri) kv.second *= inv_w;
        }
    });

    for (int i = 0; i < H.nele; ++i)
        H.row_ptr[i + 1] = H.row_ptr[i] + static_cast<int>(rows[i].size());
    H.col_idx.resize(H.row_ptr[H.nele]);
    H.vals.resize(H.row_ptr[H.nele]);
    for (int i = 0; i < H.nele; ++i) {
        int p = H.row_ptr[i];
        for (const auto& kv : rows[i]) {
            H.col_idx[p] = kv.first;
            H.vals[p] = kv.second;
            ++p;
        }
    }
    return H;
}

inline void heaviside_project(const std::vector<double>& x_filt, double beta, double eta,
                              std::vector<double>& x_proj, std::vector<double>& dx_proj) {
    const std::size_t n = x_filt.size();
    x_proj.resize(n);
    dx_proj.resize(n);
    if (beta <= 0.0) {
        x_proj = x_filt;
        dx_proj.assign(n, 1.0);
        return;
    }
    const double t_eta = std::tanh(beta * eta);
    const double denom = t_eta + std::tanh(beta * (1.0 - eta));
    const double inv_d = 1.0 / denom;
    const double b_inv_d = beta * inv_d;
    parallel_for(n, [&](std::size_t i) {
        const double td = std::tanh(beta * (x_filt[i] - eta));
        x_proj[i] = (t_eta + td) * inv_d;
        dx_proj[i] = (1.0 - td * td) * b_inv_d;
    });
}

struct SymmetryOperator3D {
    int symm_type = 0;
    int nele = 0;
    int n_reduced = 0;
    std::vector<int> elem_to_group;
    std::vector<double> group_sizes;

    static SymmetryOperator3D create(int nelx, int nely, int nelz, int symm_type) {
        SymmetryOperator3D op;
        op.symm_type = symm_type;
        op.nele = nelx * nely * nelz;
        op.elem_to_group.resize(op.nele);

        if (symm_type == 0) {
            op.n_reduced = op.nele;
            for (int e = 0; e < op.nele; ++e) op.elem_to_group[e] = e;
            op.group_sizes.assign(op.nele, 1.0);
            return op;
        }
        if (symm_type == 1234 && nelx != nely) {
            throw std::runtime_error("symm_type=1234 requires nelx == nely");
        }

        const bool mx = (symm_type == 1 || symm_type == 12 || symm_type == 13 || symm_type == 123 || symm_type == 1234);
        const bool my = (symm_type == 2 || symm_type == 12 || symm_type == 23 || symm_type == 123 || symm_type == 1234);
        const bool mz = (symm_type == 3 || symm_type == 13 || symm_type == 23 || symm_type == 123 || symm_type == 1234);
        const bool swap_xy = (symm_type == 1234);

        std::map<std::tuple<int, int, int>, int> key_to_gid;
        for (int iz = 0; iz < nelz; ++iz) {
            int cz = mz ? std::min(iz, nelz - 1 - iz) : iz;
            for (int iy = 0; iy < nely; ++iy) {
                int cy = my ? std::min(iy, nely - 1 - iy) : iy;
                for (int ix = 0; ix < nelx; ++ix) {
                    int cx = mx ? std::min(ix, nelx - 1 - ix) : ix;
                    int kx = (swap_xy && cy < cx) ? cy : cx;
                    int ky = (swap_xy && cy < cx) ? cx : cy;
                    auto key = std::make_tuple(kx, ky, cz);
                    auto it = key_to_gid.find(key);
                    int gid;
                    if (it == key_to_gid.end()) {
                        gid = op.n_reduced++;
                        key_to_gid[key] = gid;
                    } else {
                        gid = it->second;
                    }
                    int e = iz * (nelx * nely) + iy * nelx + ix;
                    op.elem_to_group[e] = gid;
                }
            }
        }
        op.group_sizes.assign(op.n_reduced, 0.0);
        for (int e = 0; e < op.nele; ++e) op.group_sizes[op.elem_to_group[e]] += 1.0;
        return op;
    }

    std::vector<double> forward_vars(const std::vector<double>& x_full) const {
        std::vector<double> out(n_reduced, 0.0);
        for (int e = 0; e < nele; ++e) out[elem_to_group[e]] += x_full[e];
        for (int g = 0; g < n_reduced; ++g) out[g] /= group_sizes[g];
        return out;
    }

    std::vector<double> forward_grads(const std::vector<double>& g_full) const {
        std::vector<double> out(n_reduced, 0.0);
        for (int e = 0; e < nele; ++e) out[elem_to_group[e]] += g_full[e];
        return out;
    }

    std::vector<double> backward_vars(const std::vector<double>& x_red) const {
        std::vector<double> out(nele);
        for (int e = 0; e < nele; ++e) out[e] = x_red[elem_to_group[e]];
        return out;
    }

    std::vector<double> symmetrize(const std::vector<double>& x_full) const {
        return backward_vars(forward_vars(x_full));
    }
};

}  // namespace rto3d
