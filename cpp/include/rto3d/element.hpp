#pragma once

#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "parallel.hpp"

namespace rto3d {

struct ElementData3D {
    static constexpr int LINT = 8;  // 2x2x2 Gauss quadrature for H8 brick
    double Bm[LINT][9][24];
    double BmL[LINT][9][24];
    double dvol[LINT];
    double CL[9][9];
    double Ktl_ele[24][24];
    double vol_ele = 0.0;
};

inline void compute_unit_linear_CL_3d(double nu, double CL[9][9]) {
    for (int i = 0; i < 9; ++i)
        for (int j = 0; j < 9; ++j)
            CL[i][j] = 0.0;

    const double kb = 1.0 / (3.0 * (1.0 - 2.0 * nu));
    const double mu = 1.0 / (2.0 * (1.0 + nu));
    const double lam = kb - (2.0 / 3.0) * mu;
    const double lam2mu = kb + (4.0 / 3.0) * mu;

    const int diag_idx[3] = {0, 4, 8};
    for (int a : diag_idx)
        for (int b : diag_idx)
            CL[a][b] = (a == b) ? lam2mu : lam;

    const int pairs[3][2] = {{1, 3}, {2, 6}, {5, 7}};
    for (int p = 0; p < 3; ++p) {
        int a = pairs[p][0], b = pairs[p][1];
        CL[a][a] = mu;
        CL[a][b] = mu;
        CL[b][a] = mu;
        CL[b][b] = mu;
    }
}

inline ElementData3D build_element_data_3d(const double xl[8][3], double nu) {
    static constexpr double H8_XI[8]   = {-1,  1,  1, -1, -1,  1,  1, -1};
    static constexpr double H8_ETA[8]  = {-1, -1,  1,  1, -1, -1,  1,  1};
    static constexpr double H8_ZETA[8] = {-1, -1, -1, -1,  1,  1,  1,  1};

    ElementData3D ed{};
    compute_unit_linear_CL_3d(nu, ed.CL);
    for (int a = 0; a < 24; ++a)
        for (int b = 0; b < 24; ++b)
            ed.Ktl_ele[a][b] = 0.0;

    const double g = std::sqrt(1.0 / 3.0);
    const double gp[2] = {-g, g};

    int ipt = 0;
    ed.vol_ele = 0.0;
    for (int kz = 0; kz < 2; ++kz) {
        for (int jy = 0; jy < 2; ++jy) {
            for (int ix = 0; ix < 2; ++ix) {
                const double xi = gp[ix], eta = gp[jy], zeta = gp[kz];
                double dN_nat[3][8];
                for (int a = 0; a < 8; ++a) {
                    const double px = 1.0 + H8_XI[a] * xi;
                    const double py = 1.0 + H8_ETA[a] * eta;
                    const double pz = 1.0 + H8_ZETA[a] * zeta;
                    dN_nat[0][a] = 0.125 * H8_XI[a] * py * pz;
                    dN_nat[1][a] = 0.125 * px * H8_ETA[a] * pz;
                    dN_nat[2][a] = 0.125 * px * py * H8_ZETA[a];
                }

                // Jacobian J[r][c] = sum_a dN_nat[r][a] * xl[a][c]
                double J[3][3] = {};
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        for (int a = 0; a < 8; ++a)
                            J[r][c] += dN_nat[r][a] * xl[a][c];

                const double detJ =
                    J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1]) -
                    J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0]) +
                    J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]);
                if (detJ <= 0.0) throw std::runtime_error("Non-positive 3D H8 Jacobian determinant");

                const double invJ = 1.0 / detJ;
                double Ji[3][3];
                Ji[0][0] =  (J[1][1] * J[2][2] - J[1][2] * J[2][1]) * invJ;
                Ji[0][1] = -(J[0][1] * J[2][2] - J[0][2] * J[2][1]) * invJ;
                Ji[0][2] =  (J[0][1] * J[1][2] - J[0][2] * J[1][1]) * invJ;
                Ji[1][0] = -(J[1][0] * J[2][2] - J[1][2] * J[2][0]) * invJ;
                Ji[1][1] =  (J[0][0] * J[2][2] - J[0][2] * J[2][0]) * invJ;
                Ji[1][2] = -(J[0][0] * J[1][2] - J[0][2] * J[1][0]) * invJ;
                Ji[2][0] =  (J[1][0] * J[2][1] - J[1][1] * J[2][0]) * invJ;
                Ji[2][1] = -(J[0][0] * J[2][1] - J[0][1] * J[2][0]) * invJ;
                Ji[2][2] =  (J[0][0] * J[1][1] - J[0][1] * J[1][0]) * invJ;

                double dN_X[3][8] = {};
                for (int r = 0; r < 3; ++r)
                    for (int a = 0; a < 8; ++a)
                        for (int k = 0; k < 3; ++k)
                            dN_X[r][a] += Ji[r][k] * dN_nat[k][a];

                for (int r = 0; r < 9; ++r)
                    for (int c = 0; c < 24; ++c)
                        ed.Bm[ipt][r][c] = 0.0;

                for (int a = 0; a < 8; ++a) {
                    const int c = 3 * a;
                    ed.Bm[ipt][0][c]     = dN_X[0][a];
                    ed.Bm[ipt][1][c + 1] = dN_X[0][a];
                    ed.Bm[ipt][2][c + 2] = dN_X[0][a];
                    ed.Bm[ipt][3][c]     = dN_X[1][a];
                    ed.Bm[ipt][4][c + 1] = dN_X[1][a];
                    ed.Bm[ipt][5][c + 2] = dN_X[1][a];
                    ed.Bm[ipt][6][c]     = dN_X[2][a];
                    ed.Bm[ipt][7][c + 1] = dN_X[2][a];
                    ed.Bm[ipt][8][c + 2] = dN_X[2][a];
                }

                for (int r = 0; r < 9; ++r)
                    for (int c = 0; c < 24; ++c)
                        ed.BmL[ipt][r][c] = ed.Bm[ipt][r][c];
                const int spairs[3][2] = {{1, 3}, {2, 6}, {5, 7}};
                for (int p = 0; p < 3; ++p) {
                    int r1 = spairs[p][0], r2 = spairs[p][1];
                    for (int c = 0; c < 24; ++c) {
                        double avg = 0.5 * (ed.Bm[ipt][r1][c] + ed.Bm[ipt][r2][c]);
                        ed.BmL[ipt][r1][c] = avg;
                        ed.BmL[ipt][r2][c] = avg;
                    }
                }

                ed.dvol[ipt] = detJ;  // Gauss weight is 1.0 for 2x2x2
                ed.vol_ele += detJ;

                // Ktl += detJ * BmL^T * CL * BmL
                double tmp[9][24] = {};
                for (int r = 0; r < 9; ++r)
                    for (int c = 0; c < 24; ++c)
                        for (int s = 0; s < 9; ++s)
                            tmp[r][c] += ed.CL[r][s] * ed.BmL[ipt][s][c];
                for (int a = 0; a < 24; ++a)
                    for (int b = 0; b < 24; ++b) {
                        double acc = 0.0;
                        for (int r = 0; r < 9; ++r)
                            acc += ed.BmL[ipt][r][a] * tmp[r][b];
                        ed.Ktl_ele[a][b] += detJ * acc;
                    }

                ++ipt;
            }
        }
    }

    for (int a = 0; a < 24; ++a)
        for (int b = a + 1; b < 24; ++b) {
            double s = 0.5 * (ed.Ktl_ele[a][b] + ed.Ktl_ele[b][a]);
            ed.Ktl_ele[a][b] = s;
            ed.Ktl_ele[b][a] = s;
        }
    return ed;
}

inline ElementData3D precompute_h8_element(
    const std::vector<std::array<double, 3>>& coords,
    const std::vector<std::array<int, 8>>& conn,
    double nu) {
    if (conn.empty()) throw std::runtime_error("Empty mesh connectivity.");
    double xl[8][3];
    for (int a = 0; a < 8; ++a) {
        int nid = conn[0][a];
        xl[a][0] = coords[nid][0];
        xl[a][1] = coords[nid][1];
        xl[a][2] = coords[nid][2];
    }
    return build_element_data_3d(xl, nu);
}

// Per-element H8 geometry bank: stores 1 shared ElementData3D on uniform grids (zero overhead),
// or exact per-element Jacobians/Bm/Ktl/volumes on curved/non-uniform 3D meshes.
struct ElementBank3D {
    bool uniform = true;
    int nele = 0;
    std::vector<ElementData3D> items;
    std::vector<double> vols;
    double total_vol = 0.0;

    ElementBank3D() = default;
    ElementBank3D(const ElementData3D& single)
        : uniform(true), nele(1), items{single}, vols{single.vol_ele}, total_vol(single.vol_ele) {}

    inline const ElementData3D& at(std::size_t e) const {
        return uniform ? items[0] : items[e];
    }

    inline double vol(std::size_t e) const {
        return uniform ? items[0].vol_ele : vols[e];
    }
};

inline ElementBank3D build_element_bank_3d(
    const std::vector<std::array<double, 3>>& coords,
    const std::vector<std::array<int, 8>>& conn,
    int nele,
    double nu,
    bool is_uniform) {
    if (conn.empty()) throw std::runtime_error("Empty mesh connectivity.");
    ElementBank3D bank;
    bank.uniform = is_uniform;
    bank.nele = nele;
    if (is_uniform || static_cast<int>(conn.size()) < nele) {
        bank.uniform = true;
        bank.items.resize(1);
        bank.items[0] = precompute_h8_element(coords, conn, nu);
        bank.vols.assign(1, bank.items[0].vol_ele);
        bank.total_vol = bank.items[0].vol_ele * static_cast<double>(nele);
        return bank;
    }

    bank.items.resize(nele);
    bank.vols.resize(nele);
    parallel_for(nele, [&](std::size_t e) {
        double xl[8][3];
        for (int a = 0; a < 8; ++a) {
            int nid = conn[e][a];
            xl[a][0] = coords[nid][0];
            xl[a][1] = coords[nid][1];
            xl[a][2] = coords[nid][2];
        }
        bank.items[e] = build_element_data_3d(xl, nu);
        bank.vols[e] = bank.items[e].vol_ele;
    });
    double tv = 0.0;
    for (int e = 0; e < nele; ++e) tv += bank.vols[e];
    bank.total_vol = tv;
    return bank;
}

}  // namespace rto3d
