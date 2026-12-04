#pragma once

// ============================================================================
// element.hpp — 3D 8-Node Brick (H8) Isoparametric Kinematics, Unit-Modulus
//               Linear Elasticity Matrix, and Per-Element Geometry Bank
// ============================================================================
// Precomputes reference-configuration shape-function derivatives and 2x2x2
// Gauss quadrature data for 8-node hexahedral (H8) solid finite elements:
//   - `Bm[ipt][9][24]`:  Full displacement-gradient operator (grad_X u = Bm * u_e,
//                        stored column-major as [u_{x,X}, u_{y,X}, u_{z,X},
//                        u_{x,Y}, u_{y,Y}, u_{z,Y}, u_{x,Z}, u_{y,Z}, u_{z,Z}]^T)
//                        used to build deformation gradient F = I + grad_X u.
//   - `BmL[ipt][9][24]`: Symmetrized small-strain operator (eps = 0.5*(grad u + grad^T u))
//                        used for the linear-elastic energy interpolation term.
//   - `CL[9][9]`:        Unit-modulus (E = 1) isotropic linear elasticity tensor
//                        compatible with the 9-component strain vector.
//   - `Ktl_ele[24][24]`: Unit-modulus (E = 1) small-strain element stiffness matrix
//                        integral(BmL^T * CL * BmL dV).
//   - `ElementBank3D`:   Stores a single shared `ElementData3D` on uniform brick
//                        grids (zero extra memory) or individual per-element data
//                        on curved / non-uniform meshes (e.g., 3D shallow arch).
// ============================================================================

#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "parallel.hpp"

namespace rto3d {

// ============================================================================
// 1. PRECOMPUTED H8 ELEMENT QUADRATURE & STIFFNESS DATA
// ============================================================================

struct ElementData3D {
    static constexpr int LINT = 8;  // 2x2x2 Gauss quadrature points for H8 brick
    double Bm[LINT][9][24];         // Displacement-gradient B-matrix at each Gauss point (9 x 24)
    double BmL[LINT][9][24];        // Symmetrized small-strain B-matrix at each Gauss point (9 x 24)
    double dvol[LINT];              // Integration weights w_g * det(J_g) at each Gauss point [mm^3]
    double CL[9][9];                // Unit-modulus (E = 1) isotropic Hooke elasticity matrix (9 x 9)
    double Ktl_ele[24][24];         // Unit-modulus (E = 1) linear-elastic stiffness matrix [mm]
    double vol_ele = 0.0;           // Reference element volume sum_g dvol[g] [mm^3]
};

// ============================================================================
// 2. UNIT-MODULUS (E = 1) ISOTROPIC LINEAR ELASTICITY TENSOR (9x9 FORM)
// ============================================================================
// Builds the 9x9 elasticity matrix C_L such that for any 9-vector strain
// eps = [e_xx, e_yx, e_zx, e_xy, e_yy, e_zy, e_xz, e_yz, e_zz]^T:
//   sigma_ii = (lam + 2*mu)*e_ii + lam*(e_jj + e_kk),
//   sigma_ij = 2*mu * e_ij  (via symmetric shear coupling mu*(e_ij + e_ji)).
inline void compute_unit_linear_CL_3d(double nu, double CL[9][9]) {
    // --- Initialize 9x9 matrix to zero ---
    for (int i = 0; i < 9; ++i)
        for (int j = 0; j < 9; ++j)
            CL[i][j] = 0.0;

    // --- Unit-modulus (E = 1) bulk, shear, and Lamé constants ---
    const double kb = 1.0 / (3.0 * (1.0 - 2.0 * nu));
    const double mu = 1.0 / (2.0 * (1.0 + nu));
    const double lam = kb - (2.0 / 3.0) * mu;
    const double lam2mu = kb + (4.0 / 3.0) * mu;

    // --- Normal stress-strain block on diagonal indices {0 (xx), 4 (yy), 8 (zz)} ---
    const int diag_idx[3] = {0, 4, 8};
    for (int a : diag_idx)
        for (int b : diag_idx)
            CL[a][b] = (a == b) ? lam2mu : lam;

    // --- Symmetric shear blocks for pairs (yx,xy)={1,3}, (zx,xz)={2,6}, (zy,yz)={5,7} ---
    const int pairs[3][2] = {{1, 3}, {2, 6}, {5, 7}};
    for (int p = 0; p < 3; ++p) {
        int a = pairs[p][0], b = pairs[p][1];
        CL[a][a] = mu;
        CL[a][b] = mu;
        CL[b][a] = mu;
        CL[b][b] = mu;
    }
}

// ============================================================================
// 3. SINGLE H8 ELEMENT ISOPARAMETRIC PRECOMPUTATION (2x2x2 GAUSS RULE)
// ============================================================================
// Evaluates shape-function gradients dN/dX, Jacobian determinants det(J),
// displacement-gradient operator Bm, small-strain operator BmL, element volume,
// and unit-modulus linear stiffness Ktl_ele from the 8 nodal coordinates `xl`.
inline ElementData3D build_element_data_3d(const double xl[8][3], double nu) {
    // --- Natural coordinates (xi, eta, zeta) of the 8 standard H8 brick corners ---
    static constexpr double H8_XI[8]   = {-1,  1,  1, -1, -1,  1,  1, -1};
    static constexpr double H8_ETA[8]  = {-1, -1,  1,  1, -1, -1,  1,  1};
    static constexpr double H8_ZETA[8] = {-1, -1, -1, -1,  1,  1,  1,  1};

    ElementData3D ed{};
    compute_unit_linear_CL_3d(nu, ed.CL);
    for (int a = 0; a < 24; ++a)
        for (int b = 0; b < 24; ++b)
            ed.Ktl_ele[a][b] = 0.0;

    // 2x2x2 Gauss-Legendre abscissas +/- 1/sqrt(3) (each weight = 1.0)
    const double g = std::sqrt(1.0 / 3.0);
    const double gp[2] = {-g, g};

    // --- Loop over all 8 Gauss integration points ---
    int ipt = 0;
    ed.vol_ele = 0.0;
    for (int kz = 0; kz < 2; ++kz) {
        for (int jy = 0; jy < 2; ++jy) {
            for (int ix = 0; ix < 2; ++ix) {
                // --- Step 1: Natural shape-function derivatives dN/d(xi,eta,zeta) ---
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

                // --- Step 2: Reference Jacobian J = dX/d(xi), det(J), and J^{-1} ---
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

                // --- Step 3: Physical shape-function gradients dN/dX = J^{-1} * dN/dxi ---
                double dN_X[3][8] = {};
                for (int r = 0; r < 3; ++r)
                    for (int a = 0; a < 8; ++a)
                        for (int k = 0; k < 3; ++k)
                            dN_X[r][a] += Ji[r][k] * dN_nat[k][a];

                // --- Step 4: Assemble 9x24 displacement-gradient matrix Bm ---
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

                // --- Step 5: Symmetrize off-diagonal shear rows -> small-strain matrix BmL ---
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

                // --- Step 6: Accumulate Gauss volume weight & linear stiffness Ktl_ele ---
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

    // --- Enforce exact numerical symmetry on Ktl_ele ---
    for (int a = 0; a < 24; ++a)
        for (int b = a + 1; b < 24; ++b) {
            double s = 0.5 * (ed.Ktl_ele[a][b] + ed.Ktl_ele[b][a]);
            ed.Ktl_ele[a][b] = s;
            ed.Ktl_ele[b][a] = s;
        }
    return ed;
}

// Convenience wrapper: precompute ElementData3D from reference element 0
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

// ============================================================================
// 4. ELEMENT GEOMETRY BANK (UNIFORM SINGLETON OR PER-ELEMENT STORAGE)
// ============================================================================

// Per-element H8 geometry bank: stores 1 shared ElementData3D on uniform grids (zero overhead),
// or exact per-element Jacobians/Bm/Ktl/volumes on curved/non-uniform 3D meshes.
struct ElementBank3D {
    bool uniform = true;              // True -> all elements share items[0]; false -> per-element items[e]
    int nele = 0;                     // Total number of elements in the mesh
    std::vector<ElementData3D> items; // Size 1 (uniform) or nele (non-uniform)
    std::vector<double> vols;         // Per-element reference volumes [mm^3]
    double total_vol = 0.0;           // Total mesh domain volume sum_e vol(e) [mm^3]

    ElementBank3D() = default;
    ElementBank3D(const ElementData3D& single)
        : uniform(true), nele(1), items{single}, vols{single.vol_ele}, total_vol(single.vol_ele) {}

    // Access precomputed ElementData3D for element `e`
    inline const ElementData3D& at(std::size_t e) const {
        return uniform ? items[0] : items[e];
    }

    // Access reference volume [mm^3] for element `e`
    inline double vol(std::size_t e) const {
        return uniform ? items[0].vol_ele : vols[e];
    }
};

// Build ElementBank3D for the entire mesh (parallelized across elements when non-uniform)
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

    // --- Fast path: uniform brick grid shares a single ElementData3D ---
    if (is_uniform || static_cast<int>(conn.size()) < nele) {
        bank.uniform = true;
        bank.items.resize(1);
        bank.items[0] = precompute_h8_element(coords, conn, nu);
        bank.vols.assign(1, bank.items[0].vol_ele);
        bank.total_vol = bank.items[0].vol_ele * static_cast<double>(nele);
        return bank;
    }

    // --- General path: compute per-element Jacobians/Bm/Ktl in parallel ---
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
