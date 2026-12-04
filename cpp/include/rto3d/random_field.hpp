#pragma once

// ============================================================================
// random_field.hpp — 3D Separable Kronecker Karhunen-Loève (KL) Random Field
//                    Discretization & UQ Data Preparation
// ============================================================================
// Discretizes spatially correlated 3D random fields (material Young's modulus
// E(x) and geometric projection threshold eta(x)) as well as uncertain nodal
// loading into a compact set of `m = m1 + m2 + m3` uncorrelated standard
// normal random variables xi = [xi_load; xi_mat; xi_geo]:
//
//   G(x_e, xi) = sum_{k=1}^{m_f} sqrt(lam_k) * V_{e,k} * xi_k
//
// Because the squared-exponential covariance kernel factors along (x, y, z):
//   R_3D = R_z (x) R_y (x) R_x,
// the 3D eigenproblem of size (nelx*nely*nelz)^2 reduces exactly to three
// tiny 1D symmetric eigenproblems solved to machine precision via cyclic
// Jacobi rotations, followed by Kronecker tensor products of the top modes
// capturing at least `kl_threshold` of the total trace (= nele).
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <vector>

#include "config.hpp"
#include "mesh.hpp"

namespace rto3d {

// ============================================================================
// 1. PRECOMPUTED UQ BASIS & RANDOM VARIABLE CONTAINER
// ============================================================================

struct UQData3D {
    // --- Random Dimension Counts ---
    int m1 = 0, m2 = 0, m3 = 0, m = 0;  // Mode counts: m1 (loading), m2 (material KL), m3 (geometric KL), m = m1+m2+m3

    // --- Loading UQ (xi_1 .. xi_{m1}) ---
    bool flg_loading = false;                      // True when uncertain external loads are active
    std::array<std::array<double, 3>, 3> load_chol{}; // Cholesky factor of 3x3 nodal-force covariance (diag(std_x, std_y, std_z))
    // g_ext1 stored column-major: g_ext1[col * ndof + dof]
    std::vector<double> g_ext1;                    // Derivative dP_ext / d(xi_col) on all global DOFs, size (ndof * m)

    // --- Material Young's Modulus Random Field (xi_{m1+1} .. xi_{m1+m2}) ---
    bool flg_material = false;                     // True when spatially varying log-normal E(x) is active
    std::vector<double> E0;                        // Baseline (median / deterministic) Young's modulus per element [MPa], size (nele)
    std::vector<double> mat_lam;                   // Retained KL eigenvalues lam_k sorted descending, size (m2)
    // Stored element-major: mat_sqrt_lam_V[e * m2 + k]
    std::vector<double> mat_V;                     // Orthonormal KL eigenvectors V_{e,k}, size (nele * m2)
    std::vector<double> mat_sqrt_lam_V;            // Weighted KL basis sqrt(lam_k) * V_{e,k}, size (nele * m2)
    double mat_mu = 0.0, mat_sig = 0.0, mat_spectrum = 1.0; // Log-normal params (mu_ln, sig_ln) and retained variance fraction

    // --- Geometric Threshold Random Field (xi_{m1+m2+1} .. xi_m) ---
    bool flg_geometric = false;                    // True when spatially varying threshold eta(x) is active
    std::vector<double> eta0;                      // Baseline (midpoint) projection threshold per element [-], size (nele)
    std::vector<double> geo_lam;                   // Retained KL eigenvalues lam_k sorted descending, size (m3)
    std::vector<double> geo_V;                     // Orthonormal KL eigenvectors V_{e,k}, size (nele * m3)
    std::vector<double> geo_sqrt_lam_V;            // Weighted KL basis sqrt(lam_k) * V_{e,k}, size (nele * m3)
    double geo_lb = 0.5, geo_ub = 0.5, geo_spectrum = 1.0;  // Uniform bounds [lb, ub] of eta(x) and retained variance fraction
};

// ============================================================================
// 2. SELF-CONTAINED CYCLIC JACOBI SYMMETRIC EIGENSOLVER
// ============================================================================
// Computes all eigenvalues (sorted descending, clamped >= 0) and orthonormal
// eigenvectors (column-major, canonical positive-dominant sign) of a dense
// symmetric n x n matrix A without external LAPACK dependencies.
// Exact cyclic Jacobi symmetric eigensolver (zero external deps, machine precision for 1D n <= 200)
inline void jacobi_symmetric_eigen(int n, std::vector<double> A,
                                   std::vector<double>& evals,
                                   std::vector<double>& evecs_colmajor) {
    // --- Step 1: Initialize eigenvector accumulator V = I ---
    evecs_colmajor.assign(static_cast<std::size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) evecs_colmajor[i * n + i] = 1.0;

    // --- Step 2: Cyclic Jacobi sweeps zeroing off-diagonal entries A_{pq} ---
    for (int sweep = 0; sweep < 100; ++sweep) {
        double max_off = 0.0;
        for (int p = 0; p < n - 1; ++p)
            for (int q = p + 1; q < n; ++q)
                max_off = std::max(max_off, std::abs(A[p * n + q]));
        if (max_off < 1e-14) break;

        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = A[p * n + q];
                if (std::abs(apq) < 1e-15) continue;

                // Compute numerically stable Givens rotation angle (c, s)
                double app = A[p * n + p];
                double aqq = A[q * n + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;

                // Similarity transform A <- J^T A J and update V <- V J
                A[p * n + p] = app - t * apq;
                A[q * n + q] = aqq + t * apq;
                A[p * n + q] = 0.0;
                A[q * n + p] = 0.0;
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r * n + p], arq = A[r * n + q];
                    double nrp = c * arp - s * arq;
                    double nrq = s * arp + c * arq;
                    A[r * n + p] = A[p * n + r] = nrp;
                    A[r * n + q] = A[q * n + r] = nrq;
                }
                for (int r = 0; r < n; ++r) {
                    double vp = evecs_colmajor[p * n + r];
                    double vq = evecs_colmajor[q * n + r];
                    evecs_colmajor[p * n + r] = c * vp - s * vq;
                    evecs_colmajor[q * n + r] = s * vp + c * vq;
                }
            }
        }
    }

    // --- Step 3: Sort eigenpairs descending and enforce deterministic sign ---
    // Sort eigenvalues descending
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int i, int j) { return A[i * n + i] > A[j * n + j]; });

    evals.resize(n);
    std::vector<double> V_sorted(static_cast<std::size_t>(n) * n);
    for (int k = 0; k < n; ++k) {
        int src = order[k];
        evals[k] = std::max(0.0, A[src * n + src]);
        // Canonical sign: largest-magnitude entry positive
        int jmax = 0;
        double vmax = -1.0;
        for (int r = 0; r < n; ++r) {
            double v = std::abs(evecs_colmajor[src * n + r]);
            if (v > vmax) { vmax = v; jmax = r; }
        }
        double sgn = (evecs_colmajor[src * n + jmax] < 0.0) ? -1.0 : 1.0;
        for (int r = 0; r < n; ++r) V_sorted[k * n + r] = sgn * evecs_colmajor[src * n + r];
    }
    evecs_colmajor.swap(V_sorted);
}

// ============================================================================
// 3. 1D SQUARED-EXPONENTIAL CORRELATION KERNEL EIGENDECOMPOSITION
// ============================================================================
// Forms R_{ij} = exp(-(s_i - s_j)^2 / (2 * lc^2)) along one coordinate axis.
// When lc == +inf (perfectly correlated / constant along that axis), returns
// the exact rank-1 constant mode lam = {n}, V = 1/sqrt(n) directly.
inline void eig_1d_kernel(const std::vector<double>& coords, double lc,
                          std::vector<double>& lam, std::vector<double>& V_colmajor) {
    const int n = static_cast<int>(coords.size());
    if (std::isinf(lc)) {
        lam = {static_cast<double>(n)};
        V_colmajor.assign(n, 1.0 / std::sqrt(static_cast<double>(n)));
        return;
    }
    std::vector<double> R(static_cast<std::size_t>(n) * n);
    const double inv2lc2 = 0.5 / (lc * lc);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double d = coords[i] - coords[j];
            R[i * n + j] = std::exp(-d * d * inv2lc2);
        }
    }
    jacobi_symmetric_eigen(n, R, lam, V_colmajor);
}

// ============================================================================
// 4. 3D SEPARABLE KRONECKER KARHUNEN-LOÈVE (KL) EXPANSION
// ============================================================================
// Builds truncated 3D KL modes on a structured (nelx, nely, nelz) mesh:
//   - On uniform Cartesian grids, uses 1D centroid coordinates (xs, ys, zs).
//   - On curved structured meshes (e.g., 3D shallow arch), uses cumulative
//     Euclidean arc-length along mid-plane coordinate fibers.
inline void kl_expansion_3d_structured(
    const FEMesh3D& mesh,
    const std::array<double, 3>& lc,
    double threshold,
    int& m_out,
    std::vector<double>& lam_out,
    std::vector<double>& V_elem_major,
    std::vector<double>& sqrt_lam_V,
    double& spectrum_out) {
    // --- Step 1: Validate structured grid dimensions ---
    const int nx = mesh.nelx, ny = mesh.nely, nz = mesh.nelz;
    const int nele = mesh.nele;
    if (nx * ny * nz != nele || nx <= 0) {
        throw std::runtime_error("3D C++ Kronecker KL requires a structured (nelx, nely, nelz) mesh.");
    }

    // --- Step 2: Extract 1D axis coordinates (Cartesian or curved arc-length) ---
    std::vector<double> xs(nx, 0.0), ys(ny, 0.0), zs(nz, 0.0);
    if (mesh.is_uniform) {
        for (int ix = 0; ix < nx; ++ix) xs[ix] = mesh.centroids[ix][0];
        for (int iy = 0; iy < ny; ++iy) ys[iy] = mesh.centroids[iy * nx][1];
        for (int iz = 0; iz < nz; ++iz) zs[iz] = mesh.centroids[iz * (nx * ny)][2];
    } else {
        // Curvilinear structured mesh (e.g., curved 3D shallow arch):
        // compute exact cumulative Euclidean arc-length along mid-fibers in (ix, iy, iz).
        auto dist3 = [](const std::array<double, 3>& a, const std::array<double, 3>& b) {
            double dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
            return std::sqrt(dx * dx + dy * dy + dz * dz);
        };
        const int iym = ny / 2, izm = nz / 2, ixm = nx / 2;
        for (int ix = 1; ix < nx; ++ix) {
            int e0 = (izm * ny + iym) * nx + (ix - 1);
            int e1 = (izm * ny + iym) * nx + ix;
            xs[ix] = xs[ix - 1] + dist3(mesh.centroids[e0], mesh.centroids[e1]);
        }
        for (int iy = 1; iy < ny; ++iy) {
            int e0 = (izm * ny + (iy - 1)) * nx + ixm;
            int e1 = (izm * ny + iy) * nx + ixm;
            ys[iy] = ys[iy - 1] + dist3(mesh.centroids[e0], mesh.centroids[e1]);
        }
        for (int iz = 1; iz < nz; ++iz) {
            int e0 = ((iz - 1) * ny + iym) * nx + ixm;
            int e1 = (iz * ny + iym) * nx + ixm;
            zs[iz] = zs[iz - 1] + dist3(mesh.centroids[e0], mesh.centroids[e1]);
        }
    }

    // --- Step 3: Solve the three independent 1D correlation eigenproblems ---
    std::vector<double> lx, Vx, ly, Vy, lz, Vz;
    eig_1d_kernel(xs, lc[0], lx, Vx);
    eig_1d_kernel(ys, lc[1], ly, Vy);
    eig_1d_kernel(zs, lc[2], lz, Vz);

    // --- Step 4: Form all 3D Kronecker eigenvalues and truncate at `threshold` ---
    struct Mode { double lam; int iz, iy, ix; };
    const int nkx = static_cast<int>(lx.size());
    const int nky = static_cast<int>(ly.size());
    const int nkz = static_cast<int>(lz.size());
    std::vector<Mode> modes;
    modes.reserve(static_cast<std::size_t>(nkx) * nky * nkz);
    for (int a = 0; a < nkz; ++a)
        for (int b = 0; b < nky; ++b)
            for (int c = 0; c < nkx; ++c)
                modes.push_back({lz[a] * ly[b] * lx[c], a, b, c});

    std::stable_sort(modes.begin(), modes.end(), [](const Mode& u, const Mode& v) { return u.lam > v.lam; });

    double cum = 0.0;
    m_out = 0;
    for (std::size_t k = 0; k < modes.size(); ++k) {
        cum += modes[k].lam;
        m_out = static_cast<int>(k) + 1;
        if (cum / static_cast<double>(nele) >= threshold) break;
    }
    spectrum_out = cum / static_cast<double>(nele);

    // --- Step 5: Materialize element-major 3D eigenvectors V and sqrt(lam)*V ---
    lam_out.resize(m_out);
    V_elem_major.resize(static_cast<std::size_t>(nele) * m_out);
    sqrt_lam_V.resize(static_cast<std::size_t>(nele) * m_out);

    for (int k = 0; k < m_out; ++k) {
        lam_out[k] = modes[k].lam;
        const double sl = std::sqrt(modes[k].lam);
        const int mz = modes[k].iz, my = modes[k].iy, mx = modes[k].ix;
        for (int iz = 0; iz < nz; ++iz) {
            const double vz = Vz[mz * nz + iz];
            for (int iy = 0; iy < ny; ++iy) {
                const double vzy = vz * Vy[my * ny + iy];
                const int base = (iz * ny + iy) * nx;
                for (int ix = 0; ix < nx; ++ix) {
                    const int e = base + ix;
                    const double v = vzy * Vx[mx * nx + ix];
                    V_elem_major[static_cast<std::size_t>(e) * m_out + k] = v;
                    sqrt_lam_V[static_cast<std::size_t>(e) * m_out + k] = sl * v;
                }
            }
        }
    }
}

// ============================================================================
// 5. MASTER UQ DATA INITIALIZATION (LOADING + MATERIAL + GEOMETRIC)
// ============================================================================
// Populates all active UQ bases, updates the mesh mean nodal load when loading
// UQ is enabled, and constructs the external load sensitivity matrix `g_ext1`.
inline UQData3D prepare_uq_data_3d(FEMesh3D& mesh, const MaterialConfig3D& mat, const UQConfig3D& uq) {
    UQData3D data;
    data.flg_loading = uq.enabled && uq.loading.enabled;
    data.flg_material = uq.enabled && uq.material.enabled;
    data.flg_geometric = uq.enabled && uq.geometric.enabled;

    // --- Step 1: Uncertain external loading (m1 = 3 Gaussian load components) ---
    if (data.flg_loading) {
        data.m1 = 3;
        mesh.set_uniform_nodal_load(uq.loading.mu[0], uq.loading.mu[1], uq.loading.mu[2]);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                data.load_chol[i][j] = (i == j) ? uq.loading.std_dev[i] : 0.0;
    }

    // --- Step 2: Spatially varying Young's modulus log-normal KL field (m2 modes) ---
    if (data.flg_material) {
        kl_expansion_3d_structured(
            mesh, uq.material.lc, uq.material.kl_threshold,
            data.m2, data.mat_lam, data.mat_V, data.mat_sqrt_lam_V, data.mat_spectrum
        );
        auto [mu, sig] = uq.material.get_lognormal_params();
        data.mat_mu = mu;
        data.mat_sig = sig;
        data.E0.assign(mesh.nele, std::exp(mu));
    } else {
        data.E0.assign(mesh.nele, mat.E);
        data.mat_mu = std::log(mat.E);
        data.mat_sig = 0.0;
    }

    // --- Step 3: Spatially varying geometric threshold KL field (m3 modes) ---
    if (data.flg_geometric) {
        kl_expansion_3d_structured(
            mesh, uq.geometric.lc, uq.geometric.kl_threshold,
            data.m3, data.geo_lam, data.geo_V, data.geo_sqrt_lam_V, data.geo_spectrum
        );
        data.geo_lb = uq.geometric.lb;
        data.geo_ub = uq.geometric.ub;
        data.eta0.assign(mesh.nele, 0.5 * (data.geo_lb + data.geo_ub));
    } else {
        data.eta0.assign(mesh.nele, 0.5);
    }

    // --- Step 4: Assemble total random dimension m and external force sensitivity g_ext1 ---
    data.m = data.m1 + data.m2 + data.m3;
    data.g_ext1.assign(static_cast<std::size_t>(mesh.ndof) * data.m, 0.0);
    if (data.flg_loading) {
        for (const auto& ld : mesh.nodal_loads) {
            for (int comp = 0; comp < 3; ++comp) {
                for (int col = 0; col < 3; ++col) {
                    data.g_ext1[static_cast<std::size_t>(col) * mesh.ndof + 3 * ld.node + comp] +=
                        data.load_chol[comp][col];
                }
            }
        }
    }
    return data;
}

}  // namespace rto3d
