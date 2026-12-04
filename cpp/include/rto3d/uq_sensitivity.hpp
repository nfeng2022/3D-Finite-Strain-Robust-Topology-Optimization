// ============================================================================
//  uq_sensitivity.hpp — 2nd-Order Perturbation UQ & Coupled Adjoint Sensitivities
// ============================================================================
// Evaluates both deterministic compliance sensitivity and robust compliance
// objective J = E[f0] + alpha * Std[f0] with exact analytical design
// sensitivities dJ/dxPhys using the 2nd-order Taylor-perturbation UQ method
// and the coupled 3-level adjoint system (mukl -> lambdak -> lambda0) for
// direct sparse LDL^T solves.
//
// Major sections in this header:
//   1. Evaluation & Element Scalar Derivative Data Structures
//   2. Per-Element Chain-Rule Scalar Derivatives (SIMP, LEI, Lognormal Mat UQ,
//      Heaviside Geo UQ up to 3rd mixed order wrt xi and xPhys)
//   3. Deterministic Compliance Adjoint Sensitivity (direct sparse path)
//   4. Robust UQ Evaluation & Coupled Adjoint Sensitivity:
//        - Forward UQ1: K_T * (du/dxi_k) = g_ext1_k - g_int1_k
//        - Forward UQ2: K_T * (d2u/dxi_k dxi_l) = -g_int2_kl
//        - 2nd-Order Taylor Compliance Mean E[f0] & Std[f0]
//        - Adjoint Solve 1: K_T * mukl = -c_kl * F_ext  (single solve + scaling)
//        - Adjoint Solve 2: K_T * lambdak = -dJ/du_k - d(mukl.Rkl)/du_k
//        - Adjoint Solve 3: K_T * lambda0 = -dJ/du0  - d(mukl.Rkl + lamk.Rk)/du0
//        - Total Design Gradient: dJ/dxPhys = dR0/dx + dRk/dx + dRkl/dx
// ============================================================================

#pragma once

#include <chrono>
#include <cmath>
#include <functional>
#include <vector>

#include "config.hpp"
#include "constitutive.hpp"
#include "element.hpp"
#include "mesh.hpp"
#include "nonlinear_solver.hpp"
#include "parallel.hpp"
#include "random_field.hpp"
#include "sparse_solver.hpp"

namespace rto3d {

// === SECTION 1: EVALUATION RESULT & ELEMENT SCALAR DERIVATIVE CONTAINERS ===

// Returned by deterministic and robust evaluation routines for each optimization loop.
struct EvaluationResult3D {
    double objective = 0.0;             // Objective value: f0 (det) or E[f0] + alpha*Std[f0] (robust)
    std::vector<double> df0_dxPhys;     // Analytical gradient d(objective)/d(xPhys) per element (nele)
    double mean_f = 0.0;                // 2nd-order perturbation mean compliance E[f0]
    double std_f = 0.0;                 // 2nd-order perturbation compliance std deviation Std[f0]
    double f0_nominal = 0.0;            // Nominal compliance F_ext^T * u0 at xi = 0
    FEASolution3D fea;                  // Converged nominal nonlinear FEA solution
    double fea_time = 0.0;              // Wall-clock time for nominal nonlinear FEA [s]
    double uq_adj_time = 0.0;           // Wall-clock time for UQ forward + coupled adjoint solves [s]
};

// All per-element scalar quantities and partial derivatives wrt random modes xi_k, xi_l
// and physical density xPhys needed across UQ1, UQ2, Adjoint1, and Adjoint2.
struct ElemScalarDerivsFull {
    double E_simped, E_simpedL, gamma, dg, d2g, d3g, dE_dxf, dEL_dxf;
    std::vector<double> dxf_dxi, d2xf_dxidxf, dE_dxi, dEL_dxi, d2E_dxidxf, d2EL_dxidxf;
    std::vector<double> d2xf_dxi2, d3xf_dxi2dxf, d2E_dxi2, d2EL_dxi2, d3E_dxi2dxf, d3EL_dxi2dxf;
};

// === SECTION 2: PER-ELEMENT SCALAR CHAIN-RULE DERIVATIVES (UQ + SIMP + LEI) ===
// Computes exact derivatives of E_simped, E_simpedL, LEI weight gamma, and
// projected density xf with respect to all m random modes (xi_1..xi_m) and xPhys.
inline ElemScalarDerivsFull compute_elem_scalar_derivs(
    int e, double xf, double xopt_e, double c_e, double E0,
    const MaterialConfig3D& mat, double pE, double pEL,
    const UQData3D& uq, bool proj_active, double beta_proj) {
    const int m = uq.m, m1 = uq.m1, m2 = uq.m2, m3 = uq.m3;
    const double E_min = mat.E_min();
    const double dminL = mat.dminL;

    // --- Sub-step: SIMP moduli (nonlinear E_simped, linear-LEI E_simpedL) & LEI gamma derivs ---
    ElemScalarDerivsFull d;
    const double simpE = pow_d0(xf, pE), d1_pE = pow_d1(xf, pE), d2_pE = pow_d2(xf, pE), d3_pE = pow_d3(xf, pE);
    const double simpEL = pow_d0(xf, pEL), d1_pEL = pow_d1(xf, pEL), d2_pEL = pow_d2(xf, pEL), d3_pEL = pow_d3(xf, pEL);
    d.E_simped = simpE * (E0 - E_min) + E_min;
    const double E_minL = dminL * E0;
    d.E_simpedL = simpEL * (E0 - E_minL) + E_minL;

    if (mat.interp_flag) {
        heaviside_gamma_derivs(xf, c_e, mat.beta0, d.gamma, d.dg, d.d2g, d.d3g);
    } else {
        d.gamma = 1.0; d.dg = d.d2g = d.d3g = 0.0;
    }

    d.dxf_dxi.assign(m, 0.0);
    d.d2xf_dxidxf.assign(m, 0.0);
    d.d2xf_dxi2.assign(m * m, 0.0);
    d.d3xf_dxi2dxf.assign(m * m, 0.0);

    // --- Sub-step: Material UQ derivatives dE0/dxi, d2E0/dxi2 (lognormal KL field) ---
    std::vector<double> dE0_dxi(m, 0.0), d2E0_dxi2(m * m, 0.0);
    if (uq.flg_material && m2 > 0) {
        const double f1 = E0 * uq.mat_sig;
        const double f2 = f1 * uq.mat_sig;
        const std::size_t off = static_cast<std::size_t>(e) * m2;
        for (int k = 0; k < m2; ++k) {
            const double vk = uq.mat_sqrt_lam_V[off + k];
            dE0_dxi[m1 + k] = f1 * vk;
            for (int l = 0; l < m2; ++l) {
                d2E0_dxi2[(m1 + k) * m + (m1 + l)] = f2 * vk * uq.mat_sqrt_lam_V[off + l];
            }
        }
    }

    // --- Sub-step: Geometric UQ derivatives dxf/dxi .. d3xf/(dxi2 dxf) (uniform eta KL field) ---
    if (uq.flg_geometric && proj_active && m3 > 0) {
        const double eta0 = uq.eta0[e];
        const double t1 = std::tanh(beta_proj * eta0);
        const double t2 = std::tanh(beta_proj * (xopt_e - eta0));
        const double t3 = std::tanh(beta_proj * (1.0 - eta0));
        const double ba = uq.geo_ub - uq.geo_lb;
        constexpr double INV_SQRT2PI = 0.39894228040143267794;
        constexpr double INV_2PI     = 0.15915494309189533577;

        const double c1 = ba * beta_proj * xf * (t2 - t3) * INV_SQRT2PI;
        const double c1_rho = ba * beta_proj * (2.0 * t2 + t1 - t3) * INV_SQRT2PI;
        const double c2 = ba * ba * 2.0 * beta_proj * beta_proj * xf * t2 * (t2 - t3) * INV_2PI;
        const double c2_rho = ba * ba * 2.0 * beta_proj * beta_proj
            * ((t1 + 2.0 * t2) * (t2 - t3) + t2 * (t1 + t2)) * INV_2PI;

        const std::size_t off = static_cast<std::size_t>(e) * m3;
        for (int k = 0; k < m3; ++k) {
            const double vk = uq.geo_sqrt_lam_V[off + k];
            const int ik = m1 + m2 + k;
            d.dxf_dxi[ik] = c1 * vk;
            d.d2xf_dxidxf[ik] = c1_rho * vk;
            for (int l = 0; l < m3; ++l) {
                const double vl = uq.geo_sqrt_lam_V[off + l];
                const int il = m1 + m2 + l;
                d.d2xf_dxi2[ik * m + il] = c2 * vk * vl;
                d.d3xf_dxi2dxf[ik * m + il] = c2_rho * vk * vl;
            }
        }
    }

    // --- Sub-step: Product-rule expansion for SIMP moduli wrt (xi_k, xi_l, xPhys) ---
    d.dE_dxf = (E0 - E_min) * d1_pE;
    d.dEL_dxf = (E0 - E_minL) * d1_pEL;
    const double om_dminL = 1.0 - dminL;
    const double fEL0 = om_dminL * simpEL + dminL;

    d.dE_dxi.resize(m); d.dEL_dxi.resize(m); d.d2E_dxidxf.resize(m); d.d2EL_dxidxf.resize(m);
    for (int k = 0; k < m; ++k) {
        d.dE_dxi[k] = simpE * dE0_dxi[k] + d.dE_dxf * d.dxf_dxi[k];
        d.dEL_dxi[k] = fEL0 * dE0_dxi[k] + d.dEL_dxf * d.dxf_dxi[k];
        d.d2E_dxidxf[k] = d1_pE * dE0_dxi[k] + (E0 - E_min) * (d2_pE * d.dxf_dxi[k] + d1_pE * d.d2xf_dxidxf[k]);
        d.d2EL_dxidxf[k] = om_dminL * d1_pEL * dE0_dxi[k] + (E0 - E_minL) * (d2_pEL * d.dxf_dxi[k] + d1_pEL * d.d2xf_dxidxf[k]);
    }

    d.d2E_dxi2.resize(m * m); d.d2EL_dxi2.resize(m * m);
    d.d3E_dxi2dxf.resize(m * m); d.d3EL_dxi2dxf.resize(m * m);
    for (int k = 0; k < m; ++k) {
        for (int l = 0; l < m; ++l) {
            const int idx = k * m + l;
            d.d2E_dxi2[idx] = simpE * d2E0_dxi2[idx]
                + d1_pE * (dE0_dxi[k] * d.dxf_dxi[l] + d.dxf_dxi[k] * dE0_dxi[l])
                + (E0 - E_min) * (d2_pE * d.dxf_dxi[k] * d.dxf_dxi[l] + d1_pE * d.d2xf_dxi2[idx]);
            d.d2EL_dxi2[idx] = fEL0 * d2E0_dxi2[idx]
                + om_dminL * d1_pEL * (dE0_dxi[k] * d.dxf_dxi[l] + d.dxf_dxi[k] * dE0_dxi[l])
                + (E0 - E_minL) * (d2_pEL * d.dxf_dxi[k] * d.dxf_dxi[l] + d1_pEL * d.d2xf_dxi2[idx]);
            d.d3E_dxi2dxf[idx] = d1_pE * d2E0_dxi2[idx]
                + d2_pE * (dE0_dxi[k] * d.dxf_dxi[l] + d.dxf_dxi[k] * dE0_dxi[l])
                + d1_pE * (dE0_dxi[k] * d.d2xf_dxidxf[l] + d.d2xf_dxidxf[k] * dE0_dxi[l])
                + (E0 - E_min) * (d3_pE * d.dxf_dxi[k] * d.dxf_dxi[l]
                    + d2_pE * (d.d2xf_dxidxf[k] * d.dxf_dxi[l] + d.dxf_dxi[k] * d.d2xf_dxidxf[l] + d.d2xf_dxi2[idx])
                    + d1_pE * d.d3xf_dxi2dxf[idx]);
            d.d3EL_dxi2dxf[idx] = om_dminL * d1_pEL * d2E0_dxi2[idx]
                + om_dminL * d2_pEL * (dE0_dxi[k] * d.dxf_dxi[l] + d.dxf_dxi[k] * dE0_dxi[l])
                + om_dminL * d1_pEL * (dE0_dxi[k] * d.d2xf_dxidxf[l] + d.d2xf_dxidxf[k] * dE0_dxi[l])
                + (E0 - E_minL) * (d3_pEL * d.dxf_dxi[k] * d.dxf_dxi[l]
                    + d2_pEL * (d.d2xf_dxidxf[k] * d.dxf_dxi[l] + d.dxf_dxi[k] * d.d2xf_dxidxf[l] + d.d2xf_dxi2[idx])
                    + d1_pEL * d.d3xf_dxi2dxf[idx]);
        }
    }
    return d;
}

// === SECTION 3: DETERMINISTIC ADJOINT COMPLIANCE SENSITIVITY (DIRECT PATH) ===
// Computes elemental sensitivity lam^T * (dF_int / dxPhys_e) using cached Gauss-point
// 1st PK stress eleP and 4th-order tangent eleA from the converged nominal FEA.
inline std::vector<double> compute_det_sensitivity_3d(
    const std::vector<double>& u,
    const std::vector<double>& lam,
    const FEMesh3D& mesh,
    const ElementBank3D& elem_bank,
    const std::vector<double>& xPhys,
    const std::vector<double>& c_vec,
    const std::vector<double>& E0_vec,
    const MaterialConfig3D& mat,
    double pE,
    double pEL,
    const std::vector<double>& eleP,
    const std::vector<double>& eleA) {
    const int nele = mesh.nele;
    const double E_min = mat.E_min();
    const double dminL = mat.dminL;
    std::vector<double> sens(nele, 0.0);

    parallel_for(nele, [&](std::size_t e) {
        const auto& elem = elem_bank.at(e);
        const double xf = xPhys[e], E0 = E0_vec[e];
        const double E_simped = pow_d0(xf, pE) * (E0 - E_min) + E_min;
        const double dE_dxf = (E0 - E_min) * pow_d1(xf, pE);
        const double E_minL = dminL * E0;
        const double E_simpedL = pow_d0(xf, pEL) * (E0 - E_minL) + E_minL;
        const double dEL_dxf = (E0 - E_minL) * pow_d1(xf, pEL);

        double gamma = 1.0, dg = 0.0, d2g = 0.0, d3g = 0.0;
        if (mat.interp_flag) heaviside_gamma_derivs(xf, c_vec[e], mat.beta0, gamma, dg, d2g, d3g);

        double ue[24], le[24];
        const auto& lme = mesh.lm[e];
        for (int a = 0; a < 24; ++a) { ue[a] = u[lme[a]]; le[a] = lam[lme[a]]; }

        const double c_lin = -2.0 * gamma * dg * E_simpedL + (1.0 - gamma * gamma) * dEL_dxf;
        double lin_quad = 0.0;
        for (int a = 0; a < 24; ++a) {
            double acc = 0.0;
            for (int b = 0; b < 24; ++b) acc += elem.Ktl_ele[a][b] * ue[b];
            lin_quad += le[a] * acc;
        }
        double val = c_lin * lin_quad;

        const double coef_P = dg + gamma * dE_dxf / E_simped;
        const double coef_A = gamma * dg;
        double Bue[9], Ble[9];
        for (int ipt = 0; ipt < 8; ++ipt) {
            const auto& B = elem.Bm[ipt];
            const double dv = elem.dvol[ipt];
            const double* Pt = &eleP[(e * 8 + ipt) * 9];
            const double* At = &eleA[(e * 8 + ipt) * 81];
            for (int r = 0; r < 9; ++r) {
                double s1 = 0.0, s2 = 0.0;
                for (int a = 0; a < 24; ++a) { s1 += B[r][a] * ue[a]; s2 += B[r][a] * le[a]; }
                Bue[r] = s1; Ble[r] = s2;
            }
            double dot_v = 0.0;
            for (int r = 0; r < 9; ++r) {
                double ab = 0.0;
                for (int s = 0; s < 9; ++s) ab += At[r * 9 + s] * Bue[s];
                dot_v += Ble[r] * (coef_P * Pt[r] + coef_A * ab);
            }
            val += dv * dot_v;
        }
        sens[e] = val;
    });
    return sens;
}

// Runs nominal nonlinear FEA, solves single adjoint K_T * lam = -F_ext, and
// returns deterministic compliance f0 = F_ext^T * u and analytical gradient df0/dxPhys.
inline EvaluationResult3D evaluate_deterministic_3d(
    const std::vector<double>& xPhys,
    const FEMesh3D& mesh,
    const ElementBank3D& elem,
    SymmetricSparseSolver& solver,
    const MaterialConfig3D& mat,
    const NonlinearSolverConfig3D& solver_cfg,
    double pE,
    double pEL,
    double c_start,
    const std::function<void(const std::string&)>& log_fn = nullptr,
    const std::vector<double>* u_init = nullptr) {
    std::vector<double> E0_vec(mesh.nele, mat.E);
    EvaluationResult3D res;
    res.fea = solve_nonlinear_fea_3d(mesh, elem, solver, xPhys, E0_vec, mat, solver_cfg, pE, pEL, c_start, log_fn, u_init);
    res.fea_time = res.fea.solve_time;

    const auto ta0 = std::chrono::steady_clock::now();
    double f0 = 0.0;
    for (int i = 0; i < mesh.nfree; ++i) f0 += mesh.Pf[i] * res.fea.u[mesh.free_dof[i]];

    std::vector<double> neg_Pf(mesh.nfree), lam_f(mesh.nfree);
    for (int i = 0; i < mesh.nfree; ++i) neg_Pf[i] = -mesh.Pf[i];
    solver.solve(neg_Pf, lam_f);

    std::vector<double> lam(mesh.ndof, 0.0);
    for (int i = 0; i < mesh.nfree; ++i) lam[mesh.free_dof[i]] = lam_f[i];

    res.df0_dxPhys = compute_det_sensitivity_3d(
        res.fea.u, lam, mesh, elem, xPhys, res.fea.c_vec, E0_vec, mat, pE, pEL, res.fea.eleP, res.fea.eleA
    );
    res.objective = res.mean_f = res.f0_nominal = f0;
    res.std_f = 0.0;
    res.uq_adj_time = std::chrono::duration<double>(std::chrono::steady_clock::now() - ta0).count();
    return res;
}

// === SECTION 4: ROBUST UQ EVALUATION & COUPLED ADJOINT SENSITIVITIES (DIRECT PATH) ===
// Computes J = E[f0] + alpha * Std[f0] via 2nd-order perturbation UQ over m KL/load modes
// and exact analytical sensitivities dJ/dxPhys via the 3-level coupled adjoint system
// (mukl -> lambdak -> lambda0), reusing the single SparseLDLT factorization of K_T(u0).
inline EvaluationResult3D evaluate_robust_3d(
    const std::vector<double>& xPhys,
    const std::vector<double>& xopt,
    double beta_proj,
    bool proj_active,
    const FEMesh3D& mesh,
    const ElementBank3D& elem_bank,
    SymmetricSparseSolver& solver,
    const MaterialConfig3D& mat,
    const UQConfig3D& uq_cfg,
    const UQData3D& uq_data,
    const NonlinearSolverConfig3D& solver_cfg,
    double pE,
    double pEL,
    double c_start,
    const std::function<void(const std::string&)>& log_fn = nullptr,
    const std::vector<double>* u_init = nullptr) {
    const int nele = mesh.nele, ndof = mesh.ndof, nfree = mesh.nfree;
    const int m = uq_data.m;
    const int n_pairs = (m * (m + 1)) / 2;

    EvaluationResult3D res;
    res.fea = solve_nonlinear_fea_3d(mesh, elem_bank, solver, xPhys, uq_data.E0, mat, solver_cfg, pE, pEL, c_start, log_fn, u_init);
    res.fea_time = res.fea.solve_time;

    const auto tu0 = std::chrono::steady_clock::now();
    const auto& u0 = res.fea.u;
    const auto& F_ext = res.fea.F_ext;
    const auto& eleF = res.fea.eleF;
    const auto& eleP = res.fea.eleP;
    const auto& eleA = res.fea.eleA;
    const auto& c_vec = res.fea.c_vec;

    // --- Sub-step 4.0: Precompute element scalar chain-rule derivatives (reused in UQ1/2 & Adj1/2) ---
    std::vector<ElemScalarDerivsFull> sd(nele);
    parallel_for(nele, [&](std::size_t e) {
        sd[e] = compute_elem_scalar_derivs(
            static_cast<int>(e), xPhys[e], xopt[e], c_vec[e], uq_data.E0[e],
            mat, pE, pEL, uq_data, proj_active, beta_proj
        );
    });

    // --- Sub-step 4.1 (UQ1): Assemble 1st-order internal force derivative g_int1 = dF_int/dxi_k ---
    // Solves K_T * (du/dxi_k) = g_ext1_k - g_int1_k for k = 0..m-1.
    std::vector<double> g_int1_ele(static_cast<std::size_t>(nele) * 24 * m, 0.0);
    parallel_for(nele, [&](std::size_t e) {
        const auto& elem = elem_bank.at(e);
        const auto& d = sd[e];
        double ue[24], kl_u[24], p_vec[24] = {}, k1_u[24] = {};
        const auto& lme = mesh.lm[e];
        for (int a = 0; a < 24; ++a) ue[a] = u0[lme[a]];
        for (int a = 0; a < 24; ++a) {
            double acc = 0.0;
            for (int b = 0; b < 24; ++b) acc += elem.Ktl_ele[a][b] * ue[b];
            kl_u[a] = acc;
        }
        double Bue[9], At_Bue[9];
        for (int ipt = 0; ipt < 8; ++ipt) {
            const auto& B = elem.Bm[ipt];
            const double dv = elem.dvol[ipt];
            const double* Pt = &eleP[(e * 8 + ipt) * 9];
            const double* At = &eleA[(e * 8 + ipt) * 81];
            for (int r = 0; r < 9; ++r) {
                double s1 = 0.0;
                for (int a = 0; a < 24; ++a) s1 += B[r][a] * ue[a];
                Bue[r] = s1;
            }
            for (int r = 0; r < 9; ++r) {
                double s1 = 0.0;
                for (int s = 0; s < 9; ++s) s1 += At[r * 9 + s] * Bue[s];
                At_Bue[r] = s1;
            }
            for (int a = 0; a < 24; ++a) {
                double sp = 0.0, sk = 0.0;
                for (int r = 0; r < 9; ++r) { sp += B[r][a] * Pt[r]; sk += B[r][a] * At_Bue[r]; }
                p_vec[a] += dv * sp;
                k1_u[a] += dv * sk;
            }
        }
        const double inv_Es = 1.0 / d.E_simped;
        const double om_g2 = 1.0 - d.gamma * d.gamma;
        const std::size_t off = e * 24 * m;
        for (int k = 0; k < m; ++k) {
            const double dxk = d.dxf_dxi[k], dEk = d.dE_dxi[k], dELk = d.dEL_dxi[k];
            if (dxk == 0.0 && dEk == 0.0 && dELk == 0.0) continue;
            const double ck_lin = -2.0 * d.gamma * d.dg * dxk * d.E_simpedL + om_g2 * dELk;
            const double ak_nl = d.dg * dxk + d.gamma * dEk * inv_Es;
            const double bk_nl = d.gamma * d.dg * dxk;
            for (int a = 0; a < 24; ++a) {
                g_int1_ele[off + k * 24 + a] = ck_lin * kl_u[a] + ak_nl * p_vec[a] + bk_nl * k1_u[a];
            }
        }
    });

    // Scatter g_int1 (col-major ndof x m) & solve du_dxi (col-major ndof x m)
    std::vector<double> rhs1_f(static_cast<std::size_t>(nfree) * m, 0.0);
    for (int e = 0; e < nele; ++e) {
        const auto& lme = mesh.lm[e];
        const std::size_t off = static_cast<std::size_t>(e) * 24 * m;
        for (int k = 0; k < m; ++k) {
            for (int a = 0; a < 24; ++a) {
                int fi = mesh.dof_to_free[lme[a]];
                if (fi >= 0) rhs1_f[static_cast<std::size_t>(k) * nfree + fi] -= g_int1_ele[off + k * 24 + a];
            }
        }
    }
    for (int k = 0; k < m; ++k) {
        for (int i = 0; i < nfree; ++i) {
            rhs1_f[static_cast<std::size_t>(k) * nfree + i] +=
                uq_data.g_ext1[static_cast<std::size_t>(k) * ndof + mesh.free_dof[i]];
        }
    }
    std::vector<double> du_f;
    solver.solve_multi(m, rhs1_f, du_f);
    std::vector<double> du_dxi(static_cast<std::size_t>(ndof) * m, 0.0);
    for (int k = 0; k < m; ++k)
        for (int i = 0; i < nfree; ++i)
            du_dxi[static_cast<std::size_t>(k) * ndof + mesh.free_dof[i]] =
                du_f[static_cast<std::size_t>(k) * nfree + i];

    // --- Sub-step 4.2 (UQ2): Assemble 2nd-order perturbation RHS g_int2 (ndof x n_pairs) ---
    // Includes 6th-order hyperelastic tangent contractions A6(dF_k, dF_l) and solves
    // K_T * (d2u / dxi_k dxi_l) = -g_int2_kl for all symmetric pairs k <= l.
    std::vector<double> g_int2_ele(static_cast<std::size_t>(nele) * 24 * n_pairs, 0.0);
    parallel_for(nele, [&](std::size_t e) {
        const auto& elem = elem_bank.at(e);
        const auto& d = sd[e];
        const auto& lme = mesh.lm[e];
        double ue[24];
        std::vector<double> due(24 * m);
        for (int a = 0; a < 24; ++a) {
            int dof = lme[a];
            ue[a] = u0[dof];
            for (int k = 0; k < m; ++k) due[k * 24 + a] = du_dxi[static_cast<std::size_t>(k) * ndof + dof];
        }
        double kl_u0[24];
        std::vector<double> kl_u1(24 * m, 0.0);
        for (int a = 0; a < 24; ++a) {
            double s0 = 0.0;
            for (int b = 0; b < 24; ++b) s0 += elem.Ktl_ele[a][b] * ue[b];
            kl_u0[a] = s0;
            for (int k = 0; k < m; ++k) {
                double sk = 0.0;
                for (int b = 0; b < 24; ++b) sk += elem.Ktl_ele[a][b] * due[k * 24 + b];
                kl_u1[k * 24 + a] = sk;
            }
        }

        const double h0 = 1.0 - d.gamma * d.gamma;
        const double h1 = -2.0 * d.gamma * d.dg;
        const double h2 = -2.0 * (d.dg * d.dg + d.gamma * d.d2g);
        std::vector<double> c_k(m);
        for (int k = 0; k < m; ++k) c_k[k] = d.dEL_dxi[k] * h0 + d.E_simpedL * h1 * d.dxf_dxi[k];

        double Bue_gp[8][9];
        std::vector<double> Bdu_gp(8 * m * 9), dF_gp(8 * m * 9);
        for (int ipt = 0; ipt < 8; ++ipt) {
            const auto& B = elem.Bm[ipt];
            for (int r = 0; r < 9; ++r) {
                double s0 = 0.0;
                for (int a = 0; a < 24; ++a) s0 += B[r][a] * ue[a];
                Bue_gp[ipt][r] = s0;
            }
            for (int k = 0; k < m; ++k) {
                const double dg_dxk = d.dg * d.dxf_dxi[k];
                for (int r = 0; r < 9; ++r) {
                    double s1 = 0.0;
                    for (int a = 0; a < 24; ++a) s1 += B[r][a] * due[k * 24 + a];
                    const int idx = (ipt * m + k) * 9 + r;
                    Bdu_gp[idx] = s1;
                    dF_gp[idx] = dg_dxk * Bue_gp[ipt][r] + d.gamma * s1;
                }
            }
        }

        const double inv_Es = 1.0 / d.E_simped;
        double vec_A[9], a6_kl[9], S_kl[9], g_tot[24];
        const std::size_t e_off = e * 24 * n_pairs;

        int pair = 0;
        for (int k = 0; k < m; ++k) {
            const double dxk = d.dxf_dxi[k], dEk = d.dE_dxi[k], ck_val = c_k[k];
            for (int l = k; l < m; ++l) {
                const double dxl = d.dxf_dxi[l], dEl = d.dE_dxi[l], cl_val = c_k[l];
                const double dxkl = d.d2xf_dxi2[k * m + l], dEkl = d.d2E_dxi2[k * m + l];
                const double h_kl = h2 * dxk * dxl + h1 * dxkl;
                const double c_kl = d.d2EL_dxi2[k * m + l] * h0 + d.dEL_dxi[k] * h1 * dxl
                                  + d.dEL_dxi[l] * h1 * dxk + d.E_simpedL * h_kl;

                for (int a = 0; a < 24; ++a)
                    g_tot[a] = c_kl * kl_u0[a] + ck_val * kl_u1[l * 24 + a] + cl_val * kl_u1[k * 24 + a];

                const double a_kl_s = (d.d2g * dxk * dxl + d.dg * dxkl)
                                    + (d.dg * dxk * dEl + d.dg * dxl * dEk + d.gamma * dEkl) * inv_Es;
                const double a_k_s = d.dg * dxk + d.gamma * dEk * inv_Es;
                const double a_l_s = d.dg * dxl + d.gamma * dEl * inv_Es;
                const double vkl_u0 = d.d2g * dxk * dxl + d.dg * dxkl;
                const double vkl_ul = d.dg * dxk;
                const double vkl_uk = d.dg * dxl;

                for (int ipt = 0; ipt < 8; ++ipt) {
                    const auto& B = elem.Bm[ipt];
                    const double dv = elem.dvol[ipt];
                    const double* Fgp = &eleF[(e * 8 + ipt) * 9];
                    const double* Pt  = &eleP[(e * 8 + ipt) * 9];
                    const double* At  = &eleA[(e * 8 + ipt) * 81];
                    const double* dFk = &dF_gp[(ipt * m + k) * 9];
                    const double* dFl = &dF_gp[(ipt * m + l) * 9];
                    const double* bduk = &Bdu_gp[(ipt * m + k) * 9];
                    const double* bdul = &Bdu_gp[(ipt * m + l) * 9];

                    for (int r = 0; r < 9; ++r) {
                        double bvkl = vkl_u0 * Bue_gp[ipt][r] + vkl_ul * bdul[r] + vkl_uk * bduk[r];
                        vec_A[r] = a_k_s * dFl[r] + a_l_s * dFk[r] + d.gamma * bvkl;
                    }
                    contract_A6_3d(Fgp, d.E_simped, mat.nu, dFk, dFl, a6_kl);
                    for (int r = 0; r < 9; ++r) {
                        double at_v = 0.0;
                        for (int s = 0; s < 9; ++s) at_v += At[r * 9 + s] * vec_A[s];
                        S_kl[r] = a_kl_s * Pt[r] + at_v + d.gamma * a6_kl[r];
                    }
                    for (int a = 0; a < 24; ++a) {
                        double acc = 0.0;
                        for (int r = 0; r < 9; ++r) acc += B[r][a] * S_kl[r];
                        g_tot[a] += dv * acc;
                    }
                }
                for (int a = 0; a < 24; ++a) g_int2_ele[e_off + pair * 24 + a] = g_tot[a];
                ++pair;
            }
        }
    });

    std::vector<double> rhs2_f(static_cast<std::size_t>(nfree) * n_pairs, 0.0);
    for (int e = 0; e < nele; ++e) {
        const auto& lme = mesh.lm[e];
        const std::size_t off = static_cast<std::size_t>(e) * 24 * n_pairs;
        for (int p = 0; p < n_pairs; ++p) {
            for (int a = 0; a < 24; ++a) {
                int fi = mesh.dof_to_free[lme[a]];
                if (fi >= 0) rhs2_f[static_cast<std::size_t>(p) * nfree + fi] -= g_int2_ele[off + p * 24 + a];
            }
        }
    }
    std::vector<double> d2u_f;
    solver.solve_multi(n_pairs, rhs2_f, d2u_f);
    std::vector<double> d2u_dxi2(static_cast<std::size_t>(ndof) * n_pairs, 0.0);
    for (int p = 0; p < n_pairs; ++p)
        for (int i = 0; i < nfree; ++i)
            d2u_dxi2[static_cast<std::size_t>(p) * ndof + mesh.free_dof[i]] =
                d2u_f[static_cast<std::size_t>(p) * nfree + i];

    // --- Sub-step 4.3: 2nd-Order Taylor Compliance Statistics (E[f0], Var[f0], Std[f0]) ---
    // E[f0] = f0(0) + 0.5 * tr(H_f), Var[f0] = ||grad_f||^2 + 0.5 * ||H_f||_F^2.
    auto dot_ndof = [&](const double* a, const double* b) {
        double s = 0.0;
        for (int i = 0; i < ndof; ++i) s += a[i] * b[i];
        return s;
    };
    const double f0_nom = dot_ndof(F_ext.data(), u0.data());
    std::vector<double> df_dxi(m, 0.0), d2f_dxi2(m * m, 0.0);
    for (int i = 0; i < m; ++i) {
        df_dxi[i] = dot_ndof(&uq_data.g_ext1[static_cast<std::size_t>(i) * ndof], u0.data())
                  + dot_ndof(F_ext.data(), &du_dxi[static_cast<std::size_t>(i) * ndof]);
    }
    int pair = 0;
    for (int i = 0; i < m; ++i) {
        for (int j = i; j < m; ++j) {
            double val = dot_ndof(&uq_data.g_ext1[static_cast<std::size_t>(i) * ndof],
                                  &du_dxi[static_cast<std::size_t>(j) * ndof])
                       + dot_ndof(&uq_data.g_ext1[static_cast<std::size_t>(j) * ndof],
                                  &du_dxi[static_cast<std::size_t>(i) * ndof])
                       + dot_ndof(F_ext.data(), &d2u_dxi2[static_cast<std::size_t>(pair) * ndof]);
            d2f_dxi2[i * m + j] = d2f_dxi2[j * m + i] = val;
            ++pair;
        }
    }
    double tr_d2 = 0.0, var_f = 0.0;
    for (int i = 0; i < m; ++i) {
        tr_d2 += d2f_dxi2[i * m + i];
        var_f += df_dxi[i] * df_dxi[i];
        for (int j = 0; j < m; ++j) var_f += 0.5 * d2f_dxi2[i * m + j] * d2f_dxi2[i * m + j];
    }
    const double mean_f = f0_nom + 0.5 * tr_d2;
    const double std_f = std::sqrt(std::max(var_f, 0.0));
    const double alpha = uq_cfg.alpha;
    const double obj = mean_f + alpha * std_f;
    const double alpha_over_std = (std_f > 1e-30) ? (alpha / std_f) : 0.0;

    // --- Sub-step 4.4: Coupled Adjoint Level 1 — mukl (for 2nd-order state d2u/dxi2) ---
    // All n_pairs RHS vectors are scalar multiples of -F_ext -> solve Kff * w = -Pf ONCE and scale!
    std::vector<double> neg_Pf(nfree), base_mu_f(nfree);
    for (int i = 0; i < nfree; ++i) neg_Pf[i] = -mesh.Pf[i];
    solver.solve(neg_Pf, base_mu_f);

    std::vector<double> mukl(static_cast<std::size_t>(ndof) * n_pairs, 0.0);
    pair = 0;
    for (int i = 0; i < m; ++i) {
        for (int j = i; j < m; ++j) {
            double coef = (i == j) ? (0.5 + 0.5 * alpha_over_std * d2f_dxi2[i * m + j])
                                   : (alpha_over_std * d2f_dxi2[i * m + j]);
            double* col = &mukl[static_cast<std::size_t>(pair) * ndof];
            for (int k = 0; k < nfree; ++k) col[mesh.free_dof[k]] = coef * base_mu_f[k];
            ++pair;
        }
    }

    // --- Sub-step 4.5: Differentiate 2nd-order residual mukl^T * Rkl wrt (u0, du/dxi_k, xPhys) ---
    // Contracts 6th-order (A6) and 8th-order (A8) hyperelastic tangents at each Gauss point.
    std::vector<double> dRkl_du0_ele(static_cast<std::size_t>(nele) * 24, 0.0);
    std::vector<double> dRkl_dui_ele(static_cast<std::size_t>(nele) * 24 * m, 0.0);
    std::vector<double> dRkl_dxf(nele, 0.0);

    parallel_for(nele, [&](std::size_t e) {
        const auto& elem = elem_bank.at(e);
        const auto& d = sd[e];
        const auto& lme = mesh.lm[e];
        double ue[24];
        std::vector<double> due(24 * m), d2ue(24 * n_pairs), mue(24 * n_pairs);
        for (int a = 0; a < 24; ++a) {
            int dof = lme[a];
            ue[a] = u0[dof];
            for (int k = 0; k < m; ++k) due[k * 24 + a] = du_dxi[static_cast<std::size_t>(k) * ndof + dof];
            for (int p = 0; p < n_pairs; ++p) {
                d2ue[p * 24 + a] = d2u_dxi2[static_cast<std::size_t>(p) * ndof + dof];
                mue[p * 24 + a]  = mukl[static_cast<std::size_t>(p) * ndof + dof];
            }
        }

        double kl_u0[24];
        std::vector<double> kl_u1(24 * m), kl_u2(24 * n_pairs), kl_mu(24 * n_pairs);
        for (int a = 0; a < 24; ++a) {
            double s0 = 0.0;
            for (int b = 0; b < 24; ++b) s0 += elem.Ktl_ele[a][b] * ue[b];
            kl_u0[a] = s0;
            for (int k = 0; k < m; ++k) {
                double sk = 0.0;
                for (int b = 0; b < 24; ++b) sk += elem.Ktl_ele[a][b] * due[k * 24 + b];
                kl_u1[k * 24 + a] = sk;
            }
            for (int p = 0; p < n_pairs; ++p) {
                double s2 = 0.0, sm = 0.0;
                for (int b = 0; b < 24; ++b) {
                    s2 += elem.Ktl_ele[a][b] * d2ue[p * 24 + b];
                    sm += elem.Ktl_ele[a][b] * mue[p * 24 + b];
                }
                kl_u2[p * 24 + a] = s2;
                kl_mu[p * 24 + a] = sm;
            }
        }

        const double h0 = 1.0 - d.gamma * d.gamma;
        const double h1 = -2.0 * d.gamma * d.dg;
        const double h2 = -2.0 * (d.dg * d.dg + d.gamma * d.d2g);
        const double h3 = -2.0 * (3.0 * d.dg * d.d2g + d.gamma * d.d3g);
        const double c_rho = d.dEL_dxf * h0 + d.E_simpedL * h1;
        const double inv_Es = 1.0 / d.E_simped;
        const double a_rho_s = d.dg + d.gamma * d.dE_dxf * inv_Es;

        std::vector<double> c_k(m), c_krho(m), a_k_s(m), a_krho_s(m), b_k_s(m);
        for (int k = 0; k < m; ++k) {
            const double dxk = d.dxf_dxi[k], dxkr = d.d2xf_dxidxf[k];
            const double hk = h1 * dxk, hkr = h2 * dxk + h1 * dxkr;
            c_k[k] = d.dEL_dxi[k] * h0 + d.E_simpedL * hk;
            c_krho[k] = d.d2EL_dxidxf[k] * h0 + d.dEL_dxi[k] * h1 + d.dEL_dxf * hk + d.E_simpedL * hkr;
            const double gk = d.dg * dxk, gkr = d.d2g * dxk + d.dg * dxkr;
            a_k_s[k] = gk + d.gamma * d.dE_dxi[k] * inv_Es;
            a_krho_s[k] = gkr + (d.dg * d.dE_dxi[k] + gk * d.dE_dxf + d.gamma * d.d2E_dxidxf[k]) * inv_Es;
            b_k_s[k] = d.gamma * gk;
        }

        double Bue_gp[8][9];
        std::vector<double> Bdu_gp(8 * m * 9), dF_gp(8 * m * 9), Bd2u_gp(8 * n_pairs * 9), Bmu_gp(8 * n_pairs * 9);
        for (int ipt = 0; ipt < 8; ++ipt) {
            const auto& B = elem.Bm[ipt];
            for (int r = 0; r < 9; ++r) {
                double s0 = 0.0;
                for (int a = 0; a < 24; ++a) s0 += B[r][a] * ue[a];
                Bue_gp[ipt][r] = s0;
            }
            for (int k = 0; k < m; ++k) {
                const double gk = d.dg * d.dxf_dxi[k];
                for (int r = 0; r < 9; ++r) {
                    double s1 = 0.0;
                    for (int a = 0; a < 24; ++a) s1 += B[r][a] * due[k * 24 + a];
                    const int idx = (ipt * m + k) * 9 + r;
                    Bdu_gp[idx] = s1;
                    dF_gp[idx] = gk * Bue_gp[ipt][r] + d.gamma * s1;
                }
            }
            for (int p = 0; p < n_pairs; ++p) {
                for (int r = 0; r < 9; ++r) {
                    double s2 = 0.0, sm = 0.0;
                    for (int a = 0; a < 24; ++a) {
                        s2 += B[r][a] * d2ue[p * 24 + a];
                        sm += B[r][a] * mue[p * 24 + a];
                    }
                    const int idx = (ipt * n_pairs + p) * 9 + r;
                    Bd2u_gp[idx] = s2;
                    Bmu_gp[idx] = sm;
                }
            }
        }

        double acc_du0[24] = {};
        std::vector<double> acc_dui(24 * m, 0.0);
        double acc_dxf = 0.0;
        const double g2 = d.gamma * d.gamma;
        double vkl[9], vkr[9], vlr[9], vklr[9], At_Bmu[9], m6_vl[9], m6_vk[9], m6_vkl[9], w8[9];
        double rhs_du0[9], rhs_uk[9], rhs_ul[9];

        int p = 0;
        for (int k = 0; k < m; ++k) {
            const double dxk = d.dxf_dxi[k], dxkr = d.d2xf_dxidxf[k];
            const double gk = d.dg * dxk, gkr = d.d2g * dxk + d.dg * dxkr;
            const double ak = a_k_s[k], akr = a_krho_s[k], bk = b_k_s[k];
            const double ck = c_k[k], ckr = c_krho[k];
            const double hk = h1 * dxk, hkr = h2 * dxk + h1 * dxkr;

            for (int l = k; l < m; ++l) {
                const double dxl = d.dxf_dxi[l], dxlr = d.d2xf_dxidxf[l];
                const double dxkl = d.d2xf_dxi2[k * m + l], dxklr = d.d3xf_dxi2dxf[k * m + l];
                const double gl = d.dg * dxl, glr = d.d2g * dxl + d.dg * dxlr;
                const double gkl = d.d2g * dxk * dxl + d.dg * dxkl;
                const double gklr = d.d3g * dxk * dxl + d.d2g * (dxkr * dxl + dxk * dxlr + dxkl) + d.dg * dxklr;

                const double al = a_k_s[l], alr = a_krho_s[l], bl = b_k_s[l];
                const double cl = c_k[l], clr = c_krho[l];
                const double hl = h1 * dxl, hlr = h2 * dxl + h1 * dxlr;
                const double hkl = h2 * dxk * dxl + h1 * dxkl;
                const double hklr = h3 * dxk * dxl + h2 * (dxkr * dxl + dxk * dxlr + dxkl) + h1 * dxklr;

                const double c_kl = d.d2EL_dxi2[k * m + l] * h0 + d.dEL_dxi[k] * hl
                                  + d.dEL_dxi[l] * hk + d.E_simpedL * hkl;
                const double c_klr = d.d3EL_dxi2dxf[k * m + l] * h0 + d.d2EL_dxi2[k * m + l] * h1
                                   + d.d2EL_dxidxf[k] * hl + d.dEL_dxi[k] * hlr
                                   + d.d2EL_dxidxf[l] * hk + d.dEL_dxi[l] * hkr
                                   + d.dEL_dxf * hkl + d.E_simpedL * hklr;

                const double a_kl_s = gkl + (gk * d.dE_dxi[l] + gl * d.dE_dxi[k] + d.gamma * d.d2E_dxi2[k * m + l]) * inv_Es;
                const double b_kl_s = d.gamma * gkl;
                const double a_klr_s = gklr + (
                    gkl * d.dE_dxf + gkr * d.dE_dxi[l] + gk * d.d2E_dxidxf[l]
                    + glr * d.dE_dxi[k] + gl * d.d2E_dxidxf[k]
                    + d.dg * d.d2E_dxi2[k * m + l] + d.gamma * d.d3E_dxi2dxf[k * m + l]
                ) * inv_Es;

                for (int a = 0; a < 24; ++a) {
                    const double mu_a = mue[p * 24 + a];
                    acc_dxf += mu_a * (c_klr * kl_u0[a] + ckr * kl_u1[l * 24 + a]
                                     + clr * kl_u1[k * 24 + a] + c_rho * kl_u2[p * 24 + a]);
                    const double km = kl_mu[p * 24 + a];
                    acc_du0[a] += c_kl * km;
                    acc_dui[k * 24 + a] += cl * km;
                    acc_dui[l * 24 + a] += ck * km;
                }

                const double coef_k1_du0 = a_kl_s * d.gamma + ak * gl + al * gk + b_kl_s;
                const double coef_k1_uk  = al * d.gamma + bl;
                const double coef_k1_ul  = ak * d.gamma + bk;

                for (int ipt = 0; ipt < 8; ++ipt) {
                    const auto& B = elem.Bm[ipt];
                    const double dv = elem.dvol[ipt];
                    const double* Fgp = &eleF[(e * 8 + ipt) * 9];
                    const double* Pt  = &eleP[(e * 8 + ipt) * 9];
                    const double* At  = &eleA[(e * 8 + ipt) * 81];

                    const double* Bue  = Bue_gp[ipt];
                    const double* Bduk = &Bdu_gp[(ipt * m + k) * 9];
                    const double* Bdul = &Bdu_gp[(ipt * m + l) * 9];
                    const double* Bd2u = &Bd2u_gp[(ipt * n_pairs + p) * 9];
                    const double* Bmu  = &Bmu_gp[(ipt * n_pairs + p) * 9];
                    const double* vk   = &dF_gp[(ipt * m + k) * 9];
                    const double* vl   = &dF_gp[(ipt * m + l) * 9];

                    for (int r = 0; r < 9; ++r) {
                        vkl[r]  = gkl * Bue[r] + gk * Bdul[r] + gl * Bduk[r] + d.gamma * Bd2u[r];
                        vkr[r]  = gkr * Bue[r] + d.dg * Bduk[r];
                        vlr[r]  = glr * Bue[r] + d.dg * Bdul[r];
                        vklr[r] = gklr * Bue[r] + gkr * Bdul[r] + glr * Bduk[r] + d.dg * Bd2u[r];
                    }
                    for (int s = 0; s < 9; ++s) {
                        double acc = 0.0;
                        for (int r = 0; r < 9; ++r) acc += Bmu[r] * At[r * 9 + s];
                        At_Bmu[s] = acc;
                    }

                    contract_A6_3d(Fgp, d.E_simped, mat.nu, Bmu, vl, m6_vl);
                    contract_A6_3d(Fgp, d.E_simped, mat.nu, Bmu, vk, m6_vk);
                    contract_A6_3d(Fgp, d.E_simped, mat.nu, Bmu, vkl, m6_vkl);
                    contract_A8_3d(Fgp, d.E_simped, mat.nu, Bmu, vk, vl, w8);

                    double dxf_gp = 0.0;
                    for (int r = 0; r < 9; ++r) {
                        double v_lin = a_kl_s * d.dg * Bue[r] + akr * vl[r] + ak * vlr[r]
                                     + alr * vk[r] + al * vkr[r] + a_rho_s * vkl[r] + d.gamma * vklr[r];
                        double m6_term = m6_vl[r] * (ak * d.dg * Bue[r] + a_rho_s * vk[r] + d.gamma * vkr[r])
                                       + m6_vk[r] * (al * d.dg * Bue[r] + d.gamma * vlr[r])
                                       + m6_vkl[r] * (d.gamma * d.dg * Bue[r]);
                        dxf_gp += a_klr_s * Bmu[r] * Pt[r] + d.gamma * d.dg * w8[r] * Bue[r]
                                + At_Bmu[r] * v_lin + m6_term;

                        double m6_v = coef_k1_ul * m6_vl[r] + coef_k1_uk * m6_vk[r] + g2 * m6_vkl[r];
                        rhs_du0[r] = coef_k1_du0 * At_Bmu[r] + m6_v + g2 * w8[r];
                        rhs_uk[r]  = coef_k1_uk  * At_Bmu[r] + g2 * m6_vl[r];
                        rhs_ul[r]  = coef_k1_ul  * At_Bmu[r] + g2 * m6_vk[r];
                    }
                    acc_dxf += dv * dxf_gp;

                    for (int a = 0; a < 24; ++a) {
                        double s0 = 0.0, ska = 0.0, sla = 0.0;
                        for (int t = 0; t < 9; ++t) {
                            double bt = B[t][a];
                            s0 += bt * rhs_du0[t];
                            ska += bt * rhs_uk[t];
                            sla += bt * rhs_ul[t];
                        }
                        acc_du0[a] += dv * s0;
                        acc_dui[k * 24 + a] += dv * ska;
                        acc_dui[l * 24 + a] += dv * sla;
                    }
                }
                ++p;
            }
        }

        for (int a = 0; a < 24; ++a) dRkl_du0_ele[e * 24 + a] = acc_du0[a];
        for (int k = 0; k < m; ++k)
            for (int a = 0; a < 24; ++a)
                dRkl_dui_ele[(e * m + k) * 24 + a] = acc_dui[k * 24 + a];
        dRkl_dxf[e] = acc_dxf;
    });

    // --- Sub-step 4.6: Coupled Adjoint Level 2 — solve lambdak (ndof x m) ---
    std::vector<double> rhs_lamk_f(static_cast<std::size_t>(nfree) * m, 0.0);
    for (int i = 0; i < m; ++i) {
        double* rcol = &rhs_lamk_f[static_cast<std::size_t>(i) * nfree];
        for (int f = 0; f < nfree; ++f) {
            int dof = mesh.free_dof[f];
            double a_vec = 0.0;
            for (int k = 0; k < m; ++k)
                a_vec += uq_data.g_ext1[static_cast<std::size_t>(k) * ndof + dof] * d2f_dxi2[i * m + k];
            double db0_dui_i = uq_data.g_ext1[static_cast<std::size_t>(i) * ndof + dof]
                             + alpha_over_std * (df_dxi[i] * F_ext[dof] + a_vec);
            rcol[f] = -db0_dui_i;
        }
    }
    for (int e = 0; e < nele; ++e) {
        const auto& lme = mesh.lm[e];
        for (int k = 0; k < m; ++k) {
            const std::size_t off = (static_cast<std::size_t>(e) * m + k) * 24;
            for (int a = 0; a < 24; ++a) {
                int fi = mesh.dof_to_free[lme[a]];
                if (fi >= 0) rhs_lamk_f[static_cast<std::size_t>(k) * nfree + fi] -= dRkl_dui_ele[off + a];
            }
        }
    }
    std::vector<double> lamk_f;
    solver.solve_multi(m, rhs_lamk_f, lamk_f);
    std::vector<double> lambdak(static_cast<std::size_t>(ndof) * m, 0.0);
    for (int k = 0; k < m; ++k)
        for (int i = 0; i < nfree; ++i)
            lambdak[static_cast<std::size_t>(k) * ndof + mesh.free_dof[i]] =
                lamk_f[static_cast<std::size_t>(k) * nfree + i];

    // --- Sub-step 4.7: Differentiate 1st-order residual lambdak^T * Rk wrt (u0, xPhys) ---
    std::vector<double> dRk_du0_ele(static_cast<std::size_t>(nele) * 24, 0.0);
    std::vector<double> dRk_dxf(nele, 0.0);

    parallel_for(nele, [&](std::size_t e) {
        const auto& elem = elem_bank.at(e);
        const auto& d = sd[e];
        const auto& lme = mesh.lm[e];
        double ue[24];
        std::vector<double> due(24 * m), le(24 * m);
        for (int a = 0; a < 24; ++a) {
            int dof = lme[a];
            ue[a] = u0[dof];
            for (int k = 0; k < m; ++k) {
                due[k * 24 + a] = du_dxi[static_cast<std::size_t>(k) * ndof + dof];
                le[k * 24 + a]  = lambdak[static_cast<std::size_t>(k) * ndof + dof];
            }
        }

        double kl_u0[24];
        std::vector<double> kl_u1(24 * m), kl_lam(24 * m);
        for (int a = 0; a < 24; ++a) {
            double s0 = 0.0;
            for (int b = 0; b < 24; ++b) s0 += elem.Ktl_ele[a][b] * ue[b];
            kl_u0[a] = s0;
            for (int k = 0; k < m; ++k) {
                double s1 = 0.0, sl = 0.0;
                for (int b = 0; b < 24; ++b) {
                    s1 += elem.Ktl_ele[a][b] * due[k * 24 + b];
                    sl += elem.Ktl_ele[a][b] * le[k * 24 + b];
                }
                kl_u1[k * 24 + a] = s1;
                kl_lam[k * 24 + a] = sl;
            }
        }

        const double h0 = 1.0 - d.gamma * d.gamma;
        const double h1 = -2.0 * d.gamma * d.dg;
        const double h2 = -2.0 * (d.dg * d.dg + d.gamma * d.d2g);
        const double c_rho = d.dEL_dxf * h0 + d.E_simpedL * h1;
        const double inv_Es = 1.0 / d.E_simped;
        const double b_rho_s = 2.0 * d.gamma * d.dg + d.gamma * d.gamma * d.dE_dxf * inv_Es;

        double Bue_gp[8][9];
        std::vector<double> Bdu_gp(8 * m * 9), Blam_gp(8 * m * 9);
        for (int ipt = 0; ipt < 8; ++ipt) {
            const auto& B = elem.Bm[ipt];
            for (int r = 0; r < 9; ++r) {
                double s0 = 0.0;
                for (int a = 0; a < 24; ++a) s0 += B[r][a] * ue[a];
                Bue_gp[ipt][r] = s0;
            }
            for (int k = 0; k < m; ++k) {
                for (int r = 0; r < 9; ++r) {
                    double s1 = 0.0, sl = 0.0;
                    for (int a = 0; a < 24; ++a) {
                        s1 += B[r][a] * due[k * 24 + a];
                        sl += B[r][a] * le[k * 24 + a];
                    }
                    const int idx = (ipt * m + k) * 9 + r;
                    Bdu_gp[idx] = s1;
                    Blam_gp[idx] = sl;
                }
            }
        }

        double acc_du0[24] = {};
        double acc_dxf = 0.0;
        double vk[9], At_Blam[9], m6_vk[9], rhs_du0[9];

        for (int k = 0; k < m; ++k) {
            const double dxk = d.dxf_dxi[k], dxkr = d.d2xf_dxidxf[k];
            const double gk = d.dg * dxk, gkr = d.d2g * dxk + d.dg * dxkr;
            const double hk = h1 * dxk, hkr = h2 * dxk + h1 * dxkr;
            const double c_k = d.dEL_dxi[k] * h0 + d.E_simpedL * hk;
            const double c_kr = d.d2EL_dxidxf[k] * h0 + d.dEL_dxi[k] * h1 + d.dEL_dxf * hk + d.E_simpedL * hkr;

            const double a_k_s = gk + d.gamma * d.dE_dxi[k] * inv_Es;
            const double a_kr_s = gkr + (d.dg * d.dE_dxi[k] + gk * d.dE_dxf + d.gamma * d.d2E_dxidxf[k]) * inv_Es;
            const double b_k_s = d.gamma * gk;
            const double b_kr_s = d.dg * gk + d.gamma * gkr + d.gamma * gk * d.dE_dxf * inv_Es;

            for (int a = 0; a < 24; ++a) {
                acc_dxf += le[k * 24 + a] * (c_kr * kl_u0[a] + c_rho * kl_u1[k * 24 + a]);
                acc_du0[a] += c_k * kl_lam[k * 24 + a];
            }

            const double coef_k1_du0 = d.gamma * a_k_s + b_k_s;
            for (int ipt = 0; ipt < 8; ++ipt) {
                const auto& B = elem.Bm[ipt];
                const double dv = elem.dvol[ipt];
                const double* Fgp = &eleF[(e * 8 + ipt) * 9];
                const double* Pt  = &eleP[(e * 8 + ipt) * 9];
                const double* At  = &eleA[(e * 8 + ipt) * 81];
                const double* Bue = Bue_gp[ipt];
                const double* Bduk = &Bdu_gp[(ipt * m + k) * 9];
                const double* Blam = &Blam_gp[(ipt * m + k) * 9];

                for (int r = 0; r < 9; ++r) vk[r] = gk * Bue[r] + d.gamma * Bduk[r];
                for (int s = 0; s < 9; ++s) {
                    double acc = 0.0;
                    for (int r = 0; r < 9; ++r) acc += Blam[r] * At[r * 9 + s];
                    At_Blam[s] = acc;
                }
                contract_A6_3d(Fgp, d.E_simped, mat.nu, Blam, vk, m6_vk);

                double dxf_gp = 0.0;
                for (int r = 0; r < 9; ++r) {
                    dxf_gp += a_kr_s * Blam[r] * Pt[r]
                            + At_Blam[r] * ((a_k_s * d.dg + b_kr_s) * Bue[r] + b_rho_s * Bduk[r])
                            + d.gamma * d.dg * m6_vk[r] * Bue[r];
                    rhs_du0[r] = coef_k1_du0 * At_Blam[r] + d.gamma * d.gamma * m6_vk[r];
                }
                acc_dxf += dv * dxf_gp;
                for (int a = 0; a < 24; ++a) {
                    double acc = 0.0;
                    for (int t = 0; t < 9; ++t) acc += B[t][a] * rhs_du0[t];
                    acc_du0[a] += dv * acc;
                }
            }
        }
        for (int a = 0; a < 24; ++a) dRk_du0_ele[e * 24 + a] = acc_du0[a];
        dRk_dxf[e] = acc_dxf;
    });

    // --- Sub-step 4.8: Coupled Adjoint Level 3 — solve nominal adjoint lambda0 & sum dJ/dxPhys ---
    std::vector<double> rhs_lam0_f(nfree, 0.0);
    for (int f = 0; f < nfree; ++f) {
        int dof = mesh.free_dof[f];
        double g_df = 0.0;
        for (int k = 0; k < m; ++k) g_df += uq_data.g_ext1[static_cast<std::size_t>(k) * ndof + dof] * df_dxi[k];
        rhs_lam0_f[f] = -(F_ext[dof] + alpha_over_std * g_df);
    }
    for (int e = 0; e < nele; ++e) {
        const auto& lme = mesh.lm[e];
        for (int a = 0; a < 24; ++a) {
            int fi = mesh.dof_to_free[lme[a]];
            if (fi >= 0) {
                rhs_lam0_f[fi] -= (dRk_du0_ele[static_cast<std::size_t>(e) * 24 + a]
                                 + dRkl_du0_ele[static_cast<std::size_t>(e) * 24 + a]);
            }
        }
    }
    std::vector<double> lam0_f;
    solver.solve(rhs_lam0_f, lam0_f);
    std::vector<double> lambda0(ndof, 0.0);
    for (int i = 0; i < nfree; ++i) lambda0[mesh.free_dof[i]] = lam0_f[i];

    auto dR0_dxf = compute_det_sensitivity_3d(
        u0, lambda0, mesh, elem_bank, xPhys, c_vec, uq_data.E0, mat, pE, pEL, eleP, eleA
    );

    res.df0_dxPhys.resize(nele);
    for (int e = 0; e < nele; ++e) res.df0_dxPhys[e] = dRkl_dxf[e] + dRk_dxf[e] + dR0_dxf[e];
    res.objective = obj;
    res.mean_f = mean_f;
    res.std_f = std_f;
    res.f0_nominal = f0_nom;
    res.uq_adj_time = std::chrono::duration<double>(std::chrono::steady_clock::now() - tu0).count();
    return res;
}

}  // namespace rto3d
