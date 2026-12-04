"""3D second-order stochastic perturbation UQ and exact coupled adjoint sensitivity analysis.

Evaluates two problem formulations for finite-strain 3D hyperelastic topology optimization:
  1. Deterministic end-compliance ``f0 = F_ext^T u`` and its exact single-adjoint gradient.
  2. Robust objective ``J = E[f] + alpha * Std[f]`` using a 2nd-order Taylor expansion of
     the displacement vector ``u(xi)`` about the standard-normal mean ``xi = 0`` (covering
     loading, material, and geometric Karhunen-Loeve random variables), together with the
     exact three-tier coupled adjoint system ``(mu_kl, lambda_k, lambda_0)``.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable, Optional
import numpy as np

from .config import MaterialConfig3D, NonlinearSolverConfig3D, UQConfig3D
from .element import ElementData3D
from .kernels import (
    assemble_adjoint_uq1_3d,
    assemble_adjoint_uq2_3d,
    assemble_uq1_3d,
    assemble_uq2_3d,
    compute_det_sensitivity_3d,
    scatter_add_1d_3d,
    scatter_add_2d_3d,
)
from .mesh import FEMesh3D
from .nonlinear_solver import FEASolution3D, solve_nonlinear_fea_3d
from .random_field import UQData3D


# ==============================================================================
# EVALUATION RESULT CONTAINER
# ==============================================================================

@dataclass
class EvaluationResult3D:
    """Objective value, statistical moments, and physical-density sensitivities."""

    objective: float           # Scalar objective: f0 (det) or E[f] + alpha * Std[f] (robust)
    df0_dxPhys: np.ndarray     # (nele,) analytical sensitivity d(objective)/d(xPhys)
    mean_f: float              # Estimated mean compliance E[f]
    std_f: float               # Estimated compliance standard deviation Std[f]
    f0_nominal: float          # Nominal compliance f(xi = 0) = F_ext^T u_0
    fea: FEASolution3D         # Converged nominal 3D nonlinear FEA state
    df_dxi: np.ndarray | None = None      # (m,) 1st-order compliance derivatives df/dxi_i
    d2f_dxi2: np.ndarray | None = None    # (m, m) 2nd-order compliance Hessian d2f/(dxi_i dxi_j)
    fea_time: float = 0.0                 # Wall time for nominal nonlinear FEA [s]
    uq_adj_time: float = 0.0              # Wall time for UQ perturbation + adjoint solves [s]


# ==============================================================================
# DETERMINISTIC OBJECTIVE & ADJOINT SENSITIVITY EVALUATION
# ==============================================================================

def evaluate_deterministic_3d(
    xPhys: np.ndarray,
    mesh: FEMesh3D,
    elem: ElementData3D,
    mat: MaterialConfig3D,
    solver_cfg: NonlinearSolverConfig3D,
    pE: float,
    pEL: float,
    c_start: float | None = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> EvaluationResult3D:
    """Evaluate 3D deterministic end-compliance and its exact analytical adjoint sensitivity."""
    # --- Sub-step: Solve nominal nonlinear equilibrium with uniform Young's modulus E ---
    E0_vec = np.full(mesh.nele, mat.E, dtype=np.float64)
    t_fea0 = time.perf_counter()
    fea = solve_nonlinear_fea_3d(
        mesh, elem, xPhys, E0_vec, mat, solver_cfg, pE, pEL,
        c_start=c_start, log_fn=log_fn,
    )
    fea_time = time.perf_counter() - t_fea0

    # --- Sub-step: Solve linear adjoint K_T * lambda = -F_ext and contract dR/dxPhys ---
    t_adj0 = time.perf_counter()
    f0 = float(np.dot(fea.F_ext, fea.u))
    lam = np.zeros(mesh.ndof, dtype=np.float64)
    lam[mesh.free_dof] = -fea.Kff_lu.solve(fea.F_ext[mesh.free_dof])

    df0 = compute_det_sensitivity_3d(
        fea.u, lam, mesh.lm, xPhys, fea.c_vec, E0_vec,
        mat.E_min, mat.dminL, pE, pEL, mat.interp_flag, mat.beta0,
        elem.Bm, elem.dvol, elem.Ktl_ele, fea.eleP, fea.eleA,
    )
    adj_time = time.perf_counter() - t_adj0

    return EvaluationResult3D(
        objective=f0, df0_dxPhys=df0, mean_f=f0, std_f=0.0, f0_nominal=f0,
        fea=fea, fea_time=fea_time, uq_adj_time=adj_time,
    )


# ==============================================================================
# ROBUST 2ND-ORDER PERTURBATION UQ & COUPLED ADJOINT SENSITIVITY
# ==============================================================================

def evaluate_robust_3d(
    xPhys: np.ndarray,
    xopt: np.ndarray,
    beta_proj: float,
    proj_active: bool,
    mesh: FEMesh3D,
    elem: ElementData3D,
    mat: MaterialConfig3D,
    uq_cfg: UQConfig3D,
    uq_data: UQData3D,
    solver_cfg: NonlinearSolverConfig3D,
    pE: float,
    pEL: float,
    c_start: float | None = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> EvaluationResult3D:
    """Evaluate 3D robust objective E[f] + alpha*Std[f] via 2nd-order perturbation
    and exact coupled adjoint sensitivities.

    All linear systems (1st/2nd-order UQ perturbations and all three adjoint tiers)
    share the same converged tangent factorization ``fea.Kff_lu`` at ``xi = 0``.
    """
    free_dof = mesh.free_dof
    ndof = mesh.ndof
    m = uq_data.m
    n_pairs = (m * (m + 1)) // 2

    # --- Sub-step 1: Solve nominal 3D nonlinear FEA at xi = 0 ---
    t_fea0 = time.perf_counter()
    fea = solve_nonlinear_fea_3d(
        mesh, elem, xPhys, uq_data.E0, mat, solver_cfg, pE, pEL,
        c_start=c_start, log_fn=log_fn,
    )
    fea_time = time.perf_counter() - t_fea0
    t_uq0 = time.perf_counter()
    u0 = fea.u
    F_ext = fea.F_ext
    Kff_lu = fea.Kff_lu

    # --- Sub-step 2: First-order displacement derivatives du/dxi (ndof, m) ---
    # Solves K_T * (du/dxi_i) = -(dF_int/dxi_i - dF_ext/dxi_i) for i = 1..m
    g_int1_ele = assemble_uq1_3d(
        u0, mesh.lm, xPhys, xopt, fea.c_vec, uq_data.E0,
        mat.E_min, mat.dminL, pE, pEL, mat.interp_flag, mat.beta0,
        elem.Bm, elem.dvol, elem.Ktl_ele, fea.eleP, fea.eleA,
        uq_data.m1, uq_data.m2, uq_data.m3,
        uq_data.flg_material, uq_data.flg_geometric, proj_active,
        uq_data.mat_sqrt_lam_V, uq_data.mat_sig,
        uq_data.geo_sqrt_lam_V, uq_data.eta0, uq_data.geo_lb, uq_data.geo_ub, beta_proj,
    )
    g_int1 = scatter_add_2d_3d(mesh.lm, g_int1_ele, ndof)
    g_ext1 = uq_data.g_ext1

    du_dxi = np.zeros((ndof, m), dtype=np.float64)
    if m > 0:
        rhs1 = g_int1[free_dof, :] - g_ext1[free_dof, :]
        du_dxi[free_dof, :] = -Kff_lu.solve(rhs1)

    # --- Sub-step 3: Second-order displacement derivatives d2u/(dxi_k dxi_l) ---
    # Solves K_T * (d2u/dxi_k dxi_l) = -g_int2_{kl} for all symmetric pairs k <= l
    g_int2_ele = assemble_uq2_3d(
        u0, du_dxi, mesh.lm, xPhys, xopt, fea.c_vec, uq_data.E0,
        mat.E_min, mat.dminL, mat.nu, pE, pEL, mat.interp_flag, mat.beta0,
        elem.Bm, elem.dvol, elem.Ktl_ele, fea.eleF, fea.eleP, fea.eleA,
        uq_data.m1, uq_data.m2, uq_data.m3,
        uq_data.flg_material, uq_data.flg_geometric, proj_active,
        uq_data.mat_sqrt_lam_V, uq_data.mat_sig,
        uq_data.geo_sqrt_lam_V, uq_data.eta0, uq_data.geo_lb, uq_data.geo_ub, beta_proj,
    )
    g_int2 = scatter_add_2d_3d(mesh.lm, g_int2_ele, ndof)

    d2u_dxi2 = np.zeros((ndof, n_pairs), dtype=np.float64)
    if n_pairs > 0:
        d2u_dxi2[free_dof, :] = -Kff_lu.solve(g_int2[free_dof, :])

    # --- Sub-step 4: Compliance Taylor coefficients and statistical moments E[f], Std[f] ---
    # E[f]   ~ f(0) + 0.5 * tr(H_f)
    # Var[f] ~ ||grad_f||^2 + 0.5 * ||H_f||_F^2   (for standard normal xi ~ N(0, I))
    f0_nom = float(np.dot(F_ext, u0))
    df_dxi = np.zeros(m, dtype=np.float64)
    d2f_dxi2 = np.zeros((m, m), dtype=np.float64)

    for i in range(m):
        df_dxi[i] = float(np.dot(g_ext1[:, i], u0) + np.dot(F_ext, du_dxi[:, i]))

    pair = 0
    for i in range(m):
        for j in range(i, m):
            val = float(
                np.dot(g_ext1[:, i], du_dxi[:, j])
                + np.dot(g_ext1[:, j], du_dxi[:, i])
                + np.dot(F_ext, d2u_dxi2[:, pair])
            )
            d2f_dxi2[i, j] = val
            d2f_dxi2[j, i] = val
            pair += 1

    mean_f = f0_nom + 0.5 * float(np.trace(d2f_dxi2))
    var_f = float(np.sum(df_dxi ** 2) + 0.5 * np.sum(d2f_dxi2 ** 2))
    std_f = float(np.sqrt(max(var_f, 0.0)))
    alpha = float(uq_cfg.alpha)
    obj = mean_f + alpha * std_f

    # --- Sub-step 5: Coupled 3-tier Adjoint System (mu_kl -> lambda_k -> lambda_0) ---
    # Compute explicit partial derivatives of robust objective J w.r.t. u_0, du/dxi_i, d2u/dxi_i dxi_j
    alpha_over_std = (alpha / std_f) if std_f > 1e-30 else 0.0

    db0_du0 = F_ext + alpha_over_std * (g_ext1 @ df_dxi)

    db0_dui = np.zeros((ndof, m), dtype=np.float64)
    for i in range(m):
        a_vec = g_ext1 @ d2f_dxi2[i, :]
        db0_dui[:, i] = g_ext1[:, i] + alpha_over_std * (df_dxi[i] * F_ext + a_vec)

    # Tier 1 adjoint: mu_kl corresponding to 2nd-order state equations R_{kl} = 0
    rhs_mukl = np.zeros((len(free_dof), n_pairs), dtype=np.float64)
    F_ext_f = F_ext[free_dof]
    pair = 0
    for i in range(m):
        for j in range(i, m):
            coef = (
                0.5 + 0.5 * alpha_over_std * d2f_dxi2[i, j]
                if i == j
                else alpha_over_std * d2f_dxi2[i, j]
            )
            rhs_mukl[:, pair] = coef * F_ext_f
            pair += 1

    mukl = np.zeros((ndof, n_pairs), dtype=np.float64)
    if n_pairs > 0:
        mukl[free_dof, :] = -Kff_lu.solve(rhs_mukl)

    # Contract mu_kl with dR_{kl}/du0, dR_{kl}/du_i, and dR_{kl}/dxPhys
    dRkl_du0_ele, dRkl_dui_ele, dRkl_dxf_mukl = assemble_adjoint_uq1_3d(
        u0, du_dxi, d2u_dxi2, mukl, mesh.lm, xPhys, xopt, fea.c_vec, uq_data.E0,
        mat.E_min, mat.dminL, mat.nu, pE, pEL, mat.interp_flag, mat.beta0,
        elem.Bm, elem.dvol, elem.Ktl_ele, fea.eleF, fea.eleP, fea.eleA,
        uq_data.m1, uq_data.m2, uq_data.m3,
        uq_data.flg_material, uq_data.flg_geometric, proj_active,
        uq_data.mat_sqrt_lam_V, uq_data.mat_sig,
        uq_data.geo_sqrt_lam_V, uq_data.eta0, uq_data.geo_lb, uq_data.geo_ub, beta_proj,
    )
    dRkl_du0_mukl = scatter_add_1d_3d(mesh.lm, dRkl_du0_ele, ndof)
    dRkl_dui_mukl = scatter_add_2d_3d(mesh.lm, dRkl_dui_ele, ndof)

    # Tier 2 adjoint: lambda_k corresponding to 1st-order state equations R_k = 0
    lambdak = np.zeros((ndof, m), dtype=np.float64)
    if m > 0:
        lambdak[free_dof, :] = -Kff_lu.solve(db0_dui[free_dof, :] + dRkl_dui_mukl[free_dof, :])

    # Contract lambda_k with dR_k/du0 and dR_k/dxPhys
    dRk_du0_ele, dRk_dxf_lambdak = assemble_adjoint_uq2_3d(
        u0, du_dxi, lambdak, mesh.lm, xPhys, xopt, fea.c_vec, uq_data.E0,
        mat.E_min, mat.dminL, mat.nu, pE, pEL, mat.interp_flag, mat.beta0,
        elem.Bm, elem.dvol, elem.Ktl_ele, fea.eleF, fea.eleP, fea.eleA,
        uq_data.m1, uq_data.m2, uq_data.m3,
        uq_data.flg_material, uq_data.flg_geometric, proj_active,
        uq_data.mat_sqrt_lam_V, uq_data.mat_sig,
        uq_data.geo_sqrt_lam_V, uq_data.eta0, uq_data.geo_lb, uq_data.geo_ub, beta_proj,
    )
    dRk_du0_lambdak = scatter_add_1d_3d(mesh.lm, dRk_du0_ele, ndof)

    # Tier 3 adjoint: lambda_0 corresponding to nominal equilibrium R_0 = 0
    lambda0 = np.zeros(ndof, dtype=np.float64)
    lambda0[free_dof] = -Kff_lu.solve(
        db0_du0[free_dof] + dRk_du0_lambdak[free_dof] + dRkl_du0_mukl[free_dof]
    )

    # Final design-sensitivity accumulation across all three adjoint tiers
    dR0_dxf_lambda0 = compute_det_sensitivity_3d(
        u0, lambda0, mesh.lm, xPhys, fea.c_vec, uq_data.E0,
        mat.E_min, mat.dminL, pE, pEL, mat.interp_flag, mat.beta0,
        elem.Bm, elem.dvol, elem.Ktl_ele, fea.eleP, fea.eleA,
    )

    df0_dxPhys = dRkl_dxf_mukl + dRk_dxf_lambdak + dR0_dxf_lambda0
    uq_adj_time = time.perf_counter() - t_uq0

    return EvaluationResult3D(
        objective=obj, df0_dxPhys=df0_dxPhys, mean_f=mean_f, std_f=std_f,
        f0_nominal=f0_nom, fea=fea, df_dxi=df_dxi, d2f_dxi2=d2f_dxi2,
        fea_time=fea_time, uq_adj_time=uq_adj_time,
    )
