"""3D second-order stochastic perturbation UQ and exact coupled adjoint sensitivity analysis."""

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


@dataclass
class EvaluationResult3D:
    objective: float
    df0_dxPhys: np.ndarray     # (nele,)
    mean_f: float
    std_f: float
    f0_nominal: float
    fea: FEASolution3D
    df_dxi: np.ndarray | None = None
    d2f_dxi2: np.ndarray | None = None
    fea_time: float = 0.0
    uq_adj_time: float = 0.0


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
    E0_vec = np.full(mesh.nele, mat.E, dtype=np.float64)
    t_fea0 = time.perf_counter()
    fea = solve_nonlinear_fea_3d(
        mesh, elem, xPhys, E0_vec, mat, solver_cfg, pE, pEL,
        c_start=c_start, log_fn=log_fn,
    )
    fea_time = time.perf_counter() - t_fea0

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
    """
    free_dof = mesh.free_dof
    ndof = mesh.ndof
    m = uq_data.m
    n_pairs = (m * (m + 1)) // 2

    # 1. Solve nominal 3D nonlinear FEA at xi = 0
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

    # 2. First-order displacement derivatives du/dxi (ndof, m)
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

    # 3. Second-order displacement derivatives d2u/(dxi_k dxi_l)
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

    # 4. Compliance Taylor expansion coefficients & statistics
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

    # 5. Coupled Adjoint System
    alpha_over_std = (alpha / std_f) if std_f > 1e-30 else 0.0

    db0_du0 = F_ext + alpha_over_std * (g_ext1 @ df_dxi)

    db0_dui = np.zeros((ndof, m), dtype=np.float64)
    for i in range(m):
        a_vec = g_ext1 @ d2f_dxi2[i, :]
        db0_dui[:, i] = g_ext1[:, i] + alpha_over_std * (df_dxi[i] * F_ext + a_vec)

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

    lambdak = np.zeros((ndof, m), dtype=np.float64)
    if m > 0:
        lambdak[free_dof, :] = -Kff_lu.solve(db0_dui[free_dof, :] + dRkl_dui_mukl[free_dof, :])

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

    lambda0 = np.zeros(ndof, dtype=np.float64)
    lambda0[free_dof] = -Kff_lu.solve(
        db0_du0[free_dof] + dRk_du0_lambdak[free_dof] + dRkl_du0_mukl[free_dof]
    )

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
