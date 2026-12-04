"""Global 3D nonlinear finite element solver with adaptive load-stepping and LEI c-updates.

Implements total-Lagrangian Newton-Raphson equilibrium solves for 3D hyperelastic
8-node hexahedral (H8) finite element meshes, supporting:
  1. Fixed uniform load increments (``scheme_type == 1``) or adaptive load-stepping
     with automatic step bisection and growth (``scheme_type == 2``).
  2. Linear Energy Interpolation (LEI) adaptive cutoff ``c`` updates whenever excessive
     mesh distortion (``det(F) <= tolj_gauss``) or Newton divergence occurs in low-density
     void elements.
  3. Sparse LU factorization (SuperLU with MMD_AT_PLUS_A ordering) cached at the converged
     full-load equilibrium state so subsequent deterministic/robust adjoint and UQ solves
     can reuse ``Kff_lu`` at negligible cost.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Callable, List, Optional
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu, SuperLU

from .config import MaterialConfig3D, NonlinearSolverConfig3D
from .element import ElementData3D
from .kernels import assemble_fe_system_3d, scatter_add_1d_3d
from .mesh import FEMesh3D


# ==============================================================================
# CONVERGENCE & SOLUTION DATA STRUCTURES
# ==============================================================================

@dataclass
class NRIterRecord3D:
    """Diagnostic metrics recorded for a single Newton-Raphson iteration."""

    iteration: int       # 1-based Newton-Raphson iteration index within the load step
    energy_norm: float   # Incremental work/energy residual |du_f^T R_f|
    force_norm: float    # Euclidean norm of free-DOF out-of-balance force ||R_f||_2
    du_norm: float       # Euclidean norm of displacement increment ||du_f||_2
    tol: float           # Active convergence metric (force_norm or energy_norm)


@dataclass
class LoadStepRecord3D:
    """History record for a single attempted load-control increment."""

    c_value: float       # Active LEI Heaviside cutoff c used during this step
    step_index: int      # 1-based load-step counter
    load_ratio: float    # Cumulative applied load factor lambda in (0, 1]
    delta_lambda: float  # Incremental load factor dLambda for this step
    converged: bool      # True if Newton-Raphson reached tol_cr within max_iter
    distorted: bool      # True if any Gauss point violated det(F) <= tolj_gauss
    nr_iters: List[NRIterRecord3D] = field(default_factory=list)
    final_tol: float = 0.0
    message: str = ""    # Optional status note (e.g. step reduction reason)


@dataclass
class FEASolution3D:
    """Converged 3D nonlinear FEA state at full load (load_factor = 1.0)."""

    u: np.ndarray            # (ndof,) converged nodal displacement vector
    F_ext: np.ndarray        # (ndof,) full external nodal force vector
    F_int: np.ndarray        # (ndof,) converged internal nodal force vector
    Kg: sparse.csc_matrix    # (ndof, ndof) global tangent stiffness matrix K_T
    Kff_lu: SuperLU          # Reusable sparse LU factorization of Kg[free, free]
    eleF: np.ndarray         # (nele, lint, 9) deformation gradients F at Gauss points
    eleP: np.ndarray         # (nele, lint, 9) 1st Piola-Kirchhoff stresses P
    eleA: np.ndarray         # (nele, lint, 9, 9) material elasticity tensors A = dP/dF
    eleEnergy: np.ndarray    # (nele,) element strain energy values
    c_vec: np.ndarray        # (nele,) final LEI cutoff parameter c per element
    num_c_updates: int       # Total number of adaptive LEI c-increments applied
    num_load_steps: int      # Number of converged load steps to reach lambda = 1.0
    total_nr_iters: int = 0  # Cumulative Newton-Raphson iterations across all attempts
    solve_time: float = 0.0  # Wall-clock FEA solve time [s]
    step_history: List[LoadStepRecord3D] = field(default_factory=list)


# ==============================================================================
# GLOBAL INTERNAL FORCE & TANGENT STIFFNESS ASSEMBLY
# ==============================================================================

def _assemble_global_3d(
    u: np.ndarray,
    mesh: FEMesh3D,
    elem: ElementData3D,
    xPhys: np.ndarray,
    c_vec: np.ndarray,
    E0_vec: np.ndarray,
    mat: MaterialConfig3D,
    pE: float,
    pEL: float,
):
    """Evaluate element kinematics/stresses and assemble global (F_int, K_T).

    Delegates element-level 3D H8 Gauss integration (F, J, P, A, Fint_ele, Ke) to the
    Numba-compiled kernel ``assemble_fe_system_3d``, checks for inverted elements, and
    scatters results into the global residual vector and CSC sparse tangent matrix.
    """
    # --- Sub-step: Element-level constitutive & tangent stiffness evaluation ---
    Fint_ele, K_vals, eleF, eleP, eleA, eleEnergy, distorted = assemble_fe_system_3d(
        u, mesh.lm, xPhys, c_vec, E0_vec,
        mat.E_min, mat.dminL, mat.nu, pE, pEL,
        mat.interp_flag, mat.beta0, mat.tolj_gauss,
        elem.Bm, elem.dvol, elem.Ktl_ele,
    )
    if np.any(distorted):
        return None, None, eleF, eleP, eleA, eleEnergy, True

    # --- Sub-step: Scatter element forces and assemble global sparse tangent K_T ---
    F_int = scatter_add_1d_3d(mesh.lm, Fint_ele, mesh.ndof)
    Kg = sparse.coo_matrix(
        (K_vals.ravel(), (mesh.k_rows, mesh.k_cols)),
        shape=(mesh.ndof, mesh.ndof),
    ).tocsc()
    return F_int, Kg, eleF, eleP, eleA, eleEnergy, False


# ==============================================================================
# SINGLE LOAD-STEP NEWTON-RAPHSON SOLVER
# ==============================================================================

def _newton_raphson_step_3d(
    u_prev: np.ndarray,
    Pf_step: np.ndarray,
    Us_step: np.ndarray,
    mesh: FEMesh3D,
    elem: ElementData3D,
    xPhys: np.ndarray,
    c_vec: np.ndarray,
    E0_vec: np.ndarray,
    mat: MaterialConfig3D,
    solver_cfg: NonlinearSolverConfig3D,
    pE: float,
    pEL: float,
):
    """Solve nonlinear equilibrium R(u) = F_int(u) - F_ext = 0 for one load step.

    Starts from the previously converged displacement ``u_prev``, enforces prescribed
    Dirichlet boundary displacements ``Us_step`` on supported DOFs, and iterates full
    Newton-Raphson updates on free DOFs until ``tol < solver_cfg.tol_cr``.
    """
    # --- Sub-step: Initialize displacement state and target external load vector ---
    free_dof = mesh.free_dof
    supp_dof = mesh.supp_dof

    u_cur = u_prev.copy()
    u_cur[supp_dof] = Us_step

    F_ext = np.zeros(mesh.ndof, dtype=np.float64)
    F_ext[free_dof] = Pf_step

    nr_records: List[NRIterRecord3D] = []

    # --- Sub-step: Evaluate initial residual before first Newton update ---
    F_int, Kg, eleF, eleP, eleA, eleEnergy, bad = _assemble_global_3d(
        u_cur, mesh, elem, xPhys, c_vec, E0_vec, mat, pE, pEL
    )
    if bad:
        return False, True, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, 0, np.inf, nr_records

    R = F_int - F_ext
    fext_norm = np.linalg.norm(F_ext[free_dof])
    r0_norm = float(np.linalg.norm(R[free_dof]))
    if fext_norm > 0.0 and r0_norm / fext_norm < 1e-12:
        return True, False, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, 0, 0.0, nr_records

    # --- Sub-step: Full Newton-Raphson equilibrium iterations ---
    tol = np.inf
    for it in range(1, solver_cfg.max_iter + 1):
        # Solve linearized tangent system K_ff * du_f = -R_f via sparse LU
        Kff = Kg[free_dof, :][:, free_dof]
        try:
            lu = splu(Kff, permc_spec="MMD_AT_PLUS_A")
            duf = -lu.solve(R[free_dof])
        except RuntimeError:
            nr_records.append(NRIterRecord3D(it, np.inf, np.inf, np.inf, np.inf))
            return False, False, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, it, np.inf, nr_records

        if not np.all(np.isfinite(duf)):
            nr_records.append(NRIterRecord3D(it, np.inf, np.inf, np.inf, np.inf))
            return False, False, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, it, np.inf, nr_records

        # Update free-DOF displacements and reassemble internal force & tangent stiffness
        du_norm = float(np.linalg.norm(duf))
        u_cur[free_dof] += duf

        F_int, Kg, eleF, eleP, eleA, eleEnergy, bad = _assemble_global_3d(
            u_cur, mesh, elem, xPhys, c_vec, E0_vec, mat, pE, pEL
        )
        if bad:
            nr_records.append(NRIterRecord3D(it, np.inf, np.inf, du_norm, np.inf))
            return False, True, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, it, np.inf, nr_records

        # Compute energy norm |du_f . R_f| and force norm ||R_f||_2 to check convergence
        R = F_int - F_ext
        Rf = R[free_dof]
        energy_norm = float(abs(np.dot(duf, Rf)))
        force_norm = float(np.linalg.norm(Rf))
        tol = force_norm if solver_cfg.tol_rforce else energy_norm
        nr_records.append(NRIterRecord3D(it, energy_norm, force_norm, du_norm, tol))

        if tol < solver_cfg.tol_cr:
            return True, False, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, it, tol, nr_records

    return False, False, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, solver_cfg.max_iter, tol, nr_records


# ==============================================================================
# DIAGNOSTIC LOG FORMATTING
# ==============================================================================

def _emit_step_nr_table(log_fn: Optional[Callable[[str], None]], rec: LoadStepRecord3D) -> None:
    """Format and emit a readable per-step Newton-Raphson convergence table to ``log_fn``."""
    if log_fn is None:
        return
    log_fn(
        f"  [FEM Step {rec.step_index:3d} | Load Ratio = {rec.load_ratio:7.5f} | "
        f"dLambda = {rec.delta_lambda:7.5f} | c = {rec.c_value:.3f}]"
    )
    if rec.nr_iters:
        log_fn(
            f"    {'NR Iter':>7s}  {'Energy Norm |du.R|':>20s}  "
            f"{'Force Norm ||R||_2':>20s}  {'Disp Incr ||du||_2':>20s}"
        )
        for nr in rec.nr_iters:
            log_fn(
                f"    {nr.iteration:7d}  {nr.energy_norm:20.6E}  "
                f"{nr.force_norm:20.6E}  {nr.du_norm:20.6E}"
            )
    if rec.converged:
        log_fn(f"    --> CONVERGED in {len(rec.nr_iters)} NR iters (Final Tol = {rec.final_tol:.4E})")
    else:
        reason = "element inversion (det F <= tolj)" if rec.distorted else "no convergence"
        extra = f" | {rec.message}" if rec.message else ""
        log_fn(
            f"    --> FAILED ({reason}) after {len(rec.nr_iters)} NR iters "
            f"(Last Tol = {rec.final_tol:.4E}){extra}"
        )


# ==============================================================================
# OUTER LOAD-CONTROL & ADAPTIVE LEI SOLVER DRIVER
# ==============================================================================

def solve_nonlinear_fea_3d(
    mesh: FEMesh3D,
    elem: ElementData3D,
    xPhys: np.ndarray,
    E0_vec: np.ndarray,
    mat: MaterialConfig3D,
    solver_cfg: NonlinearSolverConfig3D,
    pE: float,
    pEL: float,
    Pf_override: Optional[np.ndarray] = None,
    c_start: Optional[float] = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> FEASolution3D:
    """Solve 3D nonlinear hyperelastic equilibrium with adaptive load-stepping & LEI c-updates.

    Outer loop increases the Linear Energy Interpolation (LEI) Heaviside cutoff ``c``
    in steps of ``mat.dc`` whenever load-stepping fails due to severe element distortion
    or Newton non-convergence. Inner loop marches the external load factor ``lambda``
    from 0 to 1 using either fixed increments or adaptive step-size control.
    """
    # --- Sub-step: Initialize load vectors, LEI cutoff c_vec, and iteration counters ---
    t_solve0 = time.perf_counter()
    Pf_total = mesh.Pf if Pf_override is None else Pf_override
    Us_total = mesh.Us
    c_init = mat.c0 if c_start is None else max(mat.c0, float(c_start))
    c_vec = np.full(mesh.nele, c_init, dtype=np.float64)

    max_c_updates = solver_cfg.max_c_updates if mat.interp_flag else 0
    total_nr_iters = 0

    # --- Sub-step: Outer adaptive LEI cutoff c-update loop ---
    for c_iter in range(max_c_updates + 1):
        u_prev = np.zeros(mesh.ndof, dtype=np.float64)
        load_ratio = 0.0
        step_count = 0
        converged_all = False
        step_history: List[LoadStepRecord3D] = []

        if solver_cfg.scheme_type == 1:
            # --- Scheme 1: Fixed uniform load increments (dLambda = 1 / num_fixed_steps) ---
            nsteps = solver_cfg.num_fixed_steps
            ok = True
            for s in range(1, nsteps + 1):
                lf = s / float(nsteps)
                dlf = 1.0 / float(nsteps)
                ok, distorted, u_new, F_int, Kg, eleF, eleP, eleA, eleEnergy, n_it, tol, nr_recs = _newton_raphson_step_3d(
                    u_prev, Pf_total * lf, Us_total * lf,
                    mesh, elem, xPhys, c_vec, E0_vec, mat, solver_cfg, pE, pEL,
                )
                total_nr_iters += n_it
                rec = LoadStepRecord3D(float(c_vec[0]), s, lf, dlf, ok, distorted, nr_recs, tol)
                step_history.append(rec)
                _emit_step_nr_table(log_fn, rec)
                if not ok:
                    break
                u_prev = u_new
                step_count = s
            converged_all = ok
        else:
            # --- Scheme 2: Adaptive variable load-stepping with automatic cutback/growth ---
            incr = solver_cfg.ini_incr
            min_incr = solver_cfg.min_incr
            max_incr = solver_cfg.max_incr
            iter_d = solver_cfg.iter_d
            iter_buf = solver_cfg.iter_buffer
            incr_fac = solver_cfg.incr_factor

            while True:
                lf = min(1.0, load_ratio + incr)
                dlf = lf - load_ratio
                ok, distorted, u_new, F_int, Kg, eleF, eleP, eleA, eleEnergy, n_it, tol, nr_recs = _newton_raphson_step_3d(
                    u_prev, Pf_total * lf, Us_total * lf,
                    mesh, elem, xPhys, c_vec, E0_vec, mat, solver_cfg, pE, pEL,
                )
                total_nr_iters += n_it
                if ok:
                    # Accept converged load step and adjust next increment size
                    u_prev = u_new
                    load_ratio = lf
                    step_count += 1
                    rec = LoadStepRecord3D(float(c_vec[0]), step_count, lf, dlf, True, False, nr_recs, tol)
                    step_history.append(rec)
                    _emit_step_nr_table(log_fn, rec)
                    if load_ratio >= 1.0 - 1e-14:
                        converged_all = True
                        break
                    if n_it > iter_d + iter_buf:
                        incr = incr * np.sqrt(iter_d / float(n_it))
                    else:
                        incr = min(incr * incr_fac, max_incr)
                    incr = max(incr, min_incr)
                else:
                    # Step failed: bisect dLambda down to effective minimum before triggering LEI c-update
                    eff_min = min_incr if (not mat.interp_flag or c_vec[0] >= 1.0) else max(min_incr, 0.05)
                    if incr > eff_min * (1.0 + 1e-9):
                        next_incr = max(0.5 * incr, eff_min)
                        rec = LoadStepRecord3D(
                            float(c_vec[0]), step_count + 1, lf, dlf, False, distorted, nr_recs, tol,
                            message=f"Reducing step size: dLambda -> {next_incr:.5f}",
                        )
                        step_history.append(rec)
                        _emit_step_nr_table(log_fn, rec)
                        incr = next_incr
                    else:
                        rec = LoadStepRecord3D(
                            float(c_vec[0]), step_count + 1, lf, dlf, False, distorted, nr_recs, tol,
                            message="Minimum step size reached",
                        )
                        step_history.append(rec)
                        _emit_step_nr_table(log_fn, rec)
                        converged_all = False
                        break

        # --- Sub-step: Finalize converged full-load state and cache Kff sparse LU ---
        if converged_all:
            F_ext = np.zeros(mesh.ndof, dtype=np.float64)
            F_ext[mesh.free_dof] = Pf_total
            Kff = Kg[mesh.free_dof, :][:, mesh.free_dof]
            Kff_lu = splu(Kff, permc_spec="MMD_AT_PLUS_A")
            total_c_steps = int(round((c_vec[0] - mat.c0) / max(mat.dc, 1e-12))) if mat.interp_flag else 0
            return FEASolution3D(
                u=u_prev, F_ext=F_ext, F_int=F_int, Kg=Kg, Kff_lu=Kff_lu,
                eleF=eleF, eleP=eleP, eleA=eleA, eleEnergy=eleEnergy,
                c_vec=c_vec, num_c_updates=total_c_steps, num_load_steps=step_count,
                total_nr_iters=total_nr_iters, solve_time=time.perf_counter() - t_solve0,
                step_history=step_history,
            )

        # --- Sub-step: Advance LEI cutoff c -> c + dc and retry from zero load ---
        if not mat.interp_flag or c_iter >= max_c_updates:
            raise RuntimeError(f"3D Nonlinear FEA failed after {c_iter} c-updates (c={c_vec[0]:.3f}).")
        c_old = float(c_vec[0])
        c_vec = c_vec + mat.dc
        if c_vec[0] > mat.c_max:
            raise RuntimeError(f"Heaviside parameter c={c_vec[0]:.3f} exceeded c_max={mat.c_max:.3f}.")
        if log_fn is not None:
            log_fn(
                f"  [Adaptive LEI] Updating Heaviside cutoff c: "
                f"{c_old:.3f} -> {float(c_vec[0]):.3f} (attempt {c_iter + 1}/{max_c_updates})"
            )

    raise RuntimeError("3D Nonlinear FEA failed to converge.")
