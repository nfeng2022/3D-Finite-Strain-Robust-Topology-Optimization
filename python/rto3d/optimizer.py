"""Main 3D topology optimization driver for deterministic and robust finite-strain problems.

Orchestrates the full optimization workflow:
  1. Element reference-kinematics setup (H8 Gauss quadrature & linear stiffness Ktl_ele).
  2. Karhunen-Loeve / multivariate Gaussian uncertainty setup (loading, material, geometric).
  3. 3D spatial density filter matrix H and optional 3D mirror/diagonal symmetry mapping.
  4. SIMP continuation schedules (pE, pL) and Heaviside projection beta-continuation.
  5. Iterative MMA loop: filter/projection -> nonlinear FEA + adjoint/UQ sensitivities ->
     chain rule through projection & filter -> symmetry reduction -> MMA update ->
     HDF5/XDMF ParaView snapshot and ASCII log recording.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Dict, List, Optional
import numpy as np

from .config import ProblemConfig3D
from .element import build_element_data_3d
from .filters import SymmetryOperator3D, build_density_filter_3d, heaviside_project
from .io_xdmf import HDF5XDMFWriter3D
from .logger import OptimizationLogger3D
from .mesh import FEMesh3D
from .mma import mmasub
from .random_field import UQData3D, prepare_uq_data_3d
from .uq_sensitivity import evaluate_deterministic_3d, evaluate_robust_3d


# ==============================================================================
# OPTIMIZATION RESULT CONTAINER
# ==============================================================================

@dataclass
class OptimizationResult3D:
    """Final design fields, convergence history, and output file paths."""

    x_design: np.ndarray             # (nele,) raw MMA design variables x
    x_filtered: np.ndarray           # (nele,) density-filtered variables x_tilde = H x
    x_phys: np.ndarray               # (nele,) physical densities rho = Heaviside(x_tilde)
    u_final: np.ndarray              # (ndof,) converged final nodal displacement vector
    history: Dict[str, np.ndarray]   # Per-iteration scalar history arrays
    h5_path: Optional[Path]          # Path to written HDF5 archive (if output_prefix given)
    xmf_path: Optional[Path]         # Path to written ParaView XDMF companion file
    elapsed_seconds: float           # Total optimization wall-clock time [s]
    log_path: Optional[Path] = None  # Path to ASCII convergence log file


# ==============================================================================
# CONTINUATION & PROJECTION SCHEDULE HELPERS
# ==============================================================================

def _continuation_duration(ini: float, final: float, step: float, lp: int) -> int:
    """Return number of iterations required to complete all continuation stages."""
    if step <= 0.0 or final <= ini or lp <= 0:
        return 0
    n_steps = int(np.floor((final - ini) / step + 1e-9)) + 1
    return n_steps * lp


def _build_projection_schedule(opt, mat, geo_uq_active: bool, max_loop: int):
    """Build per-iteration (proj_active_sched, beta_sched, start_iter_1based, overridden).

    Delays Heaviside projection until SIMP continuation completes when
    ``opt.projection_after_continuation`` is True and geometric uncertainty is OFF.
    Automatically overrides to active from iteration 1 when geometric uncertainty is ON.
    """
    if not opt.projection_enabled:
        return (
            np.zeros(max_loop, dtype=bool),
            np.zeros(max_loop, dtype=np.float64),
            0,
            False,
        )

    overridden = bool(opt.projection_after_continuation and geo_uq_active)
    delay_proj = bool(
        opt.projection_after_continuation
        and opt.continuation_enabled
        and not geo_uq_active
    )

    start_idx = 0
    if delay_proj:
        start_idx = max(
            _continuation_duration(opt.pE_ini, mat.p_simp, opt.del_pE, opt.lp_conti),
            _continuation_duration(opt.pL_ini, mat.p_simpL, opt.del_pL, opt.lp_conti),
        )

    proj_active = np.zeros(max_loop, dtype=bool)
    beta_sched = np.zeros(max_loop, dtype=np.float64)
    if start_idx < max_loop:
        rem = max_loop - start_idx
        proj_active[start_idx:] = True
        beta_sched[start_idx:] = _build_continuation_schedule(
            opt.beta_ini, opt.beta_final, opt.del_beta, opt.lp_proj, rem
        )
    return proj_active, beta_sched, start_idx + 1, overridden


def _build_continuation_schedule(
    ini: float, final: float, step: float, lp: int, max_loop: int
) -> np.ndarray:
    """Build a piecewise-constant continuation schedule stepping from ``ini`` to ``final``
    by ``step`` every ``lp`` iterations, then holding ``final`` until ``max_loop``.
    """
    if step <= 0.0 or final <= ini:
        return np.full(max_loop, final, dtype=np.float64)
    n_steps = int(np.floor((final - ini) / step + 1e-9)) + 1
    levels = np.minimum(ini + np.arange(n_steps, dtype=np.float64) * step, final)
    sched = np.repeat(levels, lp)
    if len(sched) < max_loop:
        sched = np.concatenate([sched, np.full(max_loop - len(sched), final, dtype=np.float64)])
    return sched[:max_loop]


# ==============================================================================
# MAIN 3D TOPOLOGY OPTIMIZATION DRIVER CLASS
# ==============================================================================

class TopologyOptimizer3D:
    """Unified 3D deterministic & robust finite-strain topology optimization driver."""

    def __init__(self, mesh: FEMesh3D, config: ProblemConfig3D) -> None:
        """Precompute element data, UQ KL basis, solid mask, density filter H, and symmetry."""
        self.mesh = mesh
        self.config = config

        # --- Sub-step: Reference H8 element kinematics & UQ random-field expansion ---
        self.elem = build_element_data_3d(
            mesh.coords[mesh.conn[0]],
            nu=config.material.nu,
            intp=config.element.intp,
        )
        self.uq_data: UQData3D = prepare_uq_data_3d(mesh, config.material, config.uq)

        # --- Sub-step: Non-design solid elements mask (pinned to rho = 1.0) ---
        self.solid_mask = np.zeros(mesh.nele, dtype=bool)
        if config.opt.solid_elements is not None and len(config.opt.solid_elements) > 0:
            self.solid_mask[np.asarray(config.opt.solid_elements, dtype=np.int32)] = True
        self.design_mask = ~self.solid_mask

        # --- Sub-step: 3D spatial density filter matrix H ---
        if config.opt.filter_enabled and config.opt.filter_radius > 0.0:
            active = (
                None
                if config.opt.filter_include_solid or not np.any(self.solid_mask)
                else np.flatnonzero(self.design_mask)
            )
            self.H = build_density_filter_3d(
                mesh.centroids,
                config.opt.filter_radius,
                filter_type=config.opt.filter_type,
                active_elements=active,
            )
        else:
            self.H = None

        # --- Sub-step: 3D geometric symmetry reduction operator ---
        self.symm: Optional[SymmetryOperator3D] = None
        if config.opt.symmetry_enabled and config.opt.symmetry_type > 0:
            self.symm = SymmetryOperator3D.create(
                mesh.nelx, mesh.nely, mesh.nelz, config.opt.symmetry_type
            )

    def _apply_filter_and_projection(
        self, x_design: np.ndarray, proj_active: bool, beta_proj: float
    ):
        """Map design variables x -> filtered densities x_filt -> physical densities x_phys.

        Also returns the elementwise Heaviside derivative ``drho_dfilt = d(x_phys)/d(x_filt)``
        for applying the chain rule during sensitivity analysis.
        """
        # Enforce non-design solid regions before and after linear filtering
        x_eff = x_design.copy()
        if np.any(self.solid_mask):
            x_eff[self.solid_mask] = 1.0

        x_filt = self.H @ x_eff if self.H is not None else x_eff.copy()
        if np.any(self.solid_mask):
            x_filt[self.solid_mask] = 1.0

        # Use midpoint of uniform [lb, ub] as nominal eta when geometric UQ is active
        eta_eff = (
            0.5 * (self.uq_data.geo_lb + self.uq_data.geo_ub)
            if self.uq_data.flg_geometric
            else self.config.opt.eta
        )

        # Apply smooth Heaviside projection when active; otherwise pass filtered field through
        if proj_active:
            x_phys, drho_dfilt = heaviside_project(x_filt, beta_proj, eta_eff)
        else:
            x_phys = x_filt.copy()
            drho_dfilt = np.ones_like(x_filt)

        # Zero out sensitivity on fixed solid elements so MMA leaves them unchanged
        if np.any(self.solid_mask):
            x_phys[self.solid_mask] = 1.0
            drho_dfilt[self.solid_mask] = 0.0

        return x_filt, x_phys, drho_dfilt

    def run(
        self,
        output_prefix: Optional[str | Path] = None,
        print_every: int = 1,
        write_log: bool = True,
        log_path: Optional[str | Path] = None,
        log_fea_every: int = 1,
    ) -> OptimizationResult3D:
        """Execute the 3D topology optimization loop until convergence or ``max_loop``."""
        # --- Sub-step 1: Build SIMP & Heaviside continuation schedules ---
        t0 = time.perf_counter()
        cfg = self.config
        opt = cfg.opt
        mat = cfg.material
        nele = self.mesh.nele
        max_loop = opt.max_loop
        is_robust = cfg.uq.any_active

        if opt.continuation_enabled:
            pE_sched = _build_continuation_schedule(opt.pE_ini, mat.p_simp, opt.del_pE, opt.lp_conti, max_loop)
            pL_sched = _build_continuation_schedule(opt.pL_ini, mat.p_simpL, opt.del_pL, opt.lp_conti, max_loop)
        else:
            pE_sched = np.full(max_loop, mat.p_simp, dtype=np.float64)
            pL_sched = np.full(max_loop, mat.p_simpL, dtype=np.float64)

        geo_uq_active = bool(self.uq_data.flg_geometric)
        proj_active_sched, beta_sched, proj_start_iter, proj_overridden = (
            _build_projection_schedule(opt, mat, geo_uq_active, max_loop)
        )
        if proj_overridden:
            print(
                f"[{cfg.name}] [Projection] projection_after_continuation=True overridden to False "
                f"because geometric uncertainty uses the projection cutoff eta from iteration 1."
            )
        elif opt.projection_enabled and proj_start_iter > 1:
            print(
                f"[{cfg.name}] [Projection] Delayed until continuation completes "
                f"(projection activates at iter {proj_start_iter}: beta {opt.beta_ini:.2f} -> {opt.beta_final:.2f})."
            )

        # --- Sub-step 2: Initialize design vector, MMA state, and volume gradient ---
        x = np.full(nele, opt.volfrac, dtype=np.float64)
        if np.any(self.solid_mask):
            x[self.solid_mask] = 1.0
        if self.symm is not None:
            x = self.symm.symmetrize(x)

        xmin = np.zeros(nele, dtype=np.float64)
        xmax = np.ones(nele, dtype=np.float64)
        if np.any(self.solid_mask):
            xmin[self.solid_mask] = 1.0
            xmax[self.solid_mask] = 1.0

        xold1 = x.copy()
        xold2 = x.copy()
        low = xmin.copy()
        upp = xmax.copy()
        dv = np.full(nele, 1.0 / (nele * opt.volfrac), dtype=np.float64)

        # --- Sub-step 3: Set up HDF5/XDMF snapshot writer, ASCII logger, and history dict ---
        writer: Optional[HDF5XDMFWriter3D] = None
        if output_prefix is not None:
            writer = HDF5XDMFWriter3D(output_prefix, self.mesh, cfg, self.uq_data)

        resolved_log_path: Optional[Path] = None
        if write_log:
            if log_path is not None:
                resolved_log_path = Path(log_path)
            elif output_prefix is not None:
                resolved_log_path = Path(output_prefix).with_suffix(".log")
        logger = OptimizationLogger3D(resolved_log_path) if resolved_log_path is not None else None

        if is_robust:
            print(
                f"[{cfg.name}] 3D Robust TO | nele={nele} ({self.mesh.nelx}x{self.mesh.nely}x{self.mesh.nelz}) | "
                f"ndof={self.mesh.ndof} | m={self.uq_data.m} "
                f"(load={self.uq_data.m1}, mat={self.uq_data.m2}, geo={self.uq_data.m3}) | alpha={cfg.uq.alpha}"
            )
        else:
            print(
                f"[{cfg.name}] 3D Deterministic TO | nele={nele} ({self.mesh.nelx}x{self.mesh.nely}x{self.mesh.nelz}) | "
                f"ndof={self.mesh.ndof}"
            )
        if logger is not None:
            logger.write_header(self.mesh, cfg, self.uq_data, int(np.sum(self.solid_mask)), output_prefix)

        hist: Dict[str, List[float]] = {
            k: [] for k in (
                "iteration", "objective", "mean_compliance", "std_compliance",
                "nominal_compliance", "volume_fraction", "p_simp", "p_simpL",
                "beta", "num_c_updates", "change_x", "change_f", "iter_time",
            )
        }

        def record(it_num, ev_res, x_d, x_f, x_p, pE_v, pEL_v, beta_v, ch_x, ch_f, dt_v):
            """Append scalar history metrics and optionally write an HDF5/XDMF snapshot."""
            hist["iteration"].append(float(it_num))
            hist["objective"].append(ev_res.objective)
            hist["mean_compliance"].append(ev_res.mean_f)
            hist["std_compliance"].append(ev_res.std_f)
            hist["nominal_compliance"].append(ev_res.f0_nominal)
            hist["volume_fraction"].append(float(np.mean(x_p)))
            hist["p_simp"].append(pE_v)
            hist["p_simpL"].append(pEL_v)
            hist["beta"].append(beta_v)
            hist["num_c_updates"].append(float(ev_res.fea.num_c_updates))
            hist["change_x"].append(ch_x)
            hist["change_f"].append(ch_f)
            hist["iter_time"].append(dt_v)
            if writer is not None and (it_num == 1 or it_num == max_loop or it_num % opt.save_interval == 0):
                writer.write_snapshot(
                    it_num, x_d, x_f, x_p, ev_res.fea.u,
                    ev_res.fea.eleEnergy, ev_res.fea.eleP, ev_res.df0_dxPhys,
                )

        stop_reason = f"Reached max_loop ({max_loop})"
        try:
            # --- Sub-step 4: Iteration 1 evaluation (sets objective normalization f0_scale) ---
            t_it = time.perf_counter()
            proj_active_init = bool(proj_active_sched[0])
            beta_init = float(beta_sched[0]) if proj_active_init else 0.0
            x_filt, x_phys, drho_dfilt = self._apply_filter_and_projection(x, proj_active_init, beta_init)
            pE, pEL = float(pE_sched[0]), float(pL_sched[0])

            log_fea_1 = (logger is not None) and (log_fea_every > 0)
            if logger is not None:
                logger.write_iteration_banner(1, max_loop, pE, pEL, beta_init)

            if is_robust:
                ev = evaluate_robust_3d(
                    x_phys, x_filt, beta_init, proj_active_init,
                    self.mesh, self.elem, mat, cfg.uq, self.uq_data, cfg.solver, pE, pEL,
                    log_fn=(logger.write_line if log_fea_1 else None),
                )
            else:
                ev = evaluate_deterministic_3d(
                    x_phys, self.mesh, self.elem, mat, cfg.solver, pE, pEL,
                    log_fn=(logger.write_line if log_fea_1 else None),
                )

            f0 = ev.objective
            df0_phys = ev.df0_dxPhys
            f0_scale = 1.0 / max(abs(f0), 1e-12)
            vol_cur = float(np.mean(x_phys))
            dt_it = time.perf_counter() - t_it

            record(1, ev, x, x_filt, x_phys, pE, pEL, beta_init, 1.0, 1.0, dt_it)
            if logger is not None:
                if log_fea_1:
                    logger.write_fea_summary(ev.fea)
                logger.write_opt_stats(1, ev, vol_cur, pE, pEL, beta_init, 1.0, 1.0, 1.0, dt_it, is_robust)
            if print_every > 0:
                print(
                    f"  It:{1:4d} | f0:{f0:11.4f} (E:{ev.mean_f:9.4f}, S:{ev.std_f:8.4f}) | "
                    f"vol:{vol_cur:.4f} | pE:{pE:.1f} beta:{beta_init:.1f} | "
                    f"c_upd:{ev.fea.num_c_updates} | {dt_it:.2f}s",
                    flush=True,
                )

            change_x = 1.0
            change_f = 1.0
            f0_scaled_prev = f0_scale * f0
            c_prev_used = float(ev.fea.c_vec[0])

            # --- Sub-step 5: Main MMA optimization loop (iterations 2 .. max_loop) ---
            for loop in range(2, max_loop + 1):
                if change_f <= opt.tol_f and change_x <= opt.tol_x:
                    stop_reason = f"Converged (tolf={change_f:.3e}, tolx_inf={change_x:.3e})"
                    break
                t_it = time.perf_counter()

                # Normalize objective & volume constraint and apply chain rule through projection + filter
                f0_scaled = f0_scale * f0
                df0 = f0_scale * df0_phys.copy()
                fi = np.array([float(np.sum(x_phys)) / (nele * opt.volfrac) - 1.0], dtype=np.float64)
                dfi = dv.copy()

                df0 = df0 * drho_dfilt
                dfi = dfi * drho_dfilt
                if self.H is not None:
                    df0 = self.H.T @ df0
                    dfi = self.H.T @ dfi
                if np.any(self.solid_mask):
                    df0[self.solid_mask] = 0.0
                    dfi[self.solid_mask] = 0.0

                # Solve MMA update (on reduced independent variables when symmetry is active)
                if self.symm is not None:
                    x_s = self.symm.forward_vars(x)
                    xmin_s = self.symm.forward_vars(xmin)
                    xmax_s = self.symm.forward_vars(xmax)
                    xold1_s = self.symm.forward_vars(xold1)
                    xold2_s = self.symm.forward_vars(xold2)
                    low_s = self.symm.forward_vars(low)
                    upp_s = self.symm.forward_vars(upp)
                    df0_s = self.symm.forward_grads(df0)
                    dfi_s = self.symm.forward_grads(dfi)

                    active_s = (xmax_s - xmin_s) > 1e-12
                    xmma_s = x_s.copy()
                    if np.any(active_s):
                        x_upd, l_upd, u_upd = mmasub(
                            1, int(np.sum(active_s)), loop,
                            x_s[active_s], xmin_s[active_s], xmax_s[active_s],
                            xold1_s[active_s], xold2_s[active_s],
                            f0_scaled, df0_s[active_s], fi, dfi_s[active_s][None, :],
                            low_s[active_s], upp_s[active_s],
                            c=np.array([opt.mma_c]), move=opt.mma_move,
                        )
                        xmma_s[active_s] = x_upd
                        low_s[active_s] = l_upd
                        upp_s[active_s] = u_upd

                    xmma = self.symm.backward_vars(xmma_s)
                    low = self.symm.backward_vars(low_s)
                    upp = self.symm.backward_vars(upp_s)
                else:
                    active = self.design_mask
                    xmma = x.copy()
                    if np.any(active):
                        x_upd, l_upd, u_upd = mmasub(
                            1, int(np.sum(active)), loop,
                            x[active], xmin[active], xmax[active],
                            xold1[active], xold2[active],
                            f0_scaled, df0[active], fi, dfi[active][None, :],
                            low[active], upp[active],
                            c=np.array([opt.mma_c]), move=opt.mma_move,
                        )
                        xmma[active] = x_upd
                        low[active] = l_upd
                        upp[active] = u_upd

                if np.any(self.solid_mask):
                    xmma[self.solid_mask] = 1.0

                # Shift MMA history vectors (xold2 <- xold1 <- x <- xmma)
                xold2 = xold1
                xold1 = x
                x = xmma

                # Advance continuation & projection parameters and map updated design to x_phys
                pE = float(pE_sched[loop - 1])
                pEL = float(pL_sched[loop - 1])
                proj_active = bool(proj_active_sched[loop - 1])
                beta_cur = float(beta_sched[loop - 1]) if proj_active else 0.0
                if proj_active and proj_start_iter > 1 and loop == proj_start_iter:
                    pmsg = (
                        f"  [Projection] Iter {loop}: SIMP continuation complete -> activating "
                        f"Heaviside projection (eta={opt.eta:.3f}, beta={beta_cur:.2f}->{opt.beta_final:.2f})"
                    )
                    print(pmsg, flush=True)
                    if logger is not None:
                        logger.write_line(pmsg)
                x_filt, x_phys, drho_dfilt = self._apply_filter_and_projection(x, proj_active, beta_cur)

                # Evaluate nonlinear FEA + deterministic or robust UQ sensitivities
                # Warm-start LEI cutoff c slightly below the previous iteration's converged value
                log_fea = (logger is not None) and (log_fea_every > 0) and (loop == max_loop or loop % log_fea_every == 0)
                if logger is not None:
                    logger.write_iteration_banner(loop, max_loop, pE, pEL, beta_cur)

                c_try = max(mat.c0, c_prev_used - 0.10) if mat.interp_flag else mat.c0
                if is_robust:
                    ev = evaluate_robust_3d(
                        x_phys, x_filt, beta_cur, proj_active,
                        self.mesh, self.elem, mat, cfg.uq, self.uq_data, cfg.solver, pE, pEL,
                        c_start=c_try, log_fn=(logger.write_line if log_fea else None),
                    )
                else:
                    ev = evaluate_deterministic_3d(
                        x_phys, self.mesh, self.elem, mat, cfg.solver, pE, pEL,
                        c_start=c_try, log_fn=(logger.write_line if log_fea else None),
                    )
                c_prev_used = float(ev.fea.c_vec[0])

                # Compute iteration convergence deltas and record logs/snapshots
                f0 = ev.objective
                df0_phys = ev.df0_dxPhys
                dx_vec = x - xold1
                change_x = float(np.max(np.abs(dx_vec)))
                change_x2 = float(np.linalg.norm(dx_vec))
                change_f = float(abs(f0_scale * f0 - f0_scaled_prev))
                f0_scaled_prev = f0_scale * f0
                vol_cur = float(np.mean(x_phys))
                dt_it = time.perf_counter() - t_it

                record(loop, ev, x, x_filt, x_phys, pE, pEL, beta_cur, change_x, change_f, dt_it)
                if logger is not None:
                    if log_fea:
                        logger.write_fea_summary(ev.fea)
                    logger.write_opt_stats(loop, ev, vol_cur, pE, pEL, beta_cur, change_f, change_x, change_x2, dt_it, is_robust)
                if print_every > 0 and (loop % print_every == 0 or loop == max_loop):
                    print(
                        f"  It:{loop:4d} | f0:{f0:11.4f} (E:{ev.mean_f:9.4f}, S:{ev.std_f:8.4f}) | "
                        f"vol:{vol_cur:.4f} | pE:{pE:.1f} beta:{beta_cur:.1f} | "
                        f"dx:{change_x:.2e} | c_upd:{ev.fea.num_c_updates} | {dt_it:.2f}s",
                        flush=True,
                    )

            # --- Sub-step 6: Finalize HDF5/XDMF archive, write summary footer, and return ---
            hist_np = {k: np.asarray(v, dtype=np.float64) for k, v in hist.items()}
            h5_path = None
            xmf_path = None
            if writer is not None:
                final_it = int(hist["iteration"][-1])
                if final_it not in writer.snapshot_iters:
                    writer.write_snapshot(
                        final_it, x, x_filt, x_phys, ev.fea.u,
                        ev.fea.eleEnergy, ev.fea.eleP, ev.df0_dxPhys,
                    )
                writer.write_history(hist_np)
                h5_path = writer.h5_path
                xmf_path = writer.xmf_path
                writer.close()
                writer = None

            elapsed = time.perf_counter() - t0
            final_vol = float(np.mean(x_phys))
            if logger is not None:
                logger.write_footer(len(hist["iteration"]), stop_reason, ev, final_vol, elapsed, is_robust, h5_path, xmf_path)
            print(f"[{cfg.name}] Finished in {elapsed:.1f}s | Final f0 = {f0:.4f} | Vol = {final_vol:.4f}", flush=True)

            return OptimizationResult3D(
                x_design=x, x_filtered=x_filt, x_phys=x_phys, u_final=ev.fea.u,
                history=hist_np, h5_path=h5_path, xmf_path=xmf_path,
                elapsed_seconds=elapsed, log_path=resolved_log_path,
            )
        finally:
            if writer is not None:
                writer.close()
            if logger is not None:
                logger.close()
