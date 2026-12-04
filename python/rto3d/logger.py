"""Real-time line-buffered FEM Newton-Raphson & 3D optimization convergence logger.

Produces structured plain-text ``.log`` transcripts containing:
  - Run header summarizing mesh dimensions, material/LEI settings, solver controls,
    filter/projection/continuation parameters, and active UQ random-field modes.
  - Per-iteration banner and optional step-by-step Newton-Raphson residual tables.
  - Per-iteration MMA optimization telemetry (objective, mean/std compliance, volume
    fraction, design/objective changes, LEI cutoff ``c``, and wall-time breakdown).
  - Run completion footer with stop reason, final metrics, and archive file paths.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

from .config import ProblemConfig3D
from .mesh import FEMesh3D
from .nonlinear_solver import FEASolution3D
from .random_field import UQData3D
from .uq_sensitivity import EvaluationResult3D


# ==============================================================================
# REAL-TIME 3D OPTIMIZATION LOGGER
# ==============================================================================

class OptimizationLogger3D:
    """Writes live FEM quadratic convergence tables and optimization statistics to a .log file."""

    def __init__(self, log_path: str | Path) -> None:
        """Open a line-buffered UTF-8 log file at ``log_path`` (creating parent directories)."""
        self.path = Path(log_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = open(self.path, "w", encoding="utf-8", buffering=1)

    def write_line(self, text: str = "") -> None:
        """Append a single line and flush immediately so ``tail -f`` shows live progress."""
        if self._fp is None or self._fp.closed:
            return
        self._fp.write(text + "\n")
        self._fp.flush()

    # --- Section: Problem Configuration Header ---
    def write_header(
        self,
        mesh: FEMesh3D,
        cfg: ProblemConfig3D,
        uq_data: UQData3D,
        solid_count: int = 0,
        output_prefix: Optional[str | Path] = None,
    ) -> None:
        """Write full problem configuration banner at the start of an optimization run."""
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        mode = "ROBUST 3D TOPOLOGY OPTIMIZATION" if cfg.uq.any_active else "DETERMINISTIC 3D TOPOLOGY OPTIMIZATION"
        self.write_line("=" * 88)
        self.write_line(f"  {mode} — 3D CONVERGENCE LOG (Python)")
        self.write_line("=" * 88)
        self.write_line(f"  Case Name        : {cfg.name}")
        self.write_line(f"  Started At       : {now}")
        if output_prefix is not None:
            self.write_line(f"  Output Prefix    : {Path(output_prefix)}")
        self.write_line(
            f"  3D H8 Mesh       : {mesh.nele} elements ({mesh.nelx} x {mesh.nely} x {mesh.nelz}), "
            f"{mesh.nnodes} nodes, {mesh.ndof} DOFs ({len(mesh.free_dof)} free, {len(mesh.supp_dof)} fixed)"
        )
        self.write_line(f"  Non-design Solid : {solid_count} elements")
        self.write_line(
            f"  3D Material      : E={cfg.material.E:.4g} MPa, nu={cfg.material.nu:.4g}, "
            f"pE={cfg.material.p_simp:.2f}, pL={cfg.material.p_simpL:.2f}, "
            f"LEI={cfg.material.interp_flag} (c0={cfg.material.c0:.3f}, dc={cfg.material.dc:.3f})"
        )
        self.write_line(
            f"  Solver Control   : scheme={cfg.solver.scheme_type}, ini_incr={cfg.solver.ini_incr:.4g}, "
            f"min_incr={cfg.solver.min_incr:.4g}, max_incr={cfg.solver.max_incr:.4g}, "
            f"max_NR={cfg.solver.max_iter}, tol_cr={cfg.solver.tol_cr:.2e}"
        )
        self.write_line(
            f"  Optimization     : volfrac={cfg.opt.volfrac:.4f}, filter_r={cfg.opt.filter_radius:.4g}, "
            f"symm={cfg.opt.symmetry_type if cfg.opt.symmetry_enabled else 0}, "
            f"max_loop={cfg.opt.max_loop}, mma_move={cfg.opt.mma_move:.3g}"
        )
        # Resolve effective Heaviside threshold and delayed-projection status for auditability
        eta_used = 0.5 * (uq_data.geo_lb + uq_data.geo_ub) if uq_data.flg_geometric else cfg.opt.eta
        eff_delay = bool(
            cfg.opt.projection_after_continuation
            and cfg.opt.continuation_enabled
            and not uq_data.flg_geometric
        )
        self.write_line(
            f"  Projection       : enabled={cfg.opt.projection_enabled}, eta={eta_used:.3f}, "
            f"after_conti={cfg.opt.projection_after_continuation} (effective={eff_delay}), "
            f"lp={cfg.opt.lp_proj}, beta:{cfg.opt.beta_ini:.2f}->{cfg.opt.beta_final:.2f} (+{cfg.opt.del_beta:.2f})"
        )
        if cfg.uq.any_active:
            self.write_line(
                f"  3D UQ Settings   : alpha={cfg.uq.alpha:.4g} | m={uq_data.m} "
                f"(load={uq_data.m1}, mat={uq_data.m2}, geo={uq_data.m3})"
            )
            if uq_data.flg_material:
                self.write_line(
                    f"    Material UQ    : lc={cfg.uq.material.lc}, "
                    f"mean={cfg.uq.material.field_mean}, var={cfg.uq.material.field_var}, "
                    f"KL modes={uq_data.m2} ({100.0 * uq_data.mat_spectrum:.2f}% spectrum)"
                )
        self.write_line("=" * 88)

    # --- Section: Per-Iteration Banners & Convergence Tables ---
    def write_iteration_banner(self, loop: int, max_loop: int, pE: float, pEL: float, beta: float) -> None:
        """Write divider banner showing current iteration index and active continuation parameters."""
        self.write_line("")
        self.write_line("=" * 88)
        self.write_line(
            f"OPTIMIZATION ITERATION {loop:4d} / {max_loop:4d}  "
            f"[pE = {pE:.2f} | pL = {pEL:.2f} | beta = {beta:.2f}]"
        )
        self.write_line("=" * 88)

    def write_fea_summary(self, fea: FEASolution3D) -> None:
        """Write compact summary table of all converged load steps in the current FEA solve."""
        self.write_line("-" * 80)
        self.write_line(f"  {'Step #':>6s}  {'Load Ratio':>11s}  {'dLambda':>9s}  {'NR Iters':>9s}  {'Final Tol':>14s}  {'Status':<16s}")
        self.write_line("-" * 80)
        for rec in fea.step_history:
            if rec.converged:
                self.write_line(
                    f"  {rec.step_index:6d}  {rec.load_ratio:11.5f}  {rec.delta_lambda:9.5f}  "
                    f"{len(rec.nr_iters):9d}  {rec.final_tol:14.4E}  {'CONVERGED':<16s}"
                )
        self.write_line("-" * 80)
        self.write_line(
            f"  FEM Converged: {fea.num_load_steps} load steps | {fea.total_nr_iters} total NR iters | "
            f"c = {float(fea.c_vec[0]):.3f} (c_upd = {fea.num_c_updates}) | FEA time = {fea.solve_time:.3f}s"
        )

    def write_opt_stats(
        self, loop: int, ev: EvaluationResult3D, vol: float, pE: float, pEL: float,
        beta: float, change_f: float, change_x_inf: float, change_x_2: float,
        iter_time: float, is_robust: bool,
    ) -> None:
        """Write two-line optimization telemetry block (objective, constraints, deltas, timings)."""
        if is_robust:
            self.write_line(
                f"  OPT | It.:{loop:5d} | f0.:{ev.objective:13.4f} "
                f"(E[f0]:{ev.mean_f:12.4f}, Std[f0]:{ev.std_f:11.4f}, nom:{ev.f0_nominal:12.4f}) | "
                f"f1(Vol).:{vol:8.5f} | tolf.:{change_f:10.3e} | tolx_inf.:{change_x_inf:10.3e} | "
                f"tolx_2.:{change_x_2:10.3e}"
            )
        else:
            self.write_line(
                f"  OPT | It.:{loop:5d} | f0.:{ev.objective:13.4f} | "
                f"f1(Vol).:{vol:8.5f} | tolf.:{change_f:10.3e} | tolx_inf.:{change_x_inf:10.3e} | "
                f"tolx_2.:{change_x_2:10.3e}"
            )
        self.write_line(
            f"      | pE:{pE:5.2f} | pL:{pEL:5.2f} | beta:{beta:5.2f} | "
            f"c:{float(ev.fea.c_vec[0]):6.3f} (c_upd:{ev.fea.num_c_updates:2d}) | "
            f"Time:{iter_time:6.3f}s (FEA:{ev.fea_time:6.3f}s, UQ+Adj:{ev.uq_adj_time:6.3f}s)"
        )

    # --- Section: Final Summary Footer & Cleanup ---
    def write_footer(
        self, total_iters: int, stop_reason: str, ev: EvaluationResult3D,
        vol: float, elapsed: float, is_robust: bool,
        h5_path: Optional[Path] = None, xmf_path: Optional[Path] = None,
    ) -> None:
        """Write completion banner summarizing stop reason, final metrics, and artifact paths."""
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.write_line("")
        self.write_line("=" * 88)
        self.write_line("  3D OPTIMIZATION COMPLETED")
        self.write_line("=" * 88)
        self.write_line(f"  Finished At      : {now}")
        self.write_line(f"  Stop Reason      : {stop_reason}")
        self.write_line(f"  Total Iterations : {total_iters}")
        self.write_line(f"  Total Wall Time  : {elapsed:.2f} s ({elapsed / max(total_iters, 1):.3f} s/iter)")
        self.write_line(f"  Final Objective  : {ev.objective:.6f}")
        if is_robust:
            self.write_line(f"    E[f0] (Mean)   : {ev.mean_f:.6f}")
            self.write_line(f"    Std[f0]        : {ev.std_f:.6f}")
            self.write_line(f"    Nominal f0     : {ev.f0_nominal:.6f}")
        self.write_line(f"  Final Volume     : {vol:.6f}")
        if h5_path is not None:
            self.write_line(f"  HDF5 Archive     : {h5_path}")
        if xmf_path is not None:
            self.write_line(f"  ParaView XDMF    : {xmf_path}")
        self.write_line(f"  Convergence Log  : {self.path}")
        self.write_line("=" * 88)

    def close(self) -> None:
        """Flush and safely close the log file handle."""
        if self._fp is not None and not self._fp.closed:
            self._fp.flush()
            self._fp.close()
            self._fp = None
