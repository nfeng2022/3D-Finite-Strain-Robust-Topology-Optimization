"""Configuration dataclasses for 3D finite-strain robust topology optimization.

This module defines the user-facing "property cards" (analogous to MATLAB's
``model_property_cards.m``) controlling:
    1. Hyperelastic material properties, SIMP penalization, and Linear Energy
       Interpolation (LEI) stabilization parameters (``MaterialConfig3D``).
    2. 8-node hexahedral (H8) finite element quadrature order (``ElementConfig3D``).
    3. Uncertainty quantification (UQ) for loading, material stiffness, and
       geometric manufacturing threshold (``LoadUQConfig3D``, ``MaterialUQConfig3D``,
       ``GeometricUQConfig3D``, ``UQConfig3D``).
    4. Nonlinear Newton-Raphson load-control solver controls (``NonlinearSolverConfig3D``).
    5. Topology optimization controls: volume fraction, density filter, SIMP
       continuation, Heaviside projection, 3D symmetry, and MMA (``OptimizationConfig3D``).
    6. Top-level problem container and JSON serializer (``ProblemConfig3D``).

Consistent units convention (default):
    Length [mm], Force [N], Stress / Young's modulus [MPa = N/mm^2], Energy [N*mm].
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import json
from typing import Optional, Sequence, Tuple
import numpy as np


# =============================================================================
# 1. Material, SIMP, and Linear Energy Interpolation (LEI) Property Card
# =============================================================================

@dataclass
class MaterialConfig3D:
    """3D regularized Neo-Hookean hyperelasticity + SIMP + Linear Energy Interpolation.

    Hyperelastic strain-energy density per unit reference volume:
        psi(F) = 0.5 * kappa * (J - 1)^2 + 0.5 * mu * (J^(-2/3) * tr(F^T F) - 3)
    where J = det(F), kappa = E / (3*(1 - 2*nu)), and mu = E / (2*(1 + nu)).

    Linear Energy Interpolation (LEI, Wang et al. 2014) blends the hyperelastic
    strain energy (scaled by gamma(rho)) with small-strain linear elasticity
    (scaled by 1 - gamma(rho)^2) in low-density void elements to prevent severe
    mesh distortion (det(F) <= 0) during Newton-Raphson iterations.
    """

    # --- Base isotropic hyperelastic constants ---
    E: float = 3.0                # Nominal solid Young's modulus [MPa]; > 0 (typical elastomers/polymers: 1.0 - 3000.0 MPa).
    nu: float = 0.4               # Poisson's ratio [-]; valid range (-1.0, 0.5), typically 0.30 - 0.45 (avoid >= 0.49 due to H8 locking).

    # --- SIMP stiffness interpolation parameters ---
    E_min_ratio: float = 1e-6     # Void-to-solid stiffness ratio for nonlinear energy [-]; E_min = E_min_ratio * E (typical: 1e-9 to 1e-4).
    p_simp: float = 4.0           # Final SIMP penalty exponent pE for nonlinear Neo-Hookean energy [-]; >= 1.0 (typical: 3.0 - 4.0).
    p_simpL: float = 7.0          # Final SIMP penalty exponent pL for auxiliary linear energy [-]; >= p_simp (typical: 6.0 - 7.0) so void elements carry negligible load.
    dminL: float = 1e-6           # Void-to-solid stiffness ratio for linear energy [-]; E_minL = dminL * E0 (typical: 1e-9 to 1e-4).

    # --- Linear Energy Interpolation (LEI) stabilization parameters ---
    interp_flag: bool = True      # True -> enable LEI blending gamma(rho) to prevent void inversion | False -> pure nonlinear Neo-Hookean (gamma = 1).
    c0: float = 0.10              # Initial smooth-Heaviside cutoff c in gamma(rho) = 1 / (1 + exp(-beta0*(rho - c))) [-]; typical: 0.01 - 0.25.
    dc: float = 0.02              # Adaptive increment added to c when Newton-Raphson detects element distortion [-]; > 0 (typical: 0.01 - 0.05).
    c_max: float = 1.05           # Upper bound on adaptive cutoff c [-]; reaching c_max > 1 forces purely linear elements if needed (typical: 0.9 - 1.1).
    beta0: float = 120.0          # Steepness slope beta_0 of LEI transition gamma(rho) [-]; > 0 (typical: 50.0 - 500.0; higher = sharper cutoff).
    tolj_gauss: float = 0.005     # Minimum permissible Jacobian det(F) at any Gauss point [-]; > 0 (typical: 1e-4 to 0.05; triggers load cutback or c-update if violated).

    @property
    def E_min(self) -> float:
        """Absolute minimum Young's modulus E_min = E_min_ratio * E [MPa] for void elements."""
        return self.E_min_ratio * self.E


# =============================================================================
# 2. Finite Element Quadrature Property Card
# =============================================================================

@dataclass
class ElementConfig3D:
    """3D 8-node hexahedral (H8) finite element integration settings."""

    intp: int = 2                 # 1D Gauss-Legendre points per axis [-]; valid: 1 (1 pt, reduced/hourglass-prone), 2 (2x2x2 = 8 pts, standard full integration), 3 (3x3x3 = 27 pts, high-order).


# =============================================================================
# 3. Uncertainty Quantification (UQ) Property Cards
# =============================================================================

@dataclass
class LoadUQConfig3D:
    """3D multivariate Gaussian loading uncertainty parameters.

    Models uncertain external nodal load vector as:
        F_nodal(xi_1) = mu + L_c @ xi_1,   xi_1 ~ N(0, I_3)
    where L_c is the 3x3 lower-triangular Cholesky factor of covariance Sigma.
    """

    enabled: bool = False         # True -> activate 3D loading uncertainty (adds m1 = 3 random variables) | False -> deterministic mesh loads.
    mu: Tuple[float, float, float] = (0.0, 0.0, -100.0)
                                  # Mean nodal load components (mu_x, mu_y, mu_z) [N] applied uniformly to all loaded nodes when enabled=True.
    std: Tuple[float, float, float] = (0.0, 0.0, 0.0)
                                  # Marginal load standard deviations (std_x, std_y, std_z) [N] for independent components; ignored if ``cov`` is provided.
    cov: Optional[Tuple[Tuple[float, float, float],
                        Tuple[float, float, float],
                        Tuple[float, float, float]]] = None
                                  # Optional full 3x3 symmetric positive-definite load covariance matrix Sigma [N^2]; overrides ``std`` when not None.

    def get_cholesky(self) -> np.ndarray:
        """Return 3x3 lower-triangular Cholesky factor L_c such that Sigma = L_c @ L_c.T.

        If ``cov`` is provided and non-zero, computes ``np.linalg.cholesky(cov)``;
        otherwise falls back to ``diag(std)`` for uncorrelated load components.
        """
        # --- Case 1: Full user-supplied 3x3 covariance matrix ---
        if self.cov is not None:
            sig = np.asarray(self.cov, dtype=np.float64)
            if np.allclose(sig, 0.0):
                return np.zeros((3, 3), dtype=np.float64)
            return np.linalg.cholesky(sig)
        # --- Case 2: Uncorrelated diagonal standard deviations ---
        return np.diag(np.asarray(self.std, dtype=np.float64))


@dataclass
class MaterialUQConfig3D:
    """3D spatially varying lognormal Young's modulus random field parameters.

    Models element-wise base stiffness via a Karhunen-Loeve (KL) expansion:
        E0(x, xi_2) = exp(mu_ln + sig_ln * sum_{k=1}^{m2} sqrt(lam_k) * V_k(x) * xi_{2,k})
    where xi_2 ~ N(0, I_{m2}) and correlation kernel is separable squared-exponential.
    """

    enabled: bool = False         # True -> activate spatially varying lognormal Young's modulus field | False -> deterministic uniform E.
    lc: Tuple[float, float, float] = (400.0, 400.0, np.inf)
                                  # Correlation lengths (lcx, lcy, lcz) [mm] along X, Y, Z; use np.inf for a perfectly correlated (constant) axis, smaller values yield finer spatial fluctuations.
    kl_threshold: float = 0.90    # Cumulative KL eigenvalue energy capture ratio [-]; valid (0.0, 1.0] (typical: 0.85 - 0.99; higher = more modes m2 and higher cost).
    field_mean: Optional[float] = None
                                  # Target physical mean E[E0] [MPa]; if None, defaults to ``MaterialConfig3D.E``.
    field_var: Optional[float] = None
                                  # Target physical variance Var[E0] [MPa^2]; if provided, takes priority over ``lognormal_sig`` to derive (mu_ln, sig_ln).
    lognormal_sig: Optional[float] = None
                                  # Underlying Gaussian log-standard deviation sig_ln [-]; used only when ``field_var`` is None (defaults to 0.25 if both are None; typical: 0.05 - 0.35).

    def get_lognormal_params(self, default_E: float) -> Tuple[float, float]:
        """Convert physical mean/variance (or log-std) into underlying normal parameters (mu_ln, sig_ln).

        Uses exact lognormal moment relations:
            sig_ln = sqrt(ln(1 + Var / Mean^2)),   mu_ln = ln(Mean) - 0.5 * sig_ln^2.
        """
        mean = default_E if self.field_mean is None else float(self.field_mean)
        # --- Priority 1: Derive (mu_ln, sig_ln) from physical variance ---
        if self.field_var is not None:
            var = float(self.field_var)
            sig = float(np.sqrt(np.log(1.0 + var / (mean * mean))))
            mu = float(np.log(mean) - 0.5 * sig * sig)
            return mu, sig
        # --- Priority 2: Use log-space std directly (default 0.25) ---
        sig = 0.25 if self.lognormal_sig is None else float(self.lognormal_sig)
        mu = float(np.log(mean) - 0.5 * sig * sig)
        return mu, sig


@dataclass
class GeometricUQConfig3D:
    """3D spatially varying uniform Heaviside threshold (eta) random field parameters.

    Models manufacturing erosion/dilation errors via a Nataf-transformed uniform
    random field on [lb, ub]:
        eta(x, xi_3) = lb + (ub - lb) * Phi(sum_{k=1}^{m3} sqrt(lam_k) * V_k(x) * xi_{3,k})
    where Phi is the standard normal CDF. Requires Heaviside projection active.
    """

    enabled: bool = False         # True -> activate spatially varying geometric threshold uncertainty (forces projection active from iter 1) | False -> deterministic eta.
    lc: Tuple[float, float, float] = (400.0, 400.0, np.inf)
                                  # Spatial correlation lengths (lcx, lcy, lcz) [mm] along X, Y, Z; set np.inf for uniform (spatially constant) manufacturing bias along that axis.
    kl_threshold: float = 0.90    # Cumulative KL eigenvalue energy capture ratio [-]; valid (0.0, 1.0] (typical: 0.85 - 0.99).
    lb: float = 0.3               # Lower bound of uniform threshold eta in [0, 1] [-] (dilated/over-deposited realization; typical: 0.2 - 0.4).
    ub: float = 0.8               # Upper bound of uniform threshold eta in [0, 1] [-] (eroded/over-etched realization; must satisfy lb <= ub; typical: 0.6 - 0.8).


@dataclass
class UQConfig3D:
    """Combined 3D uncertainty quantification configuration for robust objective:
        J_robust = E[c] + alpha * Std[c]
    evaluated via 2nd-order Taylor perturbation around xi = 0.
    """

    enabled: bool = False         # Master UQ switch: True -> robust formulation (if any sub-UQ is enabled) | False -> deterministic compliance minimization.
    alpha: float = 1.0            # Risk-aversion weight on compliance standard deviation in E[c] + alpha * Std[c] [-]; >= 0 (0.0 = mean only, typical: 1.0 - 3.0).
    loading: LoadUQConfig3D = field(default_factory=LoadUQConfig3D)
                                  # Sub-card for 3D multivariate Gaussian loading uncertainty (m1 = 3 modes).
    material: MaterialUQConfig3D = field(default_factory=MaterialUQConfig3D)
                                  # Sub-card for 3D lognormal Young's modulus random field (m2 modes).
    geometric: GeometricUQConfig3D = field(default_factory=GeometricUQConfig3D)
                                  # Sub-card for 3D uniform Heaviside threshold random field (m3 modes).

    @property
    def any_active(self) -> bool:
        """Return True iff master UQ is enabled and at least one uncertainty source is active."""
        return bool(
            self.enabled
            and (self.loading.enabled or self.material.enabled or self.geometric.enabled)
        )


# =============================================================================
# 4. Nonlinear Newton-Raphson Load-Control Solver Property Card
# =============================================================================

@dataclass
class NonlinearSolverConfig3D:
    """3D nonlinear Newton-Raphson load-control solver settings."""

    scheme_type: int = 2          # Load-stepping strategy [-]; 1 -> fixed uniform load steps (num_fixed_steps) | 2 -> adaptive variable load steps (recommended for finite strain).
    num_fixed_steps: int = 10     # Number of equal load increments when scheme_type == 1 [-]; >= 1 (typical: 5 - 20; ignored when scheme_type == 2).
    ini_incr: float = 0.25        # Initial load-factor increment d_lambda when scheme_type == 2 [-]; in (0, 1] (typical: 0.10 - 0.50).
    min_incr: float = 1e-3        # Minimum allowed load-factor increment before declaring step failure & triggering LEI c-update [-]; > 0 (typical: 1e-4 - 1e-2).
    max_incr: float = 0.50        # Maximum allowed load-factor increment during adaptive step growth [-]; in [ini_incr, 1.0] (typical: 0.25 - 1.0).
    iter_d: int = 5               # Target (desired) Newton-Raphson iterations per load step for adaptive step sizing [-]; >= 1 (typical: 4 - 6).
    iter_buffer: int = 1          # Dead-band tolerance around ``iter_d`` [-]; step size stays unchanged if |iters - iter_d| <= iter_buffer (typical: 1 - 2).
    incr_factor: float = 1.5      # Multiplicative growth/shrinkage factor for adaptive load increment adjustment [-]; > 1.0 (typical: 1.25 - 2.0).
    max_iter: int = 10            # Maximum Newton-Raphson iterations allowed per load step before cutback [-]; >= 1 (typical: 8 - 15).
    tol_cr: float = 1e-12         # Convergence tolerance threshold for Newton-Raphson equilibrium check [-]; > 0 (typical: 1e-12 to 1e-8).
    tol_rforce: bool = False      # Convergence norm selector: False -> incremental energy norm |du^T * R| < tol_cr | True -> residual force norm ||R||_2 < tol_cr.
    max_c_updates: int = 45       # Maximum adaptive LEI cutoff increments (c <- c + dc) allowed if load stepping fails due to distortion [-]; >= 0 (typical: 20 - 50).
    verbose: bool = False         # True -> print per-step Newton-Raphson convergence diagnostics to stdout | False -> silent solve.


# =============================================================================
# 5. Topology Optimization & MMA Hyperparameter Property Card
# =============================================================================

@dataclass
class OptimizationConfig3D:
    """3D topology optimization hyperparameters (filter, projection, continuation, symmetry, MMA)."""

    # --- Design domain volume constraint & spatial density filter ---
    volfrac: float = 0.15         # Target upper bound on solid material volume fraction [-]; in (0, 1) (typical: 0.10 - 0.50).
    filter_radius: float = 150.0  # Spatial density filter radius R_min [mm]; > 0 (typically 1.5 - 3.5x element edge length; <= 0 disables filtering).
    filter_enabled: bool = True   # True -> apply spatial density filter H to design variables | False -> raw element densities (checkerboard-prone).
    filter_type: str = "hat"      # Filter kernel weight function: "hat" -> linear cone max(0, R - r) | "constant" -> uniform ball | "gaussian" -> exp(-0.5*(r/(R/3))^2).
    filter_include_solid: bool = False
                                  # Controls interaction with passive solid elements: True -> passive solid elements participate in filter averaging | False -> filter restricted to active design elements only.

    # --- SIMP penalization continuation schedule ---
    continuation_enabled: bool = True
                                  # True -> ramp pE (pE_ini -> p_simp) and pL (pL_ini -> p_simpL) in stages | False -> use final p_simp and p_simpL from iteration 1.
    lp_conti: int = 15            # Number of optimization iterations held at each SIMP continuation level [-]; >= 1 (typical: 10 - 25).
    pE_ini: float = 1.8           # Starting nonlinear SIMP penalty pE at iteration 1 [-]; <= MaterialConfig3D.p_simp (typical: 1.0 - 2.0).
    del_pE: float = 0.1           # Step increment added to pE every ``lp_conti`` iterations [-]; > 0 (typical: 0.1 - 0.5).
    pL_ini: float = 4.8           # Starting linear-energy SIMP penalty pL at iteration 1 [-]; <= MaterialConfig3D.p_simpL (typical: 3.0 - 5.0).
    del_pL: float = 0.1           # Step increment added to pL every ``lp_conti`` iterations [-]; > 0 (typical: 0.1 - 0.5).

    # --- Smooth Heaviside projection & beta continuation schedule ---
    projection_enabled: bool = True
                                  # True -> apply smooth tanh Heaviside projection to crisp 0/1 boundaries | False -> physical density equals filtered density.
    # If True, delay Heaviside projection until SIMP continuation completes (beta=0 during
    # continuation, then steps beta_ini -> beta_final). Automatically forced False whenever
    # geometric uncertainty is enabled, since the cutoff threshold eta models geometric UQ.
    projection_after_continuation: bool = False
                                  # True -> hold projection off until pE/pL continuation finishes | False -> project from iter 1. Auto-overridden to False if ``uq.geometric.enabled`` is True.
    eta: float = 0.5              # Deterministic Heaviside projection threshold in (0, 1) [-]; ignored when geometric UQ is active (uses 0.5*(lb+ub) instead).
    beta_ini: float = 1.0         # Initial Heaviside projection sharpness beta [-]; > 0 (typical: 1.0 - 2.0).
    del_beta: float = 0.1         # Increment added to projection beta every ``lp_proj`` iterations [-]; > 0 (typical: 0.1 - 1.0).
    lp_proj: int = 15             # Number of iterations held at each projection beta level [-]; >= 1 (typical: 10 - 30).
    beta_final: float = 4.0       # Target final Heaviside sharpness beta [-]; >= beta_ini (typical: 4.0 - 16.0; higher gives crisper 0/1 designs but stiffer gradients).

    # --- 3D geometric symmetry enforcement ---
    # 3D symmetry codes (structured brick meshes only):
    #   0    -> None (all elements independent)
    #   1    -> Half symmetry across X midplane
    #   2    -> Half symmetry across Y midplane
    #   3    -> Half symmetry across Z midplane
    #   12   -> Quarter symmetry across X and Y midplanes
    #   13   -> Quarter symmetry across X and Z midplanes
    #   23   -> Quarter symmetry across Y and Z midplanes
    #   123  -> Eighth (octant) symmetry across X, Y, and Z midplanes
    #   1234 -> Octant + X<->Y diagonal swap (D4h square-column symmetry; requires nelx == nely)
    symmetry_enabled: bool = True # True -> reduce MMA design space using ``symmetry_type`` | False -> optimize full mesh without symmetry.
    symmetry_type: int = 123      # 3D symmetry code; valid values: {0, 1, 2, 3, 12, 13, 23, 123, 1234} (see table above).

    # --- Method of Moving Asymptotes (MMA) & stopping criteria ---
    max_loop: int = 500           # Maximum outer topology optimization iterations [-]; >= 1 (typical: 200 - 600).
    mma_move: float = 0.10        # MMA move limit on per-iteration design variable change |dx| [-]; in (0, 1] (typical: 0.05 - 0.20; smaller stabilizes nonlinear solves).
    mma_c: float = 1000.0         # MMA penalty coefficient c_i on artificial constraint slack variables y_i [-]; > 0 (standard Svanberg value: 1000.0).
    tol_x: float = 1e-15          # Stopping tolerance on max design change max|x_new - x_old| [-]; checked after continuation/projection finish (typical: 1e-4 to 1e-15).
    tol_f: float = 1e-15          # Stopping tolerance on relative objective change |f_new - f_old| / |f_old| [-]; checked after continuation/projection finish.

    # --- Output & passive solid regions ---
    save_interval: int = 5        # Snapshot stride [iterations] for HDF5/XDMF field archiving; >= 1 (also always saves iter 1 and final iter).
    solid_elements: Optional[Sequence[int]] = None
                                  # Optional sequence of 0-based element indices clamped to density 1.0 (e.g., load pads or support blocks); None -> all elements are designable.


# =============================================================================
# 6. Complete Problem Specification Card
# =============================================================================

@dataclass
class ProblemConfig3D:
    """Complete 3D robust topology optimization specification bundling all sub-cards."""

    name: str = "rto3d_problem"   # Human-readable problem identifier used for output filenames, HDF5 metadata, and plot titles.
    material: MaterialConfig3D = field(default_factory=MaterialConfig3D)
                                  # Hyperelastic material, SIMP, and LEI property card.
    element: ElementConfig3D = field(default_factory=ElementConfig3D)
                                  # 3D H8 Gauss quadrature property card.
    uq: UQConfig3D = field(default_factory=UQConfig3D)
                                  # Combined loading / material / geometric UQ property card.
    solver: NonlinearSolverConfig3D = field(default_factory=NonlinearSolverConfig3D)
                                  # Nonlinear Newton-Raphson load-control solver property card.
    opt: OptimizationConfig3D = field(default_factory=OptimizationConfig3D)
                                  # Filter, continuation, projection, symmetry, and MMA property card.

    def to_json(self) -> str:
        """Serialize the complete problem configuration to a pretty-printed JSON string.

        Converts NumPy arrays to Python lists and infinite correlation lengths (``np.inf``)
        to the string ``"inf"`` so the output is strictly RFC-8259 compliant JSON.
        """
        def _clean(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, float) and np.isinf(obj):
                return "inf"
            if isinstance(obj, dict):
                return {k: _clean(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_clean(v) for v in obj]
            return obj

        return json.dumps(_clean(asdict(self)), indent=2)
