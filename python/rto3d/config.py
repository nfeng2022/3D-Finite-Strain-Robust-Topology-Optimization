"""Configuration dataclasses for 3D finite-strain robust topology optimization."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import json
from typing import Optional, Sequence, Tuple
import numpy as np


@dataclass
class MaterialConfig3D:
    """3D regularized Neo-Hookean hyperelasticity + SIMP + Linear Energy Interpolation."""

    E: float = 3.0                # Nominal Young's modulus [MPa]
    nu: float = 0.4               # Poisson's ratio
    E_min_ratio: float = 1e-6     # E_min = E_min_ratio * E
    p_simp: float = 4.0           # Final SIMP penalization for nonlinear energy (pE)
    p_simpL: float = 7.0          # Final SIMP penalization for linear energy (pL)
    dminL: float = 1e-6           # Minimum stiffness ratio for linear energy
    interp_flag: bool = True      # Enable linear energy interpolation scheme
    c0: float = 0.10              # Initial Heaviside cutoff c in gamma(rho)
    dc: float = 0.02              # Adaptive increment for cutoff c
    c_max: float = 1.05           # Maximum allowed cutoff c
    beta0: float = 120.0          # Slope parameter beta_0 in gamma(rho)
    tolj_gauss: float = 0.005     # Minimum acceptable det(F) at Gauss points

    @property
    def E_min(self) -> float:
        return self.E_min_ratio * self.E


@dataclass
class ElementConfig3D:
    """3D 8-node hexahedral (H8) finite element integration settings."""

    intp: int = 2                 # Gauss quadrature points per direction (2 -> 2x2x2 = 8 pts)


@dataclass
class LoadUQConfig3D:
    """3D multivariate Gaussian loading uncertainty parameters."""

    enabled: bool = False
    mu: Tuple[float, float, float] = (0.0, 0.0, -100.0)
    std: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    cov: Optional[Tuple[Tuple[float, float, float],
                        Tuple[float, float, float],
                        Tuple[float, float, float]]] = None

    def get_cholesky(self) -> np.ndarray:
        """Return 3x3 lower-triangular Cholesky factor L_c such that Sigma = L_c @ L_c.T."""
        if self.cov is not None:
            sig = np.asarray(self.cov, dtype=np.float64)
            if np.allclose(sig, 0.0):
                return np.zeros((3, 3), dtype=np.float64)
            return np.linalg.cholesky(sig)
        return np.diag(np.asarray(self.std, dtype=np.float64))


@dataclass
class MaterialUQConfig3D:
    """3D spatially varying lognormal Young's modulus random field parameters."""

    enabled: bool = False
    lc: Tuple[float, float, float] = (400.0, 400.0, np.inf)
    kl_threshold: float = 0.90
    field_mean: Optional[float] = None
    field_var: Optional[float] = None
    lognormal_sig: Optional[float] = None

    def get_lognormal_params(self, default_E: float) -> Tuple[float, float]:
        mean = default_E if self.field_mean is None else float(self.field_mean)
        if self.field_var is not None:
            var = float(self.field_var)
            sig = float(np.sqrt(np.log(1.0 + var / (mean * mean))))
            mu = float(np.log(mean) - 0.5 * sig * sig)
            return mu, sig
        sig = 0.25 if self.lognormal_sig is None else float(self.lognormal_sig)
        mu = float(np.log(mean) - 0.5 * sig * sig)
        return mu, sig


@dataclass
class GeometricUQConfig3D:
    """3D spatially varying uniform Heaviside threshold (eta) random field parameters."""

    enabled: bool = False
    lc: Tuple[float, float, float] = (400.0, 400.0, np.inf)
    kl_threshold: float = 0.90
    lb: float = 0.3
    ub: float = 0.8


@dataclass
class UQConfig3D:
    """Combined 3D uncertainty quantification configuration."""

    enabled: bool = False
    alpha: float = 1.0
    loading: LoadUQConfig3D = field(default_factory=LoadUQConfig3D)
    material: MaterialUQConfig3D = field(default_factory=MaterialUQConfig3D)
    geometric: GeometricUQConfig3D = field(default_factory=GeometricUQConfig3D)

    @property
    def any_active(self) -> bool:
        return bool(
            self.enabled
            and (self.loading.enabled or self.material.enabled or self.geometric.enabled)
        )


@dataclass
class NonlinearSolverConfig3D:
    """3D nonlinear Newton-Raphson load-control solver settings."""

    scheme_type: int = 2          # 1: fixed steps, 2: adaptive load steps
    num_fixed_steps: int = 10
    ini_incr: float = 0.25
    min_incr: float = 1e-3
    max_incr: float = 0.50
    iter_d: int = 5
    iter_buffer: int = 1
    incr_factor: float = 1.5
    max_iter: int = 10
    tol_cr: float = 1e-12
    tol_rforce: bool = False
    max_c_updates: int = 45
    verbose: bool = False


@dataclass
class OptimizationConfig3D:
    """3D topology optimization hyperparameters (filter, projection, continuation, symmetry, MMA)."""

    volfrac: float = 0.15
    filter_radius: float = 150.0
    filter_enabled: bool = True
    filter_type: str = "hat"
    filter_include_solid: bool = False
    # Continuation
    continuation_enabled: bool = True
    lp_conti: int = 15
    pE_ini: float = 1.8
    del_pE: float = 0.1
    pL_ini: float = 4.8
    del_pL: float = 0.1
    # Heaviside projection
    projection_enabled: bool = True
    # If True, delay Heaviside projection until SIMP continuation completes (beta=0 during
    # continuation, then steps beta_ini -> beta_final). Automatically forced False whenever
    # geometric uncertainty is enabled, since the cutoff threshold eta models geometric UQ.
    projection_after_continuation: bool = False
    eta: float = 0.5
    beta_ini: float = 1.0
    del_beta: float = 0.1
    lp_proj: int = 15
    beta_final: float = 4.0
    # 3D symmetry: 0=none, 1=X, 2=Y, 3=Z, 12=XY, 13=XZ, 23=YZ, 123=XYZ, 1234=XYZ+XY-diag
    symmetry_enabled: bool = True
    symmetry_type: int = 123
    # MMA
    max_loop: int = 500
    mma_move: float = 0.10
    mma_c: float = 1000.0
    tol_x: float = 1e-15
    tol_f: float = 1e-15
    # Output
    save_interval: int = 5
    solid_elements: Optional[Sequence[int]] = None


@dataclass
class ProblemConfig3D:
    """Complete 3D robust topology optimization specification."""

    name: str = "rto3d_problem"
    material: MaterialConfig3D = field(default_factory=MaterialConfig3D)
    element: ElementConfig3D = field(default_factory=ElementConfig3D)
    uq: UQConfig3D = field(default_factory=UQConfig3D)
    solver: NonlinearSolverConfig3D = field(default_factory=NonlinearSolverConfig3D)
    opt: OptimizationConfig3D = field(default_factory=OptimizationConfig3D)

    def to_json(self) -> str:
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
