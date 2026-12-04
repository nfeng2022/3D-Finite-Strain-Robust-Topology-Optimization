"""Model Property Card — 3D Pinned Column (Robust Topology Optimization, Material UQ).

Mirrors ``det_property_card.py`` with spatially varying lognormal Young's modulus
uncertainty enabled via Karhunen-Loeve expansion (``MaterialUQConfig3D``), optimizing
the robust risk-averse compliance objective ``J = E[f0] + alpha * Std[f0]``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple
import numpy as np

from rto3d.config import (
    ElementConfig3D,
    MaterialConfig3D,
    MaterialUQConfig3D,
    NonlinearSolverConfig3D,
    OptimizationConfig3D,
    ProblemConfig3D,
    UQConfig3D,
)
from rto3d.mesh import FEMesh3D, parse_feap_mesh_3d


# ==============================================================================
# FILE PATHS & CASE IDENTIFIER
# ==============================================================================

EXAMPLE_DIR = Path(__file__).resolve().parents[1]                 # Root directory of pinned_column_3d example
MESH_DIR = EXAMPLE_DIR / "mesh"                                   # Folder containing FEAP .txt meshes
RESULTS_DIR = EXAMPLE_DIR / "results" / "coarse_python_robust"    # Output directory for .h5/.xmf/.log files
ANIM_DIR = EXAMPLE_DIR.parents[1] / "docs" / "animations"         # Output directory for summary PNGs and GIFs

MESH_FILE = MESH_DIR / "pinned_column_3d_10x10x30.txt"            # Default 10x10x30 coarse H8 mesh (3,000 elems)
CASE_NAME = "pinned_column_3d_robust_coarse"                      # Prefix used in console logs & HDF5 metadata


# ==============================================================================
# NON-DESIGN SOLID END-CAP GEOMETRY
# ==============================================================================

# Solid non-design end caps (240 x 240 x 120 mm centered on bottom z=0 and top z=Lz faces)
SOLID_HALF_WIDTH = 120.0   # Half-width in X and Y [mm] around column centerline (full pad = 240 x 240 mm)
SOLID_HEIGHT = 120.0       # Vertical thickness in Z [mm] from bottom face (z=0) and top face (z=Lz)


# ==============================================================================
# HYPERELASTIC MATERIAL, SIMP & LINEAR ENERGY INTERPOLATION (LEI)
# ==============================================================================

MATERIAL = MaterialConfig3D(
    E=3.0,                 # Nominal Young's modulus [MPa] (also default mean for MaterialUQ if field_mean=None)
    nu=0.4,                # Poisson's ratio [-] (valid: 0.0 <= nu < 0.5)
    E_min_ratio=1e-6,      # Void stiffness ratio E_min / E [-] (typical: 1e-6 to 1e-9)
    p_simp=4.0,            # Final SIMP penalization exponent pE for nonlinear hyperelastic energy [-]
    p_simpL=7.0,           # Final SIMP penalization exponent pL for linear LEI energy [-] (typically p_simp + 3.0)
    dminL=1e-6,            # Minimum stiffness ratio for linear energy term [-]
    interp_flag=True,      # True: enable Linear Energy Interpolation (LEI) to prevent void mesh inversion | False: off
    c0=0.10,               # Initial LEI Heaviside transition cutoff c in gamma(rho) [-] (typical: 0.05–0.20)
    dc=0.02,               # Adaptive increment added to c on nonlinear FEA failure [-] (typical: 0.01–0.05)
    beta0=120.0,           # Sharpness slope beta_0 in LEI interpolation gamma(rho) [-] (typical: 80–200)
    tolj_gauss=0.005,      # Minimum acceptable Jacobian det(F) at Gauss points [-]
)


# ==============================================================================
# FINITE ELEMENT INTEGRATION & 3D MATERIAL UNCERTAINTY QUANTIFICATION (KL)
# ==============================================================================

ELEMENT = ElementConfig3D(
    intp=2,                # Gauss quadrature order per axis [-] (2 -> 2x2x2 = 8 Gauss points per H8 element)
)

# 3D Material Random Field: Lognormal(mean=3.0 MPa, var=0.5625 MPa^2 => CoV = 25%),
# correlation length lc = (400, 400, inf) mm -> constant along column height Z, varying in X-Y -> 6 KL modes (>92% spectrum)
UQ = UQConfig3D(
    enabled=True,          # True: activate robust 2nd-order perturbation UQ & coupled adjoints | False: deterministic
    alpha=1.0,             # Risk-aversion weight alpha >= 0 in objective J = E[f0] + alpha * Std[f0] [-] (typical: 0.5–3.0)
    material=MaterialUQConfig3D(
        enabled=True,                 # True: model Young's modulus E(x) as a spatially correlated lognormal random field
        lc=(400.0, 400.0, np.inf),    # Exponential correlation lengths (lc_x, lc_y, lc_z) [mm]; inf = uniform along that axis
        field_mean=3.0,               # Target mean E[E(x)] of physical lognormal field [MPa]
        field_var=0.5625,             # Target variance Var[E(x)] [MPa^2] (std = 0.75 MPa -> CoV = 25%)
    ),
)


# ==============================================================================
# NONLINEAR NEWTON-RAPHSON LOAD-CONTROL SOLVER SETTINGS
# ==============================================================================

SOLVER = NonlinearSolverConfig3D(
    scheme_type=2,         # Load-stepping mode: 1 -> fixed uniform steps | 2 -> adaptive variable load steps
    ini_incr=0.25,         # Initial adaptive load factor increment dLambda in (0, 1] [-]
    min_incr=1e-3,         # Minimum allowed load increment before triggering LEI c-update [-]
    max_incr=0.50,         # Maximum allowed load increment cap [-]
    iter_d=5,              # Target Newton-Raphson iterations per step for adaptive step control [-]
    max_iter=10,           # Maximum Newton-Raphson iterations per load step [-]
    tol_cr=1e-12,          # Convergence tolerance on incremental energy norm |du^T R| [-]
)


# ==============================================================================
# TOPOLOGY OPTIMIZATION HYPERPARAMETERS (FILTER, CONTINUATION, PROJECTION, MMA)
# ==============================================================================

OPT = OptimizationConfig3D(
    volfrac=0.15,          # Target solid volume fraction constraint V / V_domain [-] (0.15 = 15% material)
    filter_radius=160.0,   # Spatial density filter radius R_min [mm] (~1.33 * dx on 10x10x30 mesh)
    filter_enabled=True,   # True: apply 3D spatial density filter H | False: unfiltered
    filter_type="hat",     # Filter kernel weighting: "hat" (linear cone) | "gaussian"
    # --- SIMP continuation schedule ---
    continuation_enabled=True,  # True: step pE_ini->p_simp and pL_ini->p_simpL | False: fixed final exponents
    lp_conti=8,            # Iterations held at each SIMP continuation stage [-]
    pE_ini=1.8,            # Starting nonlinear SIMP exponent pE [-]
    del_pE=0.1,            # Increment in pE every lp_conti iterations [-]
    pL_ini=4.8,            # Starting linear LEI SIMP exponent pL [-]
    del_pL=0.1,            # Increment in pL every lp_conti iterations [-]
    # --- Smooth Heaviside projection ---
    projection_enabled=True,  # True: apply tanh Heaviside projection | False: off
    # Choice option: set True to delay Heaviside projection until SIMP continuation completes
    # (automatically forced False when geometric uncertainty is enabled, since eta models geo UQ).
    projection_after_continuation=False and not (UQ.enabled and UQ.geometric.enabled),
    eta=0.5,               # Heaviside projection threshold eta in (0, 1) [-] (overridden by (lb+ub)/2 if geo UQ is active)
    beta_ini=1.0,          # Initial Heaviside sharpness parameter beta [-]
    del_beta=0.1,          # Increment in beta every lp_proj iterations [-]
    lp_proj=8,             # Iterations held at each beta continuation stage [-]
    beta_final=4.0,        # Final Heaviside sharpness cap beta_final [-]
    # --- 3D geometric symmetry enforcement ---
    symmetry_enabled=True, # True: enforce exact 3D symmetry on design variables and gradients | False: unsymmetric
    symmetry_type=1234,    # Symmetry code: 0=none | 1=X | 2=Y | 3=Z | 12=XY | 13=XZ | 23=YZ | 123=XYZ | 1234=XYZ+XY-diag (D4h)
    # --- MMA optimizer & snapshot archiving ---
    max_loop=280,          # Maximum number of outer MMA optimization iterations [-]
    mma_move=0.10,         # MMA per-iteration move limit [-] (slightly tighter than det for smooth robust convergence)
    mma_c=1000.0,          # MMA constraint penalty parameter c_i [-]
    save_interval=5,       # Write full 3D HDF5/XDMF snapshot every N iterations [-]
)


# ==============================================================================
# NON-DESIGN SOLID MASK & PROBLEM BUILDER
# ==============================================================================

def get_solid_elements_3d(mesh: FEMesh3D) -> np.ndarray:
    """Return 0-based indices of elements in the top and bottom solid end caps."""
    Lx = float(mesh.coords[:, 0].max() - mesh.coords[:, 0].min())
    Ly = float(mesh.coords[:, 1].max() - mesh.coords[:, 1].min())
    Lz = float(mesh.coords[:, 2].max() - mesh.coords[:, 2].min())
    xc = mesh.centroids[:, 0]
    yc = mesh.centroids[:, 1]
    zc = mesh.centroids[:, 2]
    in_xy = (np.abs(xc - 0.5 * Lx) <= SOLID_HALF_WIDTH + 1e-6) & (
        np.abs(yc - 0.5 * Ly) <= SOLID_HALF_WIDTH + 1e-6
    )
    in_z = (zc <= SOLID_HEIGHT + 1e-6) | ((Lz - zc) <= SOLID_HEIGHT + 1e-6)
    return np.flatnonzero(in_xy & in_z).astype(np.int32)


def build_problem(
    mesh_file: Optional[Path | str] = None,
    max_loop: Optional[int] = None,
    save_interval: Optional[int] = None,
) -> Tuple[FEMesh3D, ProblemConfig3D]:
    """Load the 3D FEAP mesh and assemble the complete robust ``ProblemConfig3D``."""
    mesh = parse_feap_mesh_3d(MESH_FILE if mesh_file is None else Path(mesh_file))
    opt = OptimizationConfig3D(
        **{
            **OPT.__dict__,
            "max_loop": OPT.max_loop if max_loop is None else max_loop,
            "save_interval": OPT.save_interval if save_interval is None else save_interval,
            "solid_elements": get_solid_elements_3d(mesh),
        }
    )
    cfg = ProblemConfig3D(
        name=CASE_NAME,
        material=MATERIAL,
        element=ELEMENT,
        uq=UQ,
        solver=SOLVER,
        opt=opt,
    )
    return mesh, cfg
