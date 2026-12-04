"""Model Property Card — 3D Pinned Column (Deterministic Topology Optimization).

Mirrors the MATLAB ``model_property_cards.m`` convention: all user-defined paths,
non-design geometry, hyperelastic material & LEI parameters, nonlinear Newton-Raphson
controls, and MMA/filter/projection/symmetry settings are collected in one readable file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple
import numpy as np

from rto3d.config import (
    ElementConfig3D,
    MaterialConfig3D,
    NonlinearSolverConfig3D,
    OptimizationConfig3D,
    ProblemConfig3D,
    UQConfig3D,
)
from rto3d.mesh import FEMesh3D, parse_feap_mesh_3d


# ==============================================================================
# FILE PATHS & CASE IDENTIFIER
# ==============================================================================

EXAMPLE_DIR = Path(__file__).resolve().parents[1]              # Root directory of pinned_column_3d example
MESH_DIR = EXAMPLE_DIR / "mesh"                                # Folder containing FEAP .txt meshes
RESULTS_DIR = EXAMPLE_DIR / "results" / "coarse_python_det"    # Output directory for .h5/.xmf/.log files
ANIM_DIR = EXAMPLE_DIR.parents[1] / "docs" / "animations"      # Output directory for summary PNGs and GIFs

MESH_FILE = MESH_DIR / "pinned_column_3d_10x10x30.txt"         # Default 10x10x30 coarse H8 mesh (3,000 elems)
CASE_NAME = "pinned_column_3d_det_coarse"                      # Prefix used in console logs & HDF5 metadata


# ==============================================================================
# NON-DESIGN SOLID END-CAP GEOMETRY
# ==============================================================================

# Solid non-design end caps (240 x 240 x 120 mm centered on bottom z=0 and top z=Lz faces)
# Pinned to x_phys = 1.0 to distribute point support reactions and compressive pad loads cleanly.
SOLID_HALF_WIDTH = 120.0   # Half-width in X and Y [mm] around column centerline (full pad = 240 x 240 mm)
SOLID_HEIGHT = 120.0       # Vertical thickness in Z [mm] from bottom face (z=0) and top face (z=Lz)


# ==============================================================================
# HYPERELASTIC MATERIAL, SIMP & LINEAR ENERGY INTERPOLATION (LEI)
# ==============================================================================

MATERIAL = MaterialConfig3D(
    E=3.0,                 # Nominal Young's modulus [MPa] (soft elastomer / rubber-like column; typical: 1–10 MPa)
    nu=0.4,                # Poisson's ratio [-] (valid: 0.0 <= nu < 0.5; 0.4 models near-incompressible elastomer)
    E_min_ratio=1e-6,      # Void stiffness ratio E_min / E [-] (typical: 1e-6 to 1e-9; prevents singular K_T)
    p_simp=4.0,            # Final SIMP penalization exponent pE for nonlinear hyperelastic energy [-] (typical: 3.0–5.0)
    p_simpL=7.0,           # Final SIMP penalization exponent pL for linear LEI energy [-] (typically p_simp + 3.0)
    dminL=1e-6,            # Minimum stiffness ratio for linear energy term [-] (typical: 1e-6)
    interp_flag=True,      # True: enable Linear Energy Interpolation (LEI) to prevent void mesh inversion | False: pure nonlinear
    c0=0.10,               # Initial LEI Heaviside transition cutoff c in gamma(rho) [-] (typical: 0.05–0.20)
    dc=0.02,               # Adaptive increment added to c when nonlinear FEA fails [-] (typical: 0.01–0.05)
    beta0=120.0,           # Sharpness slope beta_0 in LEI interpolation gamma(rho) [-] (typical: 80–200)
    tolj_gauss=0.005,      # Minimum acceptable Jacobian det(F) at Gauss points [-] (det(F) <= tolj triggers cutback/c-update)
)


# ==============================================================================
# FINITE ELEMENT INTEGRATION & UNCERTAINTY QUANTIFICATION (OFF)
# ==============================================================================

ELEMENT = ElementConfig3D(
    intp=2,                # Gauss quadrature order per axis [-] (2 -> 2x2x2 = 8 Gauss points per H8 element; valid: 2 or 3)
)

UQ = UQConfig3D(
    enabled=False,         # False: deterministic end-compliance optimization (f0 = F_ext^T u) | True: robust E[f] + alpha*Std[f]
)


# ==============================================================================
# NONLINEAR NEWTON-RAPHSON LOAD-CONTROL SOLVER SETTINGS
# ==============================================================================

SOLVER = NonlinearSolverConfig3D(
    scheme_type=2,         # Load-stepping mode: 1 -> fixed uniform steps | 2 -> adaptive variable load steps (recommended)
    ini_incr=0.25,         # Initial adaptive load factor increment dLambda in (0, 1] [-] (typical: 0.1–0.5)
    min_incr=1e-3,         # Minimum allowed load increment before declaring failure [-] (typical: 1e-4–1e-2)
    max_incr=0.50,         # Maximum allowed load increment cap [-] (typical: 0.25–1.0)
    iter_d=5,              # Target Newton-Raphson iterations per load step for step-size control [-] (typical: 4–6)
    max_iter=10,           # Maximum Newton-Raphson iterations allowed per load step [-] (typical: 8–15)
    tol_cr=1e-12,          # Convergence tolerance on incremental energy norm |du^T R| (or ||R||_2) [-] (typical: 1e-10–1e-12)
)


# ==============================================================================
# TOPOLOGY OPTIMIZATION HYPERPARAMETERS (FILTER, CONTINUATION, PROJECTION, MMA)
# ==============================================================================

OPT = OptimizationConfig3D(
    volfrac=0.15,          # Target solid volume fraction constraint V / V_domain [-] (valid: (0, 1); 0.15 = 15% material)
    filter_radius=160.0,   # Spatial density filter radius R_min [mm] (must exceed element size dx=120 mm; ~1.33*dx here)
    filter_enabled=True,   # True: apply 3D spatial density filter H | False: unfiltered element densities
    filter_type="hat",     # Filter kernel weighting: "hat" (linear cone) | "gaussian"
    # --- SIMP continuation schedule (ramps pE and pL gradually for convexified early iterations) ---
    continuation_enabled=True,  # True: step pE_ini->p_simp and pL_ini->p_simpL | False: use final exponents from iter 1
    lp_conti=8,            # Iterations held at each SIMP continuation stage [-] (typical: 5–20)
    pE_ini=1.8,            # Starting nonlinear SIMP exponent pE [-] (typical: 1.0–2.0)
    del_pE=0.1,            # Increment in pE every lp_conti iterations [-] (typical: 0.1–0.25)
    pL_ini=4.8,            # Starting linear LEI SIMP exponent pL [-] (typically pE_ini + 3.0)
    del_pL=0.1,            # Increment in pL every lp_conti iterations [-] (typically matches del_pE)
    # --- Smooth Heaviside projection (pushes filtered gray densities toward crisp 0/1 designs) ---
    projection_enabled=True,  # True: apply tanh Heaviside projection | False: x_phys = x_filtered
    # Choice option: set True to delay Heaviside projection until SIMP continuation completes
    # (automatically forced False if geometric uncertainty uses cutoff eta).
    projection_after_continuation=False and not (UQ.enabled and UQ.geometric.enabled),
    eta=0.5,               # Heaviside projection threshold eta in (0, 1) [-] (0.5 = volume-neutral midpoint)
    beta_ini=1.0,          # Initial Heaviside sharpness parameter beta [-] (low = smooth; typical: 1.0)
    del_beta=0.1,          # Increment in beta every lp_proj iterations [-] (typical: 0.1–0.5)
    lp_proj=8,             # Iterations held at each beta continuation stage [-] (typical: 8–20)
    beta_final=4.0,        # Final Heaviside sharpness cap beta_final [-] (typical: 4.0–16.0)
    # --- 3D geometric symmetry enforcement ---
    symmetry_enabled=True, # True: reduce MMA design space by exact 3D symmetry | False: full unsymmetric design
    symmetry_type=1234,    # Symmetry code: 0=none | 1=X | 2=Y | 3=Z | 12=XY | 13=XZ | 23=YZ | 123=XYZ | 1234=XYZ+XY-diag (D4h)
    # --- MMA optimizer & snapshot archiving ---
    max_loop=280,          # Maximum number of outer MMA optimization iterations [-]
    mma_move=0.12,         # MMA per-iteration move limit on design variables [-] (typical: 0.05–0.20)
    mma_c=1000.0,          # MMA constraint penalty parameter c_i [-] (typical: 1000.0)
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
    """Load the 3D FEAP mesh and assemble the complete deterministic ``ProblemConfig3D``."""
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
