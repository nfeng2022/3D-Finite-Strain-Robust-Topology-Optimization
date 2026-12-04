"""Model Property Card — 3D Pinned Column (Robust Topology Optimization, Material UQ)."""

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

EXAMPLE_DIR = Path(__file__).resolve().parents[1]
MESH_DIR = EXAMPLE_DIR / "mesh"
RESULTS_DIR = EXAMPLE_DIR / "results" / "coarse_python_robust"
ANIM_DIR = EXAMPLE_DIR.parents[1] / "docs" / "animations"

MESH_FILE = MESH_DIR / "pinned_column_3d_10x10x30.txt"
CASE_NAME = "pinned_column_3d_robust_coarse"

SOLID_HALF_WIDTH = 120.0
SOLID_HEIGHT = 120.0

MATERIAL = MaterialConfig3D(
    E=3.0,
    nu=0.4,
    E_min_ratio=1e-6,
    p_simp=4.0,
    p_simpL=7.0,
    dminL=1e-6,
    interp_flag=True,
    c0=0.10,
    dc=0.02,
    beta0=120.0,
    tolj_gauss=0.005,
)

ELEMENT = ElementConfig3D(intp=2)

# 3D Material Random Field: Lognormal(3.0, 0.5625), lc = (400, 400, inf) -> 6 KL modes (>92% spectrum)
UQ = UQConfig3D(
    enabled=True,
    alpha=1.0,
    material=MaterialUQConfig3D(
        enabled=True,
        lc=(400.0, 400.0, np.inf),
        field_mean=3.0,
        field_var=0.5625,
    ),
)

SOLVER = NonlinearSolverConfig3D(
    scheme_type=2,
    ini_incr=0.25,
    min_incr=1e-3,
    max_incr=0.50,
    iter_d=5,
    max_iter=10,
    tol_cr=1e-12,
)

OPT = OptimizationConfig3D(
    volfrac=0.15,
    filter_radius=160.0,
    filter_enabled=True,
    filter_type="hat",
    continuation_enabled=True,
    lp_conti=8,
    pE_ini=1.8,
    del_pE=0.1,
    pL_ini=4.8,
    del_pL=0.1,
    projection_enabled=True,
    # Choice option: set True to delay Heaviside projection until SIMP continuation completes
    # (automatically forced False when geometric uncertainty is enabled, since eta models geo UQ).
    projection_after_continuation=False and not (UQ.enabled and UQ.geometric.enabled),
    eta=0.5,
    beta_ini=1.0,
    del_beta=0.1,
    lp_proj=8,
    beta_final=4.0,
    symmetry_enabled=True,
    symmetry_type=1234,
    max_loop=280,
    mma_move=0.10,
    mma_c=1000.0,
    save_interval=5,
)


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
