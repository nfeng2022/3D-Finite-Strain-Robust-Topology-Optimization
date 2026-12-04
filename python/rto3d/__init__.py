"""3D Finite-Strain Robust Topology Optimization Python Library (rto3d).

This package implements deterministic and second-order perturbation-based robust
topology optimization for 3D hyperelastic (regularized Neo-Hookean) structures
discretized with 8-node hexahedral (H8) finite elements under large deformations.

Public API layout:
    - Configuration dataclasses    : Material, element, UQ, solver, and optimizer cards
    - Mesh & H8 element utilities  : Structured brick builder, FEAP 3D I/O, shape functions
    - Filtering & symmetry         : 3D conic density filter, Heaviside projection, symmetry
    - Random field UQ              : Separable 3D Kronecker KL expansion & sampling
    - Nonlinear FEA & sensitivity  : Adaptive Newton-Raphson solver, coupled adjoint UQ
    - Optimization & I/O           : MMA driver, structured logger, HDF5/XDMF & PNG/GIF output
"""

# === Configuration Dataclasses ===
from .config import (
    ElementConfig3D,
    GeometricUQConfig3D,
    LoadUQConfig3D,
    MaterialConfig3D,
    MaterialUQConfig3D,
    NonlinearSolverConfig3D,
    OptimizationConfig3D,
    ProblemConfig3D,
    UQConfig3D,
)

# === Reference H8 Finite Element Matrices ===
from .element import ElementData3D, build_element_data_3d

# === Density Filtering, Heaviside Projection, and 3D Symmetry ===
from .filters import SymmetryOperator3D, build_density_filter_3d, heaviside_project

# === Output Writers & Iteration Logging ===
from .io_xdmf import HDF5XDMFWriter3D
from .logger import OptimizationLogger3D

# === 3D H8 Mesh Generation & FEAP I/O ===
from .mesh import FEMesh3D, build_box_mesh, parse_feap_mesh_3d, write_feap_mesh_3d

# === Nonlinear Finite-Strain FEA Solver ===
from .nonlinear_solver import FEASolution3D, solve_nonlinear_fea_3d

# === Topology Optimization Driver ===
from .optimizer import OptimizationResult3D, TopologyOptimizer3D

# === 3D Karhunen-Loeve Random Field UQ ===
from .random_field import UQData3D, kl_expansion_gaussian_kernel_3d, prepare_uq_data_3d, sample_random_fields_3d

# === Deterministic & Robust Objective / Sensitivity Evaluators ===
from .uq_sensitivity import EvaluationResult3D, evaluate_deterministic_3d, evaluate_robust_3d

# === 3D Visualization Utilities ===
from .visualization import (
    generate_3d_comparison_gif,
    generate_3d_optimization_gif,
    render_3d_summary_png,
)

# === Explicit Public Export List ===
__all__ = [
    # Configuration cards
    "ElementConfig3D",
    "GeometricUQConfig3D",
    "LoadUQConfig3D",
    "MaterialConfig3D",
    "MaterialUQConfig3D",
    "NonlinearSolverConfig3D",
    "OptimizationConfig3D",
    "ProblemConfig3D",
    "UQConfig3D",
    # H8 element reference data
    "ElementData3D",
    "build_element_data_3d",
    # Filters, projection, and symmetry
    "SymmetryOperator3D",
    "build_density_filter_3d",
    "heaviside_project",
    # Output and logging
    "HDF5XDMFWriter3D",
    "OptimizationLogger3D",
    # Mesh generation and FEAP I/O
    "FEMesh3D",
    "build_box_mesh",
    "parse_feap_mesh_3d",
    "write_feap_mesh_3d",
    # Nonlinear FEA solver
    "FEASolution3D",
    "solve_nonlinear_fea_3d",
    # Optimization driver
    "OptimizationResult3D",
    "TopologyOptimizer3D",
    # Random field UQ
    "UQData3D",
    "kl_expansion_gaussian_kernel_3d",
    "prepare_uq_data_3d",
    "sample_random_fields_3d",
    # Sensitivity evaluation
    "EvaluationResult3D",
    "evaluate_deterministic_3d",
    "evaluate_robust_3d",
    # 3D visualization
    "generate_3d_comparison_gif",
    "generate_3d_optimization_gif",
    "render_3d_summary_png",
]
