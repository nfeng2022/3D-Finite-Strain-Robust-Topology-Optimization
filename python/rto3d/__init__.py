"""3D Finite-Strain Robust Topology Optimization Python Library (rto3d)."""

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
from .element import ElementData3D, build_element_data_3d
from .filters import SymmetryOperator3D, build_density_filter_3d, heaviside_project
from .io_xdmf import HDF5XDMFWriter3D
from .logger import OptimizationLogger3D
from .mesh import FEMesh3D, build_box_mesh, parse_feap_mesh_3d, write_feap_mesh_3d
from .nonlinear_solver import FEASolution3D, solve_nonlinear_fea_3d
from .optimizer import OptimizationResult3D, TopologyOptimizer3D
from .random_field import UQData3D, kl_expansion_gaussian_kernel_3d, prepare_uq_data_3d, sample_random_fields_3d
from .uq_sensitivity import EvaluationResult3D, evaluate_deterministic_3d, evaluate_robust_3d
from .visualization import (
    generate_3d_comparison_gif,
    generate_3d_optimization_gif,
    render_3d_summary_png,
)

__all__ = [
    "ElementConfig3D",
    "GeometricUQConfig3D",
    "LoadUQConfig3D",
    "MaterialConfig3D",
    "MaterialUQConfig3D",
    "NonlinearSolverConfig3D",
    "OptimizationConfig3D",
    "ProblemConfig3D",
    "UQConfig3D",
    "ElementData3D",
    "build_element_data_3d",
    "SymmetryOperator3D",
    "build_density_filter_3d",
    "heaviside_project",
    "HDF5XDMFWriter3D",
    "OptimizationLogger3D",
    "FEMesh3D",
    "build_box_mesh",
    "parse_feap_mesh_3d",
    "write_feap_mesh_3d",
    "FEASolution3D",
    "solve_nonlinear_fea_3d",
    "OptimizationResult3D",
    "TopologyOptimizer3D",
    "UQData3D",
    "kl_expansion_gaussian_kernel_3d",
    "prepare_uq_data_3d",
    "sample_random_fields_3d",
    "EvaluationResult3D",
    "evaluate_deterministic_3d",
    "evaluate_robust_3d",
    "generate_3d_comparison_gif",
    "generate_3d_optimization_gif",
    "render_3d_summary_png",
]
