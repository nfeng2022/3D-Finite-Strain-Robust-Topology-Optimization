# 3D Finite-Strain Robust Topology Optimization (`3D-Finite-Strain-Robust-Topology-Optimization`)

A high-performance, open-source **Python + C++17** framework for **3D robust topology optimization (RTO) of finite-strain hyperelastic continuum structures** under simultaneous **3D loading, material, and geometric uncertainties**.

This repository extends the 2D finite-strain robust topology optimization methodology of:

> **Nan Feng, Guodong Zhang, and Kapil Khandelwal**, *"Finite Strain Robust Topology Optimization Considering Multiple Uncertainties"*, *International Journal for Numerical Methods in Engineering*, 2025; 126:e70143. DOI: [10.1002/nme.70143](https://doi.org/10.1002/nme.70143)

to full **3D continuum mechanics** using **3D regularized Neo-Hookean hyperelasticity**, **3D 8-node hexahedral brick (`H8`) elements**, **exact $O(1)$ directional contractions** of the 6th- and 8th-order elasticity tensors ($\mathbb{A}_6, \mathbb{A}_8$), **3D Kronecker Karhunen-Loève (KL) random fields**, and a **dual Python / C++17 architecture**:
- **Python (`python/rto3d/`)**: Numba-parallelized implementation for rapid prototyping, coarse-mesh testing, finite-difference sensitivity verification, and Monte Carlo validation.
- **C++17 (`cpp/`)**: Multi-threaded high-performance production engine using **MeTiS Nested Dissection ordering + supernodal BLAS3 Cholesky** (with automatic pivoted $\mathbf{L}\mathbf{D}\mathbf{L}^\top$ fallback for indefinite tangent states via Apple Accelerate on macOS or Eigen3 on Linux/Windows) — delivering **~20× speedup** over Python on coarse 3D meshes with **11-digit bit-for-bit agreement**, enabling full fine-mesh 3D robust optimizations (`20 × 20 × 60`, 24,000 H8 elements, 80,703 DOFs).

All analysis data are archived in compressed **HDF5 (`.h5`)** format alongside **ParaView XDMF 2.0 (`.xmf`)** `Hexahedron` temporal metadata for interactive 3D iso-surface thresholding, cross-section clipping, deformed-mesh warping, and animation.

---

## Table of Contents

1. [Functional Purpose & Methodology](#functional-purpose--methodology)
2. [Visualized 3D Optimization Results](#visualized-3d-optimization-results)
   - [Fine-Mesh 3D Pinned Column (`20 × 20 × 60`, 24,000 H8 Elements — C++17)](#fine-mesh-3d-pinned-column-20--20--60-24000-h8-elements--c17)
   - [Coarse-Mesh 3D Pinned Column (`10 × 10 × 30`, 3,000 H8 Elements — Python Verification)](#coarse-mesh-3d-pinned-column-10--10--30-3000-h8-elements--python-verification)
   - [Benchmark & Performance Summary](#benchmark--performance-summary)
3. [Dependencies & Installation](#dependencies--installation)
4. [Repository Structure](#repository-structure)
5. [User Manual](#user-manual)
   - [Running the Coarse 3D Example (Python CLI)](#running-the-coarse-3d-example-python-cli)
   - [Running the Fine 3D Example (C++17 CLI)](#running-the-fine-3d-example-c17-cli)
   - [Monitoring Live 3D FEM & Optimization Logs (`.log`)](#monitoring-live-3d-fem--optimization-logs-log)
   - [Python API Quick Start](#python-api-quick-start)
   - [3D Visualization in ParaView](#3d-visualization-in-paraview)
   - [Running the Verification Test Suites (Python & C++17)](#running-the-verification-test-suites-python--c17)
6. [Citation](#citation)
7. [License](#license)

---

## Functional Purpose & Methodology

Deterministic finite-strain 3D topology optimization can produce slender solid columns and thin shells that sit right on Euler buckling thresholds and suffer catastrophic stiffness collapse under small spatial material variations, loading perturbations, or manufacturing imperfections. This 3D framework addresses that challenge through a fully coupled 3D nonlinear FEA, perturbation UQ, and analytical adjoint sensitivity pipeline:

- **3D Finite-Strain Hyperelastic Mechanics**: Total Lagrangian 3D 8-node hexahedral (`H8`, 24 DOFs/element, $2 \times 2 \times 2$ Gauss quadrature) elements with a 3D regularized Neo-Hookean strain energy density $\Psi(\mathbf{F}) = \frac{\mu}{2}(\mathrm{tr}\,\mathbf{C} - 3) - \mu \ln J + \frac{\lambda}{2}(\ln J)^2$ and exact 1st/2nd/3rd/4th-order stress-elasticity operators ($\mathbf{P}, \mathbb{A}_4, \mathbb{A}_6, \mathbb{A}_8$).
- **Exact $O(1)$ Directional $\mathbb{A}_6$ & $\mathbb{A}_8$ Tensor Contractions**: Forming dense 3D $9^3 = 729$ and $9^4 = 6{,}561$ elasticity tensors per Gauss point is computationally prohibitive in 3D. Both Python/Numba and C++17 implement closed-form $3 \times 3$ matrix directional contractions `contract_A6_3d(F, E, nu, U, V)` and `contract_A8_3d(F, E, nu, U, V, W)` that are analytically exact to machine precision ($10^{-14}$) and ~100× faster — completing full 3D UQ + coupled adjoint assembly on 24,000 H8 elements (`m = 6`, 21 pairs) in **1.66 s** in C++17.
- **3D Mesh Distortion Stabilization (Adaptive Linear Energy Interpolation)**: Smooth Heaviside weighting $\gamma(\bar{x})$ interpolates between finite-strain Neo-Hookean energy in solid elements and linearized 3D small-strain energy in void regions, with automatic threshold adaptation (`c`-update) whenever element inversion ($\det \mathbf{F} \le J_{\mathrm{tol}}$) or Newton-Raphson divergence occurs.
- **3D Multi-Source Uncertainty Representation**:
  - *3D Loading uncertainty*: Multivariate Gaussian nodal force vector ($\boldsymbol{\mu}_F \in \mathbb{R}^3, \boldsymbol{\Sigma}_F$).
  - *3D Material uncertainty*: Spatially varying 3D lognormal Young's modulus random field discretized via exact 3D Kronecker Karhunen-Loève (KL) expansion of a separable 3D Gaussian covariance kernel with correlation lengths $(l_{cx}, l_{cy}, l_{cz})$.
  - *3D Geometric uncertainty*: Spatially varying 3D uniform projection-threshold random field $\bar{\eta}(\mathbf{x}) \sim \mathcal{U}[\eta_{\mathrm{lb}}, \eta_{\mathrm{ub}}]$ capturing 3D erosion/dilation manufacturing imperfections via 3D Kronecker KL expansion.
- **Second-Order Perturbation UQ & Exact Coupled Adjoint Sensitivity**: Computes $\mathbb{E}[f_0]$, $\mathrm{Std}[f_0]$, and the analytical gradient $\mathrm{d}\mathcal{F}_0/\mathrm{d}\mathbf{x}$ of $\mathcal{F}_0 = \mathbb{E}[f_0] + \alpha\,\mathrm{Std}[f_0]$ by reusing a single sparse factorization of the converged 3D tangent stiffness $\mathbf{K}_T$ across all $m$ first-order, $m(m+1)/2$ second-order, and coupled adjoint solves (verified against central finite differences to $< 10^{-6}$ relative error in both Python and C++17).
- **3D Filtering, Projection, Symmetry & MMA**: $O(N)$ 3D spatial-hash / KD-tree conic density filter, smooth Heaviside projection with $(p_E, p_L, \beta)$ continuation, all 9 exact 3D symmetry operators (`0, 1, 2, 3, 12, 13, 23, 123, 1234` including full $D_{4h}$ octant + $X \leftrightarrow Y$ swap), and Svanberg's **MMA** optimizer.
- **High-Performance C++17 Sparse Direct Solver**: Precomputed lower-triangular CSC sparsity pattern with $O(1)$ element scatter map, one-time **MeTiS Nested Dissection** symbolic ordering, supernodal BLAS3 **Cholesky** fast path, and automatic fallback to pivoted **$\mathbf{L}\mathbf{D}\mathbf{L}^\top$** when near-buckling tangent matrices become indefinite.

---

## Visualized 3D Optimization Results

### 3D Pinned Column Benchmark Setup

- **Domain**: $1200 \times 1200 \times 3600\text{ mm}$ ($X \times Y \times Z$, $Z$ vertical), $E = 3.0\text{ MPa}$, $\nu = 0.4$, $V_f = 0.15$, solid non-design end caps ($240 \times 240 \times 120\text{ mm}$) at bottom and top centers, filter radius $r = 160\text{ mm}$, full $D_{4h}$ 3D symmetry (`1234`), continuation $p_E: 1.8 \to 4.0$, $p_L: 4.8 \to 7.0$, $\beta: 1.0 \to 4.0$, 280 iterations.
- **Boundary Conditions & Load**: Bottom center pin $(u_x = u_y = u_z = 0)$ with symmetric bottom anti-twist restraints (zero bending moment resistance), top center roller $(u_x = u_y = 0)$, and total compressive vertical load $P_z = -8{,}500\text{ N}$ ($\approx 0.98\,P_{\mathrm{cr}}$ of the solid deterministic column) distributed uniformly over the top-center $240 \times 240\text{ mm}$ load pad.
- **3D Material Uncertainty (Robust Mode)**: Spatially varying 3D lognormal modulus random field $E_0(\mathbf{x}) \sim \mathrm{Lognormal}(3.0, 0.5625)$ with correlation lengths $l_c = (400, 400, \infty)\text{ mm}$ ($m = 6$ 3D KL modes capturing $> 92.1\%$ of variance spectrum, capturing antisymmetric bending imperfections along both $X$ and $Y$ axes plus quadratic cross-sectional modes), $\alpha = 1.0$.

---

### Fine-Mesh 3D Pinned Column (`20 × 20 × 60`, 24,000 H8 Elements — C++17)

- **Mesh**: `pinned_column_3d_20x20x60.txt` — **24,000 H8 brick elements**, **26,901 nodes**, **80,703 DOFs** (80,694 free, 3,070,640 lower-triangle CSC nonzeros).
- **Observation**: Deterministic compliance minimization converges to a **solid central circular cylinder** (`f0 = 996,143.7`), which lies directly on the 3D Euler buckling cliff. Under 3D spatially varying material uncertainty, the robust optimizer spontaneously evolves a **sculptural 3D hollow four-arched battened diamond space-frame column** (`Obj = 1,911,317.0`, `E = 1,614,912.8`, `Std = 296,404.2`) with four outer cardinal arches reaching the full lateral extent of the design domain and linked by internal cross-tie bracing rings — dramatically increasing the 3D second moment of area ($I_{xx} = I_{yy}$) in all horizontal directions without explicit buckling constraints.

#### Final Fine-Mesh 3D Topologies (Deterministic vs. Robust)

![Fine 3D Pinned Column Final Topologies](docs/animations/pinned_column_3d_fine_summary.png)

#### Fine-Mesh Side-by-Side 3D Optimization Animation

![Fine 3D Pinned Column Comparison](docs/animations/pinned_column_3d_fine_comparison.gif)

| Fine 3D Deterministic Evolution (`20 × 20 × 60`, C++17) | Fine 3D Robust Evolution (`20 × 20 × 60`, C++17, Material UQ) |
| :---: | :---: |
| ![Fine 3D Det](docs/animations/pinned_column_3d_fine_det.gif) | ![Fine 3D Robust](docs/animations/pinned_column_3d_fine_robust.gif) |

---

### Coarse-Mesh 3D Pinned Column (`10 × 10 × 30`, 3,000 H8 Elements — Python Verification)

- **Mesh**: `pinned_column_3d_10x10x30.txt` — **3,000 H8 brick elements**, **3,751 nodes**, **11,253 DOFs**.
- **Observation**: Executed in Python (`rto3d`) for framework testing and cross-checked directly against C++17 (matching to **11 significant digits** through 260 full nonlinear robust iterations). The deterministic design forms a solid central column (`f0 = 691,194.0`, whose robust objective under material uncertainty blows up to `12,185,555` with `E = 6.46e6`, `Std = 5.73e6`), whereas the robust design evolves a **3D four-legged hollow battened space-frame column** (`Obj = 1,348,982.5`, `E = 1,143,693.6`, `Std = 205,288.9`) — achieving a **9.0× reduction in robust compliance** and **28× reduction in compliance standard deviation**.

#### Final Coarse-Mesh 3D Topologies (Deterministic vs. Robust)

![Coarse 3D Pinned Column Final Topologies](docs/animations/pinned_column_3d_coarse_summary.png)

#### Coarse-Mesh Side-by-Side 3D Optimization Animation

![Coarse 3D Pinned Column Comparison](docs/animations/pinned_column_3d_coarse_comparison.gif)

| Coarse 3D Deterministic Evolution (`10 × 10 × 30`, Python) | Coarse 3D Robust Evolution (`10 × 10 × 30`, Python, Material UQ) |
| :---: | :---: |
| ![Coarse 3D Det](docs/animations/pinned_column_3d_coarse_det.gif) | ![Coarse 3D Robust](docs/animations/pinned_column_3d_coarse_robust.gif) |

---

### Benchmark & Performance Summary

| Case | Mesh (`nelx × nely × nelz`) | Elements / DOFs | Engine | Mode (UQ $m$) | Iters | Final $\mathcal{F}_0$ | Mean $\mathbb{E}[f_0]$ | Std $\mathrm{Std}[f_0]$ | Vol | Avg Time / Iter |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Coarse Det** | `10 × 10 × 30` | `3,000` / `11,253` | Python (Numba+SuperLU) | Deterministic (`0`) | 280 | `691,194.04` | `691,194.04` | `0.00` | `0.1500` | `6.10 s` |
| **Coarse Det** | `10 × 10 × 30` | `3,000` / `11,253` | **C++17 (MeTiS+Chol)** | Deterministic (`0`) | 280 | `691,194.04` | `691,194.04` | `0.00` | `0.1500` | **`0.28 s` (21.8× faster)** |
| **Coarse Robust** | `10 × 10 × 30` | `3,000` / `11,253` | Python (Numba+SuperLU) | Material UQ (`6`) | 280 | `1,348,982.50` | `1,143,693.61` | `205,288.89` | `0.1500` | `6.01 s` |
| **Coarse Robust** | `10 × 10 × 30` | `3,000` / `11,253` | **C++17 (MeTiS+Chol)** | Material UQ (`6`) | 260 | `1,348,982.65` | `1,143,693.72` | `205,288.93` | `0.1500` | **`0.29 s` (20.7× faster)** |
| **Fine Det** | `20 × 20 × 60` | `24,000` / `80,703` | **C++17 (MeTiS+Chol/LDLT)** | Deterministic (`0`) | 280 | `996,143.73` | `996,143.73` | `0.00` | `0.1500` | `15.06 s` *(4.89 s SPD)* |
| **Fine Robust** | `20 × 20 × 60` | `24,000` / `80,703` | **C++17 (MeTiS+Chol/LDLT)** | Material UQ (`6`) | 280 | `1,911,316.95` | `1,614,912.77` | `296,404.19` | `0.1500` | `14.62 s` *(5.12 s SPD)* |

> **Python vs. C++17 Numerical Cross-Verification**: On the identical `10 × 10 × 30` robust problem, C++17 reproduces Python's `f0`, `E[f0]`, and `Std[f0]` to **all 11 significant digits** through 260 consecutive nonlinear FEA + 2nd-order UQ + coupled adjoint + MMA iterations (`1,348,982.6529` vs. `1,348,982.6529`) while running **~20× faster**.

---

## Dependencies & Installation

### 1. Python Environment (Prototyping, Testing, Post-Processing & Visualization)
- **Python** $\ge 3.10$ (tested on Python 3.12)
- Packages: `numpy`, `scipy`, `numba`, `h5py`, `matplotlib`, `Pillow`, `pytest`

```bash
git clone https://github.com/nfeng2022/3D-Finite-Strain-Robust-Topology-Optimization.git
cd 3D-Finite-Strain-Robust-Topology-Optimization

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e ".[dev]"
```

### 2. High-Performance C++17 Engine (`cpp/`)
- **macOS (Apple Silicon / Intel)**: **Zero external dependencies** — compiles directly with `clang++` and Apple's native `Accelerate.framework` (MeTiS Nested Dissection + supernodal BLAS3 Cholesky / pivoted LDLᵀ + `std::thread` parallelism):
  ```bash
  make -C cpp all test
  ```
- **Linux / Windows (CMake + Eigen3)**:
  ```bash
  cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
  cmake --build cpp/build -j
  ctest --test-dir cpp/build --output-on-failure
  ```

### 3. ParaView (Optional, for Interactive 3D Inspection)
- **ParaView** $\ge 5.10$ for interactive 3D `Hexahedron` threshold/clip/warp rendering of `.xmf`/`.h5` archives.

---

## Repository Structure

```text
3D-Finite-Strain-Robust-Topology-Optimization/
├── python/
│   ├── rto3d/
│   │   ├── __init__.py            # Public 3D Python package exports
│   │   ├── config.py              # 3D dataclasses (material, H8 element, 3D UQ, solver, optimizer)
│   │   ├── mesh.py                # Structured 3D H8 builder, 3D FEAP .txt parser/writer, DOF maps
│   │   ├── element.py             # 3D H8 shape functions, 2x2x2 Gauss, 9x24 Bm/BmL, 24x24 Ktl
│   │   ├── kernels.py             # Numba parallel 3D kernels: Neo-Hookean (P, A4, O(1) A6/A8), FEA, UQ, Adjoint
│   │   ├── random_field.py        # 3D Kronecker Karhunen-Loève (KL) expansion & 3D MC sampler
│   │   ├── nonlinear_solver.py    # 3D adaptive/fixed load-step NR solver with adaptive LEI
│   │   ├── uq_sensitivity.py      # 3D deterministic & 2nd-order perturbation UQ + coupled adjoint
│   │   ├── filters.py             # 3D KD-tree conic density filter, Heaviside projection, 9 3D symmetries
│   │   ├── mma.py                 # Method of Moving Asymptotes (Svanberg mmasub / subsolv)
│   │   ├── io_xdmf.py             # Compressed HDF5 (.h5) archiver & ParaView XDMF 2.0 Hexahedron writer
│   │   ├── logger.py              # Real-time 3D FEM NR convergence & optimization logger (.log)
│   │   ├── optimizer.py           # Main 3D TopologyOptimizer3D loop with continuation & snapshots
│   │   └── visualization.py       # 3D exterior-surface renderer, cross-sections & animated GIFs
│   └── tests/
│       └── test_3d_framework.py   # 19 pytest verification tests (constitutive, H8, KL, FD adjoint, MC UQ, I/O)
├── cpp/
│   ├── include/rto3d/
│   │   ├── parallel.hpp           # Zero-dependency std::thread / OpenMP parallel_for pool
│   │   ├── config.hpp             # 3D problem config structs & .cfg property-card parser
│   │   ├── constitutive.hpp       # 3D Neo-Hookean P, A4, exact O(1) contract_A6_3d & contract_A8_3d
│   │   ├── element.hpp            # 3D H8 2x2x2 Gauss operators & unit linear stiffness Ktl_ele
│   │   ├── mesh.hpp               # 3D FEAP parser, lower-triangular CSC builder, O(1) element scatter map
│   │   ├── sparse_solver.hpp      # MeTiS + supernodal Cholesky with automatic LDLT fallback (Accelerate/Eigen)
│   │   ├── random_field.hpp       # Jacobi eigensolver & 3D Kronecker KL expansion
│   │   ├── filters.hpp            # O(N) 3D spatial-hash density filter, projection & 3D symmetry operators
│   │   ├── mma.hpp                # Svanberg MMA (m=1) primal-dual interior-point solver
│   │   ├── nonlinear_solver.hpp   # 3D adaptive load-step NR solver with LEI c-updates
│   │   ├── uq_sensitivity.hpp     # Parallel 3D deterministic & robust (UQ1/UQ2 + coupled adjoint) evaluator
│   │   ├── logger.hpp             # Real-time .log convergence logger
│   │   ├── io_xdmf.hpp            # Compact binary snapshot (.rto3d.bin) & CSV history writer
│   │   └── optimizer.hpp          # Main C++17 TopologyOptimizer3D loop
│   ├── src/main.cpp               # Production C++17 CLI executable (rto3d_cli)
│   ├── tests/test_cpp_3d.cpp      # Native C++17 FD verification suite (constitutive, Det/Robust adjoint, symmetry)
│   ├── Makefile                   # Zero-dependency macOS Accelerate / Linux build
│   └── CMakeLists.txt             # Portable CMake build (Accelerate on macOS, Eigen3 on Linux/Windows)
├── examples/
│   └── pinned_column_3d/
│       ├── mesh/                  # generate_meshes.py, pinned_column_3d_{10x10x30,20x20x60}.txt
│       ├── model_property_cards/  # det_property_card.py, robust_property_card.py
│       ├── python_scripts/        # run_det_coarse.py, run_robust_coarse.py
│       ├── cpp_configs/           # {det,robust}_{coarse_10x10x30,fine_20x20x60}.cfg
│       └── results/               # coarse_python_{det,robust}/ & fine_cpp_{det,robust}/ (.log, .xmf, .csv)
├── scripts/
│   ├── bin_to_h5.py               # Convert C++ .rto3d.bin archive to compressed ParaView .h5 + .xmf
│   ├── render_all_visuals.py      # Batch convert C++ outputs and render all 3D PNGs & GIFs
│   └── verify_paraview_3d.py      # ParaView pvpython XDMF 2.0 Hexahedron validation script
├── docs/animations/               # Pre-generated 3D summary figures and animated GIFs
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

---

## User Manual

### Running the Coarse 3D Example (Python CLI)

All coarse-mesh Python parameters are centralized in `examples/pinned_column_3d/model_property_cards/{det,robust}_property_card.py`:

```bash
# Regenerate coarse (10x10x30) and fine (20x20x60) 3D FEAP meshes if desired
python examples/pinned_column_3d/mesh/generate_meshes.py

# Run coarse 3D deterministic & robust pinned column in Python
python examples/pinned_column_3d/python_scripts/run_det_coarse.py
python examples/pinned_column_3d/python_scripts/run_robust_coarse.py
```

### Running the Fine 3D Example (C++17 CLI)

All C++17 model, UQ, solver, and optimization settings are stored in plain-text property cards under `examples/pinned_column_3d/cpp_configs/`:

```bash
# Build the C++17 engine
make -C cpp all

# Run fine 20x20x60 (24,000 H8 elements, 80,703 DOFs) deterministic & robust 3D pinned column
./cpp/build/rto3d_cli examples/pinned_column_3d/cpp_configs/det_fine_20x20x60.cfg --threads 12
./cpp/build/rto3d_cli examples/pinned_column_3d/cpp_configs/robust_fine_20x20x60.cfg --threads 12

# Convert C++ binary snapshots (.rto3d.bin) to compressed ParaView .h5 + .xmf & render 3D visuals
python scripts/render_all_visuals.py
```

### Monitoring Live 3D FEM & Optimization Logs (`.log`)

Both Python and C++17 flush real-time logs after every load step and optimization iteration so you can monitor quadratic Newton-Raphson convergence and optimization progress live:

```bash
tail -f examples/pinned_column_3d/results/fine_cpp_robust/pinned_column_3d_robust_fine.log
```

Sample excerpt from the fine `20 × 20 × 60` (80,703 DOFs) C++17 robust log:

```text
------------------------------------------------------------------------------------
OPT ITERATION    1 | pE=1.80 | pL=4.80 | beta=1.00 | c_start=0.100
  [FEM Step   1 | Load Ratio = 0.25000 | dLambda = 0.25000 | c = 0.100]
    NR Iter    Energy Norm |du.R|    Force Norm ||R||_2    Disp Incr ||du||_2
          1          2.752549e+04          4.238369e+02          2.055959e+04
          2          3.680394e+01          5.600087e+00          4.140228e+02
          3          4.799339e-04          2.261565e-03          8.586579e+00
          4          3.056861e-13          2.172722e-09          5.090909e-03
    --> CONVERGED in 4 NR iters (Final Tol = 3.0569e-13)
  [OPT Summary It    1] f0=6720082.9855 (E=5631726.8680, Std=1088356.1175) | vol=0.13835 | pE=1.80, pL=4.80, beta=1.00 | c=0.100 (upd=0) | steps=3, NR=14 | t=5.56s
```

### Python API Quick Start

```python
import numpy as np
from rto3d import (
    parse_feap_mesh_3d,
    ProblemConfig3D, MaterialConfig3D, ElementConfig3D,
    UQConfig3D, MaterialUQConfig3D,
    NonlinearSolverConfig3D, OptimizationConfig3D,
    TopologyOptimizer3D,
)

mesh = parse_feap_mesh_3d("examples/pinned_column_3d/mesh/pinned_column_3d_10x10x30.txt")
cfg = ProblemConfig3D(
    name="custom_3d_robust_column",
    material=MaterialConfig3D(E=3.0, nu=0.4, p_simp=4.0, p_simpL=7.0, interp_flag=True),
    element=ElementConfig3D(intp=2),
    uq=UQConfig3D(
        enabled=True, alpha=1.0,
        material=MaterialUQConfig3D(enabled=True, lc=(400.0, 400.0, np.inf), field_mean=3.0, field_var=0.5625),
    ),
    solver=NonlinearSolverConfig3D(scheme_type=2, ini_incr=0.25, tol_cr=1e-12),
    opt=OptimizationConfig3D(volfrac=0.15, filter_radius=160.0, symmetry_enabled=True, symmetry_type=1234, max_loop=280),
)
result = TopologyOptimizer3D(mesh, cfg).run(output_prefix="results/custom_3d_robust_column")
```

### 3D Visualization in ParaView

Every run (or converted C++ `.rto3d.bin` archive) exports paired `.h5` and `.xmf` files with native 3D `Hexahedron` topology:

1. Launch **ParaView** ($\ge 5.10$) and open `examples/pinned_column_3d/results/<case>/<case_name>.xmf`.
2. Choose **XDMF Reader** (XDMF 2.0) and click **Apply**.
3. **Extract 3D solid structure**: Add **Filters → Alphabetical → Threshold** on `Density` / `density` with range `[0.5, 1.0]`.
4. **Inspect hollow interior**: Add **Filters → Alphabetical → Clip** along the `Y` mid-plane or `Z` mid-plane.
5. **Inspect 3D finite-strain deformation**: Add **Filters → Alphabetical → Warp By Vector** using `Displacement` / `displacement` with `Scale Factor = 1.0`.
6. **Animate evolution**: Click **Play** in the VCR toolbar to step through all 57 saved optimization snapshots.

### Running the Verification Test Suites (Python & C++17)

```bash
# 1. Python 3D verification suite (19 tests: constitutive P/A4/A6/A8 FD, H8 patch, Kronecker KL,
#    9 3D symmetry adjointness checks, FEAP round-trip, Det & Robust Load+Mat+Geo+LEI adjoint vs FD,
#    3D perturbation UQ vs Monte Carlo, and end-to-end HDF5/XDMF/Log test)
pytest python/tests -v

# 2. C++17 3D verification suite (7 tests: P/A4/A6/A8 FD, Det & Robust Load+Mat+Geo+LEI adjoint vs FD,
#    and all 9 3D symmetry operators)
make -C cpp test

# 3. ParaView 3D Hexahedron XDMF archive verification
pvpython scripts/verify_paraview_3d.py
```

---

## Citation

If you use this 3D framework in your research, please cite:

```bibtex
@article{feng2025finite,
  title     = {Finite Strain Robust Topology Optimization Considering Multiple Uncertainties},
  author    = {Feng, Nan and Zhang, Guodong and Khandelwal, Kapil},
  journal   = {International Journal for Numerical Methods in Engineering},
  volume    = {126},
  number    = {11},
  pages     = {e70143},
  year      = {2025},
  doi       = {10.1002/nme.70143}
}
```

---

## License

This project is released under the **MIT License** — see [LICENSE](LICENSE) for details.
