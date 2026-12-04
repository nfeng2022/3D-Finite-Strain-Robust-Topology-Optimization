# 3D Finite-Strain Robust Topology Optimization (`3D-Finite-Strain-Robust-Topology-Optimization`)

A high-performance, open-source **Python + C++17** framework for **3D robust topology optimization (RTO) of finite-strain hyperelastic continuum structures** under simultaneous **3D loading, material, and geometric uncertainties**.

This repository extends the 2D finite-strain robust topology optimization methodology of:

> **Nan Feng, Guodong Zhang, and Kapil Khandelwal**, *"Finite Strain Robust Topology Optimization Considering Multiple Uncertainties"*, *International Journal for Numerical Methods in Engineering*, 2025; 126:e70143. DOI: [10.1002/nme.70143](https://doi.org/10.1002/nme.70143)

to full **3D continuum mechanics** using **3D regularized Neo-Hookean hyperelasticity**, **3D 8-node hexahedral brick (`H8`) elements**, exact $O(1)$ directional contractions of the 6th- and 8th-order elasticity tensors ($\mathbb{A}_6, \mathbb{A}_8$), **3D Kronecker Karhunen-Loève (KL) random fields**, and a **dual Python / C++17 architecture**:
- **Python (`python/rto3d/`)**: Numba-parallelized implementation for rapid prototyping, coarse-mesh testing, finite-difference sensitivity verification, and Monte Carlo validation.
- **C++17 (`cpp/`)**: Multi-threaded high-performance production engine featuring **two solvers**:
  - **Direct (`solver_type = direct`)**: One-time **MeTiS Nested Dissection** symbolic ordering + supernodal BLAS3 **Cholesky** with deterministic `SparseOrderAMD` pivoted $\mathbf{L}\mathbf{D}\mathbf{L}^\top$ fallback (Apple Accelerate on macOS; Eigen3 on Linux/Windows) — **~20–38× faster** than Python on coarse meshes with **11-digit bit-for-bit agreement**, and solves the **`240 × 16 × 24` curved 3D shallow arch (92,160 H8 elements, 307,275 DOFs, $m = 16$ UQ modes)** in `~21 s/iter`.
  - **3D Geometric Multigrid (`solver_type = gmg`)**: Memory-lean, 8-color parallel **Element-Galerkin Geometric Multigrid** preconditioned **Batched Multi-RHS PCG** (with automatic BiCGSTAB fallback and exact coarse-level Accelerate LDLᵀ) — scaling smoothly to **`40 × 40 × 120` (192,000 H8 elements, 610,203 DOFs)** in `< 4 GB` RAM (and configurable for `60 × 60 × 180` = 2.02M DOFs on HPC workstations).

All analysis data are archived in compressed **HDF5 (`.h5`)** format alongside **ParaView XDMF 2.0 (`.xmf`)** `Hexahedron` temporal metadata for interactive 3D iso-surface thresholding, cross-section clipping, deformed-mesh warping, and animation.

---

## Table of Contents

1. [Functional Purpose & Methodology](#functional-purpose--methodology)
2. [Visualized 3D Optimization Results](#visualized-3d-optimization-results)
   - [Example 1: 3D Pinned Column Benchmark](#example-1-3d-pinned-column-benchmark)
     - [Stage 1: Coarse-Mesh Verification (`10 × 10 × 30`, 3,000 H8 Elements — Python & C++17)](#stage-1-coarse-mesh-verification-10--10--30-3000-h8-elements--python--c17)
     - [Stage 2: Refined Fine-Mesh 3D Pinned Column (`40 × 40 × 120`, 192,000 H8 Elements — C++17 GMG)](#stage-2-refined-fine-mesh-3d-pinned-column-40--40--120-192000-h8-elements--c17-gmg)
   - [Example 2: 3D Curved Shallow Arch (`240 × 16 × 24`, 92,160 H8 Elements — C++17 Direct)](#example-2-3d-curved-shallow-arch-240--16--24-92160-h8-elements--c17-direct)
   - [Benchmark & Performance Summary](#benchmark--performance-summary)
3. [Dependencies & Installation](#dependencies--installation)
4. [Repository Structure](#repository-structure)
5. [User Manual](#user-manual)
   - [Running the Coarse 3D Pinned Column (Python CLI)](#running-the-coarse-3d-pinned-column-python-cli)
   - [Running the Refined 3D Pinned Column (C++17 GMG CLI)](#running-the-refined-3d-pinned-column-c17-gmg-cli)
   - [Running the 3D Curved Shallow Arch (C++17 Direct CLI)](#running-the-3d-curved-shallow-arch-c17-direct-cli)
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
- **Exact $O(1)$ Directional $\mathbb{A}_6$ & $\mathbb{A}_8$ Tensor Contractions**: Forming dense 3D $9^3 = 729$ and $9^4 = 6{,}561$ elasticity tensors per Gauss point is computationally prohibitive in 3D. Both Python/Numba and C++17 implement closed-form $3 \times 3$ matrix directional contractions `contract_A6_3d(F, E, nu, U, V)` and `contract_A8_3d(F, E, nu, U, V, W)` that are analytically exact to machine precision ($10^{-14}$) and ~100× faster.
- **3D Mesh Distortion Stabilization (Adaptive Linear Energy Interpolation)**: Smooth Heaviside weighting $\gamma(\bar{x})$ interpolates between finite-strain Neo-Hookean energy in solid elements and linearized 3D small-strain energy in void regions, with automatic threshold adaptation (`c`-update) whenever element inversion ($\det \mathbf{F} \le J_{\mathrm{tol}}$) or Newton-Raphson divergence occurs.
- **3D Multi-Source Uncertainty Representation**:
  - *3D Loading uncertainty*: Multivariate Gaussian nodal force vector ($\boldsymbol{\mu}_F \in \mathbb{R}^3, \boldsymbol{\Sigma}_F$).
  - *3D Material uncertainty*: Spatially varying 3D lognormal Young's modulus random field discretized via exact 3D Kronecker Karhunen-Loève (KL) expansion of a separable 3D Gaussian covariance kernel with correlation lengths $(l_{cx}, l_{cy}, l_{cz})$.
  - *3D Geometric uncertainty*: Spatially varying 3D uniform projection-threshold random field $\bar{\eta}(\mathbf{x}) \sim \mathcal{U}[\eta_{\mathrm{lb}}, \eta_{\mathrm{ub}}]$ capturing 3D erosion/dilation manufacturing imperfections via 3D Kronecker KL expansion.
- **Second-Order Perturbation UQ & Exact Coupled Adjoint Sensitivity**: Computes $\mathbb{E}[f_0]$, $\mathrm{Std}[f_0]$, and the analytical gradient $\mathrm{d}\mathcal{F}_0/\mathrm{d}\mathbf{x}$ of $\mathcal{F}_0 = \mathbb{E}[f_0] + \alpha\,\mathrm{Std}[f_0]$ (verified against central finite differences to $< 10^{-6}$ relative error in both Python and C++17).
- **3D Filtering, Projection, Symmetry & MMA**: $O(N)$ 3D spatial-hash / KD-tree conic density filter, smooth Heaviside projection with $(p_E, p_L, \beta)$ continuation and configurable sequential activation (`projection_after_continuation`, automatically overridden to `False` whenever geometric uncertainty is active so the cutoff $\eta$ remains active from iteration 1), all 9 exact 3D symmetry operators (`0, 1, 2, 3, 12, 13, 23, 123, 1234` including full $D_{4h}$ octant + $X \leftrightarrow Y$ swap), and Svanberg's **MMA** optimizer.
- **Scalable High-Performance C++17 Solvers**:
  - *Direct Sparse Solver (`sparse_solver.hpp`)*: Precomputed lower-triangular CSC with $O(1)$ element scatter map, MeTiS Nested Dissection ordering, supernodal BLAS3 Cholesky fast path, and lazy pivoted LDLᵀ fallback.
  - *3D Element-Galerkin Multigrid (`multigrid_solver.hpp`, `gmg_engine.hpp`)*: Persistent `std::thread` pool, race-free 8-color element-by-element matvec (zero global CSR assembly), exact element-wise Galerkin coarsening $\mathbf{K}_H = \sum_c (\mathbf{p}_c \otimes \mathbf{I}_3)^\top \mathbf{K}_e (\mathbf{p}_c \otimes \mathbf{I}_3)$, symmetric $3 \times 3$ nodal block-Jacobi smoother ($\omega = 0.4$), exact coarsest-level Accelerate LDLᵀ solve, batched multi-RHS PCG with warm-starting, and automatic BiCGSTAB fallback for indefinite tangent states.

---

## Visualized 3D Optimization Results

### Example 1: 3D Pinned Column Benchmark

#### 3D Pinned Column Benchmark Setup

- **Domain**: $1200 \times 1200 \times 3600\text{ mm}$ ($X \times Y \times Z$, $Z$ vertical), $E = 3.0\text{ MPa}$, $\nu = 0.4$, $V_f = 0.15$, solid non-design end caps ($240 \times 240 \times 120\text{ mm}$) at bottom and top centers, full $D_{4h}$ 3D symmetry (`1234`).
- **Boundary Conditions & Load**: Bottom center pin $(u_x = u_y = u_z = 0)$ with symmetric bottom anti-twist restraints at the end-cap edges ($600 \pm 120\text{ mm}$, zero bending moment resistance), top center roller $(u_x = u_y = 0)$, and total compressive vertical load $P_z = -8{,}500\text{ N}$ ($\approx 0.98\,P_{\mathrm{cr}}$ of the solid deterministic column) distributed uniformly over the top-center $240 \times 240\text{ mm}$ load pad.
- **3D Material Uncertainty (Robust Mode)**: Spatially varying 3D lognormal modulus random field $E_0(\mathbf{x}) \sim \mathrm{Lognormal}(3.0, 0.5625)$ with correlation lengths $l_c = (400, 400, \infty)\text{ mm}$ ($m = 6$ 3D KL modes capturing $> 92.1\%$ of variance spectrum, capturing antisymmetric bending imperfections along both $X$ and $Y$ axes plus quadratic cross-sectional modes), $\alpha = 1.0$.

#### Design Problem Setup

![3D Pinned Column Design Problem Setup](docs/figures/pinned_column_3d_setup.png)

---

### Stage 1: Coarse-Mesh Verification (`10 × 10 × 30`, 3,000 H8 Elements — Python & C++17)

- **Mesh**: `pinned_column_3d_10x10x30.txt` — **3,000 H8 brick elements**, **3,751 nodes**, **11,253 DOFs**, $r = 160\text{ mm}$, $p_E: 1.8 \to 4.0$, $\beta: 1.0 \to 4.0$, 280 iterations.
- **Verification**: Executed first in Python (`rto3d`) for framework testing and debugging, then cross-verified directly against the C++17 engine — matching to **all 11 significant digits** through 260 consecutive nonlinear robust iterations while C++17 runs **20–38× faster**.
- **Observation**: Deterministic optimization produces a solid central column (`f0 = 691,194.0`, whose robust objective under material uncertainty blows up to `12,185,555` with `E = 6.46e6`, `Std = 5.73e6`), whereas robust optimization evolves a **3D four-legged hollow battened space-frame column** (`Obj = 1,348,982.5`, `E = 1,143,693.6`, `Std = 205,288.9`) — achieving a **9.0× reduction in robust compliance** and **28× reduction in compliance standard deviation**.

#### Coarse-Mesh Final 3D Topologies (Deterministic vs. Robust)

![Coarse 3D Pinned Column Final Topologies](docs/animations/pinned_column_3d_coarse_summary.png)

#### Coarse-Mesh Side-by-Side 3D Optimization Animation

![Coarse 3D Pinned Column Comparison](docs/animations/pinned_column_3d_coarse_comparison.gif)

| Coarse 3D Deterministic Evolution (`10 × 10 × 30`, Python) | Coarse 3D Robust Evolution (`10 × 10 × 30`, Python, Material UQ) |
| :---: | :---: |
| ![Coarse 3D Det](docs/animations/pinned_column_3d_coarse_det.gif) | ![Coarse 3D Robust](docs/animations/pinned_column_3d_coarse_robust.gif) |

---

### Stage 2: Refined Fine-Mesh 3D Pinned Column (`40 × 40 × 120`, 192,000 H8 Elements — C++17 GMG)

- **Mesh**: `40 × 40 × 120` structured 3D H8 grid (`30 mm` element size, **64× more elements than coarse**, **8× finer than `20 × 20 × 60`**) — **192,000 H8 brick elements**, **203,401 nodes**, **610,203 DOFs** (`40 → 20 → 10` 3-level Element-Galerkin GMG), $r = 80\text{ mm}$, $p_E: 1.8 \to 4.0$, $\beta: 1.0 \to 6.0$, 200 iterations.
- **Observation**: Deterministic compliance minimization converges to a **solid central column** (`f0 = 1,292,910.0`, `Vol = 0.1499`). Under 3D spatially varying material uncertainty, the robust optimizer converges monotonically with **zero LEI `c`-updates** to a **crisp, sculptural 3D hollow four-arched battened diamond space-frame column** (`Obj = 1,837,214.6`, `E = 1,526,814.8`, `Std = 310,399.8`, `Vol = 0.1500`): four curved outer cardinal arches with flanged triangular cross-sections reach the outer faces of the $1200 \times 1200\text{ mm}$ design box, linked near mid-height by two clean horizontal bracing rings to maximize biaxial bending stiffness ($I_{xx} = I_{yy}$) and prevent 3D Euler buckling without explicit buckling constraints.

#### Refined Fine-Mesh Final 3D Topologies (Deterministic vs. Robust — Smooth 3D Iso-Surface Rendering)

![Fine 3D Pinned Column Final Topologies](docs/animations/pinned_column_3d_fine_summary.png)

#### Refined Fine-Mesh Side-by-Side 3D Optimization Animation

![Fine 3D Pinned Column Comparison](docs/animations/pinned_column_3d_fine_comparison.gif)

| Refined Fine 3D Deterministic Evolution (`40 × 40 × 120`, C++17 GMG) | Refined Fine 3D Robust Evolution (`40 × 40 × 120`, C++17 GMG, Material UQ) |
| :---: | :---: |
| ![Fine 3D Det](docs/animations/pinned_column_3d_fine_det.gif) | ![Fine 3D Robust](docs/animations/pinned_column_3d_fine_robust.gif) |

---

### Example 2: 3D Curved Shallow Arch (`240 × 16 × 24`, 92,160 H8 Elements — C++17 Direct)

#### 3D Curved Shallow Arch Benchmark Setup

- **Domain**: Curved 3D annular-sector shell extending the 2D shallow arch benchmark of Jansen, Lombaert & Schevenels (2015) into 3D: inner radius $R_{\mathrm{in}} = 100\text{ m}$, outer radius $R_{\mathrm{out}} = 104\text{ m}$ (radial depth $H = 4\text{ m}$), span angle $\alpha = 30^\circ$ ($\theta \in [-15^\circ, +15^\circ]$, inner chord $L_{\mathrm{in}} = 51.76\text{ m}$, outer span $L_{\mathrm{out}} = 53.83\text{ m}$, crown rise $z_{\max} = 7.41\text{ m}$), and 3D width $W = 4\text{ m}$.
- **Discretization & Material**: `240 × 16 × 24` curved structured 3D H8 mesh (**92,160 curved H8 elements**, **102,425 nodes**, **307,275 DOFs**), 3D regularized Neo-Hookean hyperelasticity with $E_0 = 200\text{ GPa}$, $\nu = 0.3$, **matched volume fraction** $V_f = 0.11$, conic filter radius $r_{\min} = 0.55\text{ m}$, bilateral $X$-$Y$ symmetry (`symmetry_type = 12`), continuation $p_E: 1.0 \to 4.0$, $p_L: 4.0 \to 7.0$, and Heaviside projection $\beta: 1.0 \to 5.0$.
- **Boundary Conditions & Load**: Full-width pinned inner-radius hinge lines ($u_x = u_y = u_z = 0$) along $\theta = \pm 15^\circ, r = R_{\mathrm{in}}, y \in [0, 4]\text{ m}$, with total downward crown load $P_z = -100\text{ MN}$ distributed uniformly across 85 outer-crown nodes ($f_z = -1.1765\text{ MN/node}$).
- **3D Multi-Source Uncertainties** (Robust Mode, $m = 16$ modes, $\alpha = 2.0$):
  - *3D Loading UQ (3 modes)*: $\boldsymbol{\mu}_F = (0, 0, -1.1765)\text{ MN}$, $\boldsymbol{\sigma}_F = (0.2941, 0.2941, 0.0588)\text{ MN}$ (25% horizontal/lateral imperfection, 5% vertical).
  - *3D Material UQ (8 KL modes)*: $E_0(\mathbf{x}) \sim \mathrm{Lognormal}(200\text{ GPa}, (70\text{ GPa})^2)$, $l_c = (17.45, 2.5, 1.5)\text{ m}$ ($85\%$ variance threshold).
  - *3D Geometric UQ (5 KL modes)*: $\bar{\eta}(\mathbf{x}) \sim \mathrm{Uniform}[0.3, 0.7]$, $l_c = (17.45, 4.0, 2.0)\text{ m}$ ($85\%$ variance threshold; `projection_after_continuation` automatically overridden to `false` so $\bar{\eta}$ remains active from iteration 1).
- **Observation**: At the exact same $11.0\%$ volume fraction and with **zero LEI `c`-updates** across both runs, deterministic optimization (`f0 = 8.10 MN·m`, 150 iters) converges to **two slender unbraced outer ribs** joined only by a hollow V-truss box beneath the crown (`1.17 m` quarter-span depth, zero mid-span lateral bracing). Under simultaneous 3D loading, material, and geometric uncertainties, the robust optimizer (`Obj = 32.94 MN·m`, `E = 19.21 MN·m`, `Std = 6.86 MN·m`, converged onto a flat plateau over 320 iters with `88.4%` binary crispness) reallocates the identical $11.0\%$ material budget into a **deep 3D open-web Warren truss space-frame arch** (`2.67 m` quarter-span depth) with a triangular 3-chord cross-section, open triangular web bays in the `X–Z` elevation, circular crown cutouts, and continuous multi-bay diagonal 3D X-bracing across the `X–Y` plan to resist asymmetric snap-through, lateral-torsional buckling, and geometric imperfections.

#### 3D Shallow Arch Design Problem Setup

![3D Shallow Arch Design Problem Setup](docs/figures/shallow_arch_3d_setup.png)

#### Final 3D Shallow Arch Topologies (Deterministic vs. Robust — Smooth 3D Iso-Surface Rendering)

![Fine 3D Shallow Arch Final Topologies](docs/animations/shallow_arch_3d_fine_summary.png)

#### Side-by-Side 3D Shallow Arch Optimization Animation

![Fine 3D Shallow Arch Comparison](docs/animations/shallow_arch_3d_fine_comparison.gif)

| 3D Shallow Arch Deterministic Evolution (`240 × 16 × 24`, C++17) | 3D Shallow Arch Robust Evolution (`240 × 16 × 24`, C++17, Multi-Source UQ) |
| :---: | :---: |
| ![Fine 3D Arch Det](docs/animations/shallow_arch_3d_fine_det.gif) | ![Fine 3D Arch Robust](docs/animations/shallow_arch_3d_fine_robust.gif) |

---

### Benchmark & Performance Summary

| Case | Mesh (`nelx × nely × nelz`) | Elements / DOFs | Engine / Solver | Mode (UQ $m$) | Iters | Final $\mathcal{F}_0$ | Mean $\mathbb{E}[f_0]$ | Std $\mathrm{Std}[f_0]$ | Vol | Avg Time / Iter |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Column Coarse Det** | `10 × 10 × 30` | `3,000` / `11,253` | Python (Numba+SuperLU) | Deterministic (`0`) | 280 | `691,194.04` | `691,194.04` | `0.00` | `0.1500` | `6.10 s` |
| **Column Coarse Det** | `10 × 10 × 30` | `3,000` / `11,253` | **C++17 (Direct MeTiS+Chol)** | Deterministic (`0`) | 280 | `691,194.04` | `691,194.04` | `0.00` | `0.1500` | **`0.22 s` (27× faster)** |
| **Column Coarse Robust** | `10 × 10 × 30` | `3,000` / `11,253` | Python (Numba+SuperLU) | Material UQ (`6`) | 280 | `1,348,982.50` | `1,143,693.61` | `205,288.89` | `0.1500` | `6.01 s` |
| **Column Coarse Robust** | `10 × 10 × 30` | `3,000` / `11,253` | **C++17 (Direct + Warm-Start)** | Material UQ (`6`) | 260 | `1,348,982.65` | `1,143,693.72` | `205,288.93` | `0.1500` | **`0.16 s` (37× faster)** |
| **Column Fine Det** | `40 × 40 × 120` | `192,000` / `610,203` | **C++17 (3-Level GMG)** | Deterministic (`0`) | 200 | `1,292,910.01` | `1,292,910.01` | `0.00` | `0.1499` | `~30 s` *(8.5 s SPD)* |
| **Column Fine Robust** | `40 × 40 × 120` | `192,000` / `610,203` | **C++17 (3-Level Batched GMG)** | Material UQ (`6`) | 200 | `1,837,214.63` | `1,526,814.80` | `310,399.83` | `0.1500` | `72.7 s` *(0 c-updates)* |
| **Shallow Arch Det** | `240 × 16 × 24` | `92,160` / `307,275` | **C++17 (Direct MeTiS+Chol)** | Deterministic (`0`) | 150 | `8.10` | `8.10` | `0.00` | `0.1100` | `23.9 s` *(0 c-updates)* |
| **Shallow Arch Robust** | `240 × 16 × 24` | `92,160` / `307,275` | **C++17 (Direct MeTiS+Chol)** | Load+Mat+Geo (`16`) | 320 | `32.94` | `19.21` | `6.86` | `0.1100` | `21.1 s` *(0 c-updates)* |

> **Python vs. C++17 Cross-Verification**: On the identical `10 × 10 × 30` robust problem, both `solver_type = direct` and `solver_type = gmg` in C++17 reproduce Python's `f0`, `E[f0]`, and `Std[f0]` to **all 11 significant digits** while running up to **37× faster**.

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
- **macOS (Apple Silicon / Intel)**: **Zero external dependencies** — compiles directly with `clang++` and Apple's native `Accelerate.framework` (MeTiS Nested Dissection + supernodal BLAS3 Cholesky / pivoted LDLᵀ + persistent `std::thread` pool):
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
│   │   └── visualization.py       # Smooth Numba iso-surface 3D raymarcher, cross-sections & animated GIFs
│   └── tests/
│       └── test_3d_framework.py   # 20 pytest verification tests (constitutive, H8, KL, FD adjoint, MC UQ, I/O)
├── cpp/
│   ├── include/rto3d/
│   │   ├── parallel.hpp           # Zero-dependency persistent std::thread pool / OpenMP parallel_for
│   │   ├── config.hpp             # 3D problem config structs & .cfg property-card parser
│   │   ├── constitutive.hpp       # 3D Neo-Hookean P, A4, exact O(1) contract_A6_3d & contract_A8_3d
│   │   ├── element.hpp            # 3D H8 2x2x2 Gauss operators & unit linear stiffness Ktl_ele
│   │   ├── mesh.hpp               # 3D FEAP parser, lower-triangular CSC builder, O(1) element scatter map
│   │   ├── sparse_solver.hpp      # MeTiS + supernodal Cholesky with lazy LDLT fallback (Accelerate/Eigen)
│   │   ├── multigrid_solver.hpp   # 3D Element-Galerkin Geometric Multigrid + Batched Multi-RHS PCG/BiCGSTAB
│   │   ├── gmg_engine.hpp         # Memory-lean 8-color 3D GMG nonlinear FEA, UQ & coupled adjoint engine
│   │   ├── random_field.hpp       # Jacobi eigensolver & 3D Kronecker KL expansion
│   │   ├── filters.hpp            # O(N) 3D spatial-hash density filter, projection & 3D symmetry operators
│   │   ├── mma.hpp                # Svanberg MMA (m=1) primal-dual interior-point solver
│   │   ├── nonlinear_solver.hpp   # 3D adaptive load-step NR solver with warm-start & LEI c-updates
│   │   ├── uq_sensitivity.hpp     # Parallel 3D deterministic & robust (UQ1/UQ2 + coupled adjoint) evaluator
│   │   ├── logger.hpp             # Real-time .log convergence logger
│   │   ├── io_xdmf.hpp            # Compact binary snapshot (.rto3d.bin) & CSV history writer
│   │   └── optimizer.hpp          # Main C++17 TopologyOptimizer3D loop (supports both direct & gmg)
│   ├── src/main.cpp               # Production C++17 CLI executable (rto3d_cli)
│   ├── tests/test_cpp_3d.cpp      # Native C++17 FD verification suite (constitutive, Det/Robust adjoint, symmetry)
│   ├── Makefile                   # Zero-dependency macOS Accelerate / Linux build
│   └── CMakeLists.txt             # Portable CMake build (Accelerate on macOS, Eigen3 on Linux/Windows)
├── examples/
│   ├── pinned_column_3d/
│   │   ├── mesh/                  # generate_meshes.py, pinned_column_3d_{10x10x30,20x20x60}.txt
│   │   ├── model_property_cards/  # det_property_card.py, robust_property_card.py
│   │   ├── python_scripts/        # run_det_coarse.py, run_robust_coarse.py
│   │   ├── cpp_configs/           # {det,robust}_{coarse_10x10x30,fine_20x20x60,fine_40x40x120,fine_60x60x180}.cfg
│   │   └── results/               # coarse_python_{det,robust}/ & fine_cpp_{det,robust}/ (.log, .xmf, .csv)
│   └── shallow_arch_3d/
│       ├── mesh/                  # generate_arch_meshes.py (generates 120x12x16 & 240x16x24 curved H8 meshes)
│       ├── cpp_configs/           # {det,robust}_arch_240x16x24_open.cfg
│       ├── render_live_arch.py    # Live optimization topology snapshot monitor
│       └── results/               # open_{det,robust}_240x16x24/ (.log, .xmf, .csv)
├── scripts/
│   ├── bin_to_h5.py               # Convert C++ .rto3d.bin archive to compressed ParaView .h5 + .xmf
│   ├── generate_setup_figure_3d.py      # Reproducible 3D pinned column setup schematic generator
│   ├── generate_shallow_arch_setup_3d.py # Reproducible 3D shallow arch setup schematic generator
│   ├── render_all_visuals.py      # Batch convert & render 3D pinned column PNGs & GIFs
│   ├── render_shallow_arch_visuals.py   # Render smooth curved 3D iso-surface shallow arch PNG & GIFs
│   └── verify_paraview_3d.py      # ParaView pvpython XDMF 2.0 Hexahedron validation script
├── docs/
│   ├── figures/                   # 3D design problem setup schematics (column & shallow arch)
│   └── animations/                # Pre-generated smooth 3D iso-surface summary figures & animated GIFs
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

---

## User Manual

### Running the Coarse 3D Pinned Column (Python CLI)

All coarse-mesh Python parameters are centralized in `examples/pinned_column_3d/model_property_cards/{det,robust}_property_card.py`:

```bash
# Regenerate coarse (10x10x30) & medium (20x20x60) FEAP meshes (pass --fine-60 for 60x60x180)
python examples/pinned_column_3d/mesh/generate_meshes.py

# Run coarse 3D deterministic & robust pinned column in Python
python examples/pinned_column_3d/python_scripts/run_det_coarse.py
python examples/pinned_column_3d/python_scripts/run_robust_coarse.py
```

### Running the Refined 3D Pinned Column (C++17 GMG CLI)

All C++17 pinned-column settings are stored in plain-text property cards under `examples/pinned_column_3d/cpp_configs/`:

```bash
# Build the C++17 engine
make -C cpp all

# Run refined 40x40x120 (192,000 H8 elements, 610,203 DOFs) deterministic & robust 3D pinned column via GMG
./cpp/build/rto3d_cli examples/pinned_column_3d/cpp_configs/det_fine_40x40x120.cfg --threads 12
./cpp/build/rto3d_cli examples/pinned_column_3d/cpp_configs/robust_fine_40x40x120.cfg --threads 12

# Convert C++ binary snapshots (.rto3d.bin) to compressed ParaView .h5 + .xmf & render smooth 3D visuals
python scripts/render_all_visuals.py
```

*(Property cards for `10x10x30`, `20x20x60`, `40x40x120`, and HPC-scale `60x60x180` are all included in `examples/pinned_column_3d/cpp_configs/`.)*

### Running the 3D Curved Shallow Arch (C++17 Direct CLI)

All C++17 shallow-arch settings are stored in `examples/shallow_arch_3d/cpp_configs/{det,robust}_arch_240x16x24_open.cfg`:

```bash
# 1. Generate the 240x16x24 curved H8 FEAP mesh (92,160 elements, 307,275 DOFs)
python examples/shallow_arch_3d/mesh/generate_arch_meshes.py

# 2. Run deterministic (150 iters) & robust (320 iters, m=16 UQ) 3D shallow arch optimizations
./cpp/build/rto3d_cli examples/shallow_arch_3d/cpp_configs/det_arch_240x16x24_open.cfg --threads 10
./cpp/build/rto3d_cli examples/shallow_arch_3d/cpp_configs/robust_arch_240x16x24_open.cfg --threads 10

# (Optional) Monitor live topology snapshots in a separate terminal during the run:
# python examples/shallow_arch_3d/render_live_arch.py

# 3. Convert C++ binary archives (.rto3d.bin) to compressed ParaView .h5 + .xmf
python scripts/bin_to_h5.py examples/shallow_arch_3d/results/open_det_240x16x24/shallow_arch_3d_open_det.rto3d.bin
python scripts/bin_to_h5.py examples/shallow_arch_3d/results/open_robust_240x16x24/shallow_arch_3d_open_robust.rto3d.bin

# 4. Render smooth curved 3D iso-surface summary PNG & optimization GIFs
python scripts/render_shallow_arch_visuals.py
```

### Monitoring Live 3D FEM & Optimization Logs (`.log`)

Both Python and C++17 flush real-time logs after every load step and optimization iteration so you can monitor quadratic Newton-Raphson convergence and optimization progress live:

```bash
# 3D Pinned Column (40x40x120 GMG)
tail -f examples/pinned_column_3d/results/fine_cpp_robust/pinned_column_3d_robust_fine.log

# 3D Curved Shallow Arch (240x16x24 Direct)
tail -f examples/shallow_arch_3d/results/open_robust_240x16x24/shallow_arch_3d_open_robust.log
```

Sample excerpt from the refined `40 × 40 × 120` (610,203 DOFs) C++17 GMG robust log:

```text
------------------------------------------------------------------------------------
OPT ITERATION    1 | pE=1.80 | pL=4.80 | beta=1.00 | c_start=0.100
  [FEM Step   1 | Load Ratio = 0.25000 | dLambda = 0.25000 | c = 0.100]
    NR Iter    Energy Norm |du.R|    Force Norm ||R||_2    Disp Incr ||du||_2
          1          2.283187e+04          5.519446e+02          4.853062e+04
          2          1.568154e+02          6.309541e+01          1.418730e+03
          3          9.088781e-02          4.503674e-01          1.765743e+02
          4          1.366022e-08          2.374528e-05          3.501962e-01
          5          6.804450e-21          6.772999e-11          7.462144e-05
    --> CONVERGED in 5 NR iters (Final Tol = 6.8045e-21)
  [OPT Summary It    1] f0=7405191.3724 (E=6206123.1537, Std=1199068.2188) | vol=0.13835 | c=0.100 (upd=0) | steps=3, NR=15 | t=89.69s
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

1. Launch **ParaView** ($\ge 5.10$) and open `examples/pinned_column_3d/results/<case>/<case_name>.xmf` or `examples/shallow_arch_3d/results/open_{det,robust}_240x16x24/shallow_arch_3d_open_{det,robust}.xmf`.
2. Choose **XDMF Reader** (XDMF 2.0) and click **Apply**.
3. **Extract 3D solid structure**: Add **Filters → Alphabetical → Threshold** on `Density` / `density` with range `[0.5, 1.0]` (or apply **Cell Data to Point Data → Contour** at `0.5` for a smooth marching-cubes iso-surface!).
4. **Inspect hollow interior**: Add **Filters → Alphabetical → Clip** along the `Y` mid-plane or `Z` mid-plane.
5. **Inspect 3D finite-strain deformation**: Add **Filters → Alphabetical → Warp By Vector** using `Displacement` / `displacement` with `Scale Factor = 1.0`.
6. **Animate evolution**: Click **Play** in the VCR toolbar to step through all saved optimization snapshots.

### Running the Verification Test Suites (Python & C++17)

```bash
# 1. Python 3D verification suite (20 tests)
pytest python/tests -v

# 2. C++17 3D verification suite (9 tests)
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

The curved 3D shallow arch geometry in Example 2 extends the 2D benchmark of:

> **M. Jansen, G. Lombaert, and M. Schevenels**, *"Robust topology optimization of structures with imperfect geometry based on geometric nonlinear analysis"*, *Computer Methods in Applied Mechanics and Engineering*, 2015; 285:452–469. DOI: [10.1016/j.cma.2014.11.028](https://doi.org/10.1016/j.cma.2014.11.028)

---

## License

This project is released under the **MIT License** — see [LICENSE](LICENSE) for details.
