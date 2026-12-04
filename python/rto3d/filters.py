"""3D conic density filter, smooth Heaviside projection, and 3D symmetry operators.

Implements the standard three-field topology optimization density pipeline:
    ``x_red`` --(SymmetryOperator3D)--> ``x_design`` --(H filter)--> ``x_filt``
              --(Heaviside projection)--> ``x_phys``
along with exact adjoint/chain-rule mappings back to reduced MMA design variables.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree


# =============================================================================
# 1. 3D Spatial Density Filter Construction
# =============================================================================

def build_density_filter_3d(
    centroids: np.ndarray,
    radius: float,
    filter_type: str = "hat",
    active_elements: Optional[np.ndarray] = None,
) -> sparse.csr_matrix:
    """Build sparse 3D row-normalized conic density filter matrix H (nele, nele).

    Applies ``x_filt = H @ x_design`` to enforce a minimum length scale and prevent
    checkerboarding. Sensitivity chain rule uses the transpose ``df/dx_design = H.T @ df/dx_filt``.

    Args:
        centroids: (nele, 3) element centroid coordinates [mm].
        radius: Filter neighborhood radius R_min [mm]; <= 0 returns identity matrix.
        filter_type: Weight kernel ("hat", "constant", or "gaussian").
        active_elements: Optional 0-based indices of active design elements; inactive
            (e.g., passive solid) elements receive identity rows so they neither blend
            into nor receive density from neighboring design elements.
    """
    nele = centroids.shape[0]
    if radius <= 0.0:
        return sparse.eye(nele, format="csr", dtype=np.float64)

    # --- Step 1: Identify active design elements vs. excluded passive elements ---
    if active_elements is not None:
        active = np.asarray(active_elements, dtype=np.int32)
        active_mask = np.zeros(nele, dtype=bool)
        active_mask[active] = True
    else:
        active = np.arange(nele, dtype=np.int32)
        active_mask = np.ones(nele, dtype=bool)

    # --- Step 2: Spatial ball query via 3D k-d tree in O(nele log nele) ---
    tree = cKDTree(centroids[active])
    pairs = tree.query_ball_tree(tree, r=radius)

    # --- Step 3: Evaluate kernel weights and normalize each row to unit sum ---
    rows = []
    cols = []
    vals = []

    for local_i, nbrs in enumerate(pairs):
        gi = active[local_i]
        ci = centroids[gi]
        g_nbrs = active[nbrs]
        dists = np.linalg.norm(centroids[g_nbrs] - ci, axis=1)
        if filter_type == "hat":
            w = np.maximum(0.0, radius - dists)
        elif filter_type == "constant":
            w = np.ones_like(dists)
        elif filter_type == "gaussian":
            w = np.exp(-0.5 * (dists / (radius / 3.0)) ** 2)
        else:
            raise ValueError(f"Unsupported filter_type={filter_type!r}")
        w_sum = float(np.sum(w))
        if w_sum > 0.0:
            w = w / w_sum
            rows.append(np.full(len(g_nbrs), gi, dtype=np.int32))
            cols.append(g_nbrs)
            vals.append(w)

    # --- Step 4: Assign identity rows to inactive (passive solid) elements ---
    inactive = np.flatnonzero(~active_mask).astype(np.int32)
    if len(inactive) > 0:
        rows.append(inactive)
        cols.append(inactive)
        vals.append(np.ones(len(inactive), dtype=np.float64))

    return sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(nele, nele),
        dtype=np.float64,
    )


# =============================================================================
# 2. Smooth Heaviside Density Projection
# =============================================================================

def heaviside_project(
    x_filt: np.ndarray, beta: float, eta: float = 0.5
) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth Heaviside projection and its elementwise derivative drho/dx_filt.

    Evaluates Wang et al. (2011) threshold projection:
        rho = (tanh(beta * eta) + tanh(beta * (x_filt - eta)))
              / (tanh(beta * eta) + tanh(beta * (1 - eta)))
    which maps filtered densities in [0, 1] smoothly toward crisp 0/1 designs
    as sharpness ``beta`` increases, while remaining exactly 0 at 0 and 1 at 1.
    """
    if beta <= 0.0:
        return x_filt.copy(), np.ones_like(x_filt)
    t_eta = np.tanh(beta * eta)
    t_1_eta = np.tanh(beta * (1.0 - eta))
    denom = t_eta + t_1_eta
    t_diff = np.tanh(beta * (x_filt - eta))
    x_proj = (t_eta + t_diff) / denom
    # Derivative: d/dx tanh(beta*(x - eta)) = beta * sech^2(...) = beta * (1 - tanh^2(...))
    dx_proj = (1.0 - t_diff * t_diff) * (beta / denom)
    return x_proj, dx_proj


# =============================================================================
# 3. 3D Structured-Mesh Geometric Symmetry Operator
# =============================================================================

@dataclass
class SymmetryOperator3D:
    """Exact 3D geometric symmetry mapping on a structured (nelx, nely, nelz) brick mesh.

    Groups symmetry-equivalent elements into orbits so MMA optimizes only ``n_reduced``
    independent design variables, guaranteeing exact symmetry and reducing problem size.

    Supported symm_type values:
        0    : None
        1    : Half symmetry across X midplane
        2    : Half symmetry across Y midplane
        3    : Half symmetry across Z midplane
        12   : Quarter symmetry across X and Y midplanes
        13   : Quarter symmetry across X and Z midplanes
        23   : Quarter symmetry across Y and Z midplanes
        123  : Eighth (octant) symmetry across X, Y, and Z midplanes
        1234 : Octant + X<->Y diagonal swap (D4h square column symmetry, requires nelx == nely)
    """

    symm_type: int              # Symmetry code in {0, 1, 2, 3, 12, 13, 23, 123, 1234}
    nelx: int                   # Mesh element count along X
    nely: int                   # Mesh element count along Y
    nelz: int                   # Mesh element count along Z
    nele: int                   # Total elements (nelx * nely * nelz)
    n_reduced: int              # Number of independent symmetry orbit groups
    elem_to_group: np.ndarray   # (nele,) int32 group index in [0, n_reduced) for each element
    group_sizes: np.ndarray     # (n_reduced,) float64 number of elements in each symmetry orbit
    rep_indices: np.ndarray     # (n_reduced,) int32 canonical representative element ID per orbit

    @classmethod
    def create(cls, nelx: int, nely: int, nelz: int, symm_type: int) -> "SymmetryOperator3D":
        """Construct orbit mapping tables for a structured (nelx, nely, nelz) mesh."""
        nele = nelx * nely * nelz
        # --- Fast path: no symmetry (identity mapping) ---
        if symm_type == 0:
            idx = np.arange(nele, dtype=np.int32)
            return cls(0, nelx, nely, nelz, nele, nele, idx, np.ones(nele), idx)

        # --- Step 1: Validate symmetry code and decode active mirror/swap planes ---
        if symm_type == 1234 and nelx != nely:
            raise ValueError(f"symm_type=1234 requires nelx == nely, got {nelx} vs {nely}")

        mirror_x = symm_type in (1, 12, 13, 123, 1234)
        mirror_y = symm_type in (2, 12, 23, 123, 1234)
        mirror_z = symm_type in (3, 13, 23, 123, 1234)
        swap_xy = symm_type == 1234

        if not (mirror_x or mirror_y or mirror_z or swap_xy):
            raise ValueError(f"Unsupported 3D symm_type={symm_type}")

        # --- Step 2: Fold every brick (ix, iy, iz) into its canonical fundamental domain ---
        key_to_group: dict[tuple[int, int, int], int] = {}
        elem_to_group = np.empty(nele, dtype=np.int32)
        reps: list[int] = []

        for iz in range(nelz):
            cz = min(iz, nelz - 1 - iz) if mirror_z else iz
            for iy in range(nely):
                cy = min(iy, nely - 1 - iy) if mirror_y else iy
                for ix in range(nelx):
                    cx = min(ix, nelx - 1 - ix) if mirror_x else ix
                    if swap_xy and cy < cx:
                        kx, ky = cy, cx
                    else:
                        kx, ky = cx, cy
                    key = (kx, ky, cz)
                    e = iz * (nelx * nely) + iy * nelx + ix
                    gid = key_to_group.get(key)
                    if gid is None:
                        gid = len(reps)
                        key_to_group[key] = gid
                        reps.append(e)
                    elem_to_group[e] = gid

        # --- Step 3: Tally orbit multiplicities and return SymmetryOperator3D ---
        n_red = len(reps)
        group_sizes = np.bincount(elem_to_group, minlength=n_red).astype(np.float64)
        return cls(
            symm_type=symm_type,
            nelx=nelx,
            nely=nely,
            nelz=nelz,
            nele=nele,
            n_reduced=n_red,
            elem_to_group=elem_to_group,
            group_sizes=group_sizes,
            rep_indices=np.asarray(reps, dtype=np.int32),
        )

    def forward_vars(self, x_full: np.ndarray) -> np.ndarray:
        """Average full design vector over symmetry orbits -> (n_reduced,)."""
        sums = np.bincount(self.elem_to_group, weights=x_full, minlength=self.n_reduced)
        return sums / self.group_sizes

    def forward_grads(self, g_full: np.ndarray) -> np.ndarray:
        """Exact adjoint of backward_vars: sum sensitivities over symmetry orbits -> (n_reduced,)."""
        return np.bincount(self.elem_to_group, weights=g_full, minlength=self.n_reduced)

    def backward_vars(self, x_red: np.ndarray) -> np.ndarray:
        """Broadcast reduced design variables back to full mesh -> (nele,)."""
        return x_red[self.elem_to_group]

    def symmetrize(self, x_full: np.ndarray) -> np.ndarray:
        """Project an arbitrary full-mesh vector onto the exact symmetric subspace."""
        return self.backward_vars(self.forward_vars(x_full))
