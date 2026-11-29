"""3D conic density filter, smooth Heaviside projection, and 3D symmetry operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree


def build_density_filter_3d(
    centroids: np.ndarray,
    radius: float,
    filter_type: str = "hat",
    active_elements: Optional[np.ndarray] = None,
) -> sparse.csr_matrix:
    """Build sparse 3D row-normalized conic density filter matrix H (nele, nele)."""
    nele = centroids.shape[0]
    if radius <= 0.0:
        return sparse.eye(nele, format="csr", dtype=np.float64)

    if active_elements is not None:
        active = np.asarray(active_elements, dtype=np.int32)
        active_mask = np.zeros(nele, dtype=bool)
        active_mask[active] = True
    else:
        active = np.arange(nele, dtype=np.int32)
        active_mask = np.ones(nele, dtype=bool)

    tree = cKDTree(centroids[active])
    pairs = tree.query_ball_tree(tree, r=radius)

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


def heaviside_project(
    x_filt: np.ndarray, beta: float, eta: float = 0.5
) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth Heaviside projection and its elementwise derivative drho/dx_filt."""
    if beta <= 0.0:
        return x_filt.copy(), np.ones_like(x_filt)
    t_eta = np.tanh(beta * eta)
    t_1_eta = np.tanh(beta * (1.0 - eta))
    denom = t_eta + t_1_eta
    t_diff = np.tanh(beta * (x_filt - eta))
    x_proj = (t_eta + t_diff) / denom
    dx_proj = (1.0 - t_diff * t_diff) * (beta / denom)
    return x_proj, dx_proj


@dataclass
class SymmetryOperator3D:
    """Exact 3D geometric symmetry mapping on a structured (nelx, nely, nelz) brick mesh.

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

    symm_type: int
    nelx: int
    nely: int
    nelz: int
    nele: int
    n_reduced: int
    elem_to_group: np.ndarray   # (nele,) int32 in [0, n_reduced)
    group_sizes: np.ndarray     # (n_reduced,) float64
    rep_indices: np.ndarray     # (n_reduced,) int32

    @classmethod
    def create(cls, nelx: int, nely: int, nelz: int, symm_type: int) -> "SymmetryOperator3D":
        nele = nelx * nely * nelz
        if symm_type == 0:
            idx = np.arange(nele, dtype=np.int32)
            return cls(0, nelx, nely, nelz, nele, nele, idx, np.ones(nele), idx)

        if symm_type == 1234 and nelx != nely:
            raise ValueError(f"symm_type=1234 requires nelx == nely, got {nelx} vs {nely}")

        mirror_x = symm_type in (1, 12, 13, 123, 1234)
        mirror_y = symm_type in (2, 12, 23, 123, 1234)
        mirror_z = symm_type in (3, 13, 23, 123, 1234)
        swap_xy = symm_type == 1234

        if not (mirror_x or mirror_y or mirror_z or swap_xy):
            raise ValueError(f"Unsupported 3D symm_type={symm_type}")

        # Map each (ix, iy, iz) to its canonical representative key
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
        return self.backward_vars(self.forward_vars(x_full))
