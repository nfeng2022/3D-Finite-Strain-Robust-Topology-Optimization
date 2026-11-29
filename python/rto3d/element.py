"""3D 8-node Hexahedral (H8) finite element shape functions, quadrature, and reference matrices."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np


# Standard VTK_HEXAHEDRON / FEAP H8 natural nodal coordinates
_H8_XI = np.array([-1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0], dtype=np.float64)
_H8_ETA = np.array([-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0], dtype=np.float64)
_H8_ZETA = np.array([-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)


@dataclass
class ElementData3D:
    """Precomputed 3D H8 reference element matrices."""

    lint: int               # Number of Gauss points (8 for 2x2x2)
    shp: np.ndarray         # (4, 8, lint) [dN/dx, dN/dy, dN/dz, N]
    Bm: np.ndarray          # (lint, 9, 24) 3D displacement gradient operator (col-major 3x3)
    BmL: np.ndarray         # (lint, 9, 24) 3D symmetric small-strain gradient operator
    dvol: np.ndarray        # (lint,) Jacobian * weight
    CL: np.ndarray          # (9, 9) unit-E 3D isotropic linear elasticity tensor
    Ktl_ele: np.ndarray     # (24, 24) unit-E 3D linear stiffness matrix
    vol_ele: float          # Element volume


def gauss_points_3d(intp: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Return 3D Gauss quadrature points (lint, 3) and weights (lint,)."""
    if intp == 1:
        return np.zeros((1, 3), dtype=np.float64), np.array([8.0], dtype=np.float64)
    if intp == 2:
        g = np.sqrt(1.0 / 3.0)
        pts1d = np.array([-g, g], dtype=np.float64)
        wts1d = np.array([1.0, 1.0], dtype=np.float64)
    elif intp == 3:
        g = np.sqrt(0.6)
        pts1d = np.array([-g, 0.0, g], dtype=np.float64)
        wts1d = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0], dtype=np.float64)
    else:
        raise ValueError(f"Unsupported 3D quadrature order intp={intp}")

    pts = []
    wts = []
    for k in range(len(pts1d)):
        for j in range(len(pts1d)):
            for i in range(len(pts1d)):
                pts.append([pts1d[i], pts1d[j], pts1d[k]])
                wts.append(wts1d[i] * wts1d[j] * wts1d[k])
    return np.asarray(pts, dtype=np.float64), np.asarray(wts, dtype=np.float64)


def h8_shape_functions(
    xi: float, eta: float, zeta: float, xl: np.ndarray
) -> Tuple[np.ndarray, float]:
    """Compute H8 shape functions and global derivatives at natural coords (xi, eta, zeta).

    Args:
        xi, eta, zeta: Natural coordinates in [-1, 1].
        xl: (8, 3) nodal coordinates [[x0, y0, z0], ..., [x7, y7, z7]].

    Returns:
        shp: (4, 8) where rows are [dN/dx, dN/dy, dN/dz, N].
        xsj: Determinant of the 3x3 Jacobian matrix.
    """
    px = 1.0 + _H8_XI * xi
    py = 1.0 + _H8_ETA * eta
    pz = 1.0 + _H8_ZETA * zeta

    N = 0.125 * px * py * pz
    dN_dxi = 0.125 * _H8_XI * py * pz
    dN_deta = 0.125 * px * _H8_ETA * pz
    dN_dzeta = 0.125 * px * py * _H8_ZETA

    # Jacobian J[r, c] = dX_c / d(nat_r) -> J = dN_dnat @ xl  (3 x 3)
    dN_dnat = np.vstack([dN_dxi, dN_deta, dN_dzeta])  # (3, 8)
    J = dN_dnat @ xl                                   # (3, 3)
    xsj = float(np.linalg.det(J))
    if xsj <= 0.0:
        raise ValueError(f"Non-positive H8 element Jacobian determinant: {xsj}")

    dN_dX = np.linalg.solve(J, dN_dnat)  # (3, 8): [dN/dx; dN/dy; dN/dz]
    shp = np.vstack([dN_dX, N])
    return shp, xsj


def compute_unit_linear_CL_3d(nu: float) -> np.ndarray:
    """Compute 9x9 unit-E 3D isotropic linear elasticity tensor in col-major order:
    [11, 21, 31, 12, 22, 32, 13, 23, 33].
    """
    kb = 1.0 / (3.0 * (1.0 - 2.0 * nu))
    mu = 1.0 / (2.0 * (1.0 + nu))
    lam = kb - (2.0 / 3.0) * mu
    lam2mu = kb + (4.0 / 3.0) * mu

    CL = np.zeros((9, 9), dtype=np.float64)
    # Normal components: indices 0 (11), 4 (22), 8 (33)
    for a in (0, 4, 8):
        for b in (0, 4, 8):
            CL[a, b] = lam2mu if a == b else lam
    # Shear pairs: (1,3) [21,12], (2,6) [31,13], (5,7) [32,23]
    for a, b in ((1, 3), (2, 6), (5, 7)):
        CL[a, a] = mu
        CL[a, b] = mu
        CL[b, a] = mu
        CL[b, b] = mu
    return CL


def build_element_data_3d(xl: np.ndarray, nu: float, intp: int = 2) -> ElementData3D:
    """Precompute 3D H8 element matrices for a reference brick with coordinates xl (8, 3)."""
    pts, wts = gauss_points_3d(intp)
    lint = len(wts)
    shp = np.zeros((4, 8, lint), dtype=np.float64)
    Bm = np.zeros((lint, 9, 24), dtype=np.float64)
    BmL = np.zeros((lint, 9, 24), dtype=np.float64)
    dvol = np.zeros(lint, dtype=np.float64)

    CL = compute_unit_linear_CL_3d(nu)
    Ktl = np.zeros((24, 24), dtype=np.float64)

    for ipt in range(lint):
        s_ipt, xsj = h8_shape_functions(pts[ipt, 0], pts[ipt, 1], pts[ipt, 2], xl)
        shp[:, :, ipt] = s_ipt
        dvol_i = xsj * wts[ipt]
        dvol[ipt] = dvol_i

        # Grad u in col-major 9-vector: idx(i, j) = i + 3*j -> du_i / dX_j
        B = np.zeros((9, 24), dtype=np.float64)
        for a in range(8):
            dNx, dNy, dNz = s_ipt[0, a], s_ipt[1, a], s_ipt[2, a]
            c = 3 * a
            # j = 0 (d/dx): rows 0, 1, 2
            B[0, c] = dNx
            B[1, c + 1] = dNx
            B[2, c + 2] = dNx
            # j = 1 (d/dy): rows 3, 4, 5
            B[3, c] = dNy
            B[4, c + 1] = dNy
            B[5, c + 2] = dNy
            # j = 2 (d/dz): rows 6, 7, 8
            B[6, c] = dNz
            B[7, c + 1] = dNz
            B[8, c + 2] = dNz
        Bm[ipt] = B

        # Symmetric small-strain operator BmL
        BL = B.copy()
        for r1, r2 in ((1, 3), (2, 6), (5, 7)):
            avg = 0.5 * (B[r1, :] + B[r2, :])
            BL[r1, :] = avg
            BL[r2, :] = avg
        BmL[ipt] = BL

        Ktl += dvol_i * (BL.T @ CL @ BL)

    # Enforce exact symmetry numerically
    Ktl = 0.5 * (Ktl + Ktl.T)
    vol_ele = float(np.sum(dvol))
    return ElementData3D(
        lint=lint,
        shp=shp,
        Bm=Bm,
        BmL=BmL,
        dvol=dvol,
        CL=CL,
        Ktl_ele=Ktl,
        vol_ele=vol_ele,
    )
