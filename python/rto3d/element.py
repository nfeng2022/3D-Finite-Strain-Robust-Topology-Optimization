"""3D 8-node Hexahedral (H8) finite element shape functions, quadrature, and reference matrices.

Provides precomputed kinematic operators for uniform structured 3D brick meshes:
    - Trilinear H8 shape functions and physical spatial derivatives ``dN/dX``
    - Gauss-Legendre tensor-product quadrature rules (orders 1, 2, 3)
    - Column-major 9-component displacement gradient operator ``Bm`` (for F = I + Grad u)
    - Symmetric small-strain operator ``BmL`` and unit-E linear stiffness ``Ktl_ele``
      used by the Linear Energy Interpolation (LEI) scheme in void regions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np


# =============================================================================
# 1. Reference H8 Nodal Natural Coordinates & Precomputed Element Container
# =============================================================================

# Standard VTK_HEXAHEDRON / FEAP H8 natural nodal coordinates in [-1, 1]^3:
#   Bottom face (zeta = -1): 0:(-,-,-), 1:(+,-,-), 2:(+,+,-), 3:(-,+,-)
#   Top    face (zeta = +1): 4:(-,-,+), 5:(+,-,+), 6:(+,+,+), 7:(-,+,+)
_H8_XI = np.array([-1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0], dtype=np.float64)
_H8_ETA = np.array([-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0], dtype=np.float64)
_H8_ZETA = np.array([-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)


@dataclass
class ElementData3D:
    """Precomputed 3D H8 reference element matrices shared across identical bricks."""

    lint: int               # Total number of Gauss integration points (intp^3; 8 for 2x2x2)
    shp: np.ndarray         # (4, 8, lint) shape functions & global derivatives [dN/dx, dN/dy, dN/dz, N]
    Bm: np.ndarray          # (lint, 9, 24) 3D displacement gradient operator Grad(u) in col-major 3x3 order
    BmL: np.ndarray         # (lint, 9, 24) 3D symmetric small-strain operator 0.5*(Grad u + Grad u^T)
    dvol: np.ndarray        # (lint,) reference differential volume det(J) * weight at each Gauss point [mm^3]
    CL: np.ndarray          # (9, 9) unit-E 3D isotropic linear elasticity tensor in col-major 9-vector form
    Ktl_ele: np.ndarray     # (24, 24) unit-E 3D small-strain linear stiffness matrix for LEI blending
    vol_ele: float          # Total reference element volume sum(dvol) [mm^3]


# =============================================================================
# 2. 3D Gauss-Legendre Quadrature Rule
# =============================================================================

def gauss_points_3d(intp: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Return 3D tensor-product Gauss quadrature points (lint, 3) and weights (lint,).

    Args:
        intp: 1D quadrature order per direction (1 -> 1 pt, 2 -> 8 pts, 3 -> 27 pts).
    """
    # --- Step 1: Select 1D Gauss-Legendre nodes and weights on [-1, 1] ---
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

    # --- Step 2: Form 3D tensor product over (xi, eta, zeta) ---
    pts = []
    wts = []
    for k in range(len(pts1d)):
        for j in range(len(pts1d)):
            for i in range(len(pts1d)):
                pts.append([pts1d[i], pts1d[j], pts1d[k]])
                wts.append(wts1d[i] * wts1d[j] * wts1d[k])
    return np.asarray(pts, dtype=np.float64), np.asarray(wts, dtype=np.float64)


# =============================================================================
# 3. Trilinear H8 Shape Functions & Isoparametric Jacobian Mapping
# =============================================================================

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
    # --- Step 1: Evaluate trilinear shape functions N_a and natural derivatives ---
    px = 1.0 + _H8_XI * xi
    py = 1.0 + _H8_ETA * eta
    pz = 1.0 + _H8_ZETA * zeta

    N = 0.125 * px * py * pz
    dN_dxi = 0.125 * _H8_XI * py * pz
    dN_deta = 0.125 * px * _H8_ETA * pz
    dN_dzeta = 0.125 * px * py * _H8_ZETA

    # --- Step 2: Compute isoparametric Jacobian J = dX / d(xi, eta, zeta) ---
    # Jacobian J[r, c] = dX_c / d(nat_r) -> J = dN_dnat @ xl  (3 x 3)
    dN_dnat = np.vstack([dN_dxi, dN_deta, dN_dzeta])  # (3, 8)
    J = dN_dnat @ xl                                   # (3, 3)
    xsj = float(np.linalg.det(J))
    if xsj <= 0.0:
        raise ValueError(f"Non-positive H8 element Jacobian determinant: {xsj}")

    # --- Step 3: Map natural derivatives to physical coordinates via J^{-1} ---
    dN_dX = np.linalg.solve(J, dN_dnat)  # (3, 8): [dN/dx; dN/dy; dN/dz]
    shp = np.vstack([dN_dX, N])
    return shp, xsj


# =============================================================================
# 4. Unit-E Linear Elasticity Tensor & Reference H8 Assembly
# =============================================================================

def compute_unit_linear_CL_3d(nu: float) -> np.ndarray:
    """Compute 9x9 unit-E 3D isotropic linear elasticity tensor in col-major order:
    [11, 21, 31, 12, 22, 32, 13, 23, 33].

    For E = 1, the constitutive relation sigma = lambda * tr(eps) * I + 2 * mu * eps
    is stored as a 9x9 matrix operating on full 9-component strain vectors so it matches
    the column-major 9-vector layout of the finite-strain tangent A4.
    """
    # --- Step 1: Compute unit-E bulk modulus kb, shear modulus mu, and Lame lambda ---
    kb = 1.0 / (3.0 * (1.0 - 2.0 * nu))
    mu = 1.0 / (2.0 * (1.0 + nu))
    lam = kb - (2.0 / 3.0) * mu
    lam2mu = kb + (4.0 / 3.0) * mu

    # --- Step 2: Populate normal and symmetrized shear entries in 9x9 tensor ---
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
    """Precompute 3D H8 element matrices for a reference brick with coordinates xl (8, 3).

    Evaluates shape functions, full displacement-gradient operator ``Bm``, symmetric
    small-strain operator ``BmL``, differential volumes ``dvol``, and integrates the
    unit-E small-strain stiffness matrix ``Ktl_ele = integral(BmL^T CL BmL dV)``.
    """
    # --- Step 1: Initialize Gauss rule, buffers, and unit-E constitutive tensor ---
    pts, wts = gauss_points_3d(intp)
    lint = len(wts)
    shp = np.zeros((4, 8, lint), dtype=np.float64)
    Bm = np.zeros((lint, 9, 24), dtype=np.float64)
    BmL = np.zeros((lint, 9, 24), dtype=np.float64)
    dvol = np.zeros(lint, dtype=np.float64)

    CL = compute_unit_linear_CL_3d(nu)
    Ktl = np.zeros((24, 24), dtype=np.float64)

    # --- Step 2: Loop over Gauss points to assemble Bm, BmL, and linear stiffness Ktl ---
    for ipt in range(lint):
        s_ipt, xsj = h8_shape_functions(pts[ipt, 0], pts[ipt, 1], pts[ipt, 2], xl)
        shp[:, :, ipt] = s_ipt
        dvol_i = xsj * wts[ipt]
        dvol[ipt] = dvol_i

        # Displacement gradient operator Bm: Grad u in col-major 9-vector
        # idx(i, j) = i + 3*j  ->  du_i / dX_j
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

        # Symmetric small-strain operator BmL = 0.5 * (Grad u + Grad u^T)
        BL = B.copy()
        for r1, r2 in ((1, 3), (2, 6), (5, 7)):
            avg = 0.5 * (B[r1, :] + B[r2, :])
            BL[r1, :] = avg
            BL[r2, :] = avg
        BmL[ipt] = BL

        # Accumulate Gauss contribution to unit-E small-strain stiffness matrix
        Ktl += dvol_i * (BL.T @ CL @ BL)

    # --- Step 3: Enforce exact numerical symmetry and package ElementData3D ---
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
