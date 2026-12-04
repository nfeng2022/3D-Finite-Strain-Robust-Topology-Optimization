"""Numba-accelerated 3D finite element, Neo-Hookean hyperelasticity, UQ, and adjoint kernels.

All 3D 2nd-order tensors (F, P, Grad u) use column-major 9-component ordering:
    idx(i, j) = i + 3*j  for i, j in {0, 1, 2}:
    0:(0,0)[11], 1:(1,0)[21], 2:(2,0)[31],
    3:(0,1)[12], 4:(1,1)[22], 5:(2,1)[32],
    6:(0,2)[13], 7:(1,2)[23], 8:(2,2)[33].

Instead of materializing 9^3=729 (A6) and 9^4=6561 (A8) dense tensors at every Gauss point,
exact closed-form directional contractions D^2 P[U, V] = A6:(U x V) and
D^3 P[U, V, W] = A8:(U x V x W) are computed directly via 3x3 matrix algebra to machine precision.
"""

from __future__ import annotations

import math
import numpy as np
from numba import njit, prange


# =============================================================================
# 1. Scalar Helper Functions (Overflow-Safe Heaviside & Singularity-Safe Powers)
# =============================================================================

@njit(cache=True)
def heaviside_gamma_derivs(x: float, c: float, beta: float):
    """Evaluate LEI logistic blending function gamma(x) and its 1st-3rd derivatives.

    Computes ``gamma(x) = 1 / (1 + exp(-beta * (x - c)))`` using a two-branch
    overflow-safe formulation for large ``|beta * (x - c)|``, along with closed-form
    polynomial derivatives in ``s = gamma``:
        s1 = beta * s * (1 - s)
        s2 = beta^2 * s * (1 - s) * (1 - 2s)
        s3 = beta^3 * s * (1 - s) * (1 - 6s + 6s^2)
    """
    z = beta * (x - c)
    if z >= 0.0:
        ez = math.exp(-z)
        s = 1.0 / (1.0 + ez)
    else:
        ez = math.exp(z)
        s = ez / (1.0 + ez)
    om = 1.0 - s
    s1 = beta * s * om
    s2 = beta * beta * s * om * (1.0 - 2.0 * s)
    s3 = beta * beta * beta * s * om * (1.0 - 6.0 * s + 6.0 * s * s)
    return s, s1, s2, s3


@njit(cache=True)
def pow_d0(x: float, p: float) -> float:
    """Safely evaluate x^p for x >= 0 without 0^0 or negative-base NaN issues."""
    if p == 0.0:
        return 1.0
    if x <= 0.0:
        return 0.0
    return x ** p


@njit(cache=True)
def pow_d1(x: float, p: float) -> float:
    """Safely evaluate 1st derivative d(x^p)/dx = p * x^(p-1) for x >= 0."""
    if p == 0.0:
        return 0.0
    if p == 1.0:
        return 1.0
    if x <= 0.0:
        return 0.0
    return p * (x ** (p - 1.0))


@njit(cache=True)
def pow_d2(x: float, p: float) -> float:
    """Safely evaluate 2nd derivative d^2(x^p)/dx^2 = p*(p-1)*x^(p-2) for x >= 0."""
    if p == 0.0 or p == 1.0:
        return 0.0
    if p == 2.0:
        return 2.0
    if x <= 0.0:
        return 0.0
    return p * (p - 1.0) * (x ** (p - 2.0))


@njit(cache=True)
def pow_d3(x: float, p: float) -> float:
    """Safely evaluate 3rd derivative d^3(x^p)/dx^3 = p*(p-1)*(p-2)*x^(p-3) for x >= 0."""
    if p == 0.0 or p == 1.0 or p == 2.0:
        return 0.0
    if p == 3.0:
        return 6.0
    if x <= 0.0:
        return 0.0
    return p * (p - 1.0) * (p - 2.0) * (x ** (p - 3.0))


# =============================================================================
# 2. 3x3 Matrix Helpers (Operating on Column-Major 9-Vectors)
# =============================================================================

@njit(cache=True)
def _det3_and_inv(Fv: np.ndarray):
    """Compute Jacobian J = det(F) and inverse F^{-1} (3x3) for col-major 9-vector Fv.

    Uses explicit 3x3 cofactor expansion (adjugate / det) to avoid LAPACK call
    overhead inside inner Gauss-point loops.
    """
    # Unpack columns of 3x3 deformation gradient F
    f00, f10, f20 = Fv[0], Fv[1], Fv[2]
    f01, f11, f21 = Fv[3], Fv[4], Fv[5]
    f02, f12, f22 = Fv[6], Fv[7], Fv[8]

    # First-row cofactors and determinant J = det(F)
    c00 = f11 * f22 - f12 * f21
    c01 = -(f10 * f22 - f12 * f20)
    c02 = f10 * f21 - f11 * f20

    det = f00 * c00 + f01 * c01 + f02 * c02
    invJ = 1.0 / det

    # Populate F^{-1} = adj(F) / det(F)
    Fi = np.empty((3, 3), dtype=np.float64)
    Fi[0, 0] = c00 * invJ
    Fi[1, 0] = c01 * invJ
    Fi[2, 0] = c02 * invJ
    Fi[0, 1] = -(f01 * f22 - f02 * f21) * invJ
    Fi[1, 1] = (f00 * f22 - f02 * f20) * invJ
    Fi[2, 1] = -(f00 * f21 - f01 * f20) * invJ
    Fi[0, 2] = (f01 * f12 - f02 * f11) * invJ
    Fi[1, 2] = -(f00 * f12 - f02 * f10) * invJ
    Fi[2, 2] = (f00 * f11 - f01 * f10) * invJ
    return det, Fi


@njit(cache=True)
def _mat3_mul_vec9(A: np.ndarray, Bv: np.ndarray) -> np.ndarray:
    """Compute C = A @ B where A is (3,3) and Bv is col-major 9-vector; returns (3,3)."""
    C = np.empty((3, 3), dtype=np.float64)
    for i in range(3):
        a0, a1, a2 = A[i, 0], A[i, 1], A[i, 2]
        C[i, 0] = a0 * Bv[0] + a1 * Bv[1] + a2 * Bv[2]
        C[i, 1] = a0 * Bv[3] + a1 * Bv[4] + a2 * Bv[5]
        C[i, 2] = a0 * Bv[6] + a1 * Bv[7] + a2 * Bv[8]
    return C


@njit(cache=True)
def _mat3_mul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Compute standard 3x3 matrix product C = A @ B."""
    C = np.empty((3, 3), dtype=np.float64)
    for i in range(3):
        a0, a1, a2 = A[i, 0], A[i, 1], A[i, 2]
        for j in range(3):
            C[i, j] = a0 * B[0, j] + a1 * B[1, j] + a2 * B[2, j]
    return C


@njit(cache=True)
def _mat3_mul_transpose_to_vec9(A: np.ndarray, B: np.ndarray, sign: float) -> np.ndarray:
    """Return sign * (A @ B^T) flattened in column-major 9-vector form."""
    out = np.empty(9, dtype=np.float64)
    for j in range(3):
        b0, b1, b2 = B[j, 0], B[j, 1], B[j, 2]
        for i in range(3):
            out[i + 3 * j] = sign * (A[i, 0] * b0 + A[i, 1] * b1 + A[i, 2] * b2)
    return out


# =============================================================================
# 3. 3D Regularized Neo-Hookean Constitutive Model & Exact Directional Derivatives
# =============================================================================

@njit(cache=True)
def neo_hookean_P_A4_3d(Fv: np.ndarray, E: float, nu: float):
    """Compute 3D 1st PK stress P (9,), tangent A4 (9, 9), and stored energy psi.

    Regularized 3D Neo-Hookean strain-energy density:
        psi(F) = 0.5 * kappa * (J - 1)^2 + 0.5 * mu * (J^(-2/3) * tr(F^T F) - 3)
    with 1st Piola-Kirchhoff stress P = d(psi)/dF = alpha1 * F^{-T} + c0 * F
    and 4th-order first elasticity tensor A4 = dP/dF = d^2(psi)/dF^2.
    """
    # --- Step 1: Elastic moduli, Jacobian J, inverse F^{-1}, and invariant I1 = F:F ---
    mu = E / (2.0 * (1.0 + nu))
    kb = E / (3.0 * (1.0 - 2.0 * nu))

    J, Fi = _det3_and_inv(Fv)
    I1 = 0.0
    for a in range(9):
        I1 += Fv[a] * Fv[a]

    # --- Step 2: Strain energy psi and scalar stress/tangent coefficients ---
    Jm23 = J ** (-2.0 / 3.0)
    c0 = mu * Jm23
    psi = 0.5 * kb * (J - 1.0) * (J - 1.0) + 0.5 * (c0 * I1 - 3.0 * mu)

    alpha1 = kb * (J * J - J) - (1.0 / 3.0) * c0 * I1
    alpha2 = kb * (2.0 * J * J - J) + (2.0 / 9.0) * c0 * I1
    alpha3 = -(2.0 / 3.0) * c0

    # --- Step 3: 1st Piola-Kirchhoff stress P = alpha1 * F^{-T} + c0 * F ---
    # F^{-T} flattened in col-major: Fitv[i + 3*j] = Fi[j, i]
    Fitv = np.empty(9, dtype=np.float64)
    P = np.empty(9, dtype=np.float64)
    for j in range(3):
        for i in range(3):
            a = i + 3 * j
            fit = Fi[j, i]
            Fitv[a] = fit
            P[a] = alpha1 * fit + c0 * Fv[a]

    # --- Step 4: 4th-order tangent modulus A4 = dP/dF (9x9) ---
    A4 = np.empty((9, 9), dtype=np.float64)
    for a in range(9):
        i = a % 3
        j = a // 3
        fa = Fv[a]
        fita = Fitv[a]
        for b in range(9):
            k = b % 3
            l = b // 3
            val = (
                -alpha1 * Fi[j, k] * Fi[l, i]
                + alpha2 * fita * Fitv[b]
                + alpha3 * (fita * Fv[b] + fa * Fitv[b])
            )
            if a == b:
                val += c0
            A4[a, b] = val

    return P, A4, psi


@njit(cache=True)
def contract_A6_3d(Fv: np.ndarray, E: float, nu: float, Uv: np.ndarray, Vv: np.ndarray) -> np.ndarray:
    """Exact 2nd directional derivative D^2 P[U, V] = A6 : (U x V) -> (9,) in O(1) 3x3 ops.

    Differentiates ``P(F) = alpha1(F) * F^{-T} + c0(F) * F`` twice along arbitrary
    9-vector directions U and V using closed-form Frechet derivatives of J, I1,
    and F^{-T}, avoiding materialization of the 9x9x9 = 729-entry tensor A6.
    """
    # --- Step 1: Elastic moduli, F^{-1}, and inner products with U and V ---
    mu = E / (2.0 * (1.0 + nu))
    kb = E / (3.0 * (1.0 - 2.0 * nu))

    J, Fi = _det3_and_inv(Fv)
    I1 = 0.0
    sU = 0.0
    sV = 0.0
    wUV = 0.0
    for a in range(9):
        fa = Fv[a]
        ua = Uv[a]
        va = Vv[a]
        I1 += fa * fa
        sU += fa * ua
        sV += fa * va
        wUV += ua * va

    # --- Step 2: Scalar hyperelastic derivative coefficients (g1..g3, h1..h2) ---
    Jm23 = J ** (-2.0 / 3.0)
    c0 = mu * Jm23

    g1 = kb * (J * J - J) - (1.0 / 3.0) * c0 * I1
    g2 = kb * (2.0 * J * J - J) + (2.0 / 9.0) * c0 * I1
    g3 = kb * (4.0 * J * J - J) - (4.0 / 27.0) * c0 * I1
    h1 = -(2.0 / 3.0) * c0
    h2 = (4.0 / 9.0) * c0

    # --- Step 3: Pull-back matrices A_U = F^{-1} U, A_V = F^{-1} V and trace invariants ---
    AU = _mat3_mul_vec9(Fi, Uv)
    AV = _mat3_mul_vec9(Fi, Vv)
    tU = AU[0, 0] + AU[1, 1] + AU[2, 2]
    tV = AV[0, 0] + AV[1, 1] + AV[2, 2]

    # qUV = tr(AU @ AV)
    qUV = 0.0
    for i in range(3):
        for k in range(3):
            qUV += AU[i, k] * AV[k, i]

    # --- Step 4: 1st & 2nd directional derivatives of scalar coefficients alpha1 and c0 ---
    da1_U = g2 * tU + h1 * sU
    da1_V = g2 * tV + h1 * sV
    d2a1_UV = g3 * tU * tV - g2 * qUV + h2 * (tU * sV + tV * sU) + h1 * wUV

    dc0_U = h1 * tU
    dc0_V = h1 * tV
    d2c0_UV = h2 * tU * tV - h1 * qUV

    # --- Step 5: 1st & 2nd Frechet derivatives of F^{-T} and final Leibniz combination ---
    # Fit = Fi^T
    Fit = np.empty((3, 3), dtype=np.float64)
    Fitv = np.empty(9, dtype=np.float64)
    for j in range(3):
        for i in range(3):
            Fit[i, j] = Fi[j, i]
            Fitv[i + 3 * j] = Fi[j, i]

    # M1(U) = -Fit @ AU^T, M1(V) = -Fit @ AV^T
    M1U = _mat3_mul_transpose_to_vec9(Fit, AU, -1.0)
    M1V = _mat3_mul_transpose_to_vec9(Fit, AV, -1.0)

    # M2(U, V) = Fit @ (AU @ AV + AV @ AU)^T
    AUAV = _mat3_mul(AU, AV)
    AVAU = _mat3_mul(AV, AU)
    S2 = np.empty((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            S2[i, j] = AUAV[i, j] + AVAU[i, j]
    M2UV = _mat3_mul_transpose_to_vec9(Fit, S2, 1.0)

    out = np.empty(9, dtype=np.float64)
    for a in range(9):
        out[a] = (
            d2a1_UV * Fitv[a]
            + da1_U * M1V[a]
            + da1_V * M1U[a]
            + g1 * M2UV[a]
            + d2c0_UV * Fv[a]
            + dc0_U * Vv[a]
            + dc0_V * Uv[a]
        )
    return out


@njit(cache=True)
def contract_A8_3d(
    Fv: np.ndarray, E: float, nu: float, Uv: np.ndarray, Vv: np.ndarray, Wv: np.ndarray
) -> np.ndarray:
    """Exact 3rd directional derivative D^3 P[U, V, W] = A8 : (U x V x W) -> (9,) in O(1) 3x3 ops.

    Differentiates ``P(F) = alpha1(F) * F^{-T} + c0(F) * F`` three times along
    directions U, V, W without forming the 9^4 = 6561-entry 8th-order tensor A8.
    Required by the coupled 2nd-order robust adjoint sensitivity equations.
    """
    # --- Step 1: Elastic moduli, F^{-1}, and Frobenius inner products among F, U, V, W ---
    mu = E / (2.0 * (1.0 + nu))
    kb = E / (3.0 * (1.0 - 2.0 * nu))

    J, Fi = _det3_and_inv(Fv)
    I1 = 0.0
    sU = 0.0
    sV = 0.0
    sW = 0.0
    wUV = 0.0
    wUW = 0.0
    wVW = 0.0
    for a in range(9):
        fa = Fv[a]
        ua = Uv[a]
        va = Vv[a]
        wa = Wv[a]
        I1 += fa * fa
        sU += fa * ua
        sV += fa * va
        sW += fa * wa
        wUV += ua * va
        wUW += ua * wa
        wVW += va * wa

    # --- Step 2: Scalar hyperelastic derivative coefficients (g1..g4, h1..h3) ---
    Jm23 = J ** (-2.0 / 3.0)
    c0 = mu * Jm23

    g1 = kb * (J * J - J) - (1.0 / 3.0) * c0 * I1
    g2 = kb * (2.0 * J * J - J) + (2.0 / 9.0) * c0 * I1
    g3 = kb * (4.0 * J * J - J) - (4.0 / 27.0) * c0 * I1
    g4 = kb * (8.0 * J * J - J) + (8.0 / 81.0) * c0 * I1
    h1 = -(2.0 / 3.0) * c0
    h2 = (4.0 / 9.0) * c0
    h3 = -(8.0 / 27.0) * c0

    # --- Step 3: Pull-back matrices A_U, A_V, A_W, pairwise/triple products & traces ---
    AU = _mat3_mul_vec9(Fi, Uv)
    AV = _mat3_mul_vec9(Fi, Vv)
    AW = _mat3_mul_vec9(Fi, Wv)

    tU = AU[0, 0] + AU[1, 1] + AU[2, 2]
    tV = AV[0, 0] + AV[1, 1] + AV[2, 2]
    tW = AW[0, 0] + AW[1, 1] + AW[2, 2]

    # Pairwise matrix products
    UV = _mat3_mul(AU, AV)
    VU = _mat3_mul(AV, AU)
    UW = _mat3_mul(AU, AW)
    WU = _mat3_mul(AW, AU)
    VW = _mat3_mul(AV, AW)
    WV = _mat3_mul(AW, AV)

    qUV = UV[0, 0] + UV[1, 1] + UV[2, 2]
    qUW = UW[0, 0] + UW[1, 1] + UW[2, 2]
    qVW = VW[0, 0] + VW[1, 1] + VW[2, 2]

    # Symmetrized pairwise sums
    S_UV = np.empty((3, 3), dtype=np.float64)
    S_UW = np.empty((3, 3), dtype=np.float64)
    S_VW = np.empty((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            S_UV[i, j] = UV[i, j] + VU[i, j]
            S_UW[i, j] = UW[i, j] + WU[i, j]
            S_VW[i, j] = VW[i, j] + WV[i, j]

    # r_UVW = tr((AU@AV + AV@AU) @ AW)
    rUVW = 0.0
    for i in range(3):
        for k in range(3):
            rUVW += S_UV[i, k] * AW[k, i]

    # Sum of all 6 triple products: S_UV @ AW + S_UW @ AV + S_VW @ AU
    P1 = _mat3_mul(S_UV, AW)
    P2 = _mat3_mul(S_UW, AV)
    P3 = _mat3_mul(S_VW, AU)
    S3 = np.empty((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            S3[i, j] = P1[i, j] + P2[i, j] + P3[i, j]

    # --- Step 4: 1st, 2nd, and 3rd scalar directional derivatives of alpha1 and c0 ---
    da1_U = g2 * tU + h1 * sU
    da1_V = g2 * tV + h1 * sV
    da1_W = g2 * tW + h1 * sW

    d2a1_UV = g3 * tU * tV - g2 * qUV + h2 * (tU * sV + tV * sU) + h1 * wUV
    d2a1_UW = g3 * tU * tW - g2 * qUW + h2 * (tU * sW + tW * sU) + h1 * wUW
    d2a1_VW = g3 * tV * tW - g2 * qVW + h2 * (tV * sW + tW * sV) + h1 * wVW

    d3a1 = (
        g4 * tU * tV * tW
        - g3 * (qUV * tW + qUW * tV + qVW * tU)
        + g2 * rUVW
        + h3 * (sU * tV * tW + sV * tU * tW + sW * tU * tV)
        + h2 * (wUV * tW + wUW * tV + wVW * tU - qUV * sW - qUW * sV - qVW * sU)
    )

    d2c0_UV = h2 * tU * tV - h1 * qUV
    d2c0_UW = h2 * tU * tW - h1 * qUW
    d2c0_VW = h2 * tV * tW - h1 * qVW

    d3c0 = (
        h3 * tU * tV * tW
        - h2 * (qUV * tW + qUW * tV + qVW * tU)
        + h1 * rUVW
    )

    # --- Step 5: 1st, 2nd, 3rd Frechet derivatives of F^{-T} and Leibniz assembly ---
    Fit = np.empty((3, 3), dtype=np.float64)
    Fitv = np.empty(9, dtype=np.float64)
    for j in range(3):
        for i in range(3):
            Fit[i, j] = Fi[j, i]
            Fitv[i + 3 * j] = Fi[j, i]

    M1U = _mat3_mul_transpose_to_vec9(Fit, AU, -1.0)
    M1V = _mat3_mul_transpose_to_vec9(Fit, AV, -1.0)
    M1W = _mat3_mul_transpose_to_vec9(Fit, AW, -1.0)

    M2UV = _mat3_mul_transpose_to_vec9(Fit, S_UV, 1.0)
    M2UW = _mat3_mul_transpose_to_vec9(Fit, S_UW, 1.0)
    M2VW = _mat3_mul_transpose_to_vec9(Fit, S_VW, 1.0)

    M3 = _mat3_mul_transpose_to_vec9(Fit, S3, -1.0)

    out = np.empty(9, dtype=np.float64)
    for a in range(9):
        out[a] = (
            d3a1 * Fitv[a]
            + d2a1_UV * M1W[a]
            + d2a1_UW * M1V[a]
            + d2a1_VW * M1U[a]
            + da1_U * M2VW[a]
            + da1_V * M2UW[a]
            + da1_W * M2UV[a]
            + g1 * M3[a]
            + d3c0 * Fv[a]
            + d2c0_UV * Wv[a]
            + d2c0_UW * Vv[a]
            + d2c0_VW * Uv[a]
        )
    return out


# =============================================================================
# 4. 3D Nonlinear FEA Assembly Kernel (Parallel over Elements)
# =============================================================================

@njit(parallel=True, cache=True)
def assemble_fe_system_3d(
    u: np.ndarray,
    lm: np.ndarray,
    xPhys: np.ndarray,
    c_vec: np.ndarray,
    E0_vec: np.ndarray,
    E_min: float,
    dminL: float,
    nu: float,
    pE: float,
    pEL: float,
    interp_flag: bool,
    beta0: float,
    tolj_gauss: float,
    Bm: np.ndarray,       # (lint, 9, 24)
    dvol: np.ndarray,     # (lint,)
    Ktl_ele: np.ndarray,  # (24, 24)
):
    """Assemble 3D element internal forces (nele, 24), tangent stiffnesses (nele, 576), and states.

    For each H8 element ``e``, blends nonlinear hyperelastic energy at scaled
    deformation gradient ``F = I + gamma * Grad(u)`` with small-strain linear
    energy weighted by ``(1 - gamma^2)``:
        Fint_e = gamma * integral(B^T P dV) + (1 - gamma^2) * E_simpedL * Ktl_ele @ ue
        Kt_e   = gamma^2 * integral(B^T A4 B dV) + (1 - gamma^2) * E_simpedL * Ktl_ele
    Flags ``distorted[e] = 1`` if any Gauss point violates ``det(F) <= tolj_gauss``.
    """
    nele = lm.shape[0]
    lint = Bm.shape[0]

    Fint_ele = np.zeros((nele, 24), dtype=np.float64)
    K_vals = np.zeros((nele, 576), dtype=np.float64)
    eleF = np.zeros((nele, lint, 9), dtype=np.float64)
    eleP = np.zeros((nele, lint, 9), dtype=np.float64)
    eleA = np.zeros((nele, lint, 9, 9), dtype=np.float64)
    eleEnergy = np.zeros(nele, dtype=np.float64)
    distorted = np.zeros(nele, dtype=np.int8)

    for e in prange(nele):
        # --- Step 1: SIMP-interpolated moduli & LEI blending weight gamma(xPhys) ---
        xf = xPhys[e]
        E0 = E0_vec[e]
        E_simped = pow_d0(xf, pE) * (E0 - E_min) + E_min
        E_minL = dminL * E0
        E_simpedL = pow_d0(xf, pEL) * (E0 - E_minL) + E_minL

        if interp_flag:
            gamma, _, _, _ = heaviside_gamma_derivs(xf, c_vec[e], beta0)
        else:
            gamma = 1.0
        g2 = gamma * gamma
        om_g2 = 1.0 - g2

        # Gather element nodal displacement vector ue (24,)
        ue = np.empty(24, dtype=np.float64)
        for a in range(24):
            ue[a] = u[lm[e, a]]

        p_nl = np.zeros(24, dtype=np.float64)
        kt_nl = np.zeros((24, 24), dtype=np.float64)
        e_eng = 0.0
        bad = 0

        Fv = np.empty(9, dtype=np.float64)
        tmp = np.empty((9, 24), dtype=np.float64)

        # --- Step 2: Gauss quadrature loop for nonlinear Neo-Hookean internal force & tangent ---
        for ipt in range(lint):
            B = Bm[ipt]
            # Deformation gradient F = I + gamma * B @ ue
            for r in range(9):
                s = 1.0 if (r == 0 or r == 4 or r == 8) else 0.0
                for a in range(24):
                    s += gamma * B[r, a] * ue[a]
                Fv[r] = s

            # Check element distortion via Jacobian determinant det(F)
            detF = (
                Fv[0] * (Fv[4] * Fv[8] - Fv[7] * Fv[5])
                - Fv[3] * (Fv[1] * Fv[8] - Fv[7] * Fv[2])
                + Fv[6] * (Fv[1] * Fv[5] - Fv[4] * Fv[2])
            )
            if detF <= tolj_gauss or math.isnan(detF) or math.isinf(detF):
                bad = 1
                break

            # Evaluate 1st PK stress P, tangent A4, and strain energy psi
            Pt, At, psi = neo_hookean_P_A4_3d(Fv, E_simped, nu)
            dv = dvol[ipt]
            e_eng += psi * dv

            # Cache Gauss-point constitutive state for adjoint & UQ kernels
            for r in range(9):
                eleF[e, ipt, r] = Fv[r]
                eleP[e, ipt, r] = Pt[r]
                for s in range(9):
                    eleA[e, ipt, r, s] = At[r, s]

            # Accumulate nonlinear internal force: p_nl += B^T @ P * dV
            for a in range(24):
                acc = 0.0
                for r in range(9):
                    acc += B[r, a] * Pt[r]
                p_nl[a] += dv * acc

            # Accumulate nonlinear tangent stiffness: kt_nl += B^T @ A4 @ B * dV
            # tmp = At @ B (9 x 24)
            for r in range(9):
                for b in range(24):
                    acc = 0.0
                    for s in range(9):
                        acc += At[r, s] * B[s, b]
                    tmp[r, b] = acc
            for a in range(24):
                for b in range(24):
                    acc = 0.0
                    for r in range(9):
                        acc += B[r, a] * tmp[r, b]
                    kt_nl[a, b] += dv * acc

        if bad == 1:
            distorted[e] = 1
            continue

        # --- Step 3: Blend nonlinear & auxiliary linear-elastic contributions via LEI ---
        e_lin = 0.0
        for a in range(24):
            pe_a = 0.0
            for b in range(24):
                kl_ab = E_simpedL * Ktl_ele[a, b]
                pe_a += kl_ab * ue[b]
                K_vals[e, a * 24 + b] = g2 * kt_nl[a, b] + om_g2 * kl_ab
            Fint_ele[e, a] = gamma * p_nl[a] + om_g2 * pe_a
            e_lin += 0.5 * ue[a] * pe_a

        eleEnergy[e] = e_eng + om_g2 * e_lin

    return Fint_ele, K_vals, eleF, eleP, eleA, eleEnergy, distorted


# =============================================================================
# 5. 3D Deterministic Adjoint Sensitivity Kernel
# =============================================================================

@njit(parallel=True, cache=True)
def compute_det_sensitivity_3d(
    u: np.ndarray,
    lam: np.ndarray,
    lm: np.ndarray,
    xPhys: np.ndarray,
    c_vec: np.ndarray,
    E0_vec: np.ndarray,
    E_min: float,
    dminL: float,
    pE: float,
    pEL: float,
    interp_flag: bool,
    beta0: float,
    Bm: np.ndarray,
    dvol: np.ndarray,
    Ktl_ele: np.ndarray,
    eleP: np.ndarray,
    eleA: np.ndarray,
) -> np.ndarray:
    """Compute elementwise adjoint residual contraction dR/d(xPhys)^T @ lam (nele,).

    Differentiates the LEI-blended internal force residual ``R_e(u, xPhys)`` with
    respect to physical density ``xPhys[e]`` and contracts with the adjoint vector
    ``lam`` (for deterministic compliance ``c = F_ext^T u``, ``K_T lam = -F_ext``).
    """
    nele = lm.shape[0]
    lint = Bm.shape[0]
    sens = np.zeros(nele, dtype=np.float64)

    for e in prange(nele):
        # --- Step 1: SIMP moduli, LEI gamma, and their derivatives w.r.t. xPhys ---
        xf = xPhys[e]
        E0 = E0_vec[e]
        E_simped = pow_d0(xf, pE) * (E0 - E_min) + E_min
        dE_dxf = (E0 - E_min) * pow_d1(xf, pE)
        E_minL = dminL * E0
        E_simpedL = pow_d0(xf, pEL) * (E0 - E_minL) + E_minL
        dEL_dxf = (E0 - E_minL) * pow_d1(xf, pEL)

        if interp_flag:
            gamma, dg, _, _ = heaviside_gamma_derivs(xf, c_vec[e], beta0)
        else:
            gamma = 1.0
            dg = 0.0

        # Gather element displacement ue and adjoint vector le
        ue = np.empty(24, dtype=np.float64)
        le = np.empty(24, dtype=np.float64)
        for a in range(24):
            dof = lm[e, a]
            ue[a] = u[dof]
            le[a] = lam[dof]

        # --- Step 2: Auxiliary linear-energy sensitivity d[(1 - gamma^2)*E_L]/dx * le^T Ktl ue ---
        c_lin_dxf = -2.0 * gamma * dg * E_simpedL + (1.0 - gamma * gamma) * dEL_dxf
        lin_quad = 0.0
        for a in range(24):
            acc = 0.0
            for b in range(24):
                acc += Ktl_ele[a, b] * ue[b]
            lin_quad += le[a] * acc
        val = c_lin_dxf * lin_quad

        # --- Step 3: Nonlinear hyperelastic sensitivity via cached Gauss P and A4 ---
        inv_Es = 1.0 / E_simped
        coef_P = dg + gamma * dE_dxf * inv_Es
        coef_A = gamma * dg

        Bue = np.empty(9, dtype=np.float64)
        Ble = np.empty(9, dtype=np.float64)
        for ipt in range(lint):
            B = Bm[ipt]
            dv = dvol[ipt]
            Pt = eleP[e, ipt]
            At = eleA[e, ipt]

            for r in range(9):
                s1 = 0.0
                s2 = 0.0
                for a in range(24):
                    s1 += B[r, a] * ue[a]
                    s2 += B[r, a] * le[a]
                Bue[r] = s1
                Ble[r] = s2

            dot_val = 0.0
            for r in range(9):
                At_Bue_r = 0.0
                for s in range(9):
                    At_Bue_r += At[r, s] * Bue[s]
                dot_val += Ble[r] * (coef_P * Pt[r] + coef_A * At_Bue_r)
            val += dv * dot_val

        sens[e] = val

    return sens


# =============================================================================
# 6. Element Scalar Derivative Helpers (Stochastic & Design Derivatives, App. A.11)
# =============================================================================

@njit(cache=True)
def compute_element_scalar_derivs_uq1(
    e: int,
    xf: float,
    xopt_e: float,
    c_e: float,
    E0: float,
    E_min: float,
    dminL: float,
    pE: float,
    pEL: float,
    interp_flag: bool,
    beta0: float,
    m1: int,
    m2: int,
    m3: int,
    flg_mat: bool,
    flg_geo: bool,
    proj_active: bool,
    mat_sqrt_lam_V: np.ndarray,
    mat_sig: float,
    geo_sqrt_lam_V: np.ndarray,
    geo_eta0: np.ndarray,
    geo_lb: float,
    geo_ub: float,
    beta_proj: float,
):
    """Compute 1st-order stochastic derivatives (dxf/dxi, dE/dxi, dEL/dxi) for element ``e``.

    Used by 1st-order forward UQ (``assemble_uq1_3d``) to build ``dR/dxi_k`` at ``xi = 0``.
    """
    # --- Step 1: Baseline SIMP moduli and LEI gamma(xf) ---
    m = m1 + m2 + m3
    simpE = pow_d0(xf, pE)
    dsimpE = pow_d1(xf, pE)
    E_simped = simpE * (E0 - E_min) + E_min

    simpEL = pow_d0(xf, pEL)
    dsimpEL = pow_d1(xf, pEL)
    E_minL = dminL * E0
    E_simpedL = simpEL * (E0 - E_minL) + E_minL

    if interp_flag:
        gamma, dg, _, _ = heaviside_gamma_derivs(xf, c_e, beta0)
    else:
        gamma = 1.0
        dg = 0.0

    dxf_dxi = np.zeros(m, dtype=np.float64)
    dE_dxi = np.zeros(m, dtype=np.float64)
    dEL_dxi = np.zeros(m, dtype=np.float64)

    # --- Step 2: Material UQ block [m1 : m1+m2] (lognormal E0 field) ---
    if flg_mat and m2 > 0:
        dE0_factor = E0 * mat_sig
        dEL_dE0 = simpEL * (1.0 - dminL) + dminL
        for k in range(m2):
            dE0_k = dE0_factor * mat_sqrt_lam_V[e, k]
            dE_dxi[m1 + k] = simpE * dE0_k
            dEL_dxi[m1 + k] = dEL_dE0 * dE0_k

    # --- Step 3: Geometric UQ block [m1+m2 : m] (uniform Heaviside threshold eta field) ---
    if flg_geo and proj_active and m3 > 0:
        eta0 = geo_eta0[e]
        t2 = math.tanh(beta_proj * (xopt_e - eta0))
        t3 = math.tanh(beta_proj * (1.0 - eta0))
        inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
        coef_geo = (geo_ub - geo_lb) * beta_proj * xf * (t2 - t3) * inv_sqrt2pi
        dE_dxf = (E0 - E_min) * dsimpE
        dEL_dxf = (E0 - E_minL) * dsimpEL
        for k in range(m3):
            dx_k = coef_geo * geo_sqrt_lam_V[e, k]
            idx = m1 + m2 + k
            dxf_dxi[idx] = dx_k
            dE_dxi[idx] = dE_dxf * dx_k
            dEL_dxi[idx] = dEL_dxf * dx_k

    return E_simped, E_simpedL, gamma, dg, dxf_dxi, dE_dxi, dEL_dxi


@njit(cache=True)
def compute_element_scalar_derivs_full(
    e: int,
    xf: float,
    xopt_e: float,
    c_e: float,
    E0: float,
    E_min: float,
    dminL: float,
    pE: float,
    pEL: float,
    interp_flag: bool,
    beta0: float,
    m1: int,
    m2: int,
    m3: int,
    flg_mat: bool,
    flg_geo: bool,
    proj_active: bool,
    mat_sqrt_lam_V: np.ndarray,
    mat_sig: float,
    geo_sqrt_lam_V: np.ndarray,
    geo_eta0: np.ndarray,
    geo_lb: float,
    geo_ub: float,
    beta_proj: float,
):
    """Compute up to 3rd-order mixed stochastic/design scalar derivatives for element ``e``.

    Evaluates ``gamma`` (up to 3rd deriv), ``xPhys`` and ``E0`` derivatives w.r.t.
    ``(xi_k, xi_l, xPhys)``, and chains them through the SIMP laws to produce all
    1st, 2nd, and mixed 3rd derivatives of ``E_simped`` and ``E_simpedL`` required by
    2nd-order forward UQ and coupled adjoint sensitivity assembly (Appendix A.11).
    """
    # --- Step 1: SIMP power derivatives (orders 0..3) and LEI gamma derivatives ---
    m = m1 + m2 + m3
    simpE = pow_d0(xf, pE)
    d1_pE = pow_d1(xf, pE)
    d2_pE = pow_d2(xf, pE)
    d3_pE = pow_d3(xf, pE)
    E_simped = simpE * (E0 - E_min) + E_min

    simpEL = pow_d0(xf, pEL)
    d1_pEL = pow_d1(xf, pEL)
    d2_pEL = pow_d2(xf, pEL)
    d3_pEL = pow_d3(xf, pEL)
    E_minL = dminL * E0
    E_simpedL = simpEL * (E0 - E_minL) + E_minL

    if interp_flag:
        gamma, dg, d2g, d3g = heaviside_gamma_derivs(xf, c_e, beta0)
    else:
        gamma = 1.0
        dg = 0.0
        d2g = 0.0
        d3g = 0.0

    # --- Step 2: Underlying random-field derivatives of E0 (material) and xf (geometric) ---
    dxf_dxi = np.zeros(m, dtype=np.float64)
    d2xf_dxidxf = np.zeros(m, dtype=np.float64)
    d2xf_dxi2 = np.zeros((m, m), dtype=np.float64)
    d3xf_dxi2dxf = np.zeros((m, m), dtype=np.float64)

    dE0_dxi = np.zeros(m, dtype=np.float64)
    d2E0_dxi2 = np.zeros((m, m), dtype=np.float64)

    # Material UQ: E0(xi_2) = exp(mu + sig * sqrt(lam)*V * xi_2)
    if flg_mat and m2 > 0:
        f1 = E0 * mat_sig
        f2 = E0 * mat_sig * mat_sig
        for k in range(m2):
            vk = mat_sqrt_lam_V[e, k]
            dE0_dxi[m1 + k] = f1 * vk
            for l in range(m2):
                d2E0_dxi2[m1 + k, m1 + l] = f2 * vk * mat_sqrt_lam_V[e, l]

    # Geometric UQ: tanh Heaviside projection differentiated w.r.t. Nataf-uniform eta(xi_3)
    if flg_geo and proj_active and m3 > 0:
        eta0 = geo_eta0[e]
        t1 = math.tanh(beta_proj * eta0)
        t2 = math.tanh(beta_proj * (xopt_e - eta0))
        t3 = math.tanh(beta_proj * (1.0 - eta0))
        ba = geo_ub - geo_lb
        inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
        inv_2pi = 1.0 / (2.0 * math.pi)

        c1 = ba * beta_proj * xf * (t2 - t3) * inv_sqrt2pi
        c1_rho = ba * beta_proj * (2.0 * t2 + t1 - t3) * inv_sqrt2pi
        c2 = ba * ba * 2.0 * beta_proj * beta_proj * xf * t2 * (t2 - t3) * inv_2pi
        c2_rho = (
            ba * ba * 2.0 * beta_proj * beta_proj
            * ((t1 + 2.0 * t2) * (t2 - t3) + t2 * (t1 + t2))
            * inv_2pi
        )
        for k in range(m3):
            vk = geo_sqrt_lam_V[e, k]
            ik = m1 + m2 + k
            dxf_dxi[ik] = c1 * vk
            d2xf_dxidxf[ik] = c1_rho * vk
            for l in range(m3):
                vl = geo_sqrt_lam_V[e, l]
                il = m1 + m2 + l
                d2xf_dxi2[ik, il] = c2 * vk * vl
                d3xf_dxi2dxf[ik, il] = c2_rho * vk * vl

    # --- Step 3: Chain rule for 1st-order & mixed (xi_k, xPhys) SIMP modulus derivatives ---
    dE_dxf = (E0 - E_min) * d1_pE
    dEL_dxf = (E0 - E_minL) * d1_pEL
    om_dminL = 1.0 - dminL
    fEL0 = om_dminL * simpEL + dminL

    dE_dxi = np.zeros(m, dtype=np.float64)
    dEL_dxi = np.zeros(m, dtype=np.float64)
    d2E_dxidxf = np.zeros(m, dtype=np.float64)
    d2EL_dxidxf = np.zeros(m, dtype=np.float64)
    for k in range(m):
        dE_dxi[k] = simpE * dE0_dxi[k] + dE_dxf * dxf_dxi[k]
        dEL_dxi[k] = fEL0 * dE0_dxi[k] + dEL_dxf * dxf_dxi[k]
        d2E_dxidxf[k] = (
            d1_pE * dE0_dxi[k]
            + (E0 - E_min) * (d2_pE * dxf_dxi[k] + d1_pE * d2xf_dxidxf[k])
        )
        d2EL_dxidxf[k] = (
            om_dminL * d1_pEL * dE0_dxi[k]
            + (E0 - E_minL) * (d2_pEL * dxf_dxi[k] + d1_pEL * d2xf_dxidxf[k])
        )

    # --- Step 4: Chain rule for 2nd-order (xi_k, xi_l) & 3rd-order (xi_k, xi_l, xPhys) derivatives ---
    d2E_dxi2 = np.zeros((m, m), dtype=np.float64)
    d2EL_dxi2 = np.zeros((m, m), dtype=np.float64)
    d3E_dxi2dxf = np.zeros((m, m), dtype=np.float64)
    d3EL_dxi2dxf = np.zeros((m, m), dtype=np.float64)
    for k in range(m):
        for l in range(m):
            d2E_dxi2[k, l] = (
                simpE * d2E0_dxi2[k, l]
                + d1_pE * (dE0_dxi[k] * dxf_dxi[l] + dxf_dxi[k] * dE0_dxi[l])
                + (E0 - E_min) * (d2_pE * dxf_dxi[k] * dxf_dxi[l] + d1_pE * d2xf_dxi2[k, l])
            )
            d2EL_dxi2[k, l] = (
                fEL0 * d2E0_dxi2[k, l]
                + om_dminL * d1_pEL * (dE0_dxi[k] * dxf_dxi[l] + dxf_dxi[k] * dE0_dxi[l])
                + (E0 - E_minL) * (d2_pEL * dxf_dxi[k] * dxf_dxi[l] + d1_pEL * d2xf_dxi2[k, l])
            )
            d3E_dxi2dxf[k, l] = (
                d1_pE * d2E0_dxi2[k, l]
                + d2_pE * (dE0_dxi[k] * dxf_dxi[l] + dxf_dxi[k] * dE0_dxi[l])
                + d1_pE * (dE0_dxi[k] * d2xf_dxidxf[l] + d2xf_dxidxf[k] * dE0_dxi[l])
                + (E0 - E_min) * (
                    d3_pE * dxf_dxi[k] * dxf_dxi[l]
                    + d2_pE * (d2xf_dxidxf[k] * dxf_dxi[l] + dxf_dxi[k] * d2xf_dxidxf[l] + d2xf_dxi2[k, l])
                    + d1_pE * d3xf_dxi2dxf[k, l]
                )
            )
            d3EL_dxi2dxf[k, l] = (
                om_dminL * d1_pEL * d2E0_dxi2[k, l]
                + om_dminL * d2_pEL * (dE0_dxi[k] * dxf_dxi[l] + dxf_dxi[k] * dE0_dxi[l])
                + om_dminL * d1_pEL * (dE0_dxi[k] * d2xf_dxidxf[l] + d2xf_dxidxf[k] * dE0_dxi[l])
                + (E0 - E_minL) * (
                    d3_pEL * dxf_dxi[k] * dxf_dxi[l]
                    + d2_pEL * (d2xf_dxidxf[k] * dxf_dxi[l] + dxf_dxi[k] * d2xf_dxidxf[l] + d2xf_dxi2[k, l])
                    + d1_pEL * d3xf_dxi2dxf[k, l]
                )
            )

    return (
        E_simped, E_simpedL, gamma, dg, d2g, d3g,
        dE_dxf, dEL_dxf, dxf_dxi, d2xf_dxidxf, d2xf_dxi2, d3xf_dxi2dxf,
        dE_dxi, dEL_dxi, d2E_dxidxf, d2EL_dxidxf,
        d2E_dxi2, d2EL_dxi2, d3E_dxi2dxf, d3EL_dxi2dxf,
    )


# =============================================================================
# 7. 3D Forward UQ Assembly Kernels (1st-Order & 2nd-Order Taylor Perturbation)
# =============================================================================

@njit(parallel=True, cache=True)
def assemble_uq1_3d(
    u0: np.ndarray,
    lm: np.ndarray,
    xPhys: np.ndarray,
    xopt: np.ndarray,
    c_vec: np.ndarray,
    E0_vec: np.ndarray,
    E_min: float,
    dminL: float,
    pE: float,
    pEL: float,
    interp_flag: bool,
    beta0: float,
    Bm: np.ndarray,
    dvol: np.ndarray,
    Ktl_ele: np.ndarray,
    eleP: np.ndarray,
    eleA: np.ndarray,
    m1: int,
    m2: int,
    m3: int,
    flg_mat: bool,
    flg_geo: bool,
    proj_active: bool,
    mat_sqrt_lam_V: np.ndarray,
    mat_sig: float,
    geo_sqrt_lam_V: np.ndarray,
    geo_eta0: np.ndarray,
    geo_lb: float,
    geo_ub: float,
    beta_proj: float,
) -> np.ndarray:
    """Compute 1st-order internal force stochastic derivatives g_int1_ele (nele, 24, m).

    Assembles the explicit partial derivative ``dF_int / dxi_k`` at ``xi = 0`` for
    each random variable ``k = 0..m-1``. Combined with ``g_ext1 = dF_ext / dxi_k``,
    this forms the RHS of the 1st-order perturbation system:
        K_T * (du / dxi_k) = g_ext1[:, k] - g_int1[:, k].
    """
    nele = lm.shape[0]
    lint = Bm.shape[0]
    m = m1 + m2 + m3
    g_int1_ele = np.zeros((nele, 24, m), dtype=np.float64)

    for e in prange(nele):
        # --- Step 1: Element scalar derivatives w.r.t. xi_k and baseline displacements ue ---
        E_simped, E_simpedL, gamma, dg, dxf_dxi, dE_dxi, dEL_dxi = compute_element_scalar_derivs_uq1(
            e, xPhys[e], xopt[e], c_vec[e], E0_vec[e], E_min, dminL,
            pE, pEL, interp_flag, beta0, m1, m2, m3,
            flg_mat, flg_geo, proj_active,
            mat_sqrt_lam_V, mat_sig, geo_sqrt_lam_V, geo_eta0,
            geo_lb, geo_ub, beta_proj,
        )

        ue = np.empty(24, dtype=np.float64)
        for a in range(24):
            ue[a] = u0[lm[e, a]]

        # Unit-E linear internal force vector: kl_u = Ktl_ele @ ue
        kl_u = np.zeros(24, dtype=np.float64)
        for a in range(24):
            acc = 0.0
            for b in range(24):
                acc += Ktl_ele[a, b] * ue[b]
            kl_u[a] = acc

        # --- Step 2: Integrate nonlinear stress force p_vec and tangent action k1_u ---
        p_vec = np.zeros(24, dtype=np.float64)
        k1_u = np.zeros(24, dtype=np.float64)
        Bue = np.empty(9, dtype=np.float64)
        At_Bue = np.empty(9, dtype=np.float64)
        for ipt in range(lint):
            B = Bm[ipt]
            dv = dvol[ipt]
            Pt = eleP[e, ipt]
            At = eleA[e, ipt]
            for r in range(9):
                s1 = 0.0
                for a in range(24):
                    s1 += B[r, a] * ue[a]
                Bue[r] = s1
            for r in range(9):
                s1 = 0.0
                for s in range(9):
                    s1 += At[r, s] * Bue[s]
                At_Bue[r] = s1
            for a in range(24):
                sp = 0.0
                sk = 0.0
                for r in range(9):
                    sp += B[r, a] * Pt[r]
                    sk += B[r, a] * At_Bue[r]
                p_vec[a] += dv * sp
                k1_u[a] += dv * sk

        # --- Step 3: Combine linear & nonlinear contributions for each mode k ---
        inv_Es = 1.0 / E_simped
        om_g2 = 1.0 - gamma * gamma
        for k in range(m):
            dxk = dxf_dxi[k]
            dEk = dE_dxi[k]
            dELk = dEL_dxi[k]
            if dxk == 0.0 and dEk == 0.0 and dELk == 0.0:
                continue
            ck_lin = -2.0 * gamma * dg * dxk * E_simpedL + om_g2 * dELk
            ak_nl = dg * dxk + gamma * dEk * inv_Es
            bk_nl = gamma * dg * dxk
            for a in range(24):
                g_int1_ele[e, a, k] = ck_lin * kl_u[a] + ak_nl * p_vec[a] + bk_nl * k1_u[a]

    return g_int1_ele


@njit(parallel=True, cache=True)
def assemble_uq2_3d(
    u0: np.ndarray,
    du_dxi: np.ndarray,
    lm: np.ndarray,
    xPhys: np.ndarray,
    xopt: np.ndarray,
    c_vec: np.ndarray,
    E0_vec: np.ndarray,
    E_min: float,
    dminL: float,
    nu: float,
    pE: float,
    pEL: float,
    interp_flag: bool,
    beta0: float,
    Bm: np.ndarray,
    dvol: np.ndarray,
    Ktl_ele: np.ndarray,
    eleF: np.ndarray,
    eleP: np.ndarray,
    eleA: np.ndarray,
    m1: int,
    m2: int,
    m3: int,
    flg_mat: bool,
    flg_geo: bool,
    proj_active: bool,
    mat_sqrt_lam_V: np.ndarray,
    mat_sig: float,
    geo_sqrt_lam_V: np.ndarray,
    geo_eta0: np.ndarray,
    geo_lb: float,
    geo_ub: float,
    beta_proj: float,
) -> np.ndarray:
    """Compute 2nd-order internal force perturbation RHS g_int2_ele (nele, 24, n_pairs).

    Iterates over unique symmetric pairs ``(k, l)`` with ``0 <= k <= l < m``
    (``n_pairs = m*(m+1)/2``) and assembles the total 2nd-order residual RHS
    excluding the ``K_T * d2u/(dxi_k dxi_l)`` term, including exact ``A6 : (dF_k x dF_l)``
    material/geometric nonlinearity contractions via ``contract_A6_3d``.
    """
    nele = lm.shape[0]
    lint = Bm.shape[0]
    m = m1 + m2 + m3
    n_pairs = (m * (m + 1)) // 2
    g_int2_ele = np.zeros((nele, 24, n_pairs), dtype=np.float64)

    for e in prange(nele):
        # --- Step 1: Element scalar derivatives up to 2nd order in xi ---
        (
            E_simped, E_simpedL, gamma, dg, d2g, _,
            _, _, dxf_dxi, _, d2xf_dxi2, _,
            dE_dxi, dEL_dxi, _, _,
            d2E_dxi2, d2EL_dxi2, _, _,
        ) = compute_element_scalar_derivs_full(
            e, xPhys[e], xopt[e], c_vec[e], E0_vec[e], E_min, dminL,
            pE, pEL, interp_flag, beta0, m1, m2, m3,
            flg_mat, flg_geo, proj_active,
            mat_sqrt_lam_V, mat_sig, geo_sqrt_lam_V, geo_eta0,
            geo_lb, geo_ub, beta_proj,
        )

        # --- Step 2: Gather baseline u0 and 1st-order displacement sensitivities du/dxi ---
        ue = np.empty(24, dtype=np.float64)
        due = np.empty((24, m), dtype=np.float64)
        for a in range(24):
            dof = lm[e, a]
            ue[a] = u0[dof]
            for k in range(m):
                due[a, k] = du_dxi[dof, k]

        # Precompute unit-E linear forces Ktl @ u0 and Ktl @ (du/dxi_k)
        kl_u0 = np.zeros(24, dtype=np.float64)
        kl_u1 = np.zeros((24, m), dtype=np.float64)
        for a in range(24):
            s0 = 0.0
            for b in range(24):
                s0 += Ktl_ele[a, b] * ue[b]
            kl_u0[a] = s0
            for k in range(m):
                sk = 0.0
                for b in range(24):
                    sk += Ktl_ele[a, b] * due[b, k]
                kl_u1[a, k] = sk

        # LEI linear-energy factor h(rho) = 1 - gamma^2 and its 1st/2nd derivatives
        h0 = 1.0 - gamma * gamma
        h1 = -2.0 * gamma * dg
        h2 = -2.0 * (dg * dg + gamma * d2g)
        c_k = np.empty(m, dtype=np.float64)
        for k in range(m):
            c_k[k] = dEL_dxi[k] * h0 + E_simpedL * h1 * dxf_dxi[k]

        # --- Step 3: Precompute Gauss-point displacement gradients and dF/dxi_k ---
        Bue_gp = np.zeros((lint, 9), dtype=np.float64)
        Bdu_gp = np.zeros((lint, m, 9), dtype=np.float64)
        dF_gp = np.zeros((lint, m, 9), dtype=np.float64)
        for ipt in range(lint):
            B = Bm[ipt]
            for r in range(9):
                s0 = 0.0
                for a in range(24):
                    s0 += B[r, a] * ue[a]
                Bue_gp[ipt, r] = s0
            for k in range(m):
                dg_dxk = dg * dxf_dxi[k]
                for r in range(9):
                    s1 = 0.0
                    for a in range(24):
                        s1 += B[r, a] * due[a, k]
                    Bdu_gp[ipt, k, r] = s1
                    # Total derivative dF/dxi_k = (dgamma/dxi_k) * Grad(u0) + gamma * Grad(du/dxi_k)
                    dF_gp[ipt, k, r] = dg_dxk * Bue_gp[ipt, r] + gamma * s1

        # --- Step 4: Loop over upper-triangular mode pairs (k, l) to assemble g_int2 ---
        inv_Es = 1.0 / E_simped
        vec_A = np.empty(9, dtype=np.float64)
        S_kl = np.empty(9, dtype=np.float64)
        g_tot = np.empty(24, dtype=np.float64)

        pair = 0
        for k in range(m):
            dxk = dxf_dxi[k]
            dEk = dE_dxi[k]
            ck_val = c_k[k]
            for l in range(k, m):
                dxl = dxf_dxi[l]
                dEl = dE_dxi[l]
                dxkl = d2xf_dxi2[k, l]
                dEkl = d2E_dxi2[k, l]
                cl_val = c_k[l]

                # Auxiliary linear-energy 2nd-order term
                h_kl = h2 * dxk * dxl + h1 * dxkl
                c_kl = (
                    d2EL_dxi2[k, l] * h0
                    + dEL_dxi[k] * h1 * dxl
                    + dEL_dxi[l] * h1 * dxk
                    + E_simpedL * h_kl
                )

                for a in range(24):
                    g_tot[a] = c_kl * kl_u0[a] + ck_val * kl_u1[a, l] + cl_val * kl_u1[a, k]

                # Scalar coefficients for P, A4, and A6 Gauss-point stress-derivative terms
                a_kl_s = (
                    (d2g * dxk * dxl + dg * dxkl)
                    + (dg * dxk * dEl + dg * dxl * dEk + gamma * dEkl) * inv_Es
                )
                a_k_s = dg * dxk + gamma * dEk * inv_Es
                a_l_s = dg * dxl + gamma * dEl * inv_Es
                vkl_u0 = d2g * dxk * dxl + dg * dxkl
                vkl_ul = dg * dxk
                vkl_uk = dg * dxl

                # Gauss integration of nonlinear 2nd-order stress perturbation S_kl
                for ipt in range(lint):
                    B = Bm[ipt]
                    dv = dvol[ipt]
                    Fgp = eleF[e, ipt]
                    Pt = eleP[e, ipt]
                    At = eleA[e, ipt]
                    dFk = dF_gp[ipt, k]
                    dFl = dF_gp[ipt, l]

                    for r in range(9):
                        bvkl_r = (
                            vkl_u0 * Bue_gp[ipt, r]
                            + vkl_ul * Bdu_gp[ipt, l, r]
                            + vkl_uk * Bdu_gp[ipt, k, r]
                        )
                        vec_A[r] = a_k_s * dFl[r] + a_l_s * dFk[r] + gamma * bvkl_r

                    a6_kl = contract_A6_3d(Fgp, E_simped, nu, dFk, dFl)
                    for r in range(9):
                        at_v = 0.0
                        for s in range(9):
                            at_v += At[r, s] * vec_A[s]
                        S_kl[r] = a_kl_s * Pt[r] + at_v + gamma * a6_kl[r]

                    for a in range(24):
                        acc = 0.0
                        for r in range(9):
                            acc += B[r, a] * S_kl[r]
                        g_tot[a] += dv * acc

                for a in range(24):
                    g_int2_ele[e, a, pair] = g_tot[a]
                pair += 1

    return g_int2_ele


# =============================================================================
# 8. 3D Coupled Adjoint Sensitivity Assembly Kernels (Robust Objective Gradients)
# =============================================================================

@njit(parallel=True, cache=True)
def assemble_adjoint_uq1_3d(
    u0: np.ndarray,
    du_dxi: np.ndarray,
    d2u_dxi2: np.ndarray,
    mukl: np.ndarray,
    lm: np.ndarray,
    xPhys: np.ndarray,
    xopt: np.ndarray,
    c_vec: np.ndarray,
    E0_vec: np.ndarray,
    E_min: float,
    dminL: float,
    nu: float,
    pE: float,
    pEL: float,
    interp_flag: bool,
    beta0: float,
    Bm: np.ndarray,
    dvol: np.ndarray,
    Ktl_ele: np.ndarray,
    eleF: np.ndarray,
    eleP: np.ndarray,
    eleA: np.ndarray,
    m1: int,
    m2: int,
    m3: int,
    flg_mat: bool,
    flg_geo: bool,
    proj_active: bool,
    mat_sqrt_lam_V: np.ndarray,
    mat_sig: float,
    geo_sqrt_lam_V: np.ndarray,
    geo_eta0: np.ndarray,
    geo_lb: float,
    geo_ub: float,
    beta_proj: float,
):
    """Compute element contributions from 2nd-order residual R_kl^[2] contracted with adjoint mu_kl:
        - dRkl_du0_ele: (nele, 24)    coupling term into 0th-order adjoint lambda_0 RHS
        - dRkl_dui_ele: (nele, 24, m) coupling term into 1st-order adjoint lambda_k RHS
        - dRkl_dxf_ele: (nele,)       direct contribution to robust objective sensitivity dJ/dxPhys

    Evaluates exact A6 and A8 directional contractions (``contract_A6_3d``, ``contract_A8_3d``)
    per Gauss point, exploiting full major/minor symmetry of A6 and A8.
    """
    nele = lm.shape[0]
    lint = Bm.shape[0]
    m = m1 + m2 + m3
    n_pairs = (m * (m + 1)) // 2

    dRkl_du0_ele = np.zeros((nele, 24), dtype=np.float64)
    dRkl_dui_ele = np.zeros((nele, 24, m), dtype=np.float64)
    dRkl_dxf_ele = np.zeros(nele, dtype=np.float64)

    for e in prange(nele):
        # --- Step 1: Full scalar derivatives up to 3rd mixed order (xi_k, xi_l, xPhys) ---
        (
            E_simped, E_simpedL, gamma, dg, d2g, d3g,
            dE_dxf, dEL_dxf, dxf_dxi, d2xf_dxidxf, d2xf_dxi2, d3xf_dxi2dxf,
            dE_dxi, dEL_dxi, d2E_dxidxf, d2EL_dxidxf,
            d2E_dxi2, d2EL_dxi2, d3E_dxi2dxf, d3EL_dxi2dxf,
        ) = compute_element_scalar_derivs_full(
            e, xPhys[e], xopt[e], c_vec[e], E0_vec[e], E_min, dminL,
            pE, pEL, interp_flag, beta0, m1, m2, m3,
            flg_mat, flg_geo, proj_active,
            mat_sqrt_lam_V, mat_sig, geo_sqrt_lam_V, geo_eta0,
            geo_lb, geo_ub, beta_proj,
        )

        # --- Step 2: Gather element state vectors (u0, du/dxi, d2u/dxi2) & adjoint mu_kl ---
        ue = np.empty(24, dtype=np.float64)
        due = np.empty((24, m), dtype=np.float64)
        d2ue = np.empty((24, n_pairs), dtype=np.float64)
        mue = np.empty((24, n_pairs), dtype=np.float64)
        for a in range(24):
            dof = lm[e, a]
            ue[a] = u0[dof]
            for k in range(m):
                due[a, k] = du_dxi[dof, k]
            for p in range(n_pairs):
                d2ue[a, p] = d2u_dxi2[dof, p]
                mue[a, p] = mukl[dof, p]

        # Precompute unit-E linear stiffness products Ktl @ {u0, du, d2u, mu}
        kl_u0 = np.zeros(24, dtype=np.float64)
        kl_u1 = np.zeros((24, m), dtype=np.float64)
        kl_u2 = np.zeros((24, n_pairs), dtype=np.float64)
        kl_mu = np.zeros((24, n_pairs), dtype=np.float64)
        for a in range(24):
            s0 = 0.0
            for b in range(24):
                s0 += Ktl_ele[a, b] * ue[b]
            kl_u0[a] = s0
            for k in range(m):
                sk = 0.0
                for b in range(24):
                    sk += Ktl_ele[a, b] * due[b, k]
                kl_u1[a, k] = sk
            for p in range(n_pairs):
                s2 = 0.0
                sm = 0.0
                for b in range(24):
                    s2 += Ktl_ele[a, b] * d2ue[b, p]
                    sm += Ktl_ele[a, b] * mue[b, p]
                kl_u2[a, p] = s2
                kl_mu[a, p] = sm

        # --- Step 3: Precompute single-index LEI/SIMP derivative coefficients ---
        h0 = 1.0 - gamma * gamma
        h1 = -2.0 * gamma * dg
        h2 = -2.0 * (dg * dg + gamma * d2g)
        h3 = -2.0 * (3.0 * dg * d2g + gamma * d3g)

        c_rho = dEL_dxf * h0 + E_simpedL * h1
        c_k = np.empty(m, dtype=np.float64)
        c_krho = np.empty(m, dtype=np.float64)
        for k in range(m):
            dxk = dxf_dxi[k]
            dxkr = d2xf_dxidxf[k]
            hk = h1 * dxk
            hkr = h2 * dxk + h1 * dxkr
            c_k[k] = dEL_dxi[k] * h0 + E_simpedL * hk
            c_krho[k] = d2EL_dxidxf[k] * h0 + dEL_dxi[k] * h1 + dEL_dxf * hk + E_simpedL * hkr

        inv_Es = 1.0 / E_simped
        a_rho_s = dg + gamma * dE_dxf * inv_Es
        a_k_s = np.empty(m, dtype=np.float64)
        a_krho_s = np.empty(m, dtype=np.float64)
        b_k_s = np.empty(m, dtype=np.float64)
        for k in range(m):
            dxk = dxf_dxi[k]
            dxkr = d2xf_dxidxf[k]
            gk = dg * dxk
            gkr = d2g * dxk + dg * dxkr
            a_k_s[k] = gk + gamma * dE_dxi[k] * inv_Es
            a_krho_s[k] = gkr + (dg * dE_dxi[k] + gk * dE_dxf + gamma * d2E_dxidxf[k]) * inv_Es
            b_k_s[k] = gamma * gk

        # --- Step 4: Precompute Gauss-point kinematic gradients (B*u0, B*du, B*d2u, B*mu, dF) ---
        Bue_gp = np.zeros((lint, 9), dtype=np.float64)
        Bdu_gp = np.zeros((lint, m, 9), dtype=np.float64)
        Bd2u_gp = np.zeros((lint, n_pairs, 9), dtype=np.float64)
        Bmu_gp = np.zeros((lint, n_pairs, 9), dtype=np.float64)
        dF_gp = np.zeros((lint, m, 9), dtype=np.float64)

        for ipt in range(lint):
            B = Bm[ipt]
            for r in range(9):
                s0 = 0.0
                for a in range(24):
                    s0 += B[r, a] * ue[a]
                Bue_gp[ipt, r] = s0
            for k in range(m):
                gk = dg * dxf_dxi[k]
                for r in range(9):
                    s1 = 0.0
                    for a in range(24):
                        s1 += B[r, a] * due[a, k]
                    Bdu_gp[ipt, k, r] = s1
                    dF_gp[ipt, k, r] = gk * Bue_gp[ipt, r] + gamma * s1
            for p in range(n_pairs):
                for r in range(9):
                    s2 = 0.0
                    sm = 0.0
                    for a in range(24):
                        s2 += B[r, a] * d2ue[a, p]
                        sm += B[r, a] * mue[a, p]
                    Bd2u_gp[ipt, p, r] = s2
                    Bmu_gp[ipt, p, r] = sm

        # --- Step 5: Loop over symmetric mode pairs (k, l) to accumulate adjoint contractions ---
        acc_du0 = np.zeros(24, dtype=np.float64)
        acc_dui = np.zeros((24, m), dtype=np.float64)
        acc_dxf = 0.0

        vkl = np.empty(9, dtype=np.float64)
        vkr = np.empty(9, dtype=np.float64)
        vlr = np.empty(9, dtype=np.float64)
        vklr = np.empty(9, dtype=np.float64)
        At_Bmu = np.empty(9, dtype=np.float64)
        v_comb = np.empty(9, dtype=np.float64)
        rhs_du0 = np.empty(9, dtype=np.float64)
        rhs_uk = np.empty(9, dtype=np.float64)
        rhs_ul = np.empty(9, dtype=np.float64)

        g2 = gamma * gamma
        pair = 0
        for k in range(m):
            dxk = dxf_dxi[k]
            dxkr = d2xf_dxidxf[k]
            gk = dg * dxk
            gkr = d2g * dxk + dg * dxkr
            ak = a_k_s[k]
            akr = a_krho_s[k]
            bk = b_k_s[k]
            ck = c_k[k]
            ckr = c_krho[k]
            hk = h1 * dxk
            hkr = h2 * dxk + h1 * dxkr

            for l in range(k, m):
                dxl = dxf_dxi[l]
                dxlr = d2xf_dxidxf[l]
                dxkl = d2xf_dxi2[k, l]
                dxklr = d3xf_dxi2dxf[k, l]

                gl = dg * dxl
                glr = d2g * dxl + dg * dxlr
                gkl = d2g * dxk * dxl + dg * dxkl
                gklr = d3g * dxk * dxl + d2g * (dxkr * dxl + dxk * dxlr + dxkl) + dg * dxklr

                al = a_k_s[l]
                alr = a_krho_s[l]
                bl = b_k_s[l]
                cl = c_k[l]
                clr = c_krho[l]
                hl = h1 * dxl
                hlr = h2 * dxl + h1 * dxlr

                # Two-index linear-energy and nonlinear-energy derivative scalars
                hkl = h2 * dxk * dxl + h1 * dxkl
                hklr = h3 * dxk * dxl + h2 * (dxkr * dxl + dxk * dxlr + dxkl) + h1 * dxklr
                c_kl = (
                    d2EL_dxi2[k, l] * h0
                    + dEL_dxi[k] * hl
                    + dEL_dxi[l] * hk
                    + E_simpedL * hkl
                )
                c_klr = (
                    d3EL_dxi2dxf[k, l] * h0
                    + d2EL_dxi2[k, l] * h1
                    + d2EL_dxidxf[k] * hl + dEL_dxi[k] * hlr
                    + d2EL_dxidxf[l] * hk + dEL_dxi[l] * hkr
                    + dEL_dxf * hkl + E_simpedL * hklr
                )

                a_kl_s = (
                    gkl
                    + (gk * dE_dxi[l] + gl * dE_dxi[k] + gamma * d2E_dxi2[k, l]) * inv_Es
                )
                b_kl_s = gamma * gkl
                a_klr_s = (
                    gklr
                    + (
                        gkl * dE_dxf
                        + gkr * dE_dxi[l] + gk * d2E_dxidxf[l]
                        + glr * dE_dxi[k] + gl * d2E_dxidxf[k]
                        + dg * d2E_dxi2[k, l] + gamma * d3E_dxi2dxf[k, l]
                    ) * inv_Es
                )

                # Linear energy contributions to dRkl/dxPhys, dRkl/du0, and dRkl/du_i
                lin_dxf = 0.0
                for a in range(24):
                    mu_a = mue[a, pair]
                    lin_dxf += mu_a * (
                        c_klr * kl_u0[a]
                        + ckr * kl_u1[a, l]
                        + clr * kl_u1[a, k]
                        + c_rho * kl_u2[a, pair]
                    )
                    acc_du0[a] += c_kl * kl_mu[a, pair]
                    acc_dui[a, k] += cl * kl_mu[a, pair]
                    acc_dui[a, l] += ck * kl_mu[a, pair]
                acc_dxf += lin_dxf

                coef_k1_du0 = a_kl_s * gamma + ak * gl + al * gk + b_kl_s
                coef_k1_uk = al * gamma + bl
                coef_k1_ul = ak * gamma + bk

                # Gauss integration of nonlinear A4, A6, A8 adjoint contractions
                for ipt in range(lint):
                    B = Bm[ipt]
                    dv = dvol[ipt]
                    Fgp = eleF[e, ipt]
                    Pt = eleP[e, ipt]
                    At = eleA[e, ipt]

                    Bue = Bue_gp[ipt]
                    Bduk = Bdu_gp[ipt, k]
                    Bdul = Bdu_gp[ipt, l]
                    Bd2u = Bd2u_gp[ipt, pair]
                    Bmu = Bmu_gp[ipt, pair]
                    vk = dF_gp[ipt, k]
                    vl = dF_gp[ipt, l]

                    # Higher-order deformation-gradient derivative vectors
                    for r in range(9):
                        vkl[r] = gkl * Bue[r] + gk * Bdul[r] + gl * Bduk[r] + gamma * Bd2u[r]
                        vkr[r] = gkr * Bue[r] + dg * Bduk[r]
                        vlr[r] = glr * Bue[r] + dg * Bdul[r]
                        vklr[r] = gklr * Bue[r] + gkr * Bdul[r] + glr * Bduk[r] + dg * Bd2u[r]

                    for s in range(9):
                        acc = 0.0
                        for r in range(9):
                            acc += Bmu[r] * At[r, s]
                        At_Bmu[s] = acc

                    # Exact directional contractions (using full symmetry of A6 and A8!)
                    m6_vl = contract_A6_3d(Fgp, E_simped, nu, Bmu, vl)
                    m6_vk = contract_A6_3d(Fgp, E_simped, nu, Bmu, vk)
                    m6_vkl = contract_A6_3d(Fgp, E_simped, nu, Bmu, vkl)
                    w8 = contract_A8_3d(Fgp, E_simped, nu, Bmu, vk, vl)

                    # --- Sub-step 5a: Direct design derivative dRkl/d(xPhys) . mu_kl (Eq. A13) ---
                    dxf_gp = 0.0
                    for r in range(9):
                        v_lin = (
                            a_kl_s * dg * Bue[r]
                            + akr * vl[r] + ak * vlr[r]
                            + alr * vk[r] + al * vkr[r]
                            + a_rho_s * vkl[r] + gamma * vklr[r]
                        )
                        # M6 : (Bue x (ak*dg*vl + al*dg*vk + gamma*dg*vkl) + vk x (a_rho_s*vl + gamma*vlr) + vl x (gamma*vkr))
                        # Using symmetry M6[s,t] = M6[t,s]:
                        #   sum_{s,t} M6[s,t] * X[s] * Y[t] = (M6 @ Y) . X
                        m6_term = (
                            m6_vl[r] * (ak * dg * Bue[r] + a_rho_s * vk[r] + gamma * vkr[r])
                            + m6_vk[r] * (al * dg * Bue[r] + gamma * vlr[r])
                            + m6_vkl[r] * (gamma * dg * Bue[r])
                        )
                        dxf_gp += (
                            a_klr_s * Bmu[r] * Pt[r]
                            + gamma * dg * w8[r] * Bue[r]
                            + At_Bmu[r] * v_lin
                            + m6_term
                        )
                    acc_dxf += dv * dxf_gp

                    # --- Sub-step 5b: State coupling dRkl/du0 & dRkl/du_i . mu_kl (Eq. A16) ---
                    # M6 @ (coef_k1_ul*vl + coef_k1_uk*vk + g2*vkl) = coef_k1_ul*m6_vl + coef_k1_uk*m6_vk + g2*m6_vkl
                    for t in range(9):
                        m6_v = coef_k1_ul * m6_vl[t] + coef_k1_uk * m6_vk[t] + g2 * m6_vkl[t]
                        rhs_du0[t] = coef_k1_du0 * At_Bmu[t] + m6_v + g2 * w8[t]
                        rhs_uk[t] = coef_k1_uk * At_Bmu[t] + g2 * m6_vl[t]
                        rhs_ul[t] = coef_k1_ul * At_Bmu[t] + g2 * m6_vk[t]

                    for a in range(24):
                        s0 = 0.0
                        sk_a = 0.0
                        sl_a = 0.0
                        for t in range(9):
                            bt = B[t, a]
                            s0 += bt * rhs_du0[t]
                            sk_a += bt * rhs_uk[t]
                            sl_a += bt * rhs_ul[t]
                        acc_du0[a] += dv * s0
                        acc_dui[a, k] += dv * sk_a
                        acc_dui[a, l] += dv * sl_a

                pair += 1

        # Store accumulated element contributions
        for a in range(24):
            dRkl_du0_ele[e, a] = acc_du0[a]
            for k in range(m):
                dRkl_dui_ele[e, a, k] = acc_dui[a, k]
        dRkl_dxf_ele[e] = acc_dxf

    return dRkl_du0_ele, dRkl_dui_ele, dRkl_dxf_ele


@njit(parallel=True, cache=True)
def assemble_adjoint_uq2_3d(
    u0: np.ndarray,
    du_dxi: np.ndarray,
    lambdak: np.ndarray,
    lm: np.ndarray,
    xPhys: np.ndarray,
    xopt: np.ndarray,
    c_vec: np.ndarray,
    E0_vec: np.ndarray,
    E_min: float,
    dminL: float,
    nu: float,
    pE: float,
    pEL: float,
    interp_flag: bool,
    beta0: float,
    Bm: np.ndarray,
    dvol: np.ndarray,
    Ktl_ele: np.ndarray,
    eleF: np.ndarray,
    eleP: np.ndarray,
    eleA: np.ndarray,
    m1: int,
    m2: int,
    m3: int,
    flg_mat: bool,
    flg_geo: bool,
    proj_active: bool,
    mat_sqrt_lam_V: np.ndarray,
    mat_sig: float,
    geo_sqrt_lam_V: np.ndarray,
    geo_eta0: np.ndarray,
    geo_lb: float,
    geo_ub: float,
    beta_proj: float,
):
    """Compute element contributions from 1st-order residual R_k^[1] contracted with adjoint lambda_k:
        - dRk_du0_ele: (nele, 24) coupling term into 0th-order adjoint lambda_0 RHS
        - dRk_dxf_ele: (nele,)    direct contribution to robust objective sensitivity dJ/dxPhys
    """
    nele = lm.shape[0]
    lint = Bm.shape[0]
    m = m1 + m2 + m3

    dRk_du0_ele = np.zeros((nele, 24), dtype=np.float64)
    dRk_dxf_ele = np.zeros(nele, dtype=np.float64)

    for e in prange(nele):
        # --- Step 1: Element scalar derivatives w.r.t. xi_k and mixed (xi_k, xPhys) ---
        (
            E_simped, E_simpedL, gamma, dg, d2g, _,
            dE_dxf, dEL_dxf, dxf_dxi, d2xf_dxidxf, _, _,
            dE_dxi, dEL_dxi, d2E_dxidxf, d2EL_dxidxf,
            _, _, _, _,
        ) = compute_element_scalar_derivs_full(
            e, xPhys[e], xopt[e], c_vec[e], E0_vec[e], E_min, dminL,
            pE, pEL, interp_flag, beta0, m1, m2, m3,
            flg_mat, flg_geo, proj_active,
            mat_sqrt_lam_V, mat_sig, geo_sqrt_lam_V, geo_eta0,
            geo_lb, geo_ub, beta_proj,
        )

        # --- Step 2: Gather element u0, du/dxi, and 1st-order adjoints lambda_k ---
        ue = np.empty(24, dtype=np.float64)
        due = np.empty((24, m), dtype=np.float64)
        le = np.empty((24, m), dtype=np.float64)
        for a in range(24):
            dof = lm[e, a]
            ue[a] = u0[dof]
            for k in range(m):
                due[a, k] = du_dxi[dof, k]
                le[a, k] = lambdak[dof, k]

        # Precompute unit-E linear stiffness products Ktl @ {u0, du, lambda_k}
        kl_u0 = np.zeros(24, dtype=np.float64)
        kl_u1 = np.zeros((24, m), dtype=np.float64)
        kl_lam = np.zeros((24, m), dtype=np.float64)
        for a in range(24):
            s0 = 0.0
            for b in range(24):
                s0 += Ktl_ele[a, b] * ue[b]
            kl_u0[a] = s0
            for k in range(m):
                s1 = 0.0
                sl = 0.0
                for b in range(24):
                    s1 += Ktl_ele[a, b] * due[b, k]
                    sl += Ktl_ele[a, b] * le[b, k]
                kl_u1[a, k] = s1
                kl_lam[a, k] = sl

        h0 = 1.0 - gamma * gamma
        h1 = -2.0 * gamma * dg
        h2 = -2.0 * (dg * dg + gamma * d2g)
        c_rho = dEL_dxf * h0 + E_simpedL * h1
        inv_Es = 1.0 / E_simped
        b_rho_s = 2.0 * gamma * dg + gamma * gamma * dE_dxf * inv_Es

        # --- Step 3: Precompute Gauss-point kinematic gradients (B*u0, B*du, B*lambda_k) ---
        Bue_gp = np.zeros((lint, 9), dtype=np.float64)
        Bdu_gp = np.zeros((lint, m, 9), dtype=np.float64)
        Blam_gp = np.zeros((lint, m, 9), dtype=np.float64)
        for ipt in range(lint):
            B = Bm[ipt]
            for r in range(9):
                s0 = 0.0
                for a in range(24):
                    s0 += B[r, a] * ue[a]
                Bue_gp[ipt, r] = s0
            for k in range(m):
                for r in range(9):
                    s1 = 0.0
                    sl = 0.0
                    for a in range(24):
                        s1 += B[r, a] * due[a, k]
                        sl += B[r, a] * le[a, k]
                    Bdu_gp[ipt, k, r] = s1
                    Blam_gp[ipt, k, r] = sl

        # --- Step 4: Loop over stochastic modes k = 0..m-1 to contract R_k^[1] with lambda_k ---
        acc_du0 = np.zeros(24, dtype=np.float64)
        acc_dxf = 0.0

        vk = np.empty(9, dtype=np.float64)
        At_Blam = np.empty(9, dtype=np.float64)
        rhs_du0 = np.empty(9, dtype=np.float64)

        for k in range(m):
            dxk = dxf_dxi[k]
            dxkr = d2xf_dxidxf[k]
            gk = dg * dxk
            gkr = d2g * dxk + dg * dxkr

            hk = h1 * dxk
            hkr = h2 * dxk + h1 * dxkr
            c_k = dEL_dxi[k] * h0 + E_simpedL * hk
            c_kr = d2EL_dxidxf[k] * h0 + dEL_dxi[k] * h1 + dEL_dxf * hk + E_simpedL * hkr

            a_k_s = gk + gamma * dE_dxi[k] * inv_Es
            a_kr_s = gkr + (dg * dE_dxi[k] + gk * dE_dxf + gamma * d2E_dxidxf[k]) * inv_Es
            b_k_s = gamma * gk
            b_kr_s = dg * gk + gamma * gkr + gamma * gk * dE_dxf * inv_Es

            # Linear energy contributions
            for a in range(24):
                acc_dxf += le[a, k] * (c_kr * kl_u0[a] + c_rho * kl_u1[a, k])
                acc_du0[a] += c_k * kl_lam[a, k]

            # Gauss integration of nonlinear A4 & A6 adjoint contractions
            coef_k1_du0 = gamma * a_k_s + b_k_s
            for ipt in range(lint):
                B = Bm[ipt]
                dv = dvol[ipt]
                Fgp = eleF[e, ipt]
                Pt = eleP[e, ipt]
                At = eleA[e, ipt]
                Bue = Bue_gp[ipt]
                Bduk = Bdu_gp[ipt, k]
                Blam = Blam_gp[ipt, k]

                for r in range(9):
                    vk[r] = gk * Bue[r] + gamma * Bduk[r]

                for s in range(9):
                    acc = 0.0
                    for r in range(9):
                        acc += Blam[r] * At[r, s]
                    At_Blam[s] = acc

                # Exact directional contractions:
                # m6_vk = A6 : (Blam x vk)
                # Notice: b_k_s*dg*(Bue x Bue) + gamma^2*dg*(Bue x Bduk) = gamma*dg*(Bue x vk)
                m6_vk = contract_A6_3d(Fgp, E_simped, nu, Blam, vk)

                dxf_gp = 0.0
                for r in range(9):
                    dxf_gp += (
                        a_kr_s * Blam[r] * Pt[r]
                        + At_Blam[r] * ((a_k_s * dg + b_kr_s) * Bue[r] + b_rho_s * Bduk[r])
                        + gamma * dg * m6_vk[r] * Bue[r]
                    )
                acc_dxf += dv * dxf_gp

                for t in range(9):
                    rhs_du0[t] = coef_k1_du0 * At_Blam[t] + gamma * gamma * m6_vk[t]

                for a in range(24):
                    acc = 0.0
                    for t in range(9):
                        acc += B[t, a] * rhs_du0[t]
                    acc_du0[a] += dv * acc

        for a in range(24):
            dRk_du0_ele[e, a] = acc_du0[a]
        dRk_dxf_ele[e] = acc_dxf

    return dRk_du0_ele, dRk_dxf_ele


# =============================================================================
# 9. Global DOF Scatter-Add Assembly Helpers (Serial, Race-Free)
# =============================================================================

@njit(cache=True)
def scatter_add_1d_3d(lm: np.ndarray, ele_vecs: np.ndarray, ndof: int) -> np.ndarray:
    """Assemble (nele, 24) element vectors into global (ndof,) vector via LM map."""
    out = np.zeros(ndof, dtype=np.float64)
    nele = lm.shape[0]
    for e in range(nele):
        for a in range(24):
            out[lm[e, a]] += ele_vecs[e, a]
    return out


@njit(cache=True)
def scatter_add_2d_3d(lm: np.ndarray, ele_mats: np.ndarray, ndof: int) -> np.ndarray:
    """Assemble (nele, 24, ncols) element matrices into global (ndof, ncols) matrix via LM map."""
    ncols = ele_mats.shape[2]
    out = np.zeros((ndof, ncols), dtype=np.float64)
    nele = lm.shape[0]
    for e in range(nele):
        for a in range(24):
            dof = lm[e, a]
            for c in range(ncols):
                out[dof, c] += ele_mats[e, a, c]
    return out
