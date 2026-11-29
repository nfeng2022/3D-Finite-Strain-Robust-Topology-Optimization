"""3D Karhunen-Loeve (KL) random field discretization via exact 3D Kronecker factorization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
from scipy.stats import norm

from .config import MaterialConfig3D, UQConfig3D
from .mesh import FEMesh3D


@dataclass
class UQData3D:
    """Precomputed 3D uncertainty quantification data at xi = 0."""

    m1: int
    m2: int
    m3: int
    m: int

    # 3D Load UQ
    flg_loading: bool
    load_dofs: np.ndarray       # (nloads, 3) int32
    load_chol: np.ndarray       # (3, 3) float64
    g_ext1: np.ndarray          # (ndof, m) float64

    # 3D Material UQ
    flg_material: bool
    E0: np.ndarray              # (nele,) float64 at xi = 0
    mat_lam: np.ndarray         # (m2,) float64
    mat_V: np.ndarray           # (nele, m2) float64
    mat_sqrt_lam_V: np.ndarray  # (nele, m2) float64
    mat_mu: float
    mat_sig: float
    mat_spectrum: float

    # 3D Geometric UQ
    flg_geometric: bool
    eta0: np.ndarray            # (nele,) float64 at xi = 0
    geo_lam: np.ndarray         # (m3,) float64
    geo_V: np.ndarray           # (nele, m3) float64
    geo_sqrt_lam_V: np.ndarray  # (nele, m3) float64
    geo_lb: float
    geo_ub: float
    geo_spectrum: float


def _eig_1d_kernel(coords_1d: np.ndarray, lc: float) -> Tuple[np.ndarray, np.ndarray]:
    """Compute descending eigenpairs of 1D squared-exponential correlation matrix."""
    n = len(coords_1d)
    if np.isinf(lc):
        return np.array([float(n)], dtype=np.float64), np.ones((n, 1), dtype=np.float64) / np.sqrt(n)
    d = coords_1d[:, None] - coords_1d[None, :]
    R = np.exp(-0.5 * (d / lc) ** 2)
    w, v = eigh(R)
    idx = np.argsort(w)[::-1]
    lam = np.maximum(w[idx], 0.0)
    V = v[:, idx]
    # Canonical sign convention: largest-magnitude entry positive for deterministic reproducibility
    for k in range(V.shape[1]):
        j_max = int(np.argmax(np.abs(V[:, k])))
        if V[j_max, k] < 0.0:
            V[:, k] *= -1.0
    return lam, V


def kl_expansion_gaussian_kernel_3d(
    centroids: np.ndarray,
    lc: Tuple[float, float, float],
    nelx: int = 0,
    nely: int = 0,
    nelz: int = 0,
    threshold: float = 0.90,
) -> Tuple[int, np.ndarray, np.ndarray, float]:
    """Compute truncated 3D KL expansion for separable squared-exponential kernel:

        R(X_a, X_b) = exp(-dx^2/(2*lcx^2) - dy^2/(2*lcy^2) - dz^2/(2*lcz^2))

    Uses exact 3D Kronecker factorization R = R_z (x) R_y (x) R_x on structured grids
    (O(nelx^3 + nely^3 + nelz^3)), with dense/eigsh fallback for unstructured meshes.
    """
    nele = centroids.shape[0]
    lcx, lcy, lcz = float(lc[0]), float(lc[1]), float(lc[2])

    if nelx > 0 and nely > 0 and nelz > 0 and nelx * nely * nelz == nele:
        xg = centroids[:, 0].reshape(nelz, nely, nelx)
        yg = centroids[:, 1].reshape(nelz, nely, nelx)
        zg = centroids[:, 2].reshape(nelz, nely, nelx)
        is_tensor = (
            np.allclose(xg, xg[0:1, 0:1, :], rtol=1e-10, atol=1e-10)
            and np.allclose(yg, yg[0:1, :, 0:1], rtol=1e-10, atol=1e-10)
            and np.allclose(zg, zg[:, 0:1, 0:1], rtol=1e-10, atol=1e-10)
        )
        if is_tensor:
            xs = xg[0, 0, :]
            ys = yg[0, :, 0]
            zs = zg[:, 0, 0]

            lam_x, Vx = _eig_1d_kernel(xs, lcx)
            lam_y, Vy = _eig_1d_kernel(ys, lcy)
            lam_z, Vz = _eig_1d_kernel(zs, lcz)

            # 3D Kronecker eigenvalues: lam_z[a] * lam_y[b] * lam_x[c]
            lam_3d = lam_z[:, None, None] * lam_y[None, :, None] * lam_x[None, None, :]
            flat_lam = lam_3d.ravel()
            order = np.argsort(flat_lam)[::-1]
            sorted_lam = flat_lam[order]

            cum_ratio = np.cumsum(sorted_lam) / float(nele)
            m = int(np.searchsorted(cum_ratio, threshold)) + 1
            m = min(m, len(sorted_lam))

            nx_k = len(lam_x)
            ny_k = len(lam_y)
            V = np.empty((nele, m), dtype=np.float64)
            for k in range(m):
                flat_idx = int(order[k])
                iz_m = flat_idx // (ny_k * nx_k)
                rem = flat_idx % (ny_k * nx_k)
                iy_m = rem // nx_k
                ix_m = rem % nx_k
                mode3d = Vz[:, iz_m, None, None] * Vy[None, :, iy_m, None] * Vx[None, None, :, ix_m]
                V[:, k] = mode3d.ravel()

            return m, sorted_lam[:m].copy(), V, float(cum_ratio[m - 1])

    # General unstructured mesh fallback
    dx = centroids[:, 0:1] - centroids[:, 0:1].T
    dy = centroids[:, 1:2] - centroids[:, 1:2].T
    dz = centroids[:, 2:3] - centroids[:, 2:3].T
    arg = np.zeros((nele, nele), dtype=np.float64)
    if not np.isinf(lcx):
        arg += -0.5 * (dx / lcx) ** 2
    if not np.isinf(lcy):
        arg += -0.5 * (dy / lcy) ** 2
    if not np.isinf(lcz):
        arg += -0.5 * (dz / lcz) ** 2
    R = np.exp(arg)

    if nele <= 2000:
        w, v = eigh(R)
        idx = np.argsort(w)[::-1]
        lam = np.maximum(w[idx], 0.0)
        V_all = v[:, idx]
        cum_ratio = np.cumsum(lam) / float(nele)
        m = int(np.searchsorted(cum_ratio, threshold)) + 1
        return m, lam[:m].copy(), V_all[:, :m].copy(), float(cum_ratio[m - 1])
    else:
        k_req = min(100, nele - 2)
        w, v = eigsh(R, k=k_req, which="LA")
        idx = np.argsort(w)[::-1]
        lam = np.maximum(w[idx], 0.0)
        V_all = v[:, idx]
        cum_ratio = np.cumsum(lam) / float(nele)
        m = min(int(np.searchsorted(cum_ratio, threshold)) + 1, k_req)
        return m, lam[:m].copy(), V_all[:, :m].copy(), float(cum_ratio[m - 1])


def prepare_uq_data_3d(mesh: FEMesh3D, mat_cfg: MaterialConfig3D, uq_cfg: UQConfig3D) -> UQData3D:
    """Initialize 3D UQ data structures, KL expansions, and baseline fields at xi = 0."""
    nele = mesh.nele
    ndof = mesh.ndof

    flg_load = bool(uq_cfg.enabled and uq_cfg.loading.enabled)
    flg_mat = bool(uq_cfg.enabled and uq_cfg.material.enabled)
    flg_geo = bool(uq_cfg.enabled and uq_cfg.geometric.enabled)

    # 1. 3D Load uncertainty (m1 = 3)
    if flg_load:
        m1 = 3
        mesh.set_uniform_nodal_load(
            uq_cfg.loading.mu[0], uq_cfg.loading.mu[1], uq_cfg.loading.mu[2]
        )
        load_dofs = mesh.get_loaded_node_dofs()
        load_chol = uq_cfg.loading.get_cholesky()
    else:
        m1 = 0
        load_dofs = np.zeros((0, 3), dtype=np.int32)
        load_chol = np.zeros((3, 3), dtype=np.float64)

    # 2. 3D Material uncertainty
    if flg_mat:
        m2, mat_lam, mat_V, mat_spec = kl_expansion_gaussian_kernel_3d(
            mesh.centroids,
            uq_cfg.material.lc,
            nelx=mesh.nelx,
            nely=mesh.nely,
            nelz=mesh.nelz,
            threshold=uq_cfg.material.kl_threshold,
        )
        mat_mu, mat_sig = uq_cfg.material.get_lognormal_params(mat_cfg.E)
        E0 = np.full(nele, float(np.exp(mat_mu)), dtype=np.float64)
        mat_sqrt_lam_V = mat_V * np.sqrt(mat_lam)[None, :]
    else:
        m2 = 0
        mat_lam = np.zeros(0, dtype=np.float64)
        mat_V = np.zeros((nele, 0), dtype=np.float64)
        mat_sqrt_lam_V = np.zeros((nele, 0), dtype=np.float64)
        mat_mu = float(np.log(mat_cfg.E))
        mat_sig = 0.0
        mat_spec = 1.0
        E0 = np.full(nele, mat_cfg.E, dtype=np.float64)

    # 3. 3D Geometric uncertainty
    if flg_geo:
        m3, geo_lam, geo_V, geo_spec = kl_expansion_gaussian_kernel_3d(
            mesh.centroids,
            uq_cfg.geometric.lc,
            nelx=mesh.nelx,
            nely=mesh.nely,
            nelz=mesh.nelz,
            threshold=uq_cfg.geometric.kl_threshold,
        )
        lb = float(uq_cfg.geometric.lb)
        ub = float(uq_cfg.geometric.ub)
        eta0 = np.full(nele, 0.5 * (lb + ub), dtype=np.float64)
        geo_sqrt_lam_V = geo_V * np.sqrt(geo_lam)[None, :]
    else:
        m3 = 0
        geo_lam = np.zeros(0, dtype=np.float64)
        geo_V = np.zeros((nele, 0), dtype=np.float64)
        geo_sqrt_lam_V = np.zeros((nele, 0), dtype=np.float64)
        lb = 0.5
        ub = 0.5
        geo_spec = 1.0
        eta0 = np.full(nele, 0.5, dtype=np.float64)

    m = m1 + m2 + m3

    # Assemble g_ext1 (ndof, m) for 3D loads
    g_ext1 = np.zeros((ndof, m), dtype=np.float64)
    if flg_load and len(load_dofs) > 0:
        for comp in range(3):
            for col in range(3):
                if load_chol[comp, col] != 0.0:
                    g_ext1[load_dofs[:, comp], col] += load_chol[comp, col]

    return UQData3D(
        m1=m1,
        m2=m2,
        m3=m3,
        m=m,
        flg_loading=flg_load,
        load_dofs=load_dofs,
        load_chol=load_chol,
        g_ext1=g_ext1,
        flg_material=flg_mat,
        E0=E0,
        mat_lam=mat_lam,
        mat_V=mat_V,
        mat_sqrt_lam_V=mat_sqrt_lam_V,
        mat_mu=mat_mu,
        mat_sig=mat_sig,
        mat_spectrum=mat_spec,
        flg_geometric=flg_geo,
        eta0=eta0,
        geo_lam=geo_lam,
        geo_V=geo_V,
        geo_sqrt_lam_V=geo_sqrt_lam_V,
        geo_lb=lb,
        geo_ub=ub,
        geo_spectrum=geo_spec,
    )


def sample_random_fields_3d(
    uq_data: UQData3D,
    xi: np.ndarray,
    default_E: float,
    default_eta: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate (load_delta (3,), E0_sample (nele,), eta_sample (nele,)) for standard normal xi."""
    nele = len(uq_data.E0)
    xi = np.asarray(xi, dtype=np.float64)

    if uq_data.flg_loading:
        load_delta = uq_data.load_chol @ xi[: uq_data.m1]
    else:
        load_delta = np.zeros(3, dtype=np.float64)

    if uq_data.flg_material:
        xi2 = xi[uq_data.m1 : uq_data.m1 + uq_data.m2]
        z2 = uq_data.mat_sqrt_lam_V @ xi2
        E0_sample = np.exp(uq_data.mat_mu + uq_data.mat_sig * z2)
    else:
        E0_sample = np.full(nele, default_E, dtype=np.float64)

    if uq_data.flg_geometric:
        xi3 = xi[uq_data.m1 + uq_data.m2 : uq_data.m]
        z3 = uq_data.geo_sqrt_lam_V @ xi3
        eta_sample = uq_data.geo_lb + (uq_data.geo_ub - uq_data.geo_lb) * norm.cdf(z3)
    else:
        eta_sample = np.full(nele, default_eta, dtype=np.float64)

    return load_delta, E0_sample, eta_sample
