"""3D visualization and animated GIF generation from HDF5 3D archives.

Uses:
  - Exterior-surface voxel Poly3DCollection for coarse meshes (nelx <= 16), and
  - High-speed Numba-accelerated trilinear iso-surface 3D raymarching with
    smooth gradient normals, studio Phong lighting, and ambient occlusion for
    high-resolution fine 3D meshes (e.g. 40x40x120 = 192,000 H8 elements).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from numba import njit, prange
import numpy as np
from PIL import Image


# ==============================================================================
# NUMBA RAYMARCHING KERNELS — CARTESIAN BOX DOMAINS
# ==============================================================================

@njit(cache=True)
def _trilinear_sample(rho: np.ndarray, x: float, y: float, z: float,
                      nx: int, ny: int, nz: int) -> float:
    """Sample continuous density field rho[nz, ny, nx] at normalized grid coords (x in [0,nx], ...)."""
    fx = x - 0.5
    fy = y - 0.5
    fz = z - 0.5
    ix = int(np.floor(fx))
    iy = int(np.floor(fy))
    iz = int(np.floor(fz))
    tx = fx - ix
    ty = fy - iy
    tz = fz - iz

    def get(px: int, py: int, pz: int) -> float:
        if px < 0 or px >= nx or py < 0 or py >= ny or pz < 0 or pz >= nz:
            return 0.0
        return rho[pz, py, px]

    c000 = get(ix, iy, iz)
    c100 = get(ix + 1, iy, iz)
    c010 = get(ix, iy + 1, iz)
    c110 = get(ix + 1, iy + 1, iz)
    c001 = get(ix, iy, iz + 1)
    c101 = get(ix + 1, iy, iz + 1)
    c011 = get(ix, iy + 1, iz + 1)
    c111 = get(ix + 1, iy + 1, iz + 1)

    c00 = c000 * (1.0 - tx) + c100 * tx
    c10 = c010 * (1.0 - tx) + c110 * tx
    c01 = c001 * (1.0 - tx) + c101 * tx
    c11 = c011 * (1.0 - tx) + c111 * tx
    c0 = c00 * (1.0 - ty) + c10 * ty
    c1 = c01 * (1.0 - ty) + c11 * ty
    return c0 * (1.0 - tz) + c1 * tz


@njit(parallel=True, cache=True)
def _raymarch_isosurface(
    rho: np.ndarray,
    Lx: float, Ly: float, Lz: float,
    img_w: int, img_h: int,
    elev_deg: float, azim_deg: float,
    threshold: float,
    r_base: float, g_base: float, b_base: float,
) -> np.ndarray:
    """Render smooth studio-lit 3D iso-surface of rho[nz, ny, nx] via orthographic raymarching."""
    # --- Sub-step: Build orthographic camera basis (forward v, right r, up u) & light directions ---
    nz, ny, nx = rho.shape
    dx = Lx / nx
    dy = Ly / ny
    dz = Lz / nz
    cx, cy, cz = 0.5 * Lx, 0.5 * Ly, 0.5 * Lz

    el = np.deg2rad(elev_deg)
    az = np.deg2rad(azim_deg)
    # Camera forward direction (from camera toward target)
    vx = -np.cos(el) * np.cos(az)
    vy = -np.cos(el) * np.sin(az)
    vz = -np.sin(el)
    # Camera right vector
    rx = -np.sin(az)
    ry = np.cos(az)
    rz = 0.0
    # Camera up vector = right x (-forward) = (-forward) x ... -> up = (-sin(el)*cos(az), -sin(el)*sin(az), cos(el))
    ux = -np.sin(el) * np.cos(az)
    uy = -np.sin(el) * np.sin(az)
    uz = np.cos(el)

    # Bounding projection scale so full 3D box fits cleanly with margin
    half_h = 0.54 * (Lz * np.cos(el) + np.sqrt(Lx * Lx + Ly * Ly) * np.sin(el))
    half_w = half_h * (float(img_w) / float(img_h))

    # Two studio directional lights (key + cool rim/fill) in world space
    l1x, l1y, l1z = 0.45, -0.55, 0.70
    n1 = np.sqrt(l1x * l1x + l1y * l1y + l1z * l1z)
    l1x /= n1; l1y /= n1; l1z /= n1
    # Rotate light with camera so shading stays crisp across rotating GIFs
    kx = l1x * rx + l1y * ux - l1z * vx
    ky = l1x * ry + l1y * uy - l1z * vy
    kz = l1x * rz + l1y * uz - l1z * vz
    kn = np.sqrt(kx * kx + ky * ky + kz * kz)
    kx /= kn; ky /= kn; kz /= kn

    fx_l = -0.6 * rx + 0.3 * ux - 0.7 * vx
    fy_l = -0.6 * ry + 0.3 * uy - 0.7 * vy
    fz_l = -0.6 * rz + 0.3 * uz - 0.7 * vz
    fn_l = np.sqrt(fx_l * fx_l + fy_l * fy_l + fz_l * fz_l)
    fx_l /= fn_l; fy_l /= fn_l; fz_l /= fn_l

    step = 0.35 * min(dx, min(dy, dz))
    max_diag = np.sqrt(Lx * Lx + Ly * Ly + Lz * Lz)
    out = np.ones((img_h, img_w, 3), dtype=np.float64)

    # --- Sub-step: Parallel pixel loop with 2x2 supersampling, ray-box march, and Phong shading ---
    for py in prange(img_h):
        # 2x2 supersampling for crisp anti-aliased edges
        for px in range(img_w):
            cr_acc = 0.0
            cg_acc = 0.0
            cb_acc = 0.0
            for sy in range(2):
                sv = 1.0 - 2.0 * (py + 0.25 + 0.5 * sy) / img_h
                for sx in range(2):
                    su = 2.0 * (px + 0.25 + 0.5 * sx) / img_w - 1.0
                    ox = cx + su * half_w * rx + sv * half_h * ux - max_diag * vx
                    oy = cy + su * half_w * ry + sv * half_h * uy - max_diag * vy
                    oz = cz + su * half_w * rz + sv * half_h * uz - max_diag * vz

                    # Ray-AABB intersection with [0, Lx] x [0, Ly] x [0, Lz]
                    tmin = -1e18
                    tmax = 1e18
                    # X slab
                    if abs(vx) > 1e-12:
                        t1 = (0.0 - ox) / vx
                        t2 = (Lx - ox) / vx
                        if t1 > t2:
                            t1, t2 = t2, t1
                        if t1 > tmin: tmin = t1
                        if t2 < tmax: tmax = t2
                    elif ox < 0.0 or ox > Lx:
                        tmax = -1.0
                    # Y slab
                    if abs(vy) > 1e-12:
                        t1 = (0.0 - oy) / vy
                        t2 = (Ly - oy) / vy
                        if t1 > t2:
                            t1, t2 = t2, t1
                        if t1 > tmin: tmin = t1
                        if t2 < tmax: tmax = t2
                    elif oy < 0.0 or oy > Ly:
                        tmax = -1.0
                    # Z slab
                    if abs(vz) > 1e-12:
                        t1 = (0.0 - oz) / vz
                        t2 = (Lz - oz) / vz
                        if t1 > t2:
                            t1, t2 = t2, t1
                        if t1 > tmin: tmin = t1
                        if t2 < tmax: tmax = t2
                    elif oz < 0.0 or oz > Lz:
                        tmax = -1.0

                    hit = False
                    hx = hy = hz = 0.0
                    if tmax > tmin and tmax > 0.0:
                        t_cur = max(tmin, 0.0)
                        prev_val = _trilinear_sample(
                            rho, (ox + t_cur * vx) / dx, (oy + t_cur * vy) / dy, (oz + t_cur * vz) / dz,
                            nx, ny, nz
                        )
                        if prev_val >= threshold:
                            hit = True
                            hx = ox + t_cur * vx
                            hy = oy + t_cur * vy
                            hz = oz + t_cur * vz
                        else:
                            t_prev = t_cur
                            t_cur += step
                            while t_cur <= tmax:
                                val = _trilinear_sample(
                                    rho, (ox + t_cur * vx) / dx, (oy + t_cur * vy) / dy, (oz + t_cur * vz) / dz,
                                    nx, ny, nz
                                )
                                if val >= threshold:
                                    # 5-step binary refinement for razor-sharp iso-surface
                                    a = t_prev
                                    b = t_cur
                                    for _ in range(5):
                                        mid = 0.5 * (a + b)
                                        mv = _trilinear_sample(
                                            rho, (ox + mid * vx) / dx, (oy + mid * vy) / dy, (oz + mid * vz) / dz,
                                            nx, ny, nz
                                        )
                                        if mv >= threshold:
                                            b = mid
                                        else:
                                            a = mid
                                    th = 0.5 * (a + b)
                                    hx = ox + th * vx
                                    hy = oy + th * vy
                                    hz = oz + th * vz
                                    hit = True
                                    break
                                t_prev = t_cur
                                t_cur += step

                    if hit:
                        gx = hx / dx
                        gy = hy / dy
                        gz = hz / dz
                        # Boundary-aware outward normal via central difference of density
                        eps = 0.65
                        d_x = _trilinear_sample(rho, gx + eps, gy, gz, nx, ny, nz) - _trilinear_sample(rho, gx - eps, gy, gz, nx, ny, nz)
                        d_y = _trilinear_sample(rho, gx, gy + eps, gz, nx, ny, nz) - _trilinear_sample(rho, gx, gy - eps, gz, nx, ny, nz)
                        d_z = _trilinear_sample(rho, gx, gy, gz + eps, nx, ny, nz) - _trilinear_sample(rho, gx, gy, gz - eps, nx, ny, nz)
                        nx_v = -d_x; ny_v = -d_y; nz_v = -d_z
                        # Clamp face normals at domain walls (z=0, z=Lz, etc.)
                        if gz < 0.35: nz_v -= 1.5
                        elif gz > nz - 0.35: nz_v += 1.5
                        if gx < 0.35: nx_v -= 1.5
                        elif gx > nx - 0.35: nx_v += 1.5
                        if gy < 0.35: ny_v -= 1.5
                        elif gy > ny - 0.35: ny_v += 1.5
                        nn = np.sqrt(nx_v * nx_v + ny_v * ny_v + nz_v * nz_v)
                        if nn > 1e-12:
                            nx_v /= nn; ny_v /= nn; nz_v /= nn
                        else:
                            nx_v = -vx; ny_v = -vy; nz_v = -vz

                        # Soft local ambient occlusion along normal
                        ao1 = _trilinear_sample(rho, gx + 1.4 * nx_v, gy + 1.4 * ny_v, gz + 1.4 * nz_v, nx, ny, nz)
                        ao2 = _trilinear_sample(rho, gx + 3.0 * nx_v, gy + 3.0 * ny_v, gz + 3.0 * nz_v, nx, ny, nz)
                        ao = max(0.45, 1.0 - 0.35 * ao1 - 0.25 * ao2)

                        diff1 = max(0.0, nx_v * kx + ny_v * ky + nz_v * kz)
                        diff2 = max(0.0, nx_v * fx_l + ny_v * fy_l + nz_v * fz_l)
                        # Blinn-Phong specular highlight
                        hx_l = kx - vx; hy_l = ky - vy; hz_l = kz - vz
                        hn = np.sqrt(hx_l * hx_l + hy_l * hy_l + hz_l * hz_l)
                        spec = max(0.0, (nx_v * hx_l + ny_v * hy_l + nz_v * hz_l) / max(hn, 1e-12)) ** 24

                        shade = (0.26 + 0.68 * diff1 + 0.20 * diff2) * ao
                        cr_acc += min(1.0, r_base * shade + 0.22 * spec)
                        cg_acc += min(1.0, g_base * shade + 0.22 * spec)
                        cb_acc += min(1.0, b_base * shade + 0.22 * spec)
                    else:
                        cr_acc += 1.0
                        cg_acc += 1.0
                        cb_acc += 1.0

            out[py, px, 0] = 0.25 * cr_acc
            out[py, px, 1] = 0.25 * cg_acc
            out[py, px, 2] = 0.25 * cb_acc
    return out


# ==============================================================================
# NUMBA RAYMARCHING KERNELS — CURVED CYLINDRICAL ARCH DOMAINS
# ==============================================================================

@njit(cache=True)
def _trilinear_sample_clamped(rho: np.ndarray, x: float, y: float, z: float,
                              nx: int, ny: int, nz: int) -> float:
    """Clamped trilinear sample of rho[nz, ny, nx] inside [0, nx] x [0, ny] x [0, nz]."""
    fx = x - 0.5
    fy = y - 0.5
    fz = z - 0.5
    ix = int(np.floor(fx))
    iy = int(np.floor(fy))
    iz = int(np.floor(fz))
    tx = fx - ix
    ty = fy - iy
    tz = fz - iz

    ix0 = 0 if ix < 0 else (nx - 1 if ix >= nx else ix)
    ix1 = 0 if ix + 1 < 0 else (nx - 1 if ix + 1 >= nx else ix + 1)
    iy0 = 0 if iy < 0 else (ny - 1 if iy >= ny else iy)
    iy1 = 0 if iy + 1 < 0 else (ny - 1 if iy + 1 >= ny else iy + 1)
    iz0 = 0 if iz < 0 else (nz - 1 if iz >= nz else iz)
    iz1 = 0 if iz + 1 < 0 else (nz - 1 if iz + 1 >= nz else iz + 1)

    c000 = rho[iz0, iy0, ix0]
    c100 = rho[iz0, iy0, ix1]
    c010 = rho[iz0, iy1, ix0]
    c110 = rho[iz0, iy1, ix1]
    c001 = rho[iz1, iy0, ix0]
    c101 = rho[iz1, iy0, ix1]
    c011 = rho[iz1, iy1, ix0]
    c111 = rho[iz1, iy1, ix1]

    c00 = c000 * (1.0 - tx) + c100 * tx
    c10 = c010 * (1.0 - tx) + c110 * tx
    c01 = c001 * (1.0 - tx) + c101 * tx
    c11 = c011 * (1.0 - tx) + c111 * tx
    c0 = c00 * (1.0 - ty) + c10 * ty
    c1 = c01 * (1.0 - ty) + c11 * ty
    return c0 * (1.0 - tz) + c1 * tz


@njit(cache=True)
def _sample_curved_arch(
    rho: np.ndarray,
    wx: float, wy: float, wz: float,
    R_in: float, R_out: float, alpha_rad: float, width: float, z_off: float,
    nx: int, ny: int, nz: int,
) -> float:
    """Exact inverse cylindrical map (x, y, z) -> curved annular-sector density."""
    if wy < 0.0 or wy > width:
        return 0.0
    zc = wz + z_off
    r = np.sqrt(wx * wx + zc * zc)
    if r < R_in or r > R_out:
        return 0.0
    th = np.arctan2(wx, zc)
    half_a = 0.5 * alpha_rad
    if th < -half_a or th > half_a:
        return 0.0
    gx = (th + half_a) / alpha_rad * nx
    gy = (wy / width) * ny
    gz = (r - R_in) / (R_out - R_in) * nz
    return _trilinear_sample_clamped(rho, gx, gy, gz, nx, ny, nz)


@njit(parallel=True, cache=True)
def _raymarch_curved_arch_isosurface(
    rho: np.ndarray,
    R_in: float, R_out: float, alpha_deg: float, width: float,
    img_w: int, img_h: int,
    elev_deg: float, azim_deg: float,
    threshold: float,
    r_base: float, g_base: float, b_base: float,
    zoom: float = 1.0,
    x_clip_half: float = 1e9,
    supersample: int = 2,
) -> np.ndarray:
    """Render smooth studio-lit 3D iso-surface on a curved annular-sector arch via raymarching."""
    # --- Sub-step: Compute curved arch AABB, camera basis, and projected tight viewport ---
    nz, ny, nx = rho.shape
    alpha_rad = np.deg2rad(alpha_deg)
    half_a = 0.5 * alpha_rad
    z_off = R_in * np.cos(half_a)

    # Exact AABB of the curved arch (or central x-clipped crop for close-up inspection)
    x_max_full = R_out * np.sin(half_a)
    x_lim = x_max_full if x_clip_half > x_max_full else x_clip_half
    xmin, xmax = -x_lim, x_lim
    ymin, ymax = 0.0, width
    zmin = 0.0
    if x_clip_half < x_max_full:
        th_c = np.arcsin(min(0.999, x_lim / R_in))
        zmin = max(0.0, R_in * np.cos(th_c) - z_off - 0.1)
    zmax = R_out - z_off

    cx = 0.0
    cy = 0.5 * (ymin + ymax)
    cz = 0.5 * (zmin + zmax)

    el = np.deg2rad(elev_deg)
    az = np.deg2rad(azim_deg)
    # Camera forward direction (from camera toward target)
    vx = -np.cos(el) * np.cos(az)
    vy = -np.cos(el) * np.sin(az)
    vz = -np.sin(el)
    # Camera right & up orthonormal basis
    rx = -np.sin(az)
    ry = np.cos(az)
    rz = 0.0
    ux = -np.sin(el) * np.cos(az)
    uy = -np.sin(el) * np.sin(az)
    uz = np.cos(el)

    # Tight projected bounding box across curved arch surface sample points
    span_u = 1e-6
    span_v = 1e-6
    for i_t in range(25):
        th_s = -half_a + alpha_rad * (i_t / 24.0)
        for i_r in range(2):
            rr = R_in if i_r == 0 else R_out
            px_w = rr * np.sin(th_s)
            if abs(px_w) > x_lim + 1e-9:
                continue
            pz_w = rr * np.cos(th_s) - z_off
            for i_y in range(2):
                py_w = ymin if i_y == 0 else ymax
                dxp = px_w - cx
                dyp = py_w - cy
                dzp = pz_w - cz
                pu = abs(dxp * rx + dyp * ry + dzp * rz)
                pv = abs(dxp * ux + dyp * uy + dzp * uz)
                if pu > span_u:
                    span_u = pu
                if pv > span_v:
                    span_v = pv

    aspect = float(img_w) / float(img_h)
    pad = 1.05 / zoom
    half_w = max(pad * span_u, pad * span_v * aspect)
    half_h = half_w / aspect

    # Two studio directional lights (key + cool rim/fill) locked to camera frame
    l1x, l1y, l1z = 0.42, 0.52, 0.74
    n1 = np.sqrt(l1x * l1x + l1y * l1y + l1z * l1z)
    l1x /= n1; l1y /= n1; l1z /= n1
    kx = l1x * rx + l1y * ux - l1z * vx
    ky = l1x * ry + l1y * uy - l1z * vy
    kz = l1x * rz + l1y * uz - l1z * vz
    kn = np.sqrt(kx * kx + ky * ky + kz * kz)
    kx /= kn; ky /= kn; kz /= kn

    fx_l = -0.58 * rx + 0.32 * ux - 0.75 * vx
    fy_l = -0.58 * ry + 0.32 * uy - 0.75 * vy
    fz_l = -0.58 * rz + 0.32 * uz - 0.75 * vz
    fn_l = np.sqrt(fx_l * fx_l + fy_l * fy_l + fz_l * fz_l)
    fx_l /= fn_l; fy_l /= fn_l; fz_l /= fn_l

    # World-space march step (~0.45 * min element size)
    dr_el = (R_out - R_in) / nz
    dy_el = width / ny
    ds_el = (R_in * alpha_rad) / nx
    min_el = min(dr_el, min(dy_el, ds_el))
    step = 0.42 * min_el
    eps_w = 0.72 * min_el
    max_diag = np.sqrt((xmax - xmin) ** 2 + (ymax - ymin) ** 2 + (zmax - zmin) ** 2)

    out = np.ones((img_h, img_w, 3), dtype=np.float64)
    ss = 2 if supersample >= 2 else 1
    inv_ss2 = 1.0 / float(ss * ss)

    # --- Sub-step: Parallel pixel loop with ray-AABB march, bisection hit refinement & 3-tap AO ---
    for py in prange(img_h):
        for px in range(img_w):
            cr_acc = 0.0
            cg_acc = 0.0
            cb_acc = 0.0
            for sy in range(ss):
                sv = 1.0 - 2.0 * (py + (0.5 + sy) / ss) / img_h
                for sx in range(ss):
                    su = 2.0 * (px + (0.5 + sx) / ss) / img_w - 1.0
                    ox = cx + su * half_w * rx + sv * half_h * ux - max_diag * vx
                    oy = cy + su * half_w * ry + sv * half_h * uy - max_diag * vy
                    oz = cz + su * half_w * rz + sv * half_h * uz - max_diag * vz

                    # Ray-AABB slab intersection
                    tmin = -1e18
                    tmax = 1e18
                    if abs(vx) > 1e-12:
                        t1 = (xmin - ox) / vx
                        t2 = (xmax - ox) / vx
                        if t1 > t2: t1, t2 = t2, t1
                        if t1 > tmin: tmin = t1
                        if t2 < tmax: tmax = t2
                    elif ox < xmin or ox > xmax:
                        tmax = -1.0

                    if abs(vy) > 1e-12:
                        t1 = (ymin - oy) / vy
                        t2 = (ymax - oy) / vy
                        if t1 > t2: t1, t2 = t2, t1
                        if t1 > tmin: tmin = t1
                        if t2 < tmax: tmax = t2
                    elif oy < ymin or oy > ymax:
                        tmax = -1.0

                    if abs(vz) > 1e-12:
                        t1 = (zmin - oz) / vz
                        t2 = (zmax - oz) / vz
                        if t1 > t2: t1, t2 = t2, t1
                        if t1 > tmin: tmin = t1
                        if t2 < tmax: tmax = t2
                    elif oz < zmin or oz > zmax:
                        tmax = -1.0

                    hit = False
                    hx = hy = hz = 0.0
                    if tmax > tmin and tmax > 0.0:
                        t_cur = max(tmin, 0.0)
                        prev_val = _sample_curved_arch(
                            rho, ox + t_cur * vx, oy + t_cur * vy, oz + t_cur * vz,
                            R_in, R_out, alpha_rad, width, z_off, nx, ny, nz,
                        )
                        if prev_val >= threshold:
                            hit = True
                            hx = ox + t_cur * vx
                            hy = oy + t_cur * vy
                            hz = oz + t_cur * vz
                        else:
                            t_prev = t_cur
                            t_cur += step
                            while t_cur <= tmax:
                                val = _sample_curved_arch(
                                    rho, ox + t_cur * vx, oy + t_cur * vy, oz + t_cur * vz,
                                    R_in, R_out, alpha_rad, width, z_off, nx, ny, nz,
                                )
                                if val >= threshold:
                                    # 5-step binary refinement for razor-sharp smooth iso-surface
                                    a = t_prev
                                    b = t_cur
                                    for _ in range(5):
                                        mid = 0.5 * (a + b)
                                        mv = _sample_curved_arch(
                                            rho, ox + mid * vx, oy + mid * vy, oz + mid * vz,
                                            R_in, R_out, alpha_rad, width, z_off, nx, ny, nz,
                                        )
                                        if mv >= threshold:
                                            b = mid
                                        else:
                                            a = mid
                                    th = 0.5 * (a + b)
                                    hx = ox + th * vx
                                    hy = oy + th * vy
                                    hz = oz + th * vz
                                    hit = True
                                    break
                                t_prev = t_cur
                                t_cur += step

                    if hit:
                        # Smooth world-space outward normal via central difference
                        dx_v = (
                            _sample_curved_arch(rho, hx + eps_w, hy, hz, R_in, R_out, alpha_rad, width, z_off, nx, ny, nz)
                            - _sample_curved_arch(rho, hx - eps_w, hy, hz, R_in, R_out, alpha_rad, width, z_off, nx, ny, nz)
                        )
                        dy_v = (
                            _sample_curved_arch(rho, hx, hy + eps_w, hz, R_in, R_out, alpha_rad, width, z_off, nx, ny, nz)
                            - _sample_curved_arch(rho, hx, hy - eps_w, hz, R_in, R_out, alpha_rad, width, z_off, nx, ny, nz)
                        )
                        dz_v = (
                            _sample_curved_arch(rho, hx, hy, hz + eps_w, R_in, R_out, alpha_rad, width, z_off, nx, ny, nz)
                            - _sample_curved_arch(rho, hx, hy, hz - eps_w, R_in, R_out, alpha_rad, width, z_off, nx, ny, nz)
                        )
                        nx_v = -dx_v
                        ny_v = -dy_v
                        nz_v = -dz_v
                        nn = np.sqrt(nx_v * nx_v + ny_v * ny_v + nz_v * nz_v)
                        if nn > 1e-12:
                            nx_v /= nn; ny_v /= nn; nz_v /= nn
                        else:
                            nx_v = -vx; ny_v = -vy; nz_v = -vz

                        # 3-tap world-space ambient occlusion along outward normal
                        ao1 = _sample_curved_arch(
                            rho, hx + 0.35 * nx_v, hy + 0.35 * ny_v, hz + 0.35 * nz_v,
                            R_in, R_out, alpha_rad, width, z_off, nx, ny, nz,
                        )
                        ao2 = _sample_curved_arch(
                            rho, hx + 0.85 * nx_v, hy + 0.85 * ny_v, hz + 0.85 * nz_v,
                            R_in, R_out, alpha_rad, width, z_off, nx, ny, nz,
                        )
                        ao3 = _sample_curved_arch(
                            rho, hx + 1.60 * nx_v, hy + 1.60 * ny_v, hz + 1.60 * nz_v,
                            R_in, R_out, alpha_rad, width, z_off, nx, ny, nz,
                        )
                        ao = max(0.38, 1.0 - 0.30 * ao1 - 0.24 * ao2 - 0.16 * ao3)

                        diff1 = max(0.0, nx_v * kx + ny_v * ky + nz_v * kz)
                        diff2 = max(0.0, nx_v * fx_l + ny_v * fy_l + nz_v * fz_l)
                        hx_l = kx - vx; hy_l = ky - vy; hz_l = kz - vz
                        hn = np.sqrt(hx_l * hx_l + hy_l * hy_l + hz_l * hz_l)
                        spec = max(0.0, (nx_v * hx_l + ny_v * hy_l + nz_v * hz_l) / max(hn, 1e-12)) ** 26

                        shade = (0.25 + 0.70 * diff1 + 0.22 * diff2) * ao
                        cr_acc += min(1.0, r_base * shade + 0.24 * spec)
                        cg_acc += min(1.0, g_base * shade + 0.24 * spec)
                        cb_acc += min(1.0, b_base * shade + 0.24 * spec)
                    else:
                        cr_acc += 1.0
                        cg_acc += 1.0
                        cb_acc += 1.0

            out[py, px, 0] = inv_ss2 * cr_acc
            out[py, px, 1] = inv_ss2 * cg_acc
            out[py, px, 2] = inv_ss2 * cb_acc
    return out


# ==============================================================================
# COARSE VOXEL SURFACE EXTRACTION & MATPLOTLIB 3D HELPER
# ==============================================================================

def _extract_voxel_surface(occ: np.ndarray, dx: float, dy: float, dz: float):
    """Extract only exterior boundary quad faces of an occupancy grid (nz, ny, nx) -> (verts, face_z)."""
    nz, ny, nx = occ.shape
    pad = np.pad(occ, 1, mode="constant", constant_values=False)
    directions = [
        ((-1, 0, 0), [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)], 0.55),
        ((+1, 0, 0), [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], 1.00),
        ((0, -1, 0), [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)], 0.72),
        ((0, +1, 0), [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)], 0.88),
        ((0, 0, -1), [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)], 0.68),
        ((0, 0, +1), [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)], 0.92),
    ]
    quads = []
    shades = []
    for (sz, sy, sx), corners, shade in directions:
        nbr = pad[1 + sz : 1 + sz + nz, 1 + sy : 1 + sy + ny, 1 + sx : 1 + sx + nx]
        exposed = occ & (~nbr)
        zz, yy, xx = np.nonzero(exposed)
        if len(zz) == 0:
            continue
        c = np.asarray(corners, dtype=np.float64)
        q = np.empty((len(zz), 4, 3), dtype=np.float64)
        q[:, :, 0] = (xx[:, None] + c[None, :, 0]) * dx
        q[:, :, 1] = (yy[:, None] + c[None, :, 1]) * dy
        q[:, :, 2] = (zz[:, None] + c[None, :, 2]) * dz
        quads.append(q)
        shades.append(np.full(len(zz), shade, dtype=np.float64))
    if not quads:
        return np.zeros((0, 4, 3)), np.zeros(0)
    return np.concatenate(quads, axis=0), np.concatenate(shades, axis=0)


def _plot_3d_solid(ax, rho_3d: np.ndarray, Lx: float, Ly: float, Lz: float,
                   threshold: float = 0.5, elev: float = 18.0, azim: float = 35.0,
                   base_rgb=(0.76, 0.16, 0.18), img_size: tuple[int, int] = (320, 560)):
    """Render a 3D density volume onto ``ax`` using raymarching (fine) or voxel faces (coarse)."""
    nz, ny, nx = rho_3d.shape
    # Use Numba raymarching for fine grids (nx >= 20); fall back to Poly3DCollection for coarse grids
    if nx >= 20:
        img = _raymarch_isosurface(
            np.ascontiguousarray(rho_3d, dtype=np.float64),
            float(Lx), float(Ly), float(Lz),
            img_size[0], img_size[1],
            float(elev), float(azim), float(threshold),
            float(base_rgb[0]), float(base_rgb[1]), float(base_rgb[2]),
        )
        ax.imshow(img, interpolation="bilinear")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        return

    occ = rho_3d >= threshold
    quads, shades = _extract_voxel_surface(occ, Lx / nx, Ly / ny, Lz / nz)
    if len(quads) > 0:
        r, g, b = base_rgb
        colors = np.column_stack([
            np.clip(r * shades, 0.0, 1.0),
            np.clip(g * shades, 0.0, 1.0),
            np.clip(b * shades, 0.0, 1.0),
            np.ones_like(shades),
        ])
        poly = Poly3DCollection(quads, facecolors=colors, edgecolors="none", linewidths=0.0)
        ax.add_collection3d(poly)
    ax.set_xlim(0.0, Lx)
    ax.set_ylim(0.0, Ly)
    ax.set_zlim(0.0, Lz)
    ax.set_box_aspect((Lx, Ly, Lz))
    ax.view_init(elev=elev, azim=azim)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False


def _best_vertical_slice(rho_3d: np.ndarray, ref_rho: Optional[np.ndarray] = None) -> tuple[np.ndarray, str]:
    """Select the vertical cut (Mid-Y X-Z vs Diagonal X=Y) that slices through the main load-bearing legs."""
    nz, ny, nx = rho_3d.shape
    probe = rho_3d if ref_rho is None else ref_rho
    z0, z1 = nz // 4, 3 * nz // 4
    n = min(nx, ny)
    idx = np.arange(n)
    mid_y_mass = float(probe[z0:z1, ny // 2, :].sum())
    diag_mass = float(probe[z0:z1, idx, idx].sum())
    if diag_mass > 1.15 * mid_y_mass:
        return rho_3d[:, idx, idx], "Diagonal Cut (X=Y)"
    return rho_3d[:, ny // 2, :], "Mid-Y Cut (X-Z)"


# ==============================================================================
# PUBLIC PNG SUMMARY & ANIMATED GIF RENDERING API
# ==============================================================================

def render_3d_summary_png(
    det_h5: str | Path,
    rob_h5: str | Path,
    out_png: str | Path,
    threshold: float = 0.5,
    det_label: str = "Deterministic 3D",
    rob_label: str = "Robust 3D (Material UQ)",
) -> Path:
    """Render 4-panel 3D summary PNG: Det 3D + vertical/horizontal cuts vs Robust 3D + cuts."""
    # --- Sub-step: Load final density snapshots and scalar convergence metrics from HDF5 ---
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(det_h5, "r") as fd, h5py.File(rob_h5, "r") as fr:
        dnx, dny, dnz = int(fd["mesh"].attrs["nelx"]), int(fd["mesh"].attrs["nely"]), int(fd["mesh"].attrs["nelz"])
        rnx, rny, rnz = int(fr["mesh"].attrs["nelx"]), int(fr["mesh"].attrs["nely"]), int(fr["mesh"].attrs["nelz"])
        d_nodes = fd["mesh/nodes"][:]
        r_nodes = fr["mesh/nodes"][:]
        dL = d_nodes.max(axis=0) - d_nodes.min(axis=0)
        rL = r_nodes.max(axis=0) - r_nodes.min(axis=0)
        d_key = sorted(fd["steps"].keys())[-1]
        r_key = sorted(fr["steps"].keys())[-1]
        d_rho = fd["steps"][d_key]["density"][:].reshape(dnz, dny, dnx)
        r_rho = fr["steps"][r_key]["density"][:].reshape(rnz, rny, rnx)
        d_f0 = float(fd["history/objective"][-1])
        d_vol = float(fd["history/volume_fraction"][-1])
        r_obj = float(fr["history/objective"][-1])
        r_mean = float(fr["history/mean_compliance"][-1])
        r_std = float(fr["history/std_compliance"][-1])
        r_vol = float(fr["history/volume_fraction"][-1])

    # --- Sub-step: Compose 2x4 comparison layout (Det 3D + 2 cuts | Robust 3D + 2 cuts) ---
    fig = plt.figure(figsize=(13.5, 5.4), dpi=160)
    gs = fig.add_gridspec(2, 4, width_ratios=[1.35, 0.85, 1.35, 0.85], height_ratios=[1.0, 1.0])

    d_vslice, v_title = _best_vertical_slice(d_rho, ref_rho=r_rho)
    r_vslice, _ = _best_vertical_slice(r_rho, ref_rho=r_rho)

    ax_d3d = fig.add_subplot(gs[:, 0], projection=("3d" if dnx < 20 else None))
    _plot_3d_solid(ax_d3d, d_rho, dL[0], dL[1], dL[2], threshold=threshold,
                   base_rgb=(0.18, 0.44, 0.82), img_size=(460, 760))
    ax_d3d.set_title(f"{det_label}\nf0={d_f0:,.1f}, Vol={d_vol:.4f}", fontsize=10.5, pad=6)

    ax_dxz = fig.add_subplot(gs[0, 1])
    ax_dxz.imshow(d_vslice, origin="lower", cmap="coolwarm", vmin=0, vmax=1, aspect="equal")
    ax_dxz.set_title(v_title, fontsize=9)
    ax_dxz.set_xticks([]); ax_dxz.set_yticks([])

    ax_dxy = fig.add_subplot(gs[1, 1])
    ax_dxy.imshow(d_rho[dnz // 2, :, :], origin="lower", cmap="coolwarm", vmin=0, vmax=1, aspect="equal")
    ax_dxy.set_title("Mid-Z Cross Section (X-Y)", fontsize=9)
    ax_dxy.set_xticks([]); ax_dxy.set_yticks([])

    ax_r3d = fig.add_subplot(gs[:, 2], projection=("3d" if rnx < 20 else None))
    _plot_3d_solid(ax_r3d, r_rho, rL[0], rL[1], rL[2], threshold=threshold,
                   base_rgb=(0.82, 0.18, 0.20), img_size=(460, 760))
    ax_r3d.set_title(
        f"{rob_label}\nObj={r_obj:,.1f} (E={r_mean:,.1f}, S={r_std:,.1f}), Vol={r_vol:.4f}",
        fontsize=10.0, pad=6,
    )

    ax_rxz = fig.add_subplot(gs[0, 3])
    ax_rxz.imshow(r_vslice, origin="lower", cmap="coolwarm", vmin=0, vmax=1, aspect="equal")
    ax_rxz.set_title(v_title, fontsize=9)
    ax_rxz.set_xticks([]); ax_rxz.set_yticks([])

    ax_rxy = fig.add_subplot(gs[1, 3])
    ax_rxy.imshow(r_rho[rnz // 2, :, :], origin="lower", cmap="coolwarm", vmin=0, vmax=1, aspect="equal")
    ax_rxy.set_title("Mid-Z Cross Section (X-Y)", fontsize=9)
    ax_rxy.set_xticks([]); ax_rxy.set_yticks([])

    plt.tight_layout()
    plt.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_png


def generate_3d_optimization_gif(
    h5_path: str | Path,
    gif_path: str | Path,
    title: str = "3D Topology Optimization",
    threshold: float = 0.5,
    max_frames: int = 36,
    fps: int = 6,
    dpi: int = 95,
    base_rgb=(0.82, 0.18, 0.20),
) -> Path:
    """Generate a lightweight (<5 MB) animated GIF of 3D topology evolution + convergence curve."""
    # --- Sub-step: Load HDF5 mesh, downsampled snapshot list, and full scalar history ---
    gif_path = Path(gif_path)
    gif_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(h5_path, "r") as f:
        nx = int(f["mesh"].attrs["nelx"])
        ny = int(f["mesh"].attrs["nely"])
        nz = int(f["mesh"].attrs["nelz"])
        nodes = f["mesh/nodes"][:]
        L = nodes.max(axis=0) - nodes.min(axis=0)
        step_keys = sorted(f["steps"].keys())
        iters_all = f["history/iteration"][:]
        obj_all = f["history/objective"][:]
        vol_all = f["history/volume_fraction"][:]

        if len(step_keys) > max_frames:
            idxs = np.unique(np.linspace(0, len(step_keys) - 1, max_frames, dtype=int))
            step_keys = [step_keys[i] for i in idxs]

        final_rho = f["steps"][step_keys[-1]]["density"][:].reshape(nz, ny, nx)
        _, v_cut_title = _best_vertical_slice(final_rho)
        use_log_obj = (float(np.max(obj_all)) / max(float(np.min(obj_all)), 1e-12)) > 8.0 and float(np.min(obj_all)) > 0.0

        # --- Sub-step: Render each animation frame with rotating camera and live history curves ---
        frames = []
        for f_idx, sk in enumerate(step_keys):
            it_cur = int(f["steps"][sk].attrs["iteration"])
            rho = f["steps"][sk]["density"][:].reshape(nz, ny, nx)
            mask = iters_all <= it_cur
            azim = 25.0 + 45.0 * (f_idx / max(len(step_keys) - 1, 1))
            v_slice, _ = _best_vertical_slice(rho, ref_rho=final_rho)

            fig = plt.figure(figsize=(10.0, 4.4), dpi=dpi)
            gs = fig.add_gridspec(2, 3, width_ratios=[1.35, 0.75, 1.25])

            ax3d = fig.add_subplot(gs[:, 0], projection=("3d" if nx < 20 else None))
            _plot_3d_solid(ax3d, rho, L[0], L[1], L[2], threshold=threshold, azim=azim,
                           base_rgb=base_rgb, img_size=(300, 500))
            ax3d.set_title(f"3D Iso-Surface (Iter {it_cur})", fontsize=9.5, pad=4)

            ax_xz = fig.add_subplot(gs[0, 1])
            ax_xz.imshow(v_slice, origin="lower", cmap="coolwarm", vmin=0, vmax=1, aspect="equal")
            ax_xz.set_title(v_cut_title.split(" (")[0], fontsize=8.5)
            ax_xz.set_xticks([]); ax_xz.set_yticks([])

            ax_xy = fig.add_subplot(gs[1, 1])
            ax_xy.imshow(rho[nz // 2, :, :], origin="lower", cmap="coolwarm", vmin=0, vmax=1, aspect="equal")
            ax_xy.set_title("Mid-Z Section", fontsize=8.5)
            ax_xy.set_xticks([]); ax_xy.set_yticks([])

            ax_obj = fig.add_subplot(gs[0, 2])
            ax_obj.plot(iters_all[mask], obj_all[mask], color="#1f4e79", lw=1.8)
            ax_obj.set_xlim(1, max(float(iters_all[-1]), 2.0))
            if use_log_obj:
                ax_obj.set_yscale("log")
            ax_obj.set_ylabel("Objective", fontsize=8.5)
            ax_obj.set_title(f"Obj = {obj_all[mask][-1]:,.1f}", fontsize=9)
            ax_obj.grid(True, alpha=0.3)

            ax_vol = fig.add_subplot(gs[1, 2])
            ax_vol.plot(iters_all[mask], vol_all[mask], color="#b22222", lw=1.8)
            ax_vol.set_xlim(1, max(float(iters_all[-1]), 2.0))
            ax_vol.set_ylim(0.0, min(1.0, max(float(vol_all.max()) * 1.25, 0.3)))
            ax_vol.set_xlabel("Iteration", fontsize=8.5)
            ax_vol.set_ylabel("Vol Frac", fontsize=8.5)
            ax_vol.set_title(f"Vol = {vol_all[mask][-1]:.4f}", fontsize=9)
            ax_vol.grid(True, alpha=0.3)

            fig.suptitle(title, fontsize=11, fontweight="bold", y=0.98)
            fig.tight_layout(rect=[0, 0, 1, 0.94])
            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
            frames.append(Image.fromarray(buf).quantize(colors=128))
            plt.close(fig)

    # --- Sub-step: Encode palette-quantized frames into looping GIF (extended pause on last frame) ---
    if frames:
        durations = [int(1000 / fps)] * len(frames)
        durations[-1] = 2000
        frames[0].save(
            gif_path, save_all=True, append_images=frames[1:],
            duration=durations, loop=0, optimize=True,
        )
    return gif_path


def generate_3d_comparison_gif(
    det_h5: str | Path,
    rob_h5: str | Path,
    gif_path: str | Path,
    example_title: str = "3D Pinned Column: Deterministic vs. Robust TO",
    det_subtitle: str = "Deterministic 3D",
    rob_subtitle: str = "Robust 3D (Material UQ)",
    threshold: float = 0.5,
    max_frames: int = 36,
    fps: int = 6,
    dpi: int = 92,
) -> Path:
    """Generate a side-by-side 3D comparison GIF (Det vs Robust + cross-sections)."""
    # --- Sub-step: Load paired deterministic and robust HDF5 snapshot sequences ---
    gif_path = Path(gif_path)
    gif_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(det_h5, "r") as fd, h5py.File(rob_h5, "r") as fr:
        dnx, dny, dnz = int(fd["mesh"].attrs["nelx"]), int(fd["mesh"].attrs["nely"]), int(fd["mesh"].attrs["nelz"])
        rnx, rny, rnz = int(fr["mesh"].attrs["nelx"]), int(fr["mesh"].attrs["nely"]), int(fr["mesh"].attrs["nelz"])
        dL = fd["mesh/nodes"][:].max(axis=0) - fd["mesh/nodes"][:].min(axis=0)
        rL = fr["mesh/nodes"][:].max(axis=0) - fr["mesh/nodes"][:].min(axis=0)

        d_keys = sorted(fd["steps"].keys())
        r_keys = sorted(fr["steps"].keys())
        d_iters = fd["history/iteration"][:]
        d_obj = fd["history/objective"][:]
        r_iters = fr["history/iteration"][:]
        r_obj = fr["history/objective"][:]

        n_frames = min(max_frames, max(len(d_keys), len(r_keys)))
        d_idx = np.linspace(0, len(d_keys) - 1, n_frames, dtype=int)
        r_idx = np.linspace(0, len(r_keys) - 1, n_frames, dtype=int)

        r_final_rho = fr["steps"][r_keys[-1]]["density"][:].reshape(rnz, rny, rnx)
        _, v_cmp_title = _best_vertical_slice(r_final_rho)
        v_short = v_cmp_title.split(" (")[0]

        # --- Sub-step: Render synchronized frames with matching camera azimuth and cross-sections ---
        frames = []
        for k in range(n_frames):
            dk = d_keys[d_idx[k]]
            rk = r_keys[r_idx[k]]
            it_d = int(fd["steps"][dk].attrs["iteration"])
            it_r = int(fr["steps"][rk].attrs["iteration"])
            d_rho = fd["steps"][dk]["density"][:].reshape(dnz, dny, dnx)
            r_rho = fr["steps"][rk]["density"][:].reshape(rnz, rny, rnx)
            d_vs, _ = _best_vertical_slice(d_rho, ref_rho=r_final_rho)
            r_vs, _ = _best_vertical_slice(r_rho, ref_rho=r_final_rho)
            f_d = float(d_obj[np.argmin(np.abs(d_iters - it_d))])
            f_r = float(r_obj[np.argmin(np.abs(r_iters - it_r))])
            azim = 25.0 + 50.0 * (k / max(n_frames - 1, 1))

            fig = plt.figure(figsize=(11.2, 4.6), dpi=dpi)
            gs = fig.add_gridspec(2, 4, width_ratios=[1.3, 0.75, 1.3, 0.75])

            ax1 = fig.add_subplot(gs[:, 0], projection=("3d" if dnx < 20 else None))
            _plot_3d_solid(ax1, d_rho, dL[0], dL[1], dL[2], threshold=threshold, azim=azim,
                           base_rgb=(0.18, 0.44, 0.82), img_size=(280, 480))
            ax1.set_title(f"{det_subtitle}\nIt {it_d}, f0={f_d:,.1f}", fontsize=9.2, pad=4)

            ax2 = fig.add_subplot(gs[0, 1])
            ax2.imshow(d_vs, origin="lower", cmap="coolwarm", vmin=0, vmax=1, aspect="equal")
            ax2.set_title(v_short, fontsize=8)
            ax2.set_xticks([]); ax2.set_yticks([])

            ax3 = fig.add_subplot(gs[1, 1])
            ax3.imshow(d_rho[dnz // 2, :, :], origin="lower", cmap="coolwarm", vmin=0, vmax=1, aspect="equal")
            ax3.set_title("Mid-Z Sec", fontsize=8)
            ax3.set_xticks([]); ax3.set_yticks([])

            ax4 = fig.add_subplot(gs[:, 2], projection=("3d" if rnx < 20 else None))
            _plot_3d_solid(ax4, r_rho, rL[0], rL[1], rL[2], threshold=threshold, azim=azim,
                           base_rgb=(0.82, 0.18, 0.20), img_size=(280, 480))
            ax4.set_title(f"{rob_subtitle}\nIt {it_r}, Obj={f_r:,.1f}", fontsize=9.2, pad=4)

            ax5 = fig.add_subplot(gs[0, 3])
            ax5.imshow(r_vs, origin="lower", cmap="coolwarm", vmin=0, vmax=1, aspect="equal")
            ax5.set_title(v_short, fontsize=8)
            ax5.set_xticks([]); ax5.set_yticks([])

            ax6 = fig.add_subplot(gs[1, 3])
            ax6.imshow(r_rho[rnz // 2, :, :], origin="lower", cmap="coolwarm", vmin=0, vmax=1, aspect="equal")
            ax6.set_title("Mid-Z Sec", fontsize=8)
            ax6.set_xticks([]); ax6.set_yticks([])

            fig.suptitle(example_title, fontsize=11, fontweight="bold", y=0.98)
            fig.tight_layout(rect=[0, 0, 1, 0.93])
            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
            frames.append(Image.fromarray(buf).quantize(colors=128))
            plt.close(fig)

    if frames:
        durations = [int(1000 / fps)] * len(frames)
        durations[-1] = 2200
        frames[0].save(
            gif_path, save_all=True, append_images=frames[1:],
            duration=durations, loop=0, optimize=True,
        )
    return gif_path
