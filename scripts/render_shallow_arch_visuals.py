#!/usr/bin/env python3
"""Render smooth 3D iso-surface summary PNG and optimization GIFs for the 3D Shallow Arch.

Generates (matching the pinned_column_3d visual suite in docs/animations/):
  - docs/animations/shallow_arch_3d_fine_summary.png
  - docs/animations/shallow_arch_3d_fine_det.gif
  - docs/animations/shallow_arch_3d_fine_robust.gif
  - docs/animations/shallow_arch_3d_fine_comparison.gif
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from rto3d.visualization import _raymarch_curved_arch_isosurface

# ==============================================================================
# CURVED SHALLOW ARCH GEOMETRY & COLOR PALETTE CONSTANTS
# ==============================================================================

# Exact 3D Shallow Arch geometry (must match generate_arch_meshes.py)
R_IN = 100.0               # Inner (intrados) arch radius [m]
R_OUT = 104.0              # Outer (extrados) arch radius [m] (radial thickness H = 4.0 m)
ALPHA_DEG = 30.0           # Total included arch span angle [deg]
WIDTH = 4.0                # Out-of-plane arch extrusion width along Y [m]

# Studio-shading base RGB colors (0..1) for deterministic (blue) and robust (crimson) designs
DET_RGB = (0.18, 0.44, 0.82)
ROB_RGB = (0.82, 0.18, 0.20)
PALE_DET_RGB = (0.64, 0.76, 0.92)   # Translucent tint used on uniform-density iteration 1
PALE_ROB_RGB = (0.90, 0.65, 0.66)


# ==============================================================================
# DENSITY SMOOTHING & RAYMARCHING HELPERS
# ==============================================================================

def _prep_rho(rho_3d: np.ndarray, sigma: float = 0.42) -> np.ndarray:
    """Apply subtle sub-voxel Gaussian smoothing for silk-smooth CAD-like 3D iso-surfaces."""
    arr = np.ascontiguousarray(rho_3d, dtype=np.float64)
    if sigma > 0.0:
        arr = np.ascontiguousarray(gaussian_filter(arr, sigma=sigma, mode="nearest"), dtype=np.float64)
    return arr


def _render_arch(
    rho_smooth: np.ndarray,
    img_w: int,
    img_h: int,
    elev: float,
    azim: float,
    threshold: float,
    rgb: tuple[float, float, float],
    zoom: float = 1.0,
    x_clip_half: float = 1e9,
    supersample: int = 2,
) -> np.ndarray:
    """Wrapper handling initial uniform-density frames gracefully."""
    rmax = float(rho_smooth.max())
    if rmax < 0.20:
        # Iteration 1: show pale translucent initial design domain
        eff_thr = 0.5 * rmax
        eff_rgb = PALE_DET_RGB if rgb[2] > rgb[0] else PALE_ROB_RGB
    elif rmax < threshold + 0.02:
        eff_thr = 0.68 * rmax
        eff_rgb = (0.45 * rgb[0] + 0.55 * 0.85, 0.45 * rgb[1] + 0.55 * 0.85, 0.45 * rgb[2] + 0.55 * 0.85)
    else:
        eff_thr = threshold
        eff_rgb = rgb

    return _raymarch_curved_arch_isosurface(
        rho_smooth,
        R_IN, R_OUT, ALPHA_DEG, WIDTH,
        int(img_w), int(img_h),
        float(elev), float(azim),
        float(eff_thr),
        float(eff_rgb[0]), float(eff_rgb[1]), float(eff_rgb[2]),
        float(zoom), float(x_clip_half), int(supersample),
    )


def _clean_ax(ax: plt.Axes) -> None:
    """Hide ticks and spines for borderless raymarched image panels."""
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


# ==============================================================================
# PUBLICATION SUMMARY PNG RENDERER (DET VS ROBUST)
# ==============================================================================

def render_shallow_arch_summary_png(
    det_h5: Path,
    rob_h5: Path,
    out_png: Path,
    threshold: float = 0.5,
) -> Path:
    """Render publication-grade side-by-side smooth 3D iso-surface comparison PNG."""
    # --- Sub-step 1: Read final density volumes and convergence metrics from HDF5 ---
    out_png.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    with h5py.File(det_h5, "r") as fd, h5py.File(rob_h5, "r") as fr:
        dnx, dny, dnz = int(fd["mesh"].attrs["nelx"]), int(fd["mesh"].attrs["nely"]), int(fd["mesh"].attrs["nelz"])
        rnx, rny, rnz = int(fr["mesh"].attrs["nelx"]), int(fr["mesh"].attrs["nely"]), int(fr["mesh"].attrs["nelz"])

        dk = sorted(fd["steps"].keys())[-1]
        rk = sorted(fr["steps"].keys())[-1]
        d_rho = fd["steps"][dk]["density"][:].reshape(dnz, dny, dnx)
        r_rho = fr["steps"][rk]["density"][:].reshape(rnz, rny, rnx)

        d_it = int(fd["steps"][dk].attrs["iteration"])
        r_it = int(fr["steps"][rk].attrs["iteration"])
        d_obj = float(fd["history/objective"][-1])
        d_vol = float(fd["history/volume_fraction"][-1])
        r_obj = float(fr["history/objective"][-1])
        r_mean = float(fr["history/mean_compliance"][-1]) if "mean_compliance" in fr["history"] else r_obj
        r_std = float(fr["history/std_compliance"][-1]) if "std_compliance" in fr["history"] else 0.0
        r_vol = float(fr["history/volume_fraction"][-1])

    # --- Sub-step 2: Smooth density fields and raymarch 4 orthographic camera views ---
    d_sm = _prep_rho(d_rho, sigma=0.42)
    r_sm = _prep_rho(r_rho, sigma=0.42)

    # Render high-res smooth 3D iso-surface views
    d_iso = _render_arch(d_sm, 1080, 360, elev=24.0, azim=-64.0, threshold=threshold, rgb=DET_RGB, zoom=1.02)
    r_iso = _render_arch(r_sm, 1080, 360, elev=24.0, azim=-64.0, threshold=threshold, rgb=ROB_RGB, zoom=1.02)

    d_closeup = _render_arch(d_sm, 780, 300, elev=25.0, azim=-56.0, threshold=threshold, rgb=DET_RGB, zoom=1.02, x_clip_half=14.0)
    r_closeup = _render_arch(r_sm, 780, 300, elev=25.0, azim=-56.0, threshold=threshold, rgb=ROB_RGB, zoom=1.02, x_clip_half=14.0)

    d_xz = _render_arch(d_sm, 1080, 210, elev=0.0, azim=-90.0, threshold=threshold, rgb=DET_RGB, zoom=1.02)
    r_xz = _render_arch(r_sm, 1080, 210, elev=0.0, azim=-90.0, threshold=threshold, rgb=ROB_RGB, zoom=1.02)

    d_xy = _render_arch(d_sm, 1080, 150, elev=89.9, azim=-90.0, threshold=threshold, rgb=DET_RGB, zoom=1.02)
    r_xy = _render_arch(r_sm, 1080, 150, elev=89.9, azim=-90.0, threshold=threshold, rgb=ROB_RGB, zoom=1.02)

    # Quarter-span Y-Z cross-section slices (x = -L/4 -> ix = nelx // 4)
    d_yz = d_rho[:, :, dnx // 4]
    r_yz = r_rho[:, :, rnx // 4]

    # --- Sub-step 3: Assemble 4x2 publication figure layout and save high-DPI PNG ---
    fig = plt.figure(figsize=(15.6, 10.2), dpi=220, facecolor="white")
    gs = fig.add_gridspec(
        4, 2,
        height_ratios=[1.85, 1.45, 1.08, 0.85],
        hspace=0.22, wspace=0.08,
        left=0.025, right=0.975, top=0.895, bottom=0.03,
    )

    fig.suptitle(
        "3D Curved Shallow Arch (240 × 16 × 24 = 92,160 H8 Elements, 307,275 DOFs) — Smooth 3D Iso-Surface Comparison",
        fontsize=13.5, fontweight="bold", color="#0F172A", y=0.968,
    )
    fig.text(
        0.5, 0.932,
        r"Matched Setup: $R_{\mathrm{in}} = 100\ \mathrm{m}$, $R_{\mathrm{out}} = 104\ \mathrm{m}$, $\alpha = 30^\circ$, $W = 4\ \mathrm{m}$, "
        r"$E_0 = 200\ \mathrm{GPa}$, $\nu = 0.3$, $P_z = -100\ \mathrm{MN}$, $V_f = 0.11$, $r_{\min} = 0.55\ \mathrm{m}$ (0 LEI c-updates)",
        ha="center", va="center", fontsize=9.8, color="#475569",
    )

    cols = [
        (
            0, d_iso, d_closeup, d_xz, d_xy, d_yz, "#1E40AF",
            f"Deterministic 3D (It {d_it})\nf₀ = {d_obj:.2f} MN·m  |  Vol = {d_vol:.4f}  |  Open Twin-Rib Hollow Crown",
        ),
        (
            1, r_iso, r_closeup, r_xz, r_xy, r_yz, "#991B1B",
            f"Robust 3D — 3D Load + Mat + Geo UQ (m = 16, α = 2.0, It {r_it})\n"
            f"Obj = {r_obj:.2f} MN·m (E = {r_mean:.2f}, Std = {r_std:.2f})  |  Vol = {r_vol:.4f}  |  3D Warren Space-Frame + X-Bracing",
        ),
    ]

    for col, img_iso, img_cu, img_xz, img_xy, yz_slice, hdr_col, hdr_txt in cols:
        # Row 0: Full 3D Isometric Smooth Iso-Surface
        ax0 = fig.add_subplot(gs[0, col])
        ax0.imshow(img_iso, interpolation="bilinear")
        _clean_ax(ax0)
        ax0.set_title(hdr_txt, fontsize=10.2, fontweight="bold", color=hdr_col, pad=6)

        # Row 1: Split into 3D Central Half-Span Close-Up (74%) + Quarter-Span Y-Z Cross-Section (26%)
        gs_r1 = gs[1, col].subgridspec(1, 2, width_ratios=[3.1, 1.0], wspace=0.08)
        ax1a = fig.add_subplot(gs_r1[0, 0])
        ax1a.imshow(img_cu, interpolation="bilinear")
        _clean_ax(ax1a)
        ax1a.set_title("Central Half-Span 3D Iso-Surface Detail (|X| ≤ 14 m)", fontsize=9.2, fontweight="bold", color="#334155", pad=3)

        ax1b = fig.add_subplot(gs_r1[0, 1])
        cmap_yz = "Blues" if col == 0 else "Reds"
        ax1b.imshow(yz_slice, origin="lower", cmap=cmap_yz, vmin=0.0, vmax=1.0, aspect="equal", extent=[0, WIDTH, 0, R_OUT - R_IN])
        ax1b.set_title("Quarter-Span Section\n(Y–Z Plane, X = L/4)", fontsize=8.8, fontweight="bold", color="#334155", pad=4)
        ax1b.set_xlabel("Y [m]", fontsize=8.0, color="#475569")
        ax1b.set_ylabel("Radial H [m]", fontsize=8.0, color="#475569")
        ax1b.tick_params(labelsize=7.5)

        # Row 2: Front Elevation (X-Z Plane)
        ax2 = fig.add_subplot(gs[2, col])
        ax2.imshow(img_xz, interpolation="bilinear")
        _clean_ax(ax2)
        ax2.set_title("Front Elevation (X–Z Plane — Smooth 3D Iso-Surface)", fontsize=9.2, fontweight="bold", color="#334155", pad=3)

        # Row 3: Top Plan View (X-Y Plane)
        ax3 = fig.add_subplot(gs[3, col])
        ax3.imshow(img_xy, interpolation="bilinear")
        _clean_ax(ax3)
        ax3.set_title("Top Plan View (X–Y Plane — Smooth 3D Iso-Surface)", fontsize=9.2, fontweight="bold", color="#334155", pad=3)

    fig.savefig(out_png, dpi=220, facecolor="white")
    plt.close(fig)
    print(f"Saved summary PNG -> {out_png} ({os.path.getsize(out_png)/1e6:.2f} MB) in {time.time()-t0:.1f}s")
    return out_png


# ==============================================================================
# SINGLE-RUN & SIDE-BY-SIDE ANIMATED GIF RENDERERS
# ==============================================================================

def generate_shallow_arch_single_gif(
    h5_path: Path,
    gif_path: Path,
    title: str,
    base_rgb: tuple[float, float, float],
    line_color: str,
    threshold: float = 0.5,
    fps: int = 5,
    dpi: int = 94,
) -> Path:
    """Generate smooth 3D iso-surface evolution GIF for one 3D shallow arch run."""
    # --- Sub-step: Loop over HDF5 snapshots, raymarch 3 views + convergence plots, quantize ---
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    with h5py.File(h5_path, "r") as f:
        nx, ny, nz = int(f["mesh"].attrs["nelx"]), int(f["mesh"].attrs["nely"]), int(f["mesh"].attrs["nelz"])
        step_keys = sorted(f["steps"].keys())
        iters_all = f["history/iteration"][:]
        obj_all = f["history/objective"][:]
        vol_all = f["history/volume_fraction"][:]
        use_log_obj = bool(np.all(obj_all > 0.0) and (float(obj_all.max()) / max(float(obj_all.min()), 1e-12) > 8.0))

        n_frames = len(step_keys)
        frames = []
        for k, sk in enumerate(step_keys):
            it = int(f["steps"][sk].attrs["iteration"])
            rho_3d = f["steps"][sk]["density"][:].reshape(nz, ny, nx)
            rho_sm = _prep_rho(rho_3d, sigma=0.42)

            frac = k / max(n_frames - 1, 1)
            azim = -74.0 + 18.0 * frac
            elev = 21.0 + 4.0 * frac

            img_iso = _render_arch(rho_sm, 740, 250, elev=elev, azim=azim, threshold=threshold, rgb=base_rgb, zoom=1.02, supersample=2)
            img_xz = _render_arch(rho_sm, 740, 145, elev=0.0, azim=-90.0, threshold=threshold, rgb=base_rgb, zoom=1.02, supersample=1)
            img_xy = _render_arch(rho_sm, 740, 105, elev=89.9, azim=-90.0, threshold=threshold, rgb=base_rgb, zoom=1.02, supersample=1)

            mask = iters_all <= it
            if not np.any(mask):
                mask = np.zeros_like(iters_all, dtype=bool)
                mask[0] = True
            cur_obj = float(obj_all[mask][-1])
            cur_vol = float(vol_all[mask][-1])

            fig = plt.figure(figsize=(10.6, 5.2), dpi=dpi, facecolor="white")
            gs = fig.add_gridspec(
                3, 2,
                width_ratios=[2.35, 1.0],
                height_ratios=[1.85, 1.05, 0.80],
                hspace=0.28, wspace=0.14,
                left=0.025, right=0.975, top=0.885, bottom=0.09,
            )

            ax_iso = fig.add_subplot(gs[0, 0])
            ax_iso.imshow(img_iso, interpolation="bilinear")
            _clean_ax(ax_iso)
            ax_iso.set_title(f"3D Smooth Iso-Surface  (Iter {it}/{int(iters_all[-1])})", fontsize=9.8, fontweight="bold", color=line_color, pad=3)

            ax_xz = fig.add_subplot(gs[1, 0])
            ax_xz.imshow(img_xz, interpolation="bilinear")
            _clean_ax(ax_xz)
            ax_xz.set_title("Front Elevation (X–Z Plane)", fontsize=8.6, fontweight="bold", color="#334155", pad=2)

            ax_xy = fig.add_subplot(gs[2, 0])
            ax_xy.imshow(img_xy, interpolation="bilinear")
            _clean_ax(ax_xy)
            ax_xy.set_title("Top Plan View (X–Y Plane)", fontsize=8.6, fontweight="bold", color="#334155", pad=2)

            gs_r = gs[:, 1].subgridspec(2, 1, hspace=0.40)
            ax_obj = fig.add_subplot(gs_r[0, 0])
            ax_obj.plot(iters_all[mask], obj_all[mask], color=line_color, lw=1.9)
            ax_obj.scatter([iters_all[mask][-1]], [cur_obj], color=line_color, s=24, zorder=5)
            ax_obj.set_xlim(1, max(float(iters_all[-1]), 2.0))
            if use_log_obj:
                ax_obj.set_yscale("log")
            ax_obj.set_ylabel("Objective [MN·m]", fontsize=8.2)
            ax_obj.set_title(f"Obj = {cur_obj:.2f} MN·m", fontsize=9.0, fontweight="bold", color="#0F172A")
            ax_obj.grid(True, alpha=0.3)
            ax_obj.tick_params(labelsize=7.5)

            ax_vol = fig.add_subplot(gs_r[1, 0])
            ax_vol.plot(iters_all[mask], vol_all[mask], color="#0F766E", lw=1.9)
            ax_vol.axhline(0.11, color="#64748B", ls="--", lw=1.0, alpha=0.8)
            ax_vol.set_xlim(1, max(float(iters_all[-1]), 2.0))
            ax_vol.set_ylim(0.0, 0.16)
            ax_vol.set_xlabel("Iteration", fontsize=8.2)
            ax_vol.set_ylabel("Vol Fraction", fontsize=8.2)
            ax_vol.set_title(f"Vol = {cur_vol:.4f} (Target 0.11)", fontsize=9.0, fontweight="bold", color="#0F172A")
            ax_vol.grid(True, alpha=0.3)
            ax_vol.tick_params(labelsize=7.5)

            fig.suptitle(title, fontsize=11.0, fontweight="bold", color="#0F172A", y=0.965)
            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
            frames.append(Image.fromarray(buf).quantize(colors=128))
            plt.close(fig)

    durations = [int(1000 / fps)] * len(frames)
    durations[-1] = 2400
    frames[0].save(
        gif_path, save_all=True, append_images=frames[1:],
        duration=durations, loop=0, optimize=True,
    )
    print(f"Saved GIF -> {gif_path} ({len(frames)} frames, {os.path.getsize(gif_path)/1e6:.2f} MB) in {time.time()-t0:.1f}s")
    return gif_path


def generate_shallow_arch_comparison_gif(
    det_h5: Path,
    rob_h5: Path,
    gif_path: Path,
    threshold: float = 0.5,
    fps: int = 5,
    dpi: int = 92,
) -> Path:
    """Generate side-by-side smooth 3D iso-surface evolution GIF (Det vs Robust)."""
    # --- Sub-step: Synchronize Det & Robust snapshot streams and render paired frames ---
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    with h5py.File(det_h5, "r") as fd, h5py.File(rob_h5, "r") as fr:
        dnx, dny, dnz = int(fd["mesh"].attrs["nelx"]), int(fd["mesh"].attrs["nely"]), int(fd["mesh"].attrs["nelz"])
        rnx, rny, rnz = int(fr["mesh"].attrs["nelx"]), int(fr["mesh"].attrs["nely"]), int(fr["mesh"].attrs["nelz"])

        d_keys = sorted(fd["steps"].keys())
        r_keys = sorted(fr["steps"].keys())
        d_iters = fd["history/iteration"][:]
        d_obj = fd["history/objective"][:]
        d_vol = fd["history/volume_fraction"][:]
        r_iters = fr["history/iteration"][:]
        r_obj = fr["history/objective"][:]
        r_vol = fr["history/volume_fraction"][:]

        n_frames = max(len(d_keys), len(r_keys))
        d_idx = np.linspace(0, len(d_keys) - 1, n_frames, dtype=int)
        r_idx = np.linspace(0, len(r_keys) - 1, n_frames, dtype=int)

        frames = []
        for k in range(n_frames):
            dk = d_keys[d_idx[k]]
            rk = r_keys[r_idx[k]]
            it_d = int(fd["steps"][dk].attrs["iteration"])
            it_r = int(fr["steps"][rk].attrs["iteration"])
            d_sm = _prep_rho(fd["steps"][dk]["density"][:].reshape(dnz, dny, dnx), sigma=0.42)
            r_sm = _prep_rho(fr["steps"][rk]["density"][:].reshape(rnz, rny, rnx), sigma=0.42)

            fd_i = int(np.argmin(np.abs(d_iters - it_d)))
            fr_i = int(np.argmin(np.abs(r_iters - it_r)))
            f_d, v_d = float(d_obj[fd_i]), float(d_vol[fd_i])
            f_r, v_r = float(r_obj[fr_i]), float(r_vol[fr_i])

            frac = k / max(n_frames - 1, 1)
            azim = -74.0 + 18.0 * frac
            elev = 21.0 + 4.0 * frac

            d_iso = _render_arch(d_sm, 640, 220, elev=elev, azim=azim, threshold=threshold, rgb=DET_RGB, zoom=1.02, supersample=2)
            r_iso = _render_arch(r_sm, 640, 220, elev=elev, azim=azim, threshold=threshold, rgb=ROB_RGB, zoom=1.02, supersample=2)
            d_xz = _render_arch(d_sm, 640, 128, elev=0.0, azim=-90.0, threshold=threshold, rgb=DET_RGB, zoom=1.02, supersample=1)
            r_xz = _render_arch(r_sm, 640, 128, elev=0.0, azim=-90.0, threshold=threshold, rgb=ROB_RGB, zoom=1.02, supersample=1)
            d_xy = _render_arch(d_sm, 640, 92, elev=89.9, azim=-90.0, threshold=threshold, rgb=DET_RGB, zoom=1.02, supersample=1)
            r_xy = _render_arch(r_sm, 640, 92, elev=89.9, azim=-90.0, threshold=threshold, rgb=ROB_RGB, zoom=1.02, supersample=1)

            fig = plt.figure(figsize=(12.2, 5.4), dpi=dpi, facecolor="white")
            gs = fig.add_gridspec(
                3, 2,
                height_ratios=[1.88, 1.08, 0.80],
                hspace=0.26, wspace=0.06,
                left=0.02, right=0.98, top=0.87, bottom=0.03,
            )

            for col, iso, xz, xy, hdr_col, hdr_txt in [
                (0, d_iso, d_xz, d_xy, "#1E40AF",
                 f"Deterministic 3D (240×16×24)  |  It {it_d}  |  f₀ = {f_d:.2f} MN·m  |  Vol = {v_d:.3f}"),
                (1, r_iso, r_xz, r_xy, "#991B1B",
                 f"Robust 3D (m=16 UQ, α=2)  |  It {it_r}  |  Obj = {f_r:.2f} MN·m  |  Vol = {v_r:.3f}"),
            ]:
                ax0 = fig.add_subplot(gs[0, col])
                ax0.imshow(iso, interpolation="bilinear")
                _clean_ax(ax0)
                ax0.set_title(hdr_txt, fontsize=9.2, fontweight="bold", color=hdr_col, pad=4)

                ax1 = fig.add_subplot(gs[1, col])
                ax1.imshow(xz, interpolation="bilinear")
                _clean_ax(ax1)
                ax1.set_title("Front Elevation (X–Z Plane)", fontsize=8.3, fontweight="bold", color="#334155", pad=2)

                ax2 = fig.add_subplot(gs[2, col])
                ax2.imshow(xy, interpolation="bilinear")
                _clean_ax(ax2)
                ax2.set_title("Top Plan View (X–Y Plane)", fontsize=8.3, fontweight="bold", color="#334155", pad=2)

            fig.suptitle(
                r"3D Curved Shallow Arch (92,160 H8 Elements, $V_f = 0.11$): Deterministic vs. Robust Smooth 3D Iso-Surface Evolution",
                fontsize=11.0, fontweight="bold", color="#0F172A", y=0.962,
            )
            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
            frames.append(Image.fromarray(buf).quantize(colors=128))
            plt.close(fig)

    durations = [int(1000 / fps)] * len(frames)
    durations[-1] = 2600
    frames[0].save(
        gif_path, save_all=True, append_images=frames[1:],
        duration=durations, loop=0, optimize=True,
    )
    print(f"Saved comparison GIF -> {gif_path} ({len(frames)} frames, {os.path.getsize(gif_path)/1e6:.2f} MB) in {time.time()-t0:.1f}s")
    return gif_path


# ==============================================================================
# MAIN SCRIPT ENTRY POINT
# ==============================================================================

def main() -> None:
    """Locate 240x16x24 HDF5 archives and generate all 4 shallow-arch visual assets."""
    res_dir = REPO_ROOT / "examples" / "shallow_arch_3d" / "results"
    anim_dir = REPO_ROOT / "docs" / "animations"
    anim_dir.mkdir(parents=True, exist_ok=True)

    det_h5 = res_dir / "open_det_240x16x24" / "shallow_arch_3d_open_det.h5"
    rob_h5 = res_dir / "open_robust_240x16x24" / "shallow_arch_3d_open_robust.h5"

    if not det_h5.exists() or not rob_h5.exists():
        raise FileNotFoundError(f"Expected HDF5 archives at:\n  {det_h5}\n  {rob_h5}")

    render_shallow_arch_summary_png(
        det_h5, rob_h5, anim_dir / "shallow_arch_3d_fine_summary.png",
    )
    generate_shallow_arch_single_gif(
        det_h5,
        anim_dir / "shallow_arch_3d_fine_det.gif",
        title="3D Shallow Arch (240×16×24, 92,160 H8, C++17) — Deterministic TO",
        base_rgb=DET_RGB,
        line_color="#1E40AF",
    )
    generate_shallow_arch_single_gif(
        rob_h5,
        anim_dir / "shallow_arch_3d_fine_robust.gif",
        title="3D Shallow Arch (240×16×24, 92,160 H8, C++17) — Robust TO (Load + Mat + Geo UQ)",
        base_rgb=ROB_RGB,
        line_color="#991B1B",
    )
    generate_shallow_arch_comparison_gif(
        det_h5, rob_h5, anim_dir / "shallow_arch_3d_fine_comparison.gif",
    )


if __name__ == "__main__":
    main()
