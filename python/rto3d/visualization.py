"""3D visualization and animated GIF generation from HDF5 3D archives."""

from __future__ import annotations

from pathlib import Path
from typing import Optional
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image


def _extract_voxel_surface(occ: np.ndarray, dx: float, dy: float, dz: float):
    """Extract only exterior boundary quad faces of an occupancy grid (nz, ny, nx) -> (verts, face_z)."""
    nz, ny, nx = occ.shape
    pad = np.pad(occ, 1, mode="constant", constant_values=False)

    # 6 face directions: (axis_shift, 4 corner offsets in (x, y, z), shade)
    directions = [
        ((-1, 0, 0), [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)], 0.55),  # -z
        ((+1, 0, 0), [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], 1.00),  # +z
        ((0, -1, 0), [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)], 0.72),  # -y
        ((0, +1, 0), [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)], 0.88),  # +y
        ((0, 0, -1), [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)], 0.68),  # -x
        ((0, 0, +1), [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)], 0.92),  # +x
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
                   base_rgb=(0.76, 0.16, 0.18)):
    nz, ny, nx = rho_3d.shape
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


def render_3d_summary_png(
    det_h5: str | Path,
    rob_h5: str | Path,
    out_png: str | Path,
    threshold: float = 0.5,
    det_label: str = "Deterministic 3D",
    rob_label: str = "Robust 3D (Material UQ)",
) -> Path:
    """Render 4-panel 3D summary PNG: Det 3D + mid-Z slice vs Robust 3D + mid-Z slice."""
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

    fig = plt.figure(figsize=(13.5, 5.4), dpi=150)
    gs = fig.add_gridspec(2, 4, width_ratios=[1.35, 0.85, 1.35, 0.85], height_ratios=[1.0, 1.0])

    ax_d3d = fig.add_subplot(gs[:, 0], projection="3d")
    _plot_3d_solid(ax_d3d, d_rho, dL[0], dL[1], dL[2], threshold=threshold, base_rgb=(0.18, 0.42, 0.78))
    ax_d3d.set_title(f"{det_label}\nf0={d_f0:,.1f}, Vol={d_vol:.4f}", fontsize=10.5, pad=6)

    d_vslice, v_title = _best_vertical_slice(d_rho, ref_rho=r_rho)
    r_vslice, _ = _best_vertical_slice(r_rho, ref_rho=r_rho)

    ax_dxz = fig.add_subplot(gs[0, 1])
    ax_dxz.imshow(d_vslice, origin="lower", cmap="coolwarm", vmin=0, vmax=1, aspect="equal")
    ax_dxz.set_title(v_title, fontsize=9)
    ax_dxz.set_xticks([]); ax_dxz.set_yticks([])

    ax_dxy = fig.add_subplot(gs[1, 1])
    ax_dxy.imshow(d_rho[dnz // 2, :, :], origin="lower", cmap="coolwarm", vmin=0, vmax=1, aspect="equal")
    ax_dxy.set_title("Mid-Z Cross Section (X-Y)", fontsize=9)
    ax_dxy.set_xticks([]); ax_dxy.set_yticks([])

    ax_r3d = fig.add_subplot(gs[:, 2], projection="3d")
    _plot_3d_solid(ax_r3d, r_rho, rL[0], rL[1], rL[2], threshold=threshold, base_rgb=(0.78, 0.18, 0.20))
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
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_png


def generate_3d_optimization_gif(
    h5_path: str | Path,
    gif_path: str | Path,
    title: str = "3D Topology Optimization",
    threshold: float = 0.5,
    max_frames: int = 40,
    fps: int = 6,
    dpi: int = 95,
    base_rgb=(0.76, 0.16, 0.18),
) -> Path:
    """Generate a lightweight (<5 MB) animated GIF of 3D topology evolution + convergence curve."""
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

        frames = []
        for f_idx, sk in enumerate(step_keys):
            it_cur = int(f["steps"][sk].attrs["iteration"])
            rho = f["steps"][sk]["density"][:].reshape(nz, ny, nx)
            mask = iters_all <= it_cur
            azim = 25.0 + 45.0 * (f_idx / max(len(step_keys) - 1, 1))
            v_slice, _ = _best_vertical_slice(rho, ref_rho=final_rho)

            fig = plt.figure(figsize=(10.0, 4.4), dpi=dpi)
            gs = fig.add_gridspec(2, 3, width_ratios=[1.35, 0.75, 1.25])

            ax3d = fig.add_subplot(gs[:, 0], projection="3d")
            _plot_3d_solid(ax3d, rho, L[0], L[1], L[2], threshold=threshold, azim=azim, base_rgb=base_rgb)
            ax3d.set_title(f"3D Iso-Solid (Iter {it_cur})", fontsize=9.5, pad=4)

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
    max_frames: int = 38,
    fps: int = 6,
    dpi: int = 92,
) -> Path:
    """Generate a side-by-side 3D comparison GIF (Det vs Robust + mid-Z cross-sections)."""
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

            ax1 = fig.add_subplot(gs[:, 0], projection="3d")
            _plot_3d_solid(ax1, d_rho, dL[0], dL[1], dL[2], threshold=threshold, azim=azim, base_rgb=(0.18, 0.42, 0.78))
            ax1.set_title(f"{det_subtitle}\nIt {it_d}, f0={f_d:,.1f}", fontsize=9.2, pad=4)

            ax2 = fig.add_subplot(gs[0, 1])
            ax2.imshow(d_vs, origin="lower", cmap="coolwarm", vmin=0, vmax=1, aspect="equal")
            ax2.set_title(v_short, fontsize=8)
            ax2.set_xticks([]); ax2.set_yticks([])

            ax3 = fig.add_subplot(gs[1, 1])
            ax3.imshow(d_rho[dnz // 2, :, :], origin="lower", cmap="coolwarm", vmin=0, vmax=1, aspect="equal")
            ax3.set_title("Mid-Z Sec", fontsize=8)
            ax3.set_xticks([]); ax3.set_yticks([])

            ax4 = fig.add_subplot(gs[:, 2], projection="3d")
            _plot_3d_solid(ax4, r_rho, rL[0], rL[1], rL[2], threshold=threshold, azim=azim, base_rgb=(0.78, 0.18, 0.20))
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
