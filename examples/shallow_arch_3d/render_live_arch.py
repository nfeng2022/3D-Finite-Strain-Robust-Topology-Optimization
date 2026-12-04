"""Live & Final 3D Shallow Arch Topology Renderer (Multi-View Engineering Dashboard).

Reads a C++17 `.rto3d.bin` checkpoint (either `_live.rto3d.bin` during an active run
or the final `.rto3d.bin` archive) and atomically saves a crisp 4-panel PNG showing:
  1. 3D Isometric Surface View of the curved shallow arch (boundary faces of solid
     elements xPhys >= threshold with Phong directional shading + curved domain frame)
  2. Front Elevation (X-Z View) — directly comparable to Jansen et al. (2015) Fig. 1b / Fig. 7
  3. Top Plan View (X-Y View) — reveals 3D twin-arch ribs & transverse space-frame bracing
  4. Live Convergence History (Robust Objective F0, Mean E[f0], Std[f0], Volume Fraction)

Usage:
  # One-shot render
  python render_live_arch.py --bin <prefix>_live.rto3d.bin --out live_topology.png

  # Continuous live watcher while C++ runs (auto-exits when final .rto3d.bin appears or PID ends)
  python render_live_arch.py --bin <prefix>_live.rto3d.bin --out live_topology.png --watch --poll 3
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import struct
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection


# ==============================================================================
# C++17 BINARY CHECKPOINT READER (.rto3d.bin)
# ==============================================================================

def read_rto3d_bin_latest(bin_path: Path) -> dict:
    """Parse an RTO3DB01 binary checkpoint and return mesh, history, and latest snapshot."""
    with open(bin_path, "rb") as f:
        magic = f.read(8)
        if magic != b"RTO3DB01":
            raise ValueError(f"Invalid magic header in {bin_path}: {magic!r}")
        nnodes, nele, nelx, nely, nelz, nhist, nsnaps = struct.unpack("<7i", f.read(28))
        coords = np.frombuffer(f.read(nnodes * 3 * 8), dtype=np.float64).reshape(nnodes, 3).copy()
        conn = np.frombuffer(f.read(nele * 8 * 4), dtype=np.int32).reshape(nele, 8).copy()
        hist = np.frombuffer(f.read(nhist * 17 * 8), dtype=np.float64).reshape(nhist, 17).copy() if nhist > 0 else np.zeros((0, 17))
        # Skip intermediate snapshots to reach the final snapshot directly
        snap_bytes = 4 + (nele + 3 * nnodes + nele) * 8
        if nsnaps > 0:
            f.seek(nsnaps * snap_bytes, 1)
        it_num = struct.unpack("<i", f.read(4))[0]
        xPhys = np.frombuffer(f.read(nele * 8), dtype=np.float64).copy()
        u = np.frombuffer(f.read(3 * nnodes * 8), dtype=np.float64).copy()
        eleEnergy = np.frombuffer(f.read(nele * 8), dtype=np.float64).copy()
    return {
        "nnodes": nnodes,
        "nele": nele,
        "nelx": nelx,
        "nely": nely,
        "nelz": nelz,
        "coords": coords,
        "conn": conn,
        "hist": hist,
        "iter": it_num,
        "xPhys": xPhys,
        "u": u,
        "eleEnergy": eleEnergy,
    }


# ==============================================================================
# EXTERIOR HEX SURFACE EXTRACTION & ORTHOGRAPHIC 3D RENDERING
# ==============================================================================

def extract_exposed_quads(
    coords: np.ndarray,
    conn: np.ndarray,
    solid_mask_3d: np.ndarray,
    density_3d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract only exterior boundary quad faces of solid H8 elements for fast 3D rendering.

    solid_mask_3d has shape (nelz, nely, nelx).
    Returns:
      quads: (N_faces, 4, 3) vertex coordinates
      normals: (N_faces, 3) outward unit normals
      dens: (N_faces,) element density values
    """
    nz, ny, nx = solid_mask_3d.shape
    # Face local node indices (CCW when viewed from outside each hex)
    # 0:-x, 1:+x, 2:-y, 3:+y, 4:-z, 5:+z
    face_defs = [
        (0, -1, (0, 4, 7, 3)),  # -x (axis 2 = ix)
        (0, +1, (1, 2, 6, 5)),  # +x
        (1, -1, (0, 1, 5, 4)),  # -y (axis 1 = iy)
        (1, +1, (3, 7, 6, 2)),  # +y
        (2, -1, (0, 3, 2, 1)),  # -z (axis 0 = iz)
        (2, +1, (4, 5, 6, 7)),  # +z
    ]
    axis_map = {0: 2, 1: 1, 2: 0}  # x->2, y->1, z->0

    all_quads = []
    all_dens = []
    for f_axis, step, local_idx in face_defs:
        arr_ax = axis_map[f_axis]
        # Build neighbor solid array shifted along arr_ax
        nbr = np.zeros_like(solid_mask_3d, dtype=bool)
        if arr_ax == 2:
            if step == -1:
                nbr[:, :, 1:] = solid_mask_3d[:, :, :-1]
            else:
                nbr[:, :, :-1] = solid_mask_3d[:, :, 1:]
        elif arr_ax == 1:
            if step == -1:
                nbr[:, 1:, :] = solid_mask_3d[:, :-1, :]
            else:
                nbr[:, :-1, :] = solid_mask_3d[:, 1:, :]
        else:
            if step == -1:
                nbr[1:, :, :] = solid_mask_3d[:-1, :, :]
            else:
                nbr[:-1, :, :] = solid_mask_3d[1:, :, :]

        exposed = solid_mask_3d & (~nbr)
        e_idx = np.flatnonzero(exposed.ravel())
        if e_idx.size == 0:
            continue
        f_nodes = conn[e_idx][:, list(local_idx)]  # (Nf, 4)
        all_quads.append(coords[f_nodes])
        all_dens.append(density_3d.ravel()[e_idx])

    if not all_quads:
        return np.zeros((0, 4, 3)), np.zeros((0, 3)), np.zeros((0,))

    quads = np.concatenate(all_quads, axis=0)
    dens = np.concatenate(all_dens, axis=0)
    # Outward normals via cross product of diagonals (v2 - v0) x (v3 - v1)
    d1 = quads[:, 2, :] - quads[:, 0, :]
    d2 = quads[:, 3, :] - quads[:, 1, :]
    normals = np.cross(d1, d2)
    nlen = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(nlen, 1e-12)
    return quads, normals, dens


def project_ortho(pts: np.ndarray, azim_deg: float, elev_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Orthographic 3D -> 2D projection + depth along view ray."""
    az = np.deg2rad(azim_deg)
    el = np.deg2rad(elev_deg)
    u = np.array([-np.sin(az), np.cos(az), 0.0])
    v = np.array([-np.cos(az) * np.sin(el), -np.sin(az) * np.sin(el), np.cos(el)])
    w = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
    xy = np.stack([pts @ u, pts @ v], axis=-1)
    depth = pts @ w
    return xy, depth


def draw_curved_wireframe(
    ax: plt.Axes,
    coords_3d: np.ndarray,
    azim: float,
    elev: float,
    color: str = "#64748B",
    lw: float = 0.85,
    alpha: float = 0.55,
) -> None:
    """Draw the 12 curved edges of the annular-sector arch domain."""
    # coords_3d has shape (nz, ny, nx, 3)
    nz, ny, nx, _ = coords_3d.shape
    curves = [
        coords_3d[0, 0, :, :], coords_3d[0, -1, :, :],
        coords_3d[-1, 0, :, :], coords_3d[-1, -1, :, :],
        coords_3d[0, :, 0, :], coords_3d[0, :, -1, :],
        coords_3d[-1, :, 0, :], coords_3d[-1, :, -1, :],
        coords_3d[:, 0, 0, :], coords_3d[:, -1, 0, :],
        coords_3d[:, 0, -1, :], coords_3d[:, -1, -1, :],
    ]
    for c in curves:
        xy, _ = project_ortho(c, azim, elev)
        ax.plot(xy[:, 0], xy[:, 1], color=color, lw=lw, alpha=alpha, zorder=1)


def render_projected_surface(
    ax: plt.Axes,
    quads: np.ndarray,
    normals: np.ndarray,
    dens: np.ndarray,
    coords_3d: np.ndarray,
    azim: float,
    elev: float,
    title: str,
    base_rgb: tuple[float, float, float] = (0.76, 0.16, 0.16),
    pad_frac: float = 0.06,
) -> None:
    """Render painter-sorted lit 3D quad surface onto an orthographic 2D axis."""
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=11.0, fontweight="bold", color="#1E3A5F", pad=6)

    draw_curved_wireframe(ax, coords_3d, azim, elev)

    # Bounding box from full curved domain so framing never jumps across iterations
    dom_xy, _ = project_ortho(coords_3d.reshape(-1, 3), azim, elev)
    xmin, xmax = dom_xy[:, 0].min(), dom_xy[:, 0].max()
    ymin, ymax = dom_xy[:, 1].min(), dom_xy[:, 1].max()
    dx = max(xmax - xmin, 1e-6)
    dy = max(ymax - ymin, 1e-6)
    ax.set_xlim(xmin - pad_frac * dx, xmax + pad_frac * dx)
    ax.set_ylim(ymin - pad_frac * dy, ymax + pad_frac * dy)

    if len(quads) == 0:
        return

    # Project vertices & compute face depth
    xy, depth = project_ortho(quads, azim, elev)  # xy: (Nf, 4, 2), depth: (Nf, 4)
    face_depth = depth.mean(axis=1)

    # Back-face culling for speed & cleanliness
    az = np.deg2rad(azim)
    el = np.deg2rad(elev)
    view_dir = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
    front = (normals @ view_dir) > -0.05
    xy = xy[front]
    normals_f = normals[front]
    face_depth = face_depth[front]
    dens_f = dens[front]

    # Sort back-to-front (painter's algorithm)
    order = np.argsort(face_depth)
    xy = xy[order]
    normals_f = normals_f[order]
    dens_f = dens_f[order]

    # Two-light directional shading (key + soft fill)
    light1 = np.array([0.42, -0.55, 0.72])
    light1 /= np.linalg.norm(light1)
    light2 = np.array([-0.55, 0.35, 0.75])
    light2 /= np.linalg.norm(light2)
    diff1 = np.clip(normals_f @ light1, 0.0, 1.0)
    diff2 = np.clip(normals_f @ light2, 0.0, 1.0)
    # Specular highlight
    half_v = light1 + view_dir
    half_v /= np.linalg.norm(half_v)
    spec = np.clip(normals_f @ half_v, 0.0, 1.0) ** 24

    shade = 0.32 + 0.56 * diff1 + 0.20 * diff2
    # Slightly tint lower-density intermediate elements cooler/lighter while solid=1 is rich crimson
    r = np.clip(base_rgb[0] * shade + 0.22 * spec, 0.0, 1.0)
    g = np.clip(base_rgb[1] * shade + 0.22 * spec + 0.10 * (1.0 - dens_f), 0.0, 1.0)
    b = np.clip(base_rgb[2] * shade + 0.22 * spec + 0.14 * (1.0 - dens_f), 0.0, 1.0)
    facecolors = np.column_stack([r, g, b, np.ones_like(r)])

    pc = PolyCollection(xy, facecolors=facecolors, edgecolors=(0.15, 0.05, 0.05, 0.08), linewidths=0.18, zorder=3)
    ax.add_collection(pc)


# ==============================================================================
# 4-PANEL LIVE ENGINEERING DASHBOARD COMPOSER
# ==============================================================================

def render_dashboard(bin_path: Path, out_path: Path, threshold: float = 0.5, title_prefix: str = "3D Robust Shallow Arch") -> int:
    """Render 4-panel dashboard (3D iso, X-Z front, X-Y top, convergence curves) atomically."""
    # --- Sub-step 1: Load latest checkpoint and extract exterior solid quad faces ---
    data = read_rto3d_bin_latest(bin_path)
    nx, ny, nz = data["nelx"], data["nely"], data["nelz"]
    coords_3d = data["coords"].reshape(nz + 1, ny + 1, nx + 1, 3)
    xPhys = data["xPhys"]
    density_3d = xPhys.reshape(nz, ny, nx)

    # Adaptive fallback threshold at Iteration 1 (when uniform xPhys = 0.30 < 0.50)
    eff_th = threshold
    if np.max(xPhys) < threshold:
        eff_th = max(0.05, float(np.percentile(xPhys, 70)) - 1e-6)
    solid_mask = density_3d >= eff_th
    quads, normals, dens = extract_exposed_quads(data["coords"], data["conn"], solid_mask, density_3d)

    # --- Sub-step 2: Build 2x2 matplotlib figure and banner title ---
    hist = data["hist"]
    it_num = data["iter"]

    fig = plt.figure(figsize=(15.2, 8.6), dpi=180, facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.18, 1.0], width_ratios=[1.15, 1.0], hspace=0.22, wspace=0.14, left=0.03, right=0.935, top=0.90, bottom=0.07)

    if len(hist) > 0:
        last = hist[-1]
        f0, mf, sf, vol, pE, beta = last[1], last[2], last[3], last[4], last[7], last[9]
        suptitle = (
            f"{title_prefix} ({nx}×{ny}×{nz} = {nx*ny*nz:,} H8) — Iter {it_num}  |  "
            f"F0 = {f0:,.2f} (E = {mf:,.2f}, Std = {sf:,.2f})  |  Vol = {vol:.4f}  |  pE = {pE:.1f}, β = {beta:.1f}"
        )
    else:
        suptitle = f"{title_prefix} ({nx}×{ny}×{nz}) — Iter {it_num}"
    fig.suptitle(suptitle, fontsize=12.2, fontweight="bold", color="#0F172A", y=0.965)

    # Panel 1 (Top-Left): 3D Isometric View
    ax_iso = fig.add_subplot(gs[0, 0])
    render_projected_surface(
        ax_iso, quads, normals, dens, coords_3d,
        azim=-62.0, elev=22.0,
        title=f"3D Isometric View (xPhys ≥ {eff_th:.2f}, {int(solid_mask.sum()):,} solid elems)",
    )

    # Panel 2 (Top-Right): Front Elevation (X-Z Plane)
    ax_front = fig.add_subplot(gs[0, 1])
    render_projected_surface(
        ax_front, quads, normals, dens, coords_3d,
        azim=-90.0, elev=0.0,
        title="Front Elevation (X–Z Plane)",
    )

    # Panel 3 (Bottom-Left): Top Plan View (X-Y Plane)
    ax_top = fig.add_subplot(gs[1, 0])
    render_projected_surface(
        ax_top, quads, normals, dens, coords_3d,
        azim=-90.0, elev=89.5,
        title="Top Plan View (X–Y Plane)",
    )

    # Panel 4 (Bottom-Right): Live Optimization Convergence Curves
    ax_conv = fig.add_subplot(gs[1, 1])
    if len(hist) > 0:
        iters = hist[:, 0]
        is_robust = float(np.max(np.abs(hist[:, 3]))) > 1e-10
        if is_robust:
            ax_conv.plot(iters, hist[:, 1], color="#B91C1C", lw=2.1, label=r"Robust $\mathcal{F}_0$")
            ax_conv.plot(iters, hist[:, 2], color="#1D4ED8", lw=1.7, ls="--", label=r"Mean $\mathbb{E}[f_0]$")
            ax_conv.plot(iters, hist[:, 3], color="#0F766E", lw=1.6, ls=":", label=r"Std $\mathrm{Std}[f_0]$")
        else:
            ax_conv.plot(iters, hist[:, 1], color="#1D4ED8", lw=2.1, label=r"Deterministic $f_0$")
        ax_conv.set_xlabel("Optimization Iteration", fontsize=9.8, fontweight="bold")
        ax_conv.set_ylabel("Compliance [MN·m]", fontsize=9.8, fontweight="bold")
        ax_conv.set_title("Live Optimization Convergence", fontsize=11.0, fontweight="bold", color="#1E3A5F", pad=6)
        ax_conv.grid(True, ls=":", alpha=0.55)
        if np.max(hist[:, 1]) > 0 and np.min(hist[:, 1]) > 0 and (np.max(hist[:, 1]) / max(np.min(hist[:, 1]), 1e-12) > 8.0):
            ax_conv.set_yscale("log")

        ax_v = ax_conv.twinx()
        ax_v.plot(iters, hist[:, 4], color="#64748B", lw=1.4, alpha=0.85, label="Volume Fraction")
        ax_v.set_ylabel("Volume Fraction", fontsize=9.4, color="#475569")
        ax_v.set_ylim(0.0, max(0.45, float(np.max(hist[:, 4])) * 1.45))

        h1, l1 = ax_conv.get_legend_handles_labels()
        h2, l2 = ax_v.get_legend_handles_labels()
        ax_conv.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    else:
        ax_conv.axis("off")

    # --- Sub-step 3: Atomic save (write .tmp.png then os.replace so viewers never see partial PNGs) ---
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.png")
    fig.savefig(tmp_path, dpi=180, facecolor="white")
    plt.close(fig)
    os.replace(tmp_path, out_path)
    return it_num


# ==============================================================================
# CLI ENTRY POINT (ONE-SHOT OR CONTINUOUS LIVE WATCHER)
# ==============================================================================

def main() -> None:
    """Parse CLI arguments and run either one-shot rendering or live file polling."""
    parser = argparse.ArgumentParser(description="Live 3D Shallow Arch Topology Renderer")
    parser.add_argument("--bin", required=True, help="Path to _live.rto3d.bin or final .rto3d.bin")
    parser.add_argument("--out", required=True, help="Output PNG path (atomically updated)")
    parser.add_argument("--threshold", type=float, default=0.50, help="Solid iso-threshold (default 0.5)")
    parser.add_argument("--title", default="3D Robust Shallow Arch", help="Dashboard title prefix")
    parser.add_argument("--watch", action="store_true", help="Continuously watch --bin and update --out")
    parser.add_argument("--poll", type=float, default=3.0, help="Polling interval in seconds when --watch is set")
    parser.add_argument("--stop-file", default="", help="Optional final .rto3d.bin path that stops watcher after final render")
    args = parser.parse_args()

    bin_path = Path(args.bin)
    out_path = Path(args.out)
    stop_path = Path(args.stop_file) if args.stop_file else None

    if not args.watch:
        it = render_dashboard(bin_path, out_path, threshold=args.threshold, title_prefix=args.title)
        print(f"Rendered Iter {it} -> {out_path}")
        return

    last_mtime = -1.0
    print(f"[Live Watcher] Watching {bin_path} -> updating {out_path} every {args.poll}s", flush=True)
    while True:
        try:
            if stop_path is not None and stop_path.is_file():
                it = render_dashboard(stop_path, out_path, threshold=args.threshold, title_prefix=args.title)
                print(f"[Live Watcher] Final archive detected! Rendered Iter {it} -> {out_path}. Exiting.", flush=True)
                break
            if bin_path.is_file():
                mtime = bin_path.stat().st_mtime
                if mtime > last_mtime + 1e-6:
                    it = render_dashboard(bin_path, out_path, threshold=args.threshold, title_prefix=args.title)
                    last_mtime = mtime
                    print(f"[Live Watcher] Updated {out_path} (Iter {it})", flush=True)
        except Exception as exc:
            print(f"[Live Watcher] Transient read warning: {exc}", flush=True)
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
