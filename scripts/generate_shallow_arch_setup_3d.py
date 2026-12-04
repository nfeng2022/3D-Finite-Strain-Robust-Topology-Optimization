"""Generate publication-grade 3D Curved Shallow Arch design problem setup schematic.

Creates:
  docs/figures/shallow_arch_3d_setup.png

Multi-panel engineering schematic matching pinned_column_3d_setup.png:
  - Top-Left:  3D isometric curved annular-sector arch schematic with pinned
               inner-radius hinge lines, distributed downward crown load
               Pz = -100 MN, symmetry planes, and (X, Y, Z) triad.
  - Top-Right: Front Elevation (X-Z Plane) and Top Plan View (X-Y Plane)
               with exact radii (R_in = 100 m, R_out = 104 m), span angle
               alpha = 30 deg, width W = 4 m, crown load pad, and pinned hinges.
  - Bottom:    Unified Engineering Parameter & 3D Multi-Source UQ Specification Card.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

# =============================================================================
# Unified Publication Color Palette & Typography (matches pinned_column_3d_setup)
# =============================================================================
C_DOMAIN_FACE_TOP = "#E8F1FA"
C_DOMAIN_FACE_FRONT = "#D6E5F4"
C_DOMAIN_FACE_SIDE = "#C5DAF0"
C_DOMAIN_FACE_INNER = "#B8D2EC"
C_DOMAIN_EDGE = "#1E3A5F"
C_DOMAIN_BACK_EDGE = "#64748B"

C_LOAD = "#C81E1E"
C_SUPPORT = "#1F2937"
C_SUPPORT_FILL = "#E5E7EB"
C_HINGE = "#0F766E"
C_SYM = "#2563EB"
C_DIM = "#334155"
C_CARD_BG = "#F8FAFC"
C_CARD_EDGE = "#CBD5E1"
C_HEADER = "#1E3A5F"
C_TEXT = "#0F172A"
C_SUBTEXT = "#475569"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "axes.edgecolor": "none",
})

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


class IsoProjector:
    """Orthographic 3D -> 2D projector with adjustable azimuth and elevation."""

    def __init__(self, azim_deg: float = -60.0, elev_deg: float = 22.0) -> None:
        az = np.deg2rad(azim_deg)
        el = np.deg2rad(elev_deg)
        self.u_vec = np.array([-np.sin(az), np.cos(az), 0.0])
        self.v_vec = np.array([-np.cos(az) * np.sin(el), -np.sin(az) * np.sin(el), np.cos(el)])
        self.w_vec = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])

    def proj(self, pts: np.ndarray) -> np.ndarray:
        p = np.asarray(pts, dtype=float)
        if p.ndim == 1:
            return np.array([p @ self.u_vec, p @ self.v_vec])
        return np.column_stack([p @ self.u_vec, p @ self.v_vec])


def arch_pt(theta: np.ndarray | float, y: np.ndarray | float, r: np.ndarray | float,
            R_in: float, alpha: float) -> np.ndarray:
    z_off = R_in * np.cos(0.5 * alpha)
    x = r * np.sin(theta)
    z = r * np.cos(theta) - z_off
    return np.stack([x, np.broadcast_to(y, np.shape(x)), z], axis=-1)


def draw_pin_2d(ax: plt.Axes, cx: float, cy: float, w: float, h: float, zorder: int = 12) -> None:
    tri = Polygon(
        [[cx, cy], [cx - 0.5 * w, cy - h], [cx + 0.5 * w, cy - h]],
        closed=True, facecolor=C_SUPPORT_FILL, edgecolor=C_SUPPORT, lw=1.45, zorder=zorder,
    )
    ax.add_patch(tri)
    ax.add_patch(Circle((cx, cy), 0.16 * h, facecolor="white", edgecolor=C_SUPPORT, lw=1.4, zorder=zorder + 1))
    gx0, gx1 = cx - 0.72 * w, cx + 0.72 * w
    gy = cy - h
    ax.plot([gx0, gx1], [gy, gy], color=C_SUPPORT, lw=1.7, zorder=zorder)
    hh = 0.42 * h
    for t in np.linspace(0.08, 0.94, 6):
        px = gx0 + t * (gx1 - gx0)
        ax.plot([px, px - 0.55 * hh], [gy, gy - hh], color=C_SUPPORT, lw=0.95, zorder=zorder - 1)


def generate_3d_shallow_arch_setup() -> Path:
    fig = plt.figure(figsize=(14.4, 8.6), dpi=240, facecolor="white")
    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[1.22, 1.0],
        height_ratios=[1.12, 1.0],
        wspace=0.06, hspace=0.08,
        left=0.025, right=0.975, top=0.915, bottom=0.035,
    )
    fig.suptitle(
        "3D Curved Shallow Arch — Design Problem Setup "
        r"($R_{\mathrm{in}} = 100\ \mathrm{m},\ R_{\mathrm{out}} = 104\ \mathrm{m},\ \alpha = 30^\circ,\ W = 4\ \mathrm{m}$)",
        fontsize=13.5, fontweight="bold", color=C_TEXT, y=0.965,
    )

    # =========================================================================
    # TOP-LEFT: 3D Isometric Schematic of the Curved Annular-Sector Arch
    # =========================================================================
    ax3 = fig.add_subplot(gs[0, 0])
    ax3.set_aspect("equal")
    ax3.axis("off")
    ax3.set_title("3D Isometric View of Curved Annular-Sector Design Domain (Schematic)",
                  fontsize=10.2, fontweight="bold", color=C_HEADER, pad=4)

    # Schematic geometry with moderate radial/width clarity (clearly labeled)
    R_in_s = 46.0
    R_out_s = 51.5
    W_s = 9.0
    alpha_s = np.deg2rad(34.0)
    proj = IsoProjector(azim_deg=-64.0, elev_deg=23.0)

    n_arc = 80
    th = np.linspace(-0.5 * alpha_s, 0.5 * alpha_s, n_arc)

    # Back face (y = W_s): dashed hidden contour + subtle translucent fill
    arc_in_b = arch_pt(th, W_s, R_in_s, R_in_s, alpha_s)
    arc_out_b = arch_pt(th, W_s, R_out_s, R_in_s, alpha_s)
    back_poly = np.vstack([arc_in_b, arc_out_b[::-1]])
    ax3.add_patch(Polygon(
        proj.proj(back_poly), closed=True, facecolor=C_DOMAIN_FACE_FRONT,
        edgecolor=C_DOMAIN_BACK_EDGE, lw=0.9, ls="--", alpha=0.35, zorder=1,
    ))

    # Inner curved soffit (r = R_in_s, y in [0, W_s])
    arc_in_f = arch_pt(th, 0.0, R_in_s, R_in_s, alpha_s)
    arc_out_f = arch_pt(th, 0.0, R_out_s, R_in_s, alpha_s)
    inner_poly = np.vstack([arc_in_f, arc_in_b[::-1]])
    ax3.add_patch(Polygon(
        proj.proj(inner_poly), closed=True, facecolor=C_DOMAIN_FACE_INNER,
        edgecolor=C_DOMAIN_EDGE, lw=0.9, alpha=0.52, zorder=2,
    ))

    # Right end cap (theta = +alpha_s/2) — visible from azim=-64
    cap_r = np.array([
        arch_pt(0.5 * alpha_s, 0.0, R_in_s, R_in_s, alpha_s),
        arch_pt(0.5 * alpha_s, W_s, R_in_s, R_in_s, alpha_s),
        arch_pt(0.5 * alpha_s, W_s, R_out_s, R_in_s, alpha_s),
        arch_pt(0.5 * alpha_s, 0.0, R_out_s, R_in_s, alpha_s),
    ])
    ax3.add_patch(Polygon(
        proj.proj(cap_r), closed=True, facecolor=C_DOMAIN_FACE_SIDE,
        edgecolor=C_DOMAIN_EDGE, lw=1.6, alpha=0.82, zorder=4,
    ))

    # Left end cap (theta = -alpha_s/2) — partially back/visible
    cap_l = np.array([
        arch_pt(-0.5 * alpha_s, 0.0, R_in_s, R_in_s, alpha_s),
        arch_pt(-0.5 * alpha_s, W_s, R_in_s, R_in_s, alpha_s),
        arch_pt(-0.5 * alpha_s, W_s, R_out_s, R_in_s, alpha_s),
        arch_pt(-0.5 * alpha_s, 0.0, R_out_s, R_in_s, alpha_s),
    ])
    ax3.add_patch(Polygon(
        proj.proj(cap_l), closed=True, facecolor=C_DOMAIN_FACE_SIDE,
        edgecolor=C_DOMAIN_BACK_EDGE, lw=1.0, ls="--", alpha=0.38, zorder=2,
    ))

    # Outer curved top surface (r = R_out_s, y in [0, W_s])
    outer_poly = np.vstack([arc_out_f, arc_out_b[::-1]])
    ax3.add_patch(Polygon(
        proj.proj(outer_poly), closed=True, facecolor=C_DOMAIN_FACE_TOP,
        edgecolor=C_DOMAIN_EDGE, lw=1.55, alpha=0.72, zorder=5,
    ))

    # Front face (y = 0)
    front_poly = np.vstack([arc_in_f, arc_out_f[::-1]])
    ax3.add_patch(Polygon(
        proj.proj(front_poly), closed=True, facecolor=C_DOMAIN_FACE_FRONT,
        edgecolor=C_DOMAIN_EDGE, lw=1.75, alpha=0.78, zorder=6,
    ))

    # Subtle mesh iso-lines on outer surface to show curved H8 structure
    for th_grid in np.linspace(-0.5 * alpha_s, 0.5 * alpha_s, 13)[1:-1]:
        p0 = proj.proj(arch_pt(th_grid, 0.0, R_out_s, R_in_s, alpha_s))
        p1 = proj.proj(arch_pt(th_grid, W_s, R_out_s, R_in_s, alpha_s))
        ax3.plot([p0[0], p1[0]], [p0[1], p1[1]], color=C_DOMAIN_EDGE, lw=0.45, alpha=0.25, zorder=6)
    for y_grid in np.linspace(0.0, W_s, 5)[1:-1]:
        arc_g = proj.proj(arch_pt(th, y_grid, R_out_s, R_in_s, alpha_s))
        ax3.plot(arc_g[:, 0], arc_g[:, 1], color=C_DOMAIN_EDGE, lw=0.45, alpha=0.25, zorder=6)

    # Bilateral symmetry planes (X=0 crown slice & Y=W/2 mid-width arc)
    sym_x = proj.proj(np.array([
        arch_pt(0.0, 0.0, R_in_s, R_in_s, alpha_s),
        arch_pt(0.0, W_s, R_in_s, R_in_s, alpha_s),
        arch_pt(0.0, W_s, R_out_s, R_in_s, alpha_s),
        arch_pt(0.0, 0.0, R_out_s, R_in_s, alpha_s),
        arch_pt(0.0, 0.0, R_in_s, R_in_s, alpha_s),
    ]))
    ax3.plot(sym_x[:, 0], sym_x[:, 1], color=C_SYM, ls="-.", lw=1.25, alpha=0.85, zorder=7)
    sym_y = proj.proj(arch_pt(th, 0.5 * W_s, R_out_s, R_in_s, alpha_s))
    ax3.plot(sym_y[:, 0], sym_y[:, 1], color=C_SYM, ls="-.", lw=1.2, alpha=0.85, zorder=7)

    # Pinned inner-radius hinge lines (theta = +/- alpha/2, r = R_in, y in [0, W])
    for sign, lbl_side in [(-1.0, "left"), (+1.0, "right")]:
        h0 = arch_pt(sign * 0.5 * alpha_s, 0.0, R_in_s, R_in_s, alpha_s)
        h1 = arch_pt(sign * 0.5 * alpha_s, W_s, R_in_s, R_in_s, alpha_s)
        ph0, ph1 = proj.proj(h0), proj.proj(h1)
        ax3.plot([ph0[0], ph1[0]], [ph0[1], ph1[1]], color=C_HINGE, lw=4.0, solid_capstyle="round", zorder=10)
        for yf in (0.0, 0.5 * W_s, W_s):
            pm = proj.proj(arch_pt(sign * 0.5 * alpha_s, yf, R_in_s, R_in_s, alpha_s))
            draw_pin_2d(ax3, pm[0], pm[1], w=1.75, h=1.45, zorder=11 if yf == 0.0 else 9)

    # Crown load strip (highlighted red patch + array of downward arrows)
    th_pad = np.deg2rad(1.6)
    pad_pts = np.array([
        arch_pt(-th_pad, 0.0, R_out_s, R_in_s, alpha_s),
        arch_pt(+th_pad, 0.0, R_out_s, R_in_s, alpha_s),
        arch_pt(+th_pad, W_s, R_out_s, R_in_s, alpha_s),
        arch_pt(-th_pad, W_s, R_out_s, R_in_s, alpha_s),
    ])
    ax3.add_patch(Polygon(
        proj.proj(pad_pts), closed=True, facecolor=C_LOAD, edgecolor=C_LOAD, lw=1.2, alpha=0.32, zorder=8,
    ))
    arrow_dz = 4.6
    ys_l = np.linspace(0.4, W_s - 0.4, 5)
    for yl in ys_l:
        p_head = proj.proj(arch_pt(0.0, yl, R_out_s, R_in_s, alpha_s) + np.array([0, 0, 0.12]))
        p_tail = proj.proj(arch_pt(0.0, yl, R_out_s, R_in_s, alpha_s) + np.array([0, 0, arrow_dz]))
        ax3.add_patch(FancyArrowPatch(
            tuple(p_tail), tuple(p_head),
            arrowstyle="-|>", mutation_scale=10.0, lw=1.5, color=C_LOAD, zorder=12,
            shrinkA=0, shrinkB=0,
        ))
    # Connecting bar across top of load arrows
    pt_bar0 = proj.proj(arch_pt(0.0, ys_l[0], R_out_s, R_in_s, alpha_s) + np.array([0, 0, arrow_dz]))
    pt_bar1 = proj.proj(arch_pt(0.0, ys_l[-1], R_out_s, R_in_s, alpha_s) + np.array([0, 0, arrow_dz]))
    ax3.plot([pt_bar0[0], pt_bar1[0]], [pt_bar0[1], pt_bar1[1]], color=C_LOAD, lw=2.0, zorder=12)

    p_load_lbl = proj.proj(arch_pt(0.0, 0.5 * W_s, R_out_s, R_in_s, alpha_s) + np.array([0, 0, arrow_dz + 1.0]))
    ax3.text(
        p_load_lbl[0] + 2.4, p_load_lbl[1] + 0.4,
        r"Uniform crown load $P_z = -100\ \mathrm{MN}$" + "\n" + r"(85 nodes across full width $W = 4\ \mathrm{m}$)",
        ha="center", va="bottom", fontsize=9.2, color=C_LOAD, fontweight="bold", zorder=14,
    )

    # Clean non-overlapping callouts on 3D view
    p_hr_mid = proj.proj(arch_pt(0.5 * alpha_s, 0.5 * W_s, R_in_s, R_in_s, alpha_s))
    ax3.annotate(
        "Pinned hinge line\n" + r"$u_x = u_y = u_z = 0$" + "\n" + r"($\theta = +15^\circ,\,r = R_{\mathrm{in}}$)",
        xy=(p_hr_mid[0] + 0.4, p_hr_mid[1] - 0.8),
        xytext=(p_hr_mid[0] - 0.3, p_hr_mid[1] - 6.8),
        ha="center", va="top", fontsize=8.3, color=C_HINGE, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=C_HINGE, lw=1.15, connectionstyle="arc3,rad=0.12"),
        bbox=dict(facecolor="white", edgecolor=C_CARD_EDGE, boxstyle="round,pad=0.25"),
        zorder=14,
    )

    p_hl_mid = proj.proj(arch_pt(-0.5 * alpha_s, 0.0, R_in_s, R_in_s, alpha_s))
    ax3.annotate(
        "Pinned hinge line\n" + r"($\theta = -15^\circ,\,r = R_{\mathrm{in}}$)",
        xy=(p_hl_mid[0] + 0.2, p_hl_mid[1] - 1.1),
        xytext=(p_hl_mid[0] + 5.2, p_hl_mid[1] - 6.8),
        ha="center", va="top", fontsize=8.3, color=C_HINGE, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=C_HINGE, lw=1.15, connectionstyle="arc3,rad=-0.18"),
        bbox=dict(facecolor="white", edgecolor=C_CARD_EDGE, boxstyle="round,pad=0.25"),
        zorder=14,
    )

    # Width W dimension along right end cap
    pw0 = proj.proj(arch_pt(0.5 * alpha_s, 0.0, R_out_s, R_in_s, alpha_s) + np.array([1.2, 0.0, 0.8]))
    pw1 = proj.proj(arch_pt(0.5 * alpha_s, W_s, R_out_s, R_in_s, alpha_s) + np.array([1.2, 0.0, 0.8]))
    ax3.add_patch(FancyArrowPatch(tuple(pw0), tuple(pw1), arrowstyle="<|-|>", mutation_scale=9, lw=1.2, color=C_DIM, zorder=12))
    pmid_w = 0.5 * (pw0 + pw1)
    ax3.text(pmid_w[0] + 1.1, pmid_w[1] + 1.0, r"$W = 4\ \mathrm{m}$",
             ha="left", va="bottom", fontsize=9.0, color=C_TEXT, fontweight="bold",
             bbox=dict(facecolor="white", edgecolor="none", pad=1.2), zorder=13)

    # Radial depth H dimension cleanly on open front face at theta = +8 deg
    th_h = np.deg2rad(8.0)
    ph_in = proj.proj(arch_pt(th_h, 0.0, R_in_s, R_in_s, alpha_s))
    ph_out = proj.proj(arch_pt(th_h, 0.0, R_out_s, R_in_s, alpha_s))
    ax3.add_patch(FancyArrowPatch(tuple(ph_in), tuple(ph_out), arrowstyle="<|-|>", mutation_scale=9, lw=1.25, color=C_DIM, zorder=12))
    ax3.text(0.5 * (ph_in[0] + ph_out[0]) - 0.8, 0.5 * (ph_in[1] + ph_out[1]) - 0.3,
             r"$H = 4\ \mathrm{m}$", ha="right", va="center", fontsize=8.8, color=C_TEXT, fontweight="bold",
             bbox=dict(facecolor=C_DOMAIN_FACE_FRONT, edgecolor="none", pad=1.2), zorder=13)

    # Symmetry label
    p_sym = proj.proj(arch_pt(-np.deg2rad(11.0), 0.5 * W_s, R_out_s, R_in_s, alpha_s))
    ax3.annotate(
        "Bilateral symmetry\n" + r"($X=0$, $Y=W/2$)",
        xy=(p_sym[0], p_sym[1]),
        xytext=(p_sym[0] - 4.4, p_sym[1] + 4.4),
        ha="center", va="bottom", fontsize=8.2, color=C_SYM, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=C_SYM, lw=1.05, connectionstyle="arc3,rad=0.14"),
        bbox=dict(facecolor="white", edgecolor=C_CARD_EDGE, boxstyle="round,pad=0.24"),
        zorder=14,
    )

    # 3D Coordinate Triad (X, Y, Z) well separated at bottom-left
    orig_3d = np.array([-18.8, -1.5, -5.2])
    p_o = proj.proj(orig_3d)
    alen = 4.0
    for vec, lbl, dxy in [
        (np.array([alen, 0, 0]), r"$X$", (0.9, -0.5)),
        (np.array([0, alen, 0]), r"$Y$", (0.8, 0.6)),
        (np.array([0, 0, alen]), r"$Z$", (0.0, 1.0)),
    ]:
        p_e = proj.proj(orig_3d + vec)
        ax3.add_patch(FancyArrowPatch(tuple(p_o), tuple(p_e), arrowstyle="-|>", mutation_scale=9, lw=1.4, color=C_TEXT, zorder=14))
        ax3.text(p_e[0] + dxy[0], p_e[1] + dxy[1], lbl, ha="center", va="center", fontsize=9.5, color=C_TEXT, fontweight="bold", zorder=14)

    ax3.set_xlim(-20.8, 22.0)
    ax3.set_ylim(-10.8, 16.5)

    # =========================================================================
    # TOP-RIGHT: Front Elevation (X-Z Plane) — Exact Geometry
    # =========================================================================
    ax_xz = fig.add_subplot(gs[0, 1])
    ax_xz.set_aspect("equal")
    ax_xz.axis("off")
    ax_xz.set_title("Front Elevation (X–Z Plane, Exact Proportions)",
                    fontsize=10.2, fontweight="bold", color=C_HEADER, pad=4)

    R_in, R_out = 100.0, 104.0
    alpha = np.deg2rad(30.0)
    z_off = R_in * np.cos(0.5 * alpha)
    th_e = np.linspace(-0.5 * alpha, 0.5 * alpha, 160)
    x_in, z_in = R_in * np.sin(th_e), R_in * np.cos(th_e) - z_off
    x_out, z_out = R_out * np.sin(th_e), R_out * np.cos(th_e) - z_off

    arch_2d = np.vstack([np.column_stack([x_in, z_in]), np.column_stack([x_out[::-1], z_out[::-1]])])
    ax_xz.add_patch(Polygon(arch_2d, closed=True, facecolor=C_DOMAIN_FACE_FRONT, edgecolor=C_DOMAIN_EDGE, lw=1.7, zorder=3))

    # Symmetry centerline X = 0
    ax_xz.plot([0, 0], [-4.5, 11.5], color=C_SYM, ls="-.", lw=1.1, alpha=0.85, zorder=2)

    # Radial dashed guide rays pointing toward center of curvature (shortened cleanly)
    for sign in (-1.0, +1.0):
        th_end = sign * 0.5 * alpha
        xs_ray = [R_in * np.sin(th_end), 78.0 * np.sin(th_end)]
        zs_ray = [R_in * np.cos(th_end) - z_off, 78.0 * np.cos(th_end) - z_off]
        ax_xz.plot(xs_ray, zs_ray, color=C_DIM, ls=":", lw=1.0, alpha=0.7, zorder=1)

    # Pinned supports at inner-radius corners (z = 0)
    x_pin = R_in * np.sin(0.5 * alpha)
    draw_pin_2d(ax_xz, -x_pin, 0.0, w=3.2, h=2.7, zorder=8)
    draw_pin_2d(ax_xz, +x_pin, 0.0, w=3.2, h=2.7, zorder=8)

    # Crown downward load arrow at (0, 7.41)
    z_top_crown = R_out - z_off
    ax_xz.add_patch(FancyArrowPatch(
        (0.0, z_top_crown + 5.8), (0.0, z_top_crown + 0.15),
        arrowstyle="-|>", mutation_scale=13, lw=2.3, color=C_LOAD, zorder=10,
        shrinkA=0, shrinkB=0,
    ))
    ax_xz.text(1.4, z_top_crown + 3.4, r"$P_z = -100\ \mathrm{MN}$",
               ha="left", va="center", fontsize=9.4, color=C_LOAD, fontweight="bold", zorder=11)

    # Chord span dimension L_in = 51.76 m
    y_dim = -6.2
    ax_xz.plot([-x_pin, -x_pin], [-3.8, y_dim - 0.8], color=C_DIM, lw=0.8, zorder=2)
    ax_xz.plot([+x_pin, +x_pin], [-3.8, y_dim - 0.8], color=C_DIM, lw=0.8, zorder=2)
    ax_xz.add_patch(FancyArrowPatch((-x_pin, y_dim), (+x_pin, y_dim), arrowstyle="<|-|>", mutation_scale=9, lw=1.15, color=C_DIM, zorder=8))
    ax_xz.text(0.0, y_dim - 0.3, r"Inner span $L_{\mathrm{in}} = 2R_{\mathrm{in}}\sin 15^\circ = 51.76\ \mathrm{m}$",
               ha="center", va="top", fontsize=8.4, color=C_TEXT, fontweight="bold",
               bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=10)

    # Rise dimension z_max = 7.41 m on right
    x_rdim = 30.2
    ax_xz.plot([+x_pin + 1.2, x_rdim + 0.8], [0.0, 0.0], color=C_DIM, lw=0.75, ls=":", zorder=2)
    ax_xz.plot([0.0, x_rdim + 0.8], [z_top_crown, z_top_crown], color=C_DIM, lw=0.75, ls=":", zorder=2)
    ax_xz.add_patch(FancyArrowPatch((x_rdim, 0.0), (x_rdim, z_top_crown), arrowstyle="<|-|>", mutation_scale=8.5, lw=1.1, color=C_DIM, zorder=8))
    ax_xz.text(x_rdim + 1.0, 0.5 * z_top_crown, r"$7.41\ \mathrm{m}$",
               ha="left", va="center", fontsize=8.3, color=C_TEXT, fontweight="bold", zorder=10)

    # Radii & angle callouts cleanly placed
    ax_xz.text(-16.5, 9.6, r"$R_{\mathrm{out}} = 104\ \mathrm{m}$" + "\n" + r"$R_{\mathrm{in}} = 100\ \mathrm{m}$ ($H = 4\ \mathrm{m}$)",
               ha="center", va="center", fontsize=8.4, color=C_DOMAIN_EDGE, fontweight="bold",
               bbox=dict(facecolor="white", edgecolor=C_CARD_EDGE, boxstyle="round,pad=0.25"), zorder=10)
    ax_xz.annotate(
        "", xy=(-11.5, R_out * np.cos(np.deg2rad(6.5)) - z_off), xytext=(-14.5, 7.6),
        arrowprops=dict(arrowstyle="-|>", color=C_DOMAIN_EDGE, lw=1.0), zorder=9,
    )
    ax_xz.text(0.0, -2.5, r"Span angle $\alpha = 30^\circ$ ($\theta \in [-15^\circ,\,+15^\circ]$)",
               ha="center", va="center", fontsize=8.3, color=C_SUBTEXT, fontweight="bold",
               bbox=dict(facecolor="white", edgecolor="none", pad=1.2), zorder=9)

    ax_xz.set_xlim(-31.5, 37.5)
    ax_xz.set_ylim(-10.8, 16.5)

    # =========================================================================
    # BOTTOM-LEFT: Top Plan View (X-Y Plane) + Quarter-Span Context
    # =========================================================================
    ax_xy = fig.add_subplot(gs[1, 0])
    ax_xy.set_aspect("equal")
    ax_xy.axis("off")
    ax_xy.set_title("Top Plan View (X–Y Plane) — Pinned Hinge Lines, Crown Load Strip & Symmetry",
                    fontsize=10.0, fontweight="bold", color=C_HEADER, pad=6)

    # Use slightly expanded Y visual scale (2.2x) for crystal-clear top plan readability, clearly annotated
    y_scale = 2.2
    x_out_max = R_out * np.sin(0.5 * alpha)  # 26.917 m
    x_in_max = R_in * np.sin(0.5 * alpha)    # 25.882 m
    W_real = 4.0
    W_vis = W_real * y_scale

    # Outer footprint rectangle [-x_out_max, +x_out_max] x [0, W_vis]
    ax_xy.add_patch(Rectangle(
        (-x_out_max, 0.0), 2.0 * x_out_max, W_vis,
        facecolor=C_DOMAIN_FACE_TOP, edgecolor=C_DOMAIN_EDGE, lw=1.8, zorder=2,
    ))
    # Inner hinge projection lines at x = +/- x_in_max
    for sx in (-x_in_max, +x_in_max):
        ax_xy.plot([sx, sx], [0.0, W_vis], color=C_HINGE, lw=3.8, solid_capstyle="butt", zorder=5)
        for ydot in np.linspace(0.7, W_vis - 0.7, 5):
            ax_xy.plot(sx, ydot, "o", color="white", markeredgecolor=C_HINGE, ms=4.5, mew=1.4, zorder=6)

    # Bilateral symmetry axes X=0 and Y=W/2
    ax_xy.plot([0.0, 0.0], [-1.8, W_vis + 1.8], color=C_SYM, ls="-.", lw=1.2, alpha=0.85, zorder=4)
    ax_xy.plot([-x_out_max - 2.0, x_out_max + 2.0], [0.5 * W_vis, 0.5 * W_vis], color=C_SYM, ls="-.", lw=1.2, alpha=0.85, zorder=4)

    # Crown load strip (5 x 17 = 85 nodes across full width, dx ~ 0.91 m)
    pad_hw = 1.1  # slight visual pad width for readability
    ax_xy.add_patch(Rectangle(
        (-pad_hw, 0.0), 2.0 * pad_hw, W_vis,
        facecolor=C_LOAD, edgecolor=C_LOAD, alpha=0.28, lw=1.3, zorder=5,
    ))
    for yx in np.linspace(0.8, W_vis - 0.8, 7):
        ax_xy.plot(0.0, yx, "x", color=C_LOAD, ms=5.0, mew=1.5, zorder=6)

    # Labels and dimensions
    ax_xy.annotate(
        "Crown load strip (85 nodes)\n" + r"$P_z = -100\ \mathrm{MN}$ ($\Delta s \approx 0.91\ \mathrm{m}$)",
        xy=(pad_hw + 0.2, 0.72 * W_vis), xytext=(11.5, W_vis + 4.4),
        ha="center", va="center", fontsize=8.4, color=C_LOAD, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=C_LOAD, lw=1.1, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(facecolor="white", edgecolor=C_CARD_EDGE, boxstyle="round,pad=0.25"), zorder=9,
    )
    ax_xy.annotate(
        "Left pinned hinge line\n" + r"$u_x=u_y=u_z=0$ (17 nodes)",
        xy=(-x_in_max, 0.85 * W_vis), xytext=(-14.5, W_vis + 4.4),
        ha="center", va="center", fontsize=8.2, color=C_HINGE, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=C_HINGE, lw=1.1, connectionstyle="arc3,rad=0.14"),
        bbox=dict(facecolor="white", edgecolor=C_CARD_EDGE, boxstyle="round,pad=0.25"), zorder=9,
    )
    ax_xy.text(-13.5, 0.5 * W_vis + 0.55, r"Symmetry plane $Y = W/2 = 2\ \mathrm{m}$",
               ha="center", va="bottom", fontsize=7.9, color=C_SYM, fontweight="bold",
               bbox=dict(facecolor=C_DOMAIN_FACE_TOP, edgecolor="none", pad=1.0), zorder=7)
    ax_xy.text(14.5, 0.22 * W_vis, r"240 $\times$ 16 $\times$ 24 curved H8 mesh" + "\n(92,160 elems, 307,275 DOFs)",
               ha="center", va="center", fontsize=8.0, color=C_DOMAIN_EDGE, fontweight="bold",
               bbox=dict(facecolor="white", edgecolor=C_CARD_EDGE, alpha=0.88, boxstyle="round,pad=0.22"), zorder=7)

    # Outer span & width dimensions
    ax_xy.add_patch(FancyArrowPatch((-x_out_max, -2.5), (+x_out_max, -2.5), arrowstyle="<|-|>", mutation_scale=9, lw=1.15, color=C_DIM, zorder=8))
    ax_xy.plot([-x_out_max, -x_out_max], [-0.3, -3.2], color=C_DIM, lw=0.8)
    ax_xy.plot([+x_out_max, +x_out_max], [-0.3, -3.2], color=C_DIM, lw=0.8)
    ax_xy.text(0.0, -3.2, r"Outer span $L_{\mathrm{out}} = 2R_{\mathrm{out}}\sin 15^\circ = 53.83\ \mathrm{m}$  ($X$)",
               ha="center", va="top", fontsize=8.5, color=C_TEXT, fontweight="bold")

    ax_xy.add_patch(FancyArrowPatch((x_out_max + 2.5, 0.0), (x_out_max + 2.5, W_vis), arrowstyle="<|-|>", mutation_scale=9, lw=1.15, color=C_DIM, zorder=8))
    ax_xy.plot([x_out_max + 0.3, x_out_max + 3.2], [0.0, 0.0], color=C_DIM, lw=0.8)
    ax_xy.plot([x_out_max + 0.3, x_out_max + 3.2], [W_vis, W_vis], color=C_DIM, lw=0.8)
    ax_xy.text(x_out_max + 3.6, 0.5 * W_vis, r"$W = 4\ \mathrm{m}$" + "\n" + r"($Y$)",
               ha="left", va="center", fontsize=8.5, color=C_TEXT, fontweight="bold")

    ax_xy.text(-x_out_max, -5.8, "(Note: Y-width expanded 2.2× in plan view for clarity)",
               ha="left", va="top", fontsize=7.6, color=C_SUBTEXT, style="italic")

    ax_xy.set_xlim(-30.5, 36.5)
    ax_xy.set_ylim(-7.5, W_vis + 8.5)

    # =========================================================================
    # BOTTOM-RIGHT: Unified Parameter & 3D Multi-Source UQ Specification Card
    # =========================================================================
    ax_info = fig.add_subplot(gs[1, 1])
    ax_info.set_xlim(0, 1)
    ax_info.set_ylim(0, 1)
    ax_info.axis("off")

    card = FancyBboxPatch(
        (0.01, 0.01), 0.98, 0.98,
        boxstyle="round,pad=0.01,rounding_size=0.025",
        facecolor=C_CARD_BG, edgecolor=C_CARD_EDGE, lw=1.3, zorder=1,
    )
    ax_info.add_patch(card)
    header = FancyBboxPatch(
        (0.01, 0.875), 0.98, 0.115,
        boxstyle="round,pad=0.01,rounding_size=0.025",
        facecolor=C_HEADER, edgecolor=C_HEADER, lw=1.0, zorder=2,
    )
    ax_info.add_patch(header)
    ax_info.add_patch(Rectangle((0.0, 0.865), 1.0, 0.035, facecolor=C_HEADER, edgecolor="none", zorder=2))
    ax_info.text(0.5, 0.93, "3D Shallow Arch Parameters & Multi-Source UQ",
                 ha="center", va="center", color="white", fontsize=10.4, fontweight="bold", zorder=3)

    # Legend strip
    y = 0.822
    ax_info.add_patch(Rectangle((0.035, y - 0.024), 0.044, 0.038, facecolor=C_DOMAIN_FACE_FRONT, edgecolor=C_DOMAIN_EDGE, lw=1.1))
    ax_info.text(0.09, y - 0.005, "Curved H8 domain", fontsize=8.0, color=C_TEXT, va="center")
    ax_info.plot([0.33, 0.375], [y - 0.005, y - 0.005], color=C_HINGE, lw=3.2)
    ax_info.text(0.39, y - 0.005, "Pinned hinge", fontsize=8.0, color=C_TEXT, va="center")
    ax_info.add_patch(FancyArrowPatch((0.585, y - 0.005), (0.635, y - 0.005), arrowstyle="-|>", mutation_scale=8, lw=1.6, color=C_LOAD))
    ax_info.text(0.645, y - 0.005, "Load", fontsize=8.0, color=C_TEXT, va="center")
    ax_info.plot([0.745, 0.79], [y - 0.005, y - 0.005], color=C_SYM, ls="-.", lw=1.3)
    ax_info.text(0.80, y - 0.005, "Symmetry", fontsize=8.0, color=C_TEXT, va="center")

    ax_info.plot([0.03, 0.97], [0.758, 0.758], color=C_CARD_EDGE, lw=0.9)

    sections = [
        ("GEOMETRY, MATERIAL & DISCRETIZATION", [
            r"Annular sector: $R_{\mathrm{in}} = 100\ \mathrm{m}$, $R_{\mathrm{out}} = 104\ \mathrm{m}$ ($H = 4\ \mathrm{m}$), $\alpha = 30^\circ$, $W = 4\ \mathrm{m}$",
            r"3D Neo-Hookean: $E_0 = 200\ \mathrm{GPa}$, $\nu = 0.3$, matched volume fraction $V_f = 0.11$",
            r"Mesh: $240 \times 16 \times 24$ curved H8 (92,160 elems, 307,275 DOFs), $r_{\min} = 0.55\ \mathrm{m}$",
        ]),
        ("3D LOADING, SUPPORTS & OPTIMIZATION", [
            r"Crown load: $P_z = -100\ \mathrm{MN}$ over 85 outer-crown nodes ($f_z = -1.1765\ \mathrm{MN/node}$)",
            r"Bilateral $X$–$Y$ symmetry (type 12); SIMP $p_E: 1 \to 4$, Heaviside $\beta: 1 \to 5$",
        ]),
        ("3D MULTI-SOURCE UNCERTAINTIES (ROBUST MODE, m = 16)", [
            r"Load UQ (3): $\boldsymbol{\mu}_F = (0,0,-1.1765)\ \mathrm{MN}$, $\boldsymbol{\sigma}_F = (0.2941,0.2941,0.0588)\ \mathrm{MN}$",
            r"Material UQ (8 KL): $E_0(\mathbf{x}) \sim \mathrm{Lognormal}(200\ \mathrm{GPa},(70\ \mathrm{GPa})^2)$, $l_c=(17.45,2.5,1.5)\ \mathrm{m}$",
            r"Geometric UQ (5 KL): $\bar{\eta}(\mathbf{x}) \sim \mathrm{Uniform}[0.3,0.7]$, $l_c=(17.45,4.0,2.0)\ \mathrm{m}$; $\alpha = 2.0$",
        ]),
    ]

    y = 0.728
    for sec_title, lines in sections:
        ax_info.text(0.035, y, sec_title, fontsize=8.0, fontweight="bold", color=C_HEADER, va="top")
        y -= 0.047
        for ln in lines:
            ax_info.text(0.048, y, f"•  {ln}", fontsize=7.85, color=C_TEXT, va="top")
            y -= 0.062
        y -= 0.018

    out = OUT_DIR / "shallow_arch_3d_setup.png"
    fig.savefig(out, dpi=240, facecolor="white")
    plt.close(fig)
    return out


if __name__ == "__main__":
    p = generate_3d_shallow_arch_setup()
    print(f"Generated 3D shallow arch setup figure: {p}")
