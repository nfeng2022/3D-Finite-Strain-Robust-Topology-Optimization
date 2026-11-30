"""Generate publication-grade 3D design problem setup schematic for README.md.

Creates:
  docs/figures/pinned_column_3d_setup.png

Multi-panel engineering figure showing:
  - Left: 3D isometric schematic of the 1200 x 1200 x 3600 mm design box,
    solid non-design 240 x 240 x 120 mm top and bottom end caps, distributed
    compressive load Pz = -8,500 N over the top-center pad, top roller, bottom
    pin + anti-twist restraints, symmetry axis, and (X, Y, Z) triad.
  - Top-Right: Top Face Plan View (z = 3600 mm) showing the 240 x 240 mm load
    pad, center roller (ux = uy = 0), and D4h cross-sectional symmetry planes.
  - Mid-Right: Bottom Face Plan View (z = 0 mm) showing the bottom center pin
    (ux = uy = uz = 0) and symmetric anti-twist edge restraints (ux=0 / uy=0
    at 600 +/- 120 mm, zero bending moment resistance).
  - Bottom-Right: Engineering Parameter & 3D Material UQ Specification Card.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

# =============================================================================
# Unified Publication Color Palette & Typography
# =============================================================================
C_DOMAIN_FACE_TOP = "#E8F1FA"
C_DOMAIN_FACE_LEFT = "#D6E5F4"
C_DOMAIN_FACE_RIGHT = "#C5DAF0"
C_DOMAIN_EDGE = "#1E3A5F"
C_DOMAIN_BACK_EDGE = "#64748B"

C_SOLID_TOP = "#6B7280"
C_SOLID_LEFT = "#4B5563"
C_SOLID_RIGHT = "#374151"
C_SOLID_EDGE = "#111827"

C_LOAD = "#C81E1E"
C_SUPPORT = "#1F2937"
C_SUPPORT_FILL = "#E5E7EB"
C_ANTI_TWIST = "#0F766E"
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


# =============================================================================
# Clean Orthographic 3D Projection Helper
# =============================================================================

class IsoProjector:
    """Orthographic 3D -> 2D projector with adjustable azimuth and elevation."""

    def __init__(self, azim_deg: float = -34.0, elev_deg: float = 18.0) -> None:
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


def box_vertices(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> np.ndarray:
    return np.array([
        [x0, y0, z0],  # 0
        [x1, y0, z0],  # 1
        [x1, y1, z0],  # 2
        [x0, y1, z0],  # 3
        [x0, y0, z1],  # 4
        [x1, y0, z1],  # 5
        [x1, y1, z1],  # 6
        [x0, y1, z1],  # 7
    ], dtype=float)


def draw_3d_solid_box(
    ax: plt.Axes,
    proj: IsoProjector,
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float,
    face_colors: tuple[str, str, str],
    edge_color: str = C_SOLID_EDGE,
    alpha: float = 1.0,
    lw: float = 1.2,
    zorder: int = 5,
) -> None:
    """Draw a 3D axis-aligned cuboid with correct visible front faces."""
    v = box_vertices(x0, x1, y0, y1, z0, z1)
    faces = [
        ([4, 5, 6, 7], np.array([0.0, 0.0, 1.0]), 0),
        ([0, 3, 2, 1], np.array([0.0, 0.0, -1.0]), 0),
        ([1, 2, 6, 5], np.array([1.0, 0.0, 0.0]), 1),
        ([0, 4, 7, 3], np.array([-1.0, 0.0, 0.0]), 1),
        ([2, 3, 7, 6], np.array([0.0, 1.0, 0.0]), 2),
        ([0, 1, 5, 4], np.array([0.0, -1.0, 0.0]), 2),
    ]
    for idxs, nrm, cidx in faces:
        if float(nrm @ proj.w_vec) > 0.0:
            poly2d = proj.proj(v[idxs])
            ax.add_patch(Polygon(
                poly2d, closed=True, facecolor=face_colors[cidx],
                edgecolor=edge_color, lw=lw, alpha=alpha, zorder=zorder,
            ))


def draw_3d_dim(
    ax: plt.Axes,
    proj: IsoProjector,
    p0: np.ndarray,
    p1: np.ndarray,
    ext_dir: np.ndarray,
    offset: float,
    label: str,
    text_shift: tuple[float, float] = (0.0, 0.0),
    fontsize: float = 9.8,
    rot: float = 0.0,
) -> None:
    """Draw a 3D projected engineering dimension line with extension ticks."""
    d_unit = ext_dir / np.linalg.norm(ext_dir)
    q0 = p0 + d_unit * offset
    q1 = p1 + d_unit * offset
    e0a, e0b = p0 + d_unit * (0.12 * offset), p0 + d_unit * (1.12 * offset)
    e1a, e1b = p1 + d_unit * (0.12 * offset), p1 + d_unit * (1.12 * offset)

    for a, b in ((e0a, e0b), (e1a, e1b)):
        pa, pb = proj.proj(a), proj.proj(b)
        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color=C_DIM, lw=0.85, zorder=3)

    pq0, pq1 = proj.proj(q0), proj.proj(q1)
    ax.add_patch(FancyArrowPatch(
        tuple(pq0), tuple(pq1),
        arrowstyle="<|-|>", mutation_scale=10, lw=1.15, color=C_DIM, zorder=8,
    ))
    mid = 0.5 * (pq0 + pq1)
    ax.text(
        mid[0] + text_shift[0], mid[1] + text_shift[1], label,
        ha="center", va="center", rotation=rot, fontsize=fontsize, color=C_TEXT, fontweight="bold",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.8), zorder=12,
    )


def draw_pin_2d(ax: plt.Axes, cx: float, cy: float, w: float, h: float, zorder: int = 12) -> None:
    tri = Polygon(
        [[cx, cy], [cx - 0.5 * w, cy - h], [cx + 0.5 * w, cy - h]],
        closed=True, facecolor=C_SUPPORT_FILL, edgecolor=C_SUPPORT, lw=1.6, zorder=zorder,
    )
    ax.add_patch(tri)
    ax.add_patch(Circle((cx, cy), 0.16 * h, facecolor="white", edgecolor=C_SUPPORT, lw=1.5, zorder=zorder + 1))
    gx0, gx1 = cx - 0.75 * w, cx + 0.75 * w
    gy = cy - h
    ax.plot([gx0, gx1], [gy, gy], color=C_SUPPORT, lw=1.9, zorder=zorder)
    hh = 0.42 * h
    for t in np.linspace(0.08, 0.94, 7):
        px = gx0 + t * (gx1 - gx0)
        ax.plot([px, px - 0.55 * hh], [gy, gy - hh], color=C_SUPPORT, lw=1.0, zorder=zorder - 1)


def generate_3d_pinned_column() -> Path:
    fig = plt.figure(figsize=(13.8, 8.4), dpi=240, facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.18, 1.06], wspace=0.04, left=0.02, right=0.98, top=0.91, bottom=0.04)
    fig.suptitle(
        "3D Pinned Column — Design Problem Setup (1200 × 1200 × 3600 mm, 3D Material UQ)",
        fontsize=14.0, fontweight="bold", color=C_TEXT, y=0.965,
    )

    # =========================================================================
    # LEFT PANEL: 3D Isometric Engineering Schematic
    # =========================================================================
    ax3 = fig.add_subplot(gs[0, 0])
    ax3.set_aspect("equal")
    ax3.axis("off")

    proj = IsoProjector(azim_deg=-34.0, elev_deg=18.0)

    Lx, Ly, Lz = 1200.0, 1200.0, 3600.0
    p0_solid, p1_solid = 480.0, 720.0
    h_solid = 120.0

    # 1. Back faces of design box (dashed hidden edges + light fill)
    v_dom = box_vertices(0, Lx, 0, Ly, 0, Lz)
    back_faces = [
        ([0, 3, 2, 1], C_DOMAIN_FACE_TOP),
        ([0, 4, 7, 3], C_DOMAIN_FACE_LEFT),
        ([2, 3, 7, 6], C_DOMAIN_FACE_RIGHT),
    ]
    for idxs, fc in back_faces:
        ax3.add_patch(Polygon(
            proj.proj(v_dom[idxs]), closed=True, facecolor=fc,
            edgecolor=C_DOMAIN_BACK_EDGE, lw=0.85, ls="--", alpha=0.32, zorder=1,
        ))

    # Vertical centerline Z-axis inside translucent box
    c_bot = proj.proj(np.array([600.0, 600.0, -80.0]))
    c_top = proj.proj(np.array([600.0, 600.0, Lz + 120.0]))
    ax3.plot([c_bot[0], c_top[0]], [c_bot[1], c_top[1]], color=C_SYM, ls="-.", lw=1.25, zorder=2)

    # Mid-height horizontal symmetry plane outline (z = 1800 mm)
    mid_ring = proj.proj(np.array([
        [0, 0, 1800], [Lx, 0, 1800], [Lx, Ly, 1800], [0, Ly, 1800], [0, 0, 1800]
    ], dtype=float))
    ax3.plot(mid_ring[:, 0], mid_ring[:, 1], color=C_SYM, ls=":", lw=1.0, alpha=0.7, zorder=3)

    # 2. Bottom solid non-design end cap (240 x 240 x 120 mm)
    draw_3d_solid_box(
        ax3, proj, p0_solid, p1_solid, p0_solid, p1_solid, 0.0, h_solid,
        face_colors=(C_SOLID_TOP, C_SOLID_LEFT, C_SOLID_RIGHT),
        edge_color=C_SOLID_EDGE, alpha=0.95, lw=1.1, zorder=5,
    )

    # 3. Top solid non-design end cap (240 x 240 x 120 mm)
    draw_3d_solid_box(
        ax3, proj, p0_solid, p1_solid, p0_solid, p1_solid, Lz - h_solid, Lz,
        face_colors=(C_SOLID_TOP, C_SOLID_LEFT, C_SOLID_RIGHT),
        edge_color=C_SOLID_EDGE, alpha=0.95, lw=1.1, zorder=7,
    )

    # 4. Translucent front faces of design box (+X, -Y, +Z)
    front_faces = [
        ([1, 2, 6, 5], C_DOMAIN_FACE_RIGHT, 0.30),
        ([0, 1, 5, 4], C_DOMAIN_FACE_LEFT, 0.28),
        ([4, 5, 6, 7], C_DOMAIN_FACE_TOP, 0.26),
    ]
    for idxs, fc, alp in front_faces:
        ax3.add_patch(Polygon(
            proj.proj(v_dom[idxs]), closed=True, facecolor=fc,
            edgecolor=C_DOMAIN_EDGE, lw=1.8, alpha=alp, zorder=6,
        ))
    front_edges = [(0, 1), (1, 2), (0, 4), (1, 5), (2, 6), (4, 5), (5, 6), (6, 7), (7, 4)]
    for i, j in front_edges:
        pi, pj = proj.proj(v_dom[i]), proj.proj(v_dom[j])
        ax3.plot([pi[0], pj[0]], [pi[1], pj[1]], color=C_DOMAIN_EDGE, lw=1.8, zorder=8)

    # Top face of top solid end cap above translucent top face
    top_pad_pts = proj.proj(np.array([
        [p0_solid, p0_solid, Lz], [p1_solid, p0_solid, Lz],
        [p1_solid, p1_solid, Lz], [p0_solid, p1_solid, Lz],
    ], dtype=float))
    ax3.add_patch(Polygon(
        top_pad_pts, closed=True, facecolor=C_SOLID_TOP, edgecolor=C_SOLID_EDGE, lw=1.3, alpha=0.92, zorder=9,
    ))

    # 5. Distributed compressive vertical load Pz = -8,500 N (3 x 3 arrow grid)
    arrow_dz = 440.0
    xs_load = np.linspace(p0_solid + 15.0, p1_solid - 15.0, 3)
    ys_load = np.linspace(p0_solid + 15.0, p1_solid - 15.0, 3)
    top_frame = proj.proj(np.array([
        [xs_load[0], ys_load[0], Lz + arrow_dz],
        [xs_load[-1], ys_load[0], Lz + arrow_dz],
        [xs_load[-1], ys_load[-1], Lz + arrow_dz],
        [xs_load[0], ys_load[-1], Lz + arrow_dz],
    ], dtype=float))
    ax3.add_patch(Polygon(
        top_frame, closed=True, facecolor=C_LOAD, edgecolor=C_LOAD, lw=1.4, alpha=0.14, zorder=10,
    ))
    ax3.plot(
        np.append(top_frame[:, 0], top_frame[0, 0]),
        np.append(top_frame[:, 1], top_frame[0, 1]),
        color=C_LOAD, lw=1.5, zorder=11,
    )
    for xl in xs_load:
        for yl in ys_load:
            p_tail = proj.proj(np.array([xl, yl, Lz + arrow_dz]))
            p_head = proj.proj(np.array([xl, yl, Lz + 10.0]))
            ax3.add_patch(FancyArrowPatch(
                tuple(p_tail), tuple(p_head),
                arrowstyle="-|>", mutation_scale=9.5, lw=1.35, color=C_LOAD, zorder=12,
                shrinkA=0, shrinkB=0,
            ))

    p_load_lbl = proj.proj(np.array([600.0, 600.0, Lz + arrow_dz + 90.0]))
    ax3.text(
        p_load_lbl[0], p_load_lbl[1] + 20.0,
        r"Uniform load $P_z = -8{,}500\ \mathrm{N}$" + "\n" + r"on $240 \times 240\ \mathrm{mm}$ top pad",
        ha="center", va="bottom", fontsize=10.0, color=C_LOAD, fontweight="bold", zorder=13,
    )

    # 6. Top center roller marker at (600, 600, 3600)
    p_top_ctr = proj.proj(np.array([600.0, 600.0, Lz]))
    ax3.plot(p_top_ctr[0], p_top_ctr[1], "o", color="white", markeredgecolor=C_SUPPORT, ms=6.0, mew=1.8, zorder=13)
    ax3.annotate(
        "Top center roller\n" + r"$u_x = u_y = 0$" + " ($u_z$ free)",
        xy=(p_top_ctr[0] + 15.0, p_top_ctr[1]),
        xytext=(p_top_ctr[0] + 540.0, p_top_ctr[1] + 210.0),
        ha="left", va="center", fontsize=8.8, color=C_SUPPORT, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=C_SUPPORT, lw=1.15, connectionstyle="arc3,rad=0.14"),
        bbox=dict(facecolor="white", edgecolor=C_CARD_EDGE, boxstyle="round,pad=0.28"),
        zorder=14,
    )

    # Callout for top solid end cap
    p_tcap = proj.proj(np.array([p0_solid, p0_solid, Lz - 0.5 * h_solid]))
    ax3.annotate(
        "Top solid end cap\n" + r"($240 \times 240 \times 120\ \mathrm{mm}$)",
        xy=(p_tcap[0], p_tcap[1]),
        xytext=(p_tcap[0] - 640.0, p_tcap[1] + 60.0),
        ha="right", va="center", fontsize=8.6, color=C_SOLID_EDGE, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=C_SOLID_EDGE, lw=1.15, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(facecolor="white", edgecolor=C_CARD_EDGE, boxstyle="round,pad=0.28"),
        zorder=14,
    )

    # 7. Bottom center pin symbol at (600, 600, 0) + 4 anti-twist edge markers
    p_bot_ctr = proj.proj(np.array([600.0, 600.0, 0.0]))
    draw_pin_2d(ax3, p_bot_ctr[0], p_bot_ctr[1], w=230.0, h=200.0, zorder=12)

    at_pts = np.array([
        [480.0, 600.0, 0.0],
        [720.0, 600.0, 0.0],
        [600.0, 480.0, 0.0],
        [600.0, 720.0, 0.0],
    ])
    for pt in at_pts:
        p2 = proj.proj(pt)
        ax3.plot(p2[0], p2[1], "s", color=C_ANTI_TWIST, markeredgecolor="white", ms=5.5, mew=0.9, zorder=13)

    # Place Bottom center pin callout cleanly BELOW the Ly dimension line (zero overlap!)
    ax3.annotate(
        "Bottom center pin\n" + r"$u_x = u_y = u_z = 0$" + "\n+ 4 anti-twist edge restraints",
        xy=(p_bot_ctr[0] + 10.0, p_bot_ctr[1] - 205.0),
        xytext=(p_bot_ctr[0] + 430.0, p_bot_ctr[1] - 580.0),
        ha="left", va="center", fontsize=8.6, color=C_SUPPORT, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=C_SUPPORT, lw=1.15, connectionstyle="arc3,rad=-0.16"),
        bbox=dict(facecolor="white", edgecolor=C_CARD_EDGE, boxstyle="round,pad=0.28"),
        zorder=14,
    )

    # Place Bottom solid end cap callout HIGH enough above the (X, Y, Z) triad (zero overlap!)
    p_bcap = proj.proj(np.array([p0_solid, p0_solid, 0.5 * h_solid]))
    ax3.annotate(
        "Bottom solid end cap\n" + r"($240 \times 240 \times 120\ \mathrm{mm}$)",
        xy=(p_bcap[0], p_bcap[1] + 25.0),
        xytext=(p_bcap[0] - 640.0, p_bcap[1] + 680.0),
        ha="right", va="center", fontsize=8.6, color=C_SOLID_EDGE, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=C_SOLID_EDGE, lw=1.15, connectionstyle="arc3,rad=0.18"),
        bbox=dict(facecolor="white", edgecolor=C_CARD_EDGE, boxstyle="round,pad=0.28"),
        zorder=14,
    )

    # Design domain label in middle of box
    p_mid = proj.proj(np.array([600.0, 600.0, 2040.0]))
    ax3.text(
        p_mid[0], p_mid[1],
        "3D Design Domain\n" + r"$1200 \times 1200 \times 3600\ \mathrm{mm}$" + "\n" + r"($D_{4h}$ symmetry, type 1234)",
        ha="center", va="center", fontsize=9.4, color=C_DOMAIN_EDGE, fontweight="bold",
        bbox=dict(facecolor="white", edgecolor=C_CARD_EDGE, alpha=0.92, boxstyle="round,pad=0.35"),
        zorder=11,
    )

    # 8. 3D Dimensions
    draw_3d_dim(
        ax3, proj,
        np.array([Lx, Ly, 0.0]), np.array([Lx, Ly, Lz]),
        ext_dir=np.array([0.4, 1.0, 0.0]), offset=320.0,
        label=r"$L_z = 3600\ \mathrm{mm}$", text_shift=(35.0, 0.0), fontsize=9.6, rot=90,
    )
    draw_3d_dim(
        ax3, proj,
        np.array([0.0, 0.0, 0.0]), np.array([Lx, 0.0, 0.0]),
        ext_dir=np.array([0.0, -1.0, 0.0]), offset=380.0,
        label=r"$L_x = 1200\ \mathrm{mm}$", text_shift=(-55.0, -55.0), fontsize=9.3, rot=0,
    )
    draw_3d_dim(
        ax3, proj,
        np.array([Lx, 0.0, 0.0]), np.array([Lx, Ly, 0.0]),
        ext_dir=np.array([1.0, 0.0, 0.0]), offset=320.0,
        label=r"$L_y = 1200\ \mathrm{mm}$", text_shift=(180.0, -45.0), fontsize=9.3, rot=0,
    )

    # 9. Clean 3D Coordinate Triad (X, Y, Z) well below Bottom solid end cap callout
    orig_3d = np.array([-760.0, -680.0, -480.0])
    p_o = proj.proj(orig_3d)
    axis_len = 380.0
    for vec, lbl, dxy in [
        (np.array([axis_len, 0, 0]), r"$X$", (14, -18)),
        (np.array([0, axis_len, 0]), r"$Y$", (20, 12)),
        (np.array([0, 0, axis_len]), r"$Z$", (0, 22)),
    ]:
        p_e = proj.proj(orig_3d + vec)
        ax3.add_patch(FancyArrowPatch(tuple(p_o), tuple(p_e), arrowstyle="-|>", mutation_scale=10, lw=1.5, color=C_TEXT, zorder=14))
        ax3.text(p_e[0] + dxy[0], p_e[1] + dxy[1], lbl, ha="center", va="center", fontsize=10.2, color=C_TEXT, fontweight="bold", zorder=14)

    ax3.set_xlim(-1480, 1980)
    ax3.set_ylim(-1120, 4440)

    # =========================================================================
    # RIGHT COLUMN: Top Face Plan View + Bottom Face Plan View + Parameter Card
    # =========================================================================
    gs_r = gs[0, 1].subgridspec(2, 1, height_ratios=[1.05, 1.02], hspace=0.07)
    gs_views = gs_r[0, 0].subgridspec(1, 2, wspace=0.14)

    # --- Top-Right Left: Top Face Plan View (z = 3600 mm) ---
    ax_top = fig.add_subplot(gs_views[0, 0])
    ax_top.set_aspect("equal")
    ax_top.axis("off")
    ax_top.set_title("Top Face View (z = 3600 mm)", fontsize=10.0, fontweight="bold", color=C_HEADER, pad=6)

    ax_top.add_patch(Rectangle((0, 0), 1200, 1200, facecolor=C_DOMAIN_FACE_TOP, edgecolor=C_DOMAIN_EDGE, lw=1.8, zorder=1))
    ax_top.plot([600, 600], [-60, 1260], color=C_SYM, ls="-.", lw=1.0, alpha=0.8, zorder=2)
    ax_top.plot([-60, 1260], [600, 600], color=C_SYM, ls="-.", lw=1.0, alpha=0.8, zorder=2)
    ax_top.plot([30, 1170], [30, 1170], color=C_SYM, ls=":", lw=0.9, alpha=0.65, zorder=2)
    ax_top.plot([30, 1170], [1170, 30], color=C_SYM, ls=":", lw=0.9, alpha=0.65, zorder=2)
    ax_top.add_patch(Rectangle((480, 480), 240, 240, facecolor=C_SOLID_RIGHT, edgecolor=C_SOLID_EDGE, hatch="////", lw=1.3, zorder=3))
    for lx_p in (520, 600, 680):
        for ly_p in (520, 600, 680):
            if lx_p == 600 and ly_p == 600:
                continue
            ax_top.plot(lx_p, ly_p, "x", color="#FCA5A5", ms=4.5, mew=1.4, zorder=5)
    ax_top.add_patch(Circle((600, 600), 38, facecolor="white", edgecolor=C_LOAD, lw=1.8, zorder=6))
    ax_top.plot(600, 600, "o", color=C_SUPPORT, ms=4.0, zorder=7)

    ax_top.annotate(
        "Center roller\n" + r"$u_x=u_y=0$",
        xy=(625, 625), xytext=(890, 1005),
        ha="center", va="center", fontsize=7.8, color=C_SUPPORT, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=C_SUPPORT, lw=1.0),
        bbox=dict(facecolor="white", edgecolor=C_CARD_EDGE, boxstyle="round,pad=0.22"), zorder=8,
    )
    ax_top.annotate(
        "Load pad\n" + r"$240\times 240$" + "\n" + r"$P_z=-8.5\,\mathrm{kN}$",
        xy=(480, 520), xytext=(235, 225),
        ha="center", va="center", fontsize=7.7, color=C_LOAD, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=C_LOAD, lw=1.0),
        bbox=dict(facecolor="white", edgecolor=C_CARD_EDGE, boxstyle="round,pad=0.22"), zorder=8,
    )
    ax_top.text(600, -130, r"$X$: $1200\ \mathrm{mm}$", ha="center", va="top", fontsize=8.4, color=C_TEXT, fontweight="bold")
    ax_top.text(-130, 600, r"$Y$: $1200\ \mathrm{mm}$", ha="right", va="center", rotation=90, fontsize=8.4, color=C_TEXT, fontweight="bold")
    ax_top.text(
        180, 1070, r"$D_{4h}$", fontsize=8.2, color=C_SYM, fontweight="bold", ha="center", va="center",
        bbox=dict(facecolor=C_DOMAIN_FACE_TOP, edgecolor="none", pad=1.5), zorder=5,
    )
    ax_top.set_xlim(-220, 1340)
    ax_top.set_ylim(-310, 1340)

    # --- Top-Right Right: Bottom Face Plan View (z = 0 mm) ---
    ax_bot = fig.add_subplot(gs_views[0, 1])
    ax_bot.set_aspect("equal")
    ax_bot.axis("off")
    ax_bot.set_title("Bottom Face View (z = 0 mm)", fontsize=10.0, fontweight="bold", color=C_HEADER, pad=6)

    ax_bot.add_patch(Rectangle((0, 0), 1200, 1200, facecolor=C_DOMAIN_FACE_TOP, edgecolor=C_DOMAIN_EDGE, lw=1.8, zorder=1))
    ax_bot.plot([600, 600], [-60, 1260], color=C_SYM, ls="-.", lw=1.0, alpha=0.8, zorder=2)
    ax_bot.plot([-60, 1260], [600, 600], color=C_SYM, ls="-.", lw=1.0, alpha=0.8, zorder=2)
    ax_bot.add_patch(Rectangle((480, 480), 240, 240, facecolor=C_SOLID_RIGHT, edgecolor=C_SOLID_EDGE, hatch="////", lw=1.3, zorder=3))

    ax_bot.add_patch(Circle((600, 600), 42, facecolor="white", edgecolor=C_SUPPORT, lw=2.0, zorder=6))
    ax_bot.plot(600, 600, "o", color=C_SUPPORT, ms=5.0, zorder=7)

    for px in (480, 720):
        ax_bot.plot(px, 600, "s", color=C_ANTI_TWIST, markeredgecolor="white", ms=7.0, mew=1.0, zorder=8)
    for py in (480, 720):
        ax_bot.plot(600, py, "s", color=C_ANTI_TWIST, markeredgecolor="white", ms=7.0, mew=1.0, zorder=8)

    ax_bot.annotate(
        "Center pin\n" + r"$u_x=u_y=u_z=0$",
        xy=(632, 568), xytext=(910, 215),
        ha="center", va="center", fontsize=7.8, color=C_SUPPORT, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=C_SUPPORT, lw=1.0),
        bbox=dict(facecolor="white", edgecolor=C_CARD_EDGE, boxstyle="round,pad=0.22"), zorder=9,
    )
    ax_bot.annotate(
        "Anti-twist:\n" + r"$u_x=0$ at $600\pm 120$",
        xy=(600, 735), xytext=(720, 1045),
        ha="center", va="center", fontsize=7.6, color=C_ANTI_TWIST, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=C_ANTI_TWIST, lw=1.0),
        bbox=dict(facecolor="white", edgecolor=C_CARD_EDGE, boxstyle="round,pad=0.22"), zorder=9,
    )
    ax_bot.annotate(
        r"$u_y=0$" + "\nat " + r"$600\pm 120$",
        xy=(465, 600), xytext=(220, 260),
        ha="center", va="center", fontsize=7.6, color=C_ANTI_TWIST, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=C_ANTI_TWIST, lw=1.0),
        bbox=dict(facecolor="white", edgecolor=C_CARD_EDGE, boxstyle="round,pad=0.22"), zorder=9,
    )
    ax_bot.text(600, -130, r"$X$: $1200\ \mathrm{mm}$", ha="center", va="top", fontsize=8.4, color=C_TEXT, fontweight="bold")
    ax_bot.text(600, -245, "(zero bending moment resistance)", ha="center", va="top", fontsize=7.6, color=C_SUBTEXT, style="italic")
    ax_bot.set_xlim(-140, 1340)
    ax_bot.set_ylim(-310, 1340)

    # --- Bottom-Right: Unified Parameter & 3D UQ Specification Card ---
    ax_info = fig.add_subplot(gs_r[1, 0])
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
    ax_info.text(0.5, 0.93, "3D Problem Parameters & Material UQ", ha="center", va="center", color="white", fontsize=10.6, fontweight="bold", zorder=3)

    y = 0.82
    ax_info.add_patch(Rectangle((0.04, y - 0.028), 0.048, 0.042, facecolor=C_DOMAIN_FACE_LEFT, edgecolor=C_DOMAIN_EDGE, lw=1.1))
    ax_info.text(0.10, y - 0.007, "Design box", fontsize=8.4, color=C_TEXT, va="center")
    ax_info.add_patch(Rectangle((0.28, y - 0.028), 0.048, 0.042, facecolor=C_SOLID_RIGHT, edgecolor=C_SOLID_EDGE, hatch="////", lw=1.0))
    ax_info.text(0.34, y - 0.007, "Solid end cap", fontsize=8.4, color=C_TEXT, va="center")
    ax_info.add_patch(FancyArrowPatch((0.56, y - 0.007), (0.615, y - 0.007), arrowstyle="-|>", mutation_scale=8.5, lw=1.8, color=C_LOAD))
    ax_info.text(0.625, y - 0.007, "Load", fontsize=8.4, color=C_TEXT, va="center")
    ax_info.plot(0.755, y - 0.007, "s", color=C_ANTI_TWIST, ms=5.5)
    ax_info.text(0.775, y - 0.007, "Anti-twist BC", fontsize=8.4, color=C_TEXT, va="center")

    ax_info.plot([0.03, 0.97], [0.75, 0.75], color=C_CARD_EDGE, lw=0.9)

    sections = [
        ("GEOMETRY, MATERIAL & DISCRETIZATION", [
            r"Domain: $1200 \times 1200 \times 3600\ \mathrm{mm}$; solid end caps: $240 \times 240 \times 120\ \mathrm{mm}$",
            r"3D Neo-Hookean: $E_0 = 3.0\ \mathrm{MPa}$, $\nu = 0.4$, volume fraction $V_f = 0.15$",
            r"Coarse mesh: $10 \times 10 \times 30$ (3,000 H8, 11,253 DOFs, $r = 160\ \mathrm{mm}$)",
            r"Refined fine mesh: $40 \times 40 \times 120$ (192,000 H8, 610,203 DOFs, $r = 80\ \mathrm{mm}$)",
        ]),
        ("3D LOADING, SUPPORTS & SYMMETRY", [
            r"Load: $P_z = -8{,}500\ \mathrm{N}$ ($\approx 0.98\,P_{\mathrm{cr}}$) uniform on top $240 \times 240\ \mathrm{mm}$ pad",
            r"Symmetry: full $D_{4h}$ 3D symmetry (type 1234: $X, Y, Z$ mirrors + $X \leftrightarrow Y$)",
        ]),
        ("3D MATERIAL RANDOM FIELD (ROBUST MODE)", [
            r"$E_0(\mathbf{x}) \sim \mathrm{Lognormal}(3.0,\,0.5625)$, $l_c = (400,\,400,\,\infty)\ \mathrm{mm}$",
            r"3D Kronecker KL: $m = 6$ modes ($>92.1\%$ variance); $\mathcal{F}_0 = \mathbb{E}[f_0] + 1.0\,\mathrm{Std}[f_0]$",
        ]),
    ]

    y = 0.72
    for sec_title, lines in sections:
        ax_info.text(0.04, y, sec_title, fontsize=8.3, fontweight="bold", color=C_HEADER, va="top")
        y -= 0.048
        for ln in lines:
            ax_info.text(0.055, y, f"•  {ln}", fontsize=8.3, color=C_TEXT, va="top")
            y -= 0.058
        y -= 0.018

    out = OUT_DIR / "pinned_column_3d_setup.png"
    fig.savefig(out, dpi=240, facecolor="white")
    plt.close(fig)
    return out


if __name__ == "__main__":
    p = generate_3d_pinned_column()
    print(f"Generated 3D setup figure: {p}")
