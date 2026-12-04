"""Generate 3D FEAP-format (.txt) meshes for the 3D Pinned Column benchmark.

Domain: 1200 x 1200 x 3600 mm (X x Y x Z, Z vertical).
Boundary conditions (3D pinned-roller column with zero rigid-body torsion):
  - Bottom center pin at (600, 600, 0): ux = uy = uz = 0
  - Symmetric bottom anti-twist restraints (no bending moment resistance):
      uy = 0 at (600 +/- dx, 600, 0),  ux = 0 at (600, 600 +/- dy, 0)
  - Top center roller at (600, 600, 3600): ux = uy = 0 (free uz and free X/Y rotations)
  - Total compressive vertical load Pz = -8,500 N (calibrated at ~0.98 * P_cr of the
    deterministic solid column) distributed uniformly over the top-center 240 x 240 mm
    solid load pad (matching the solid non-design end caps).
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

# Add the local Python rto3d package to sys.path when executed directly
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

from rto3d.mesh import FEMesh3D, build_box_mesh, write_feap_mesh_3d


# ==============================================================================
# STRUCTURED 3D PINNED-COLUMN MESH BUILDER
# ==============================================================================

def build_3d_pinned_column_mesh(
    nelx: int,                        # Number of H8 elements along X (must be even for center node)
    nely: int,                        # Number of H8 elements along Y (must be even for center node)
    nelz: int,                        # Number of H8 elements along Z (vertical column axis; even)
    Lx: float = 1200.0,               # Column cross-section width in X [mm]
    Ly: float = 1200.0,               # Column cross-section depth in Y [mm]
    Lz: float = 3600.0,               # Column height in Z [mm] (aspect ratio 1:1:3)
    total_fz: float = -8500.0,        # Total compressive vertical load applied at top pad [N]
    load_pad_half_width: float = 120.0,  # Half-width of square top load pad [mm] (full pad = 240x240 mm)
) -> FEMesh3D:
    """Construct a structured 3D H8 mesh for the 3D pinned column."""
    # --- Sub-step: Validate mesh parity and compute uniform element spacing ---
    assert nelx % 2 == 0 and nely % 2 == 0 and nelz % 2 == 0, "Use even element counts for exact center node"
    nx, ny = nelx + 1, nely + 1
    ix_c, iy_c = nelx // 2, nely // 2
    dx = Lx / float(nelx)
    dy = Ly / float(nely)

    def nid(ix: int, iy: int, iz: int) -> int:
        """Convert 0-based (ix, iy, iz) grid indices to flattened node ID."""
        return iz * (ny * nx) + iy * nx + ix

    # --- Sub-step: Define pinned-roller and anti-twist Dirichlet supports ---
    # Bottom center pin: ux=uy=uz=0
    bot_center = nid(ix_c, iy_c, 0)
    # Symmetric bottom anti-twist at end-cap edge (600 +/- pad_hw) for mesh-independent BCs
    off_x = max(1, int(round(load_pad_half_width / dx)))
    off_y = max(1, int(round(load_pad_half_width / dy)))
    bot_xm = nid(ix_c - off_x, iy_c, 0)
    bot_xp = nid(ix_c + off_x, iy_c, 0)
    bot_ym = nid(ix_c, iy_c - off_y, 0)
    bot_yp = nid(ix_c, iy_c + off_y, 0)

    # Top center roller: ux=uy=0 (uz free)
    top_center = nid(ix_c, iy_c, nelz)

    supp_x = [bot_center, bot_ym, bot_yp, top_center]
    supp_y = [bot_center, bot_xm, bot_xp, top_center]
    supp_z = [bot_center]

    # --- Sub-step: Distribute compressive load uniformly over top-center load pad ---
    loaded_nodes = []
    for iy in range(ny):
        y = iy * dy
        if abs(y - 0.5 * Ly) <= load_pad_half_width + 1e-6:
            for ix in range(nx):
                x = ix * dx
                if abs(x - 0.5 * Lx) <= load_pad_half_width + 1e-6:
                    loaded_nodes.append(nid(ix, iy, nelz))

    fz_node = float(total_fz) / float(len(loaded_nodes))
    loads = np.column_stack([
        np.asarray(loaded_nodes, dtype=np.float64),
        np.zeros(len(loaded_nodes), dtype=np.float64),
        np.zeros(len(loaded_nodes), dtype=np.float64),
        np.full(len(loaded_nodes), fz_node, dtype=np.float64),
    ])

    return build_box_mesh(Lx, Ly, Lz, nelx, nely, nelz, supp_x, supp_y, supp_z, loads)


# ==============================================================================
# CLI ENTRY POINT — GENERATE BENCHMARK MESH SUITE
# ==============================================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate 3D Pinned Column FEAP meshes")
    parser.add_argument("--fine-60", action="store_true", help="Also write 60x60x180 (648k elems, ~85 MB) FEAP mesh")
    args = parser.parse_args()
    mesh_dir = Path(__file__).resolve().parent

    # 1. Coarse mesh for Python testing & debugging (10 x 10 x 30 = 3,000 H8 elements, 11,253 DOFs)
    coarse = build_3d_pinned_column_mesh(10, 10, 30)
    p_coarse = write_feap_mesh_3d(
        coarse,
        mesh_dir / "pinned_column_3d_10x10x30.txt",
        title="3D Pinned Column Coarse Mesh (10x10x30 H8, 1200x1200x3600 mm, Pz=-8500 N)",
    )
    print(f"Wrote coarse FEAP mesh: {p_coarse} ({coarse.nele} elems, {coarse.nnodes} nodes, {coarse.ndof} DOFs, {len(coarse.nodal_loads)} loaded nodes)")

    # 2. Medium-fine mesh (20 x 20 x 60 = 24,000 H8 elements, 80,703 DOFs)
    fine = build_3d_pinned_column_mesh(20, 20, 60)
    p_fine = write_feap_mesh_3d(
        fine,
        mesh_dir / "pinned_column_3d_20x20x60.txt",
        title="3D Pinned Column Medium-Fine Mesh (20x20x60 H8, 1200x1200x3600 mm, Pz=-8500 N)",
    )
    print(f"Wrote 20x20x60 FEAP mesh: {p_fine} ({fine.nele} elems, {fine.nnodes} nodes, {fine.ndof} DOFs, {len(fine.nodal_loads)} loaded nodes)")

    # 3. Optional ultra-fine mesh (60 x 60 x 180 = 648,000 H8 elements, 2,020,503 DOFs)
    if args.fine_60:
        ultra = build_3d_pinned_column_mesh(60, 60, 180)
        p_ultra = write_feap_mesh_3d(
            ultra,
            mesh_dir / "pinned_column_3d_60x60x180.txt",
            title="3D Pinned Column Refined Fine Mesh (60x60x180 H8, 1200x1200x3600 mm, Pz=-8500 N)",
        )
        print(f"Wrote 60x60x180 FEAP mesh: {p_ultra} ({ultra.nele} elems, {ultra.nnodes} nodes, {ultra.ndof} DOFs, {len(ultra.nodal_loads)} loaded nodes)")
