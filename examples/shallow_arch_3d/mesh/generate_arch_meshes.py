"""Generate 3D FEAP-format (.txt) curved H8 brick meshes for the 3D Shallow Arch.

Extends the 2D shallow arch benchmark from Figure 1 of:
    M. Jansen, G. Lombaert, and M. Schevenels,
    "Robust topology optimization of structures with imperfect geometry based on
     geometric nonlinear analysis", CMAME 285 (2015) 452-469.

Exact 3D annular-sector geometry (consistent units: meters [m] and MegaNewtons [MN]):
  - Inner radius  R_in  = 100.0 m
  - Outer radius  R_out = 104.0 m  (radial depth H = 4.0 m)
  - Span angle    alpha = 30 deg   (theta in [-15 deg, +15 deg])
  - 3D width      W     = 4.0 m    (out-of-plane extrusion along Y in [0, 4.0] m)
  - Supports:     Pinned hinge lines (ux = uy = uz = 0) along both bottom inner-radius
                  edges (r = R_in, theta = +/- 15 deg, y in [0, W]).
  - Load:         Total downward crown load Pz = -100.0 MN distributed uniformly across
                  the top-center outer crown strip (r = R_out, theta ~ 0 deg, y in [0, W]).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np


# ==============================================================================
# CURVED 3D ANNULAR-SECTOR FEAP MESH GENERATOR
# ==============================================================================

def write_curved_arch_feap_mesh(
    out_path: Path,             # Destination FEAP .txt file path
    nelx: int,                  # Number of H8 elements along circumferential span theta (must be even)
    nely: int,                  # Number of H8 elements along out-of-plane width Y (must be even)
    nelz: int,                  # Number of H8 elements through radial thickness R_in -> R_out
    R_in: float = 100.0,        # Inner (intrados) arch radius [m]
    R_out: float = 104.0,       # Outer (extrados) arch radius [m] (radial depth H = R_out - R_in = 4.0 m)
    alpha_deg: float = 30.0,    # Total included span angle alpha [deg] (theta in [-alpha/2, +alpha/2])
    width: float = 4.0,         # Out-of-plane extrusion width along Y [m]
    total_fz: float = -100.0,   # Total vertical downward load at outer crown [MN]
    crown_half_cols: int = 2,   # Half-width (in node columns) of loaded crown strip around theta = 0 [-]
) -> dict:
    """Build and write a structured curved 3D H8 FEAP mesh for the shallow arch."""
    # --- Sub-step 1: Compute cylindrical grid parameters and nodal (x, y, z) coordinates ---
    assert nelx % 2 == 0 and nely % 2 == 0, "Use even nelx and nely for exact symmetry planes"
    nx, ny, nz = nelx + 1, nely + 1, nelz + 1
    nnodes = nx * ny * nz
    nele = nelx * nely * nelz

    alpha = np.deg2rad(alpha_deg)
    thetas = np.linspace(-0.5 * alpha, 0.5 * alpha, nx)
    ys = np.linspace(0.0, width, ny)
    rs = np.linspace(R_in, R_out, nz)
    z_offset = R_in * np.cos(0.5 * alpha)  # Shift vertically so inner support hinges sit at z = 0

    def nid(ix: int, iy: int, iz: int) -> int:
        """Convert 0-based (ix, iy, iz) cylindrical grid indices to flat node ID."""
        return (iz * ny + iy) * nx + ix  # 0-based

    coords = np.zeros((nnodes, 3), dtype=np.float64)
    for iz in range(nz):
        r = rs[iz]
        for iy in range(ny):
            y = ys[iy]
            for ix in range(nx):
                th = thetas[ix]
                idx = nid(ix, iy, iz)
                coords[idx, 0] = r * np.sin(th)
                coords[idx, 1] = y
                coords[idx, 2] = r * np.cos(th) - z_offset

    # --- Sub-step 2: Identify pinned hinge supports and crown-loaded nodes ---
    # Pinned inner-radius hinge lines at left (ix=0, iz=0) and right (ix=nelx, iz=0)
    pinned_nodes = []
    for iy in range(ny):
        pinned_nodes.append(nid(0, iy, 0))
        pinned_nodes.append(nid(nelx, iy, 0))
    pinned_nodes = sorted(set(pinned_nodes))

    # Downward load along top-center outer crown (iz=nelz, ix in [nelx//2 - crown_half_cols, nelx//2 + crown_half_cols])
    ix_c = nelx // 2
    loaded_nodes = []
    for iy in range(ny):
        for ix in range(ix_c - crown_half_cols, ix_c + crown_half_cols + 1):
            loaded_nodes.append(nid(ix, iy, nelz))
    fz_per_node = float(total_fz) / float(len(loaded_nodes))

    # --- Sub-step 3: Write FEAP ASCII mesh file (COORdinates, ELEMents, BOUNdary, FORCe) ---
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.write(
            f"FEAP * * 3D Shallow Arch ({nelx}x{nely}x{nelz} H8, Rin={R_in}m, Rout={R_out}m, "
            f"alpha={alpha_deg}deg, W={width}m, Pz={total_fz}MN)\n"
        )
        f.write(f"! GRID {nelx} {nely} {nelz}\n")
        f.write(f"  {nnodes:8d}  {nele:8d}  1  3  3  8\n\n")

        f.write("COORdinates\n")
        for i in range(nnodes):
            f.write(f"  {i + 1:8d} 0  {coords[i, 0]:18.10e}  {coords[i, 1]:18.10e}  {coords[i, 2]:18.10e}\n")
        f.write("\n")

        f.write("ELEMents\n")
        eid = 0
        for iz in range(nelz):
            for iy in range(nely):
                for ix in range(nelx):
                    eid += 1
                    n0 = nid(ix, iy, iz) + 1
                    n1 = nid(ix + 1, iy, iz) + 1
                    n2 = nid(ix + 1, iy + 1, iz) + 1
                    n3 = nid(ix, iy + 1, iz) + 1
                    n4 = nid(ix, iy, iz + 1) + 1
                    n5 = nid(ix + 1, iy, iz + 1) + 1
                    n6 = nid(ix + 1, iy + 1, iz + 1) + 1
                    n7 = nid(ix, iy + 1, iz + 1) + 1
                    f.write(f"  {eid:8d} 0 1  {n0} {n1} {n2} {n3} {n4} {n5} {n6} {n7}\n")
        f.write("\n")

        f.write("BOUNdary\n")
        for n in pinned_nodes:
            f.write(f"  {n + 1:8d} 0  1  1  1\n")
        f.write("\n")

        f.write("FORCe\n")
        for n in loaded_nodes:
            f.write(f"  {n + 1:8d} 0  0.0000000000e+00  0.0000000000e+00  {fz_per_node:18.10e}\n")
        f.write("\n")
        f.write("END\nSTOP\n")

    return {
        "path": out_path,
        "nelx": nelx,
        "nely": nely,
        "nelz": nelz,
        "nnodes": nnodes,
        "nele": nele,
        "ndof": 3 * nnodes,
        "n_pinned": len(pinned_nodes),
        "n_loaded": len(loaded_nodes),
        "fz_per_node": fz_per_node,
    }


# ==============================================================================
# CLI ENTRY POINT — GENERATE MEDIUM & FINE SHALLOW ARCH MESHES
# ==============================================================================

if __name__ == "__main__":
    mesh_dir = Path(__file__).resolve().parent
    # Each tuple: (filename, nelx, nely, nelz, width [m], total_fz [MN], crown_half_cols)
    specs = [
        ("shallow_arch_3d_120x12x16_open.txt", 120, 12, 16, 4.0, -100.0, 1),
        ("shallow_arch_3d_240x16x24_open.txt", 240, 16, 24, 4.0, -100.0, 2),
    ]
    for fname, nx, ny, nz, w, fz, chw in specs:
        info = write_curved_arch_feap_mesh(
            mesh_dir / fname, nx, ny, nz, width=w, total_fz=fz, crown_half_cols=chw
        )
        print(
            f"Wrote {info['path'].name}: {nx}x{ny}x{nz} (W={w}m, Pz={fz}MN) | "
            f"{info['nele']:,} H8 elems, {info['nnodes']:,} nodes, {info['ndof']:,} DOFs | "
            f"{info['n_pinned']} pinned, {info['n_loaded']} loaded (fz/node={info['fz_per_node']:.6f} MN)"
        )
