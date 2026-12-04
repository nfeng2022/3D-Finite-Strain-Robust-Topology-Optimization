"""3D 8-node Hexahedral (H8) finite element mesh builder, FEAP 3D parser/writer, and DOF maps.

Conventions used throughout ``rto3d``:
    - Each node has 3 translational DOFs: ``[3*n, 3*n + 1, 3*n + 2]`` -> ``(ux, uy, uz)``.
    - Each H8 brick element has 8 nodes -> 24 local DOFs in FEAP / VTK_HEXAHEDRON order:
          bottom face (z-): 0:(0,0,0), 1:(1,0,0), 2:(1,1,0), 3:(0,1,0)
          top    face (z+): 4:(0,0,1), 5:(1,0,1), 6:(1,1,1), 7:(0,1,1)
    - Structured box meshes index nodes/elements with X varying fastest, then Y, then Z.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence
import numpy as np


# =============================================================================
# 1. Core 3D Finite Element Mesh Container
# =============================================================================

@dataclass
class FEMesh3D:
    """Structured or unstructured 3D H8 (8-node brick) finite element mesh.

    Stores nodal geometry, H8 element connectivity, Dirichlet support sets,
    external nodal point loads, and precomputed DOF/assembly maps (element
    location matrix ``lm``, free/supported DOF partitions, centroids, and
    sparse COO sparsity pattern for global tangent stiffness assembly).
    """

    # --- Primary user-supplied mesh definition ---
    coords: np.ndarray        # (nnodes, 3) float64 nodal coordinates [x, y, z] [mm]
    conn: np.ndarray          # (nele, 8) int32 0-based H8 element connectivity (FEAP/VTK order)
    supp_x: np.ndarray        # 0-based node indices with prescribed ux = 0
    supp_y: np.ndarray        # 0-based node indices with prescribed uy = 0
    supp_z: np.ndarray        # 0-based node indices with prescribed uz = 0
    nodal_loads: np.ndarray   # (nloads, 4) float64 rows [node_id (0-based), fx, fy, fz] [N]
    nelx: int = 0             # Structured grid element count along X (0 if unstructured)
    nely: int = 0             # Structured grid element count along Y (0 if unstructured)
    nelz: int = 0             # Structured grid element count along Z (0 if unstructured)

    # --- Derived topology, DOF maps, and assembly arrays (populated in __post_init__) ---
    nnodes: int = 0                 # Total number of mesh nodes
    nele: int = 0                   # Total number of H8 elements
    ndof: int = 0                   # Total global DOFs = 3 * nnodes
    lm: np.ndarray = None           # (nele, 24) int32 element-to-global DOF location matrix
    free_dof: np.ndarray = None     # (nfree,) int32 unconstrained global DOF indices
    supp_dof: np.ndarray = None     # (nsupp,) int32 Dirichlet-constrained global DOF indices
    Pf: np.ndarray = None           # (nfree,) float64 external force vector restricted to free DOFs [N]
    Us: np.ndarray = None           # (nsupp,) float64 prescribed support displacements (zeros) [mm]
    centroids: np.ndarray = None    # (nele, 3) float64 element geometric centroids [mm]
    k_rows: np.ndarray = None       # (nele * 576,) int32 flat COO row indices for 24x24 stiffness assembly
    k_cols: np.ndarray = None       # (nele * 576,) int32 flat COO col indices for 24x24 stiffness assembly
    is_uniform: bool = False        # True if all H8 elements share identical local brick geometry

    def __post_init__(self) -> None:
        """Sanitize input arrays and precompute DOF partitions, centroids, and COO indices."""
        # --- Step 1: Normalize input array dtypes and shapes ---
        self.coords = np.asarray(self.coords, dtype=np.float64)
        self.conn = np.asarray(self.conn, dtype=np.int32)
        self.supp_x = np.unique(np.asarray(self.supp_x, dtype=np.int32))
        self.supp_y = np.unique(np.asarray(self.supp_y, dtype=np.int32))
        self.supp_z = np.unique(np.asarray(self.supp_z, dtype=np.int32))
        if len(self.nodal_loads) == 0:
            self.nodal_loads = np.zeros((0, 4), dtype=np.float64)
        else:
            self.nodal_loads = np.asarray(self.nodal_loads, dtype=np.float64).reshape(-1, 4)

        self.nnodes = self.coords.shape[0]
        self.nele = self.conn.shape[0]
        self.ndof = 3 * self.nnodes

        # --- Step 2: Build element location matrix (LM) mapping 24 local DOFs -> global DOFs ---
        # Element location matrix (nele, 24): [3*n0, 3*n0+1, 3*n0+2, ..., 3*n7+2]
        lm = np.empty((self.nele, 24), dtype=np.int32)
        for a in range(8):
            lm[:, 3 * a] = 3 * self.conn[:, a]
            lm[:, 3 * a + 1] = 3 * self.conn[:, a] + 1
            lm[:, 3 * a + 2] = 3 * self.conn[:, a] + 2
        self.lm = lm

        # --- Step 3: Partition global DOFs into supported (Dirichlet) and free sets ---
        supp_dofs = []
        if len(self.supp_x) > 0:
            supp_dofs.append(3 * self.supp_x)
        if len(self.supp_y) > 0:
            supp_dofs.append(3 * self.supp_y + 1)
        if len(self.supp_z) > 0:
            supp_dofs.append(3 * self.supp_z + 2)
        if supp_dofs:
            self.supp_dof = np.unique(np.concatenate(supp_dofs)).astype(np.int32)
        else:
            self.supp_dof = np.zeros(0, dtype=np.int32)

        is_free = np.ones(self.ndof, dtype=bool)
        is_free[self.supp_dof] = False
        self.free_dof = np.flatnonzero(is_free).astype(np.int32)

        # --- Step 4: Compute element centroids & check geometric brick uniformity ---
        # Centroids are used by the 3D density filter and KL random-field correlation kernel.
        self.centroids = self.coords[self.conn].mean(axis=1)

        # Check geometric uniformity (identical brick dimensions across all elements)
        # so the solver can reuse a single reference ElementData3D across all elements.
        el0 = self.coords[self.conn[0]] - self.coords[self.conn[0, 0]]
        diffs = (self.coords[self.conn] - self.coords[self.conn[:, 0:1]]) - el0[None, :, :]
        self.is_uniform = bool(np.max(np.abs(diffs)) < 1e-9)

        # --- Step 5: Assemble external load vector and sparse COO stiffness pattern ---
        self.rebuild_load_vector()
        self.Us = np.zeros(len(self.supp_dof), dtype=np.float64)

        # Precompute sparse COO indices for 24x24 = 576 entries per element stiffness matrix
        self.k_rows = np.repeat(self.lm, 24, axis=1).ravel()
        self.k_cols = np.tile(self.lm, (1, 24)).ravel()

    def rebuild_load_vector(self) -> None:
        """Scatter ``nodal_loads`` into the global force vector and extract free-DOF ``Pf``."""
        P_full = np.zeros(self.ndof, dtype=np.float64)
        for row in self.nodal_loads:
            nid = int(round(row[0]))
            P_full[3 * nid] += row[1]
            P_full[3 * nid + 1] += row[2]
            P_full[3 * nid + 2] += row[3]
        self.Pf = P_full[self.free_dof].copy()

    def set_uniform_nodal_load(self, fx: float, fy: float, fz: float) -> None:
        """Overwrite all loaded nodes with a uniform (fx, fy, fz) [N] force vector and rebuild ``Pf``."""
        if len(self.nodal_loads) > 0:
            self.nodal_loads[:, 1] = fx
            self.nodal_loads[:, 2] = fy
            self.nodal_loads[:, 3] = fz
            self.rebuild_load_vector()

    def get_loaded_node_dofs(self) -> np.ndarray:
        """Return (nloads, 3) array of [dof_x, dof_y, dof_z] for each loaded node."""
        if len(self.nodal_loads) == 0:
            return np.zeros((0, 3), dtype=np.int32)
        nids = np.rint(self.nodal_loads[:, 0]).astype(np.int32)
        return np.column_stack([3 * nids, 3 * nids + 1, 3 * nids + 2])


# =============================================================================
# 2. Structured 3D Box Mesh Generator
# =============================================================================

def build_box_mesh(
    Lx: float,
    Ly: float,
    Lz: float,
    nelx: int,
    nely: int,
    nelz: int,
    supp_x_nodes: Sequence[int],
    supp_y_nodes: Sequence[int],
    supp_z_nodes: Sequence[int],
    loads: np.ndarray,
) -> FEMesh3D:
    """Create a structured 3D rectangular brick mesh of H8 elements.

    Node ordering: n = iz*(nx*ny) + iy*nx + ix  (x fastest, then y, then z).
    Element ordering: e = iz*(nelx*nely) + iy*nelx + ix.
    H8 local node ordering (matches FEAP & VTK_HEXAHEDRON):
        0:(0,0,0), 1:(1,0,0), 2:(1,1,0), 3:(0,1,0),
        4:(0,0,1), 5:(1,0,1), 6:(1,1,1), 7:(0,1,1).
    """
    # --- Step 1: Generate structured 3D nodal coordinate grid ---
    nx, ny, nz = nelx + 1, nely + 1, nelz + 1
    xs = np.linspace(0.0, Lx, nx)
    ys = np.linspace(0.0, Ly, ny)
    zs = np.linspace(0.0, Lz, nz)
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
    coords = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])

    # --- Step 2: Assemble 8-node brick connectivity in FEAP / VTK_HEXAHEDRON order ---
    ix = np.arange(nelx, dtype=np.int32)
    iy = np.arange(nely, dtype=np.int32)
    iz = np.arange(nelz, dtype=np.int32)
    IZ, IY, IX = np.meshgrid(iz, iy, ix, indexing="ij")
    n0 = (IZ * (ny * nx) + IY * nx + IX).ravel()
    n1 = n0 + 1
    n2 = n0 + nx + 1
    n3 = n0 + nx
    n4 = n0 + ny * nx
    n5 = n4 + 1
    n6 = n4 + nx + 1
    n7 = n4 + nx
    conn = np.column_stack([n0, n1, n2, n3, n4, n5, n6, n7]).astype(np.int32)

    # --- Step 3: Package into FEMesh3D container ---
    return FEMesh3D(
        coords=coords,
        conn=conn,
        supp_x=np.asarray(supp_x_nodes, dtype=np.int32),
        supp_y=np.asarray(supp_y_nodes, dtype=np.int32),
        supp_z=np.asarray(supp_z_nodes, dtype=np.int32),
        nodal_loads=np.asarray(loads, dtype=np.float64),
        nelx=nelx,
        nely=nely,
        nelz=nelz,
    )


# =============================================================================
# 3. FEAP 3D ASCII Mesh Parser & Writer
# =============================================================================

def parse_feap_mesh_3d(filepath: str | Path) -> FEMesh3D:
    """Parse a 3D FEAP-format mesh (.txt) containing 8-node brick elements.

    Reads standard FEAP sections ``COORdinates``, ``ELEMents``, ``BOUNdary``,
    and ``FORCe``, converting 1-based FEAP node/element IDs to 0-based indices
    and auto-detecting structured grid counts ``(nelx, nely, nelz)`` when possible.
    """
    lines = Path(filepath).read_text(encoding="utf-8", errors="ignore").splitlines()

    coords_list = []
    conn_list = []
    supp_x = []
    supp_y = []
    supp_z = []
    loads_list = []

    # --- Step 1: State-machine scan through FEAP sections ---
    section = None
    for raw in lines:
        s = raw.strip()
        if not s or s.startswith("!") or s.startswith("#"):
            continue
        low = s.lower()
        if low.startswith("feap"):
            section = "header"
            continue
        if low.startswith("coor"):
            section = "coords"
            continue
        if low.startswith("elem"):
            section = "elems"
            continue
        if low.startswith("boun"):
            section = "boun"
            continue
        if low.startswith("forc"):
            section = "force"
            continue
        if low.startswith(("mate", "para", "end", "stop", "inte", "soli")):
            section = None
            continue

        # Parse active section record (converting FEAP 1-based IDs to 0-based)
        parts = s.split()
        if section == "coords" and len(parts) >= 5:
            nid = int(parts[0])
            x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
            coords_list.append((nid, x, y, z))
        elif section == "elems" and len(parts) >= 11:
            eid = int(parts[0])
            nodes = [int(parts[k]) - 1 for k in range(3, 11)]
            conn_list.append((eid, nodes))
        elif section == "boun" and len(parts) >= 5:
            nid = int(parts[0]) - 1
            bx, by, bz = int(parts[2]), int(parts[3]), int(parts[4])
            if bx != 0:
                supp_x.append(nid)
            if by != 0:
                supp_y.append(nid)
            if bz != 0:
                supp_z.append(nid)
        elif section == "force" and len(parts) >= 5:
            nid = int(parts[0]) - 1
            fx, fy, fz = float(parts[2]), float(parts[3]), float(parts[4])
            loads_list.append((float(nid), fx, fy, fz))

    # --- Step 2: Sort records by FEAP ID and build NumPy arrays ---
    coords_list.sort(key=lambda r: r[0])
    conn_list.sort(key=lambda r: r[0])

    coords = np.array([[r[1], r[2], r[3]] for r in coords_list], dtype=np.float64)
    conn = np.array([r[1] for r in conn_list], dtype=np.int32)
    loads = (
        np.array(loads_list, dtype=np.float64)
        if loads_list
        else np.zeros((0, 4), dtype=np.float64)
    )

    # --- Step 3: Detect structured Cartesian grid dimensions (nelx, nely, nelz) ---
    ux = np.unique(np.round(coords[:, 0], 6))
    uy = np.unique(np.round(coords[:, 1], 6))
    uz = np.unique(np.round(coords[:, 2], 6))
    nelx = len(ux) - 1 if (len(ux) - 1) * (len(uy) - 1) * (len(uz) - 1) == len(conn) else 0
    nely = len(uy) - 1 if nelx > 0 else 0
    nelz = len(uz) - 1 if nelx > 0 else 0

    return FEMesh3D(
        coords=coords,
        conn=conn,
        supp_x=np.array(supp_x, dtype=np.int32),
        supp_y=np.array(supp_y, dtype=np.int32),
        supp_z=np.array(supp_z, dtype=np.int32),
        nodal_loads=loads,
        nelx=nelx,
        nely=nely,
        nelz=nelz,
    )


def write_feap_mesh_3d(
    mesh: FEMesh3D,
    filepath: str | Path,
    title: str = "3D FEAP H8 Mesh",
) -> Path:
    """Export an FEMesh3D to a standard 3D FEAP-format .txt mesh file.

    Writes 1-based ``COORdinates``, ``ELEMents``, ``BOUNdary conditions``, and
    ``FORCe conditions`` blocks compatible with FEAP and ``parse_feap_mesh_3d``.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    # --- Step 1: Collect unique constrained nodes across X, Y, Z supports ---
    sx_set = set(int(i) for i in mesh.supp_x)
    sy_set = set(int(i) for i in mesh.supp_y)
    sz_set = set(int(i) for i in mesh.supp_z)
    all_supp = sorted(sx_set | sy_set | sz_set)

    # --- Step 2: Format FEAP header & COORdinates section ---
    # Header control line: numnp, numel, nummat=1, ndm=3, ndf=3, nen=8
    out = [
        f"FEAP * * {title}",
        f"{mesh.nnodes:8d} {mesh.nele:8d}       1       3       3       8",
        "",
        "COORdinates",
    ]
    for i in range(mesh.nnodes):
        x, y, z = mesh.coords[i]
        out.append(f"{i + 1:8d}  0  {x:16.8E}  {y:16.8E}  {z:16.8E}")

    # --- Step 3: Format ELEMents connectivity section (1-based) ---
    out.append("")
    out.append("ELEMents")
    for e in range(mesh.nele):
        n = mesh.conn[e] + 1
        out.append(
            f"{e + 1:8d}  0  1 "
            f"{n[0]:7d} {n[1]:7d} {n[2]:7d} {n[3]:7d} "
            f"{n[4]:7d} {n[5]:7d} {n[6]:7d} {n[7]:7d}"
        )

    # --- Step 4: Format BOUNdary & FORCe sections and terminate file ---
    out.append("")
    out.append("BOUNdary conditions")
    for nid in all_supp:
        bx = 1 if nid in sx_set else 0
        by = 1 if nid in sy_set else 0
        bz = 1 if nid in sz_set else 0
        out.append(f"{nid + 1:8d}  0  {bx:2d}  {by:2d}  {bz:2d}")

    out.append("")
    out.append("FORCe conditions")
    for row in mesh.nodal_loads:
        nid = int(round(row[0])) + 1
        out.append(f"{nid:8d}  0  {row[1]:16.8E}  {row[2]:16.8E}  {row[3]:16.8E}")

    out.extend(["", "END", "STOP", ""])
    path.write_text("\n".join(out), encoding="utf-8")
    return path
