"""HDF5 (.h5) 3D analysis data archiver and ParaView XDMF 2.0 (.xmf) Hexahedron writer.

Stores mesh geometry, boundary conditions, optional Karhunen-Loeve UQ eigenmodes,
gzip-compressed per-iteration 3D field snapshots (density, design/filtered fields,
nodal displacements, strain energy, PK1 stress norm, sensitivities), and scalar
optimization history inside a single self-contained ``.h5`` archive, paired with
a temporal collection ``.xmf`` file ready to open directly in ParaView.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
import h5py
import numpy as np

from .config import ProblemConfig3D
from .mesh import FEMesh3D
from .random_field import UQData3D


# ==============================================================================
# HDF5 + PARAVIEW XDMF 2.0 STREAMING WRITER
# ==============================================================================

class HDF5XDMFWriter3D:
    """Streams 3D topology optimization snapshots to compressed HDF5 and ParaView XDMF 2.0."""

    def __init__(
        self,
        prefix: str | Path,
        mesh: FEMesh3D,
        config: ProblemConfig3D,
        uq_data: Optional[UQData3D] = None,
    ) -> None:
        """Create the ``.h5`` archive and write static mesh, config metadata, and UQ data."""
        # --- Sub-step: Initialize output file paths and top-level HDF5 attributes ---
        prefix = Path(prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        self.h5_path = prefix.with_suffix(".h5")
        self.xmf_path = prefix.with_suffix(".xmf")
        self.h5_relname = self.h5_path.name
        self.mesh = mesh
        self.snapshot_iters: List[int] = []

        self._f = h5py.File(self.h5_path, "w")
        self._f.attrs["name"] = config.name
        self._f.attrs["dimension"] = 3
        self._f.attrs["config_json"] = config.to_json()

        # --- Sub-step: Write static 3D H8 mesh topology, coordinates, and BCs ---
        mg = self._f.create_group("mesh")
        mg.create_dataset("nodes", data=np.ascontiguousarray(mesh.coords, dtype=np.float64))
        mg.create_dataset("connectivity", data=np.ascontiguousarray(mesh.conn, dtype=np.int32))
        mg.create_dataset("centroids", data=mesh.centroids)
        mg.create_dataset("supp_x", data=mesh.supp_x)
        mg.create_dataset("supp_y", data=mesh.supp_y)
        mg.create_dataset("supp_z", data=mesh.supp_z)
        mg.create_dataset("nodal_loads", data=mesh.nodal_loads)
        mg.attrs["nelx"] = int(mesh.nelx)
        mg.attrs["nely"] = int(mesh.nely)
        mg.attrs["nelz"] = int(mesh.nelz)
        mg.attrs["nnodes"] = int(mesh.nnodes)
        mg.attrs["nele"] = int(mesh.nele)

        # --- Sub-step: Write UQ random-field metadata & KL eigenmodes (if active) ---
        if uq_data is not None:
            ug = self._f.create_group("uq")
            ug.attrs["m1"] = int(uq_data.m1)
            ug.attrs["m2"] = int(uq_data.m2)
            ug.attrs["m3"] = int(uq_data.m3)
            ug.attrs["m"] = int(uq_data.m)
            ug.attrs["mat_spectrum"] = float(uq_data.mat_spectrum)
            ug.attrs["geo_spectrum"] = float(uq_data.geo_spectrum)
            if uq_data.flg_loading:
                ug.create_dataset("load_chol", data=uq_data.load_chol)
            if uq_data.flg_material and uq_data.m2 > 0:
                ug.create_dataset("mat_eigenvalues", data=uq_data.mat_lam)
                ug.create_dataset("mat_eigenmodes", data=uq_data.mat_V, compression="gzip", compression_opts=4)
                ug.create_dataset("E0_nominal", data=uq_data.E0)
            if uq_data.flg_geometric and uq_data.m3 > 0:
                ug.create_dataset("geo_eigenvalues", data=uq_data.geo_lam)
                ug.create_dataset("geo_eigenmodes", data=uq_data.geo_V, compression="gzip", compression_opts=4)
                ug.create_dataset("eta0_nominal", data=uq_data.eta0)

        self._steps_grp = self._f.create_group("steps")
        self._f.flush()

    def write_snapshot(
        self,
        iteration: int,
        x_design: np.ndarray,
        x_filtered: np.ndarray,
        x_phys: np.ndarray,
        u: np.ndarray,
        ele_energy: np.ndarray,
        ele_P: np.ndarray,
        sensitivity: np.ndarray,
    ) -> None:
        """Archive one optimization iteration's 3D cell/nodal fields and refresh ``.xmf``."""
        # --- Sub-step: Create/overwrite iteration subgroup under /steps/iter_XXXX ---
        gname = f"iter_{iteration:04d}"
        if gname in self._steps_grp:
            del self._steps_grp[gname]
        sg = self._steps_grp.create_group(gname)
        sg.attrs["iteration"] = int(iteration)

        # Reshape nodal displacements to (nnodes, 3) and compute element RMS Frobenius PK1 stress
        disp3 = np.ascontiguousarray(u.reshape(self.mesh.nnodes, 3), dtype=np.float64)
        pk1_norm = np.sqrt(np.mean(np.sum(ele_P ** 2, axis=2), axis=1))

        # --- Sub-step: Store gzip-compressed cell and node datasets ---
        sg.create_dataset("density", data=x_phys.astype(np.float64), compression="gzip", compression_opts=4)
        sg.create_dataset("x_design", data=x_design.astype(np.float64), compression="gzip", compression_opts=4)
        sg.create_dataset("x_filtered", data=x_filtered.astype(np.float64), compression="gzip", compression_opts=4)
        sg.create_dataset("displacement", data=disp3, compression="gzip", compression_opts=4)
        sg.create_dataset("strain_energy", data=ele_energy.astype(np.float64), compression="gzip", compression_opts=4)
        sg.create_dataset("pk1_stress_norm", data=pk1_norm.astype(np.float64), compression="gzip", compression_opts=4)
        sg.create_dataset("sensitivity", data=sensitivity.astype(np.float64), compression="gzip", compression_opts=4)

        if iteration not in self.snapshot_iters:
            self.snapshot_iters.append(int(iteration))
        self._f.flush()
        self._write_xdmf()

    def write_history(self, history: Dict[str, np.ndarray]) -> None:
        """Write all scalar convergence history arrays into ``/history/<key>``."""
        if "history" in self._f:
            del self._f["history"]
        hg = self._f.create_group("history")
        for key, arr in history.items():
            hg.create_dataset(key, data=np.asarray(arr, dtype=np.float64))
        self._f.flush()

    def _write_xdmf(self) -> None:
        """Regenerate the ParaView XDMF 2.0 XML descriptor pointing to all saved snapshots."""
        nn = self.mesh.nnodes
        ne = self.mesh.nele
        h5 = self.h5_relname
        lines = [
            '<?xml version="1.0" ?>',
            '<!DOCTYPE Xdmf SYSTEM "Xdmf.dtd" []>',
            '<Xdmf Version="2.0">',
            "  <Domain>",
            '    <Grid Name="TopologyOptimization3D" GridType="Collection" CollectionType="Temporal">',
        ]
        # Emit one uniform Hexahedron grid entry per archived optimization iteration
        for it in self.snapshot_iters:
            gname = f"iter_{it:04d}"
            lines.extend([
                f'      <Grid Name="Iter_{it:04d}" GridType="Uniform">',
                f'        <Time Value="{it}" />',
                f'        <Topology TopologyType="Hexahedron" NumberOfElements="{ne}">',
                f'          <DataItem Dimensions="{ne} 8" NumberType="Int" Precision="4" Format="HDF">',
                f"            {h5}:/mesh/connectivity",
                "          </DataItem>",
                "        </Topology>",
                '        <Geometry GeometryType="XYZ">',
                f'          <DataItem Dimensions="{nn} 3" NumberType="Float" Precision="8" Format="HDF">',
                f"            {h5}:/mesh/nodes",
                "          </DataItem>",
                "        </Geometry>",
                '        <Attribute Name="density" AttributeType="Scalar" Center="Cell">',
                f'          <DataItem Dimensions="{ne}" NumberType="Float" Precision="8" Format="HDF">',
                f"            {h5}:/steps/{gname}/density",
                "          </DataItem>",
                "        </Attribute>",
                '        <Attribute Name="x_design" AttributeType="Scalar" Center="Cell">',
                f'          <DataItem Dimensions="{ne}" NumberType="Float" Precision="8" Format="HDF">',
                f"            {h5}:/steps/{gname}/x_design",
                "          </DataItem>",
                "        </Attribute>",
                '        <Attribute Name="x_filtered" AttributeType="Scalar" Center="Cell">',
                f'          <DataItem Dimensions="{ne}" NumberType="Float" Precision="8" Format="HDF">',
                f"            {h5}:/steps/{gname}/x_filtered",
                "          </DataItem>",
                "        </Attribute>",
                '        <Attribute Name="strain_energy" AttributeType="Scalar" Center="Cell">',
                f'          <DataItem Dimensions="{ne}" NumberType="Float" Precision="8" Format="HDF">',
                f"            {h5}:/steps/{gname}/strain_energy",
                "          </DataItem>",
                "        </Attribute>",
                '        <Attribute Name="pk1_stress_norm" AttributeType="Scalar" Center="Cell">',
                f'          <DataItem Dimensions="{ne}" NumberType="Float" Precision="8" Format="HDF">',
                f"            {h5}:/steps/{gname}/pk1_stress_norm",
                "          </DataItem>",
                "        </Attribute>",
                '        <Attribute Name="sensitivity" AttributeType="Scalar" Center="Cell">',
                f'          <DataItem Dimensions="{ne}" NumberType="Float" Precision="8" Format="HDF">',
                f"            {h5}:/steps/{gname}/sensitivity",
                "          </DataItem>",
                "        </Attribute>",
                '        <Attribute Name="displacement" AttributeType="Vector" Center="Node">',
                f'          <DataItem Dimensions="{nn} 3" NumberType="Float" Precision="8" Format="HDF">',
                f"            {h5}:/steps/{gname}/displacement",
                "          </DataItem>",
                "        </Attribute>",
                "      </Grid>",
            ])
        lines.extend(["    </Grid>", "  </Domain>", "</Xdmf>", ""])
        self.xmf_path.write_text("\n".join(lines), encoding="utf-8")

    def close(self) -> None:
        """Flush final XDMF index and close the underlying HDF5 file handle."""
        if self._f is not None:
            self._write_xdmf()
            self._f.close()
            self._f = None
