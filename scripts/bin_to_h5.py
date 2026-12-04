#!/usr/bin/env python3
"""Convert C++17 .rto3d.bin binary archive into compressed ParaView .h5 + .xmf
matching the exact HDF5/XDMF schema produced by the Python rto3d engine."""

from __future__ import annotations

import argparse
import os
import struct
import sys
from pathlib import Path
import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))


# ==============================================================================
# BINARY SCHEMA CONSTANTS (17-COLUMN SCALAR HISTORY MATRIX)
# ==============================================================================

# Column layout of each 17-double history row emitted by the C++17 solver
HISTORY_COLS = [
    "iteration", "objective", "mean_compliance", "std_compliance",
    "volume_fraction", "change_x", "change_f", "p_simp", "p_simpL",
    "beta", "c_final", "num_c_updates", "fea_steps",
    "fea_nr", "fea_time", "uq_adj_time", "iter_time",
]


# ==============================================================================
# RTO3DB01 BINARY ARCHIVE PARSER
# ==============================================================================

def read_rto3d_bin(bin_path: str) -> dict:
    """Read a C++17 ``RTO3DB01`` binary archive into a dictionary of NumPy arrays."""
    with open(bin_path, "rb") as f:
        # --- Sub-step 1: Validate magic header and unpack 7 integer dimensions ---
        magic = f.read(8)
        if magic != b"RTO3DB01":
            raise ValueError(f"Invalid magic header in {bin_path}: {magic!r}")
        nnodes, nele, nelx, nely, nelz, nhist, nsnaps = struct.unpack("<7i", f.read(28))
        ndof = 3 * nnodes

        # --- Sub-step 2: Read static mesh coordinates, H8 connectivity, and scalar history ---
        coords = np.frombuffer(f.read(nnodes * 3 * 8), dtype=np.float64).reshape(nnodes, 3).copy()
        conn = np.frombuffer(f.read(nele * 8 * 4), dtype=np.int32).reshape(nele, 8).copy()

        hist_raw = np.frombuffer(f.read(nhist * 17 * 8), dtype=np.float64).reshape(nhist, 17).copy()
        history = {name: hist_raw[:, j] for j, name in enumerate(HISTORY_COLS)}

        # --- Sub-step 3: Read intermediate and final 3D field snapshots ---
        snapshots = {}
        for _ in range(nsnaps):
            (it,) = struct.unpack("<i", f.read(4))
            xPhys = np.frombuffer(f.read(nele * 8), dtype=np.float64).copy()
            u = np.frombuffer(f.read(ndof * 8), dtype=np.float64).copy()
            eleEnergy = np.frombuffer(f.read(nele * 8), dtype=np.float64).copy()
            snapshots[int(it)] = {"xPhys": xPhys, "u": u, "eleEnergy": eleEnergy}

        (final_it,) = struct.unpack("<i", f.read(4))
        final_xPhys = np.frombuffer(f.read(nele * 8), dtype=np.float64).copy()
        final_u = np.frombuffer(f.read(ndof * 8), dtype=np.float64).copy()
        final_eleEnergy = np.frombuffer(f.read(nele * 8), dtype=np.float64).copy()

    return {
        "nnodes": nnodes,
        "nele": nele,
        "nelx": nelx,
        "nely": nely,
        "nelz": nelz,
        "coords": coords,
        "conn": conn,
        "history": history,
        "snapshots": snapshots,
        "final": {"iter": final_it, "xPhys": final_xPhys, "u": final_u, "eleEnergy": final_eleEnergy},
    }


# ==============================================================================
# HDF5 + PARAVIEW XDMF 2.0 WRITER
# ==============================================================================

def write_h5_xdmf_from_bin(bin_path: str, prefix: str, name: str = "rto3d_cpp") -> tuple[str, str]:
    """Convert ``bin_path`` into compressed ``<prefix>.h5`` and temporal ``<prefix>.xmf``."""
    data = read_rto3d_bin(bin_path)
    h5_path = prefix + ".h5"
    xmf_path = prefix + ".xmf"
    h5_rel = os.path.basename(h5_path)
    nn, ne = data["nnodes"], data["nele"]

    # --- Sub-step 1: Write compressed HDF5 datasets (/mesh, /history, /steps/iter_XXXX) ---
    Path(h5_path).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5_path, "w") as f:
        f.attrs["name"] = name
        f.attrs["dimension"] = 3
        f.attrs["engine"] = "cpp17"

        mg = f.create_group("mesh")
        mg.create_dataset("nodes", data=np.ascontiguousarray(data["coords"], dtype=np.float64))
        mg.create_dataset("connectivity", data=np.ascontiguousarray(data["conn"], dtype=np.int32))
        mg.attrs["nelx"] = int(data["nelx"])
        mg.attrs["nely"] = int(data["nely"])
        mg.attrs["nelz"] = int(data["nelz"])
        mg.attrs["nnodes"] = int(nn)
        mg.attrs["nele"] = int(ne)

        hg = f.create_group("history")
        for k, arr in data["history"].items():
            hg.create_dataset(k, data=np.asarray(arr, dtype=np.float64))

        sg_root = f.create_group("steps")
        snap_iters = sorted(data["snapshots"].keys())
        if data["final"]["iter"] not in data["snapshots"]:
            data["snapshots"][data["final"]["iter"]] = {
                "xPhys": data["final"]["xPhys"],
                "u": data["final"]["u"],
                "eleEnergy": data["final"]["eleEnergy"],
            }
            snap_iters.append(data["final"]["iter"])
            snap_iters = sorted(set(snap_iters))

        for it in snap_iters:
            s = data["snapshots"][it]
            g = sg_root.create_group(f"iter_{it:04d}")
            g.attrs["iteration"] = int(it)
            g.create_dataset("density", data=s["xPhys"], compression="gzip", compression_opts=4)
            g.create_dataset(
                "displacement",
                data=np.ascontiguousarray(s["u"].reshape(nn, 3), dtype=np.float64),
                compression="gzip",
                compression_opts=4,
            )
            g.create_dataset("strain_energy", data=s["eleEnergy"], compression="gzip", compression_opts=4)

    # --- Sub-step 2: Emit ParaView XDMF 2.0 Hexahedron temporal collection XML ---
    lines = [
        '<?xml version="1.0" ?>',
        '<!DOCTYPE Xdmf SYSTEM "Xdmf.dtd" []>',
        '<Xdmf Version="2.0">',
        '  <Domain>',
        '    <Grid Name="TimeSeries" GridType="Collection" CollectionType="Temporal">',
    ]
    for it in snap_iters:
        grp = f"steps/iter_{it:04d}"
        lines.extend([
            f'      <Grid Name="Iteration_{it:04d}" GridType="Uniform">',
            f'        <Time Value="{it}" />',
            f'        <Topology TopologyType="Hexahedron" NumberOfElements="{ne}">',
            f'          <DataItem Dimensions="{ne} 8" NumberType="Int" Format="HDF">{h5_rel}:/mesh/connectivity</DataItem>',
            '        </Topology>',
            '        <Geometry GeometryType="XYZ">',
            f'          <DataItem Dimensions="{nn} 3" NumberType="Float" Precision="8" Format="HDF">{h5_rel}:/mesh/nodes</DataItem>',
            '        </Geometry>',
            '        <Attribute Name="Density" AttributeType="Scalar" Center="Cell">',
            f'          <DataItem Dimensions="{ne}" NumberType="Float" Precision="8" Format="HDF">{h5_rel}:/{grp}/density</DataItem>',
            '        </Attribute>',
            '        <Attribute Name="StrainEnergy" AttributeType="Scalar" Center="Cell">',
            f'          <DataItem Dimensions="{ne}" NumberType="Float" Precision="8" Format="HDF">{h5_rel}:/{grp}/strain_energy</DataItem>',
            '        </Attribute>',
            '        <Attribute Name="Displacement" AttributeType="Vector" Center="Node">',
            f'          <DataItem Dimensions="{nn} 3" NumberType="Float" Precision="8" Format="HDF">{h5_rel}:/{grp}/displacement</DataItem>',
            '        </Attribute>',
            '      </Grid>',
        ])
    lines.extend([
        '    </Grid>',
        '  </Domain>',
        '</Xdmf>',
        '',
    ])
    Path(xmf_path).write_text("\n".join(lines), encoding="utf-8")
    return h5_path, xmf_path


# ==============================================================================
# COMMAND-LINE INTERFACE
# ==============================================================================

def main():
    """CLI wrapper converting one ``.rto3d.bin`` archive to ``.h5`` + ``.xmf``."""
    parser = argparse.ArgumentParser(description="Convert .rto3d.bin to ParaView .h5 + .xmf")
    parser.add_argument("bin_path", help="Path to .rto3d.bin file")
    parser.add_argument("--out-prefix", default=None, help="Output prefix (default: strip .rto3d.bin)")
    parser.add_argument("--name", default="rto3d_cpp", help="Dataset name attribute")
    args = parser.parse_args()

    bin_path = args.bin_path
    if args.out_prefix:
        prefix = args.out_prefix
    elif bin_path.endswith(".rto3d.bin"):
        prefix = bin_path[: -len(".rto3d.bin")]
    else:
        prefix = os.path.splitext(bin_path)[0]

    h5_path, xmf_path = write_h5_xdmf_from_bin(bin_path, prefix, name=args.name)
    print(f"Converted {bin_path} -> {h5_path} ({os.path.getsize(h5_path)/1e6:.2f} MB) & {xmf_path}")


if __name__ == "__main__":
    main()
