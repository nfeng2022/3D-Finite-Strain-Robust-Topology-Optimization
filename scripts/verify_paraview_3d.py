#!/usr/bin/env python3
"""Validate all 3D ParaView XDMF 2.0 (.xmf) Hexahedron archives using pvpython.

Run via ParaView's bundled Python interpreter, e.g.:
    pvpython scripts/verify_paraview_3d.py

Checks that each ``.xmf`` file exists, loads cleanly via ``XDMFReader``, contains
non-zero Hexahedron cells, points, and timesteps, and reports all cell/point arrays.
"""

from pathlib import Path
from paraview.simple import XDMFReader, UpdatePipeline

# ==============================================================================
# ARCHIVE LIST TO VERIFY
# ==============================================================================

REPO_ROOT = Path(__file__).resolve().parents[1]
XMF_FILES = [
    REPO_ROOT / "examples/pinned_column_3d/results/coarse_python_det/pinned_column_3d_det_coarse.xmf",
    REPO_ROOT / "examples/pinned_column_3d/results/coarse_python_robust/pinned_column_3d_robust_coarse.xmf",
    REPO_ROOT / "examples/pinned_column_3d/results/fine_cpp_det/pinned_column_3d_det_fine.xmf",
    REPO_ROOT / "examples/pinned_column_3d/results/fine_cpp_robust/pinned_column_3d_robust_fine.xmf",
]

# ==============================================================================
# PARAVIEW XDMF PIPELINE VALIDATION LOOP
# ==============================================================================

ok = 0
for p in XMF_FILES:
    assert p.exists(), f"Missing XDMF file: {p}"
    # Load XDMF temporal collection and force pipeline execution to verify HDF5 links
    rdr = XDMFReader(FileNames=[str(p)])
    UpdatePipeline(proxy=rdr)
    info = rdr.GetDataInformation()
    ncells = info.GetNumberOfCells()
    npts = info.GetNumberOfPoints()
    tsteps = list(rdr.TimestepValues)
    c_arrs = [info.GetCellDataInformation().GetArrayInformation(i).GetName()
              for i in range(info.GetCellDataInformation().GetNumberOfArrays())]
    p_arrs = [info.GetPointDataInformation().GetArrayInformation(i).GetName()
              for i in range(info.GetPointDataInformation().GetNumberOfArrays())]
    assert ncells > 0 and npts > 0 and len(tsteps) > 0
    print(f"[PARAVIEW OK] {p.name}: {ncells} Hexahedra, {npts} nodes, {len(tsteps)} timesteps | Cell={c_arrs}, Point={p_arrs}")
    ok += 1

print(f"\nALL {ok}/{len(XMF_FILES)} 3D ParaView XDMF archives validated successfully!")
