#!/usr/bin/env python3
"""Convert C++ .rto3d.bin outputs to ParaView .h5/.xmf and render all 3D summary PNGs and GIFs.

Batch post-processing pipeline for the 3D Pinned Column benchmark (both fine 40x40x120
C++17 GMG runs and coarse 10x10x30 Python runs), writing publication-ready visuals into
``docs/animations/``.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

# Add rto3d package and helper scripts directory to sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from bin_to_h5 import write_h5_xdmf_from_bin
from rto3d.visualization import (
    generate_3d_comparison_gif,
    generate_3d_optimization_gif,
    render_3d_summary_png,
)


# ==============================================================================
# BATCH CONVERSION & 3D VISUALIZATION DRIVER
# ==============================================================================

def main():
    """Convert binary archives and render all coarse/fine pinned-column visual assets."""
    ex_dir = REPO_ROOT / "examples" / "pinned_column_3d"
    res_dir = ex_dir / "results"
    anim_dir = REPO_ROOT / "docs" / "animations"
    anim_dir.mkdir(parents=True, exist_ok=True)

    # --- Step 1: Convert fine C++ binary archives (.rto3d.bin) to ParaView .h5 + .xmf ---
    fine_det_bin = res_dir / "fine_cpp_det" / "pinned_column_3d_det_fine.rto3d.bin"
    fine_rob_bin = res_dir / "fine_cpp_robust" / "pinned_column_3d_robust_fine.rto3d.bin"
    fine_det_h5 = res_dir / "fine_cpp_det" / "pinned_column_3d_det_fine.h5"
    fine_rob_h5 = res_dir / "fine_cpp_robust" / "pinned_column_3d_robust_fine.h5"

    if fine_det_bin.exists():
        write_h5_xdmf_from_bin(
            str(fine_det_bin),
            str(res_dir / "fine_cpp_det" / "pinned_column_3d_det_fine"),
            name="pinned_column_3d_det_fine",
        )
        print(f"Converted fine Det -> {fine_det_h5}")

    if fine_rob_bin.exists():
        write_h5_xdmf_from_bin(
            str(fine_rob_bin),
            str(res_dir / "fine_cpp_robust" / "pinned_column_3d_robust_fine"),
            name="pinned_column_3d_robust_fine",
        )
        print(f"Converted fine Robust -> {fine_rob_h5}")

    # --- Step 2: Render refined fine 40x40x120 3D visuals (raymarched iso-surfaces) ---
    if fine_det_h5.exists():
        generate_3d_optimization_gif(
            fine_det_h5,
            anim_dir / "pinned_column_3d_fine_det.gif",
            title="3D Pinned Column (Fine 40x40x120, C++17 GMG) — Deterministic TO",
            base_rgb=(0.18, 0.44, 0.82),
        )
    if fine_rob_h5.exists():
        generate_3d_optimization_gif(
            fine_rob_h5,
            anim_dir / "pinned_column_3d_fine_robust.gif",
            title="3D Pinned Column (Fine 40x40x120, C++17 GMG) — Robust TO (Material UQ)",
            base_rgb=(0.82, 0.18, 0.20),
        )
    if fine_det_h5.exists() and fine_rob_h5.exists():
        render_3d_summary_png(
            fine_det_h5,
            fine_rob_h5,
            anim_dir / "pinned_column_3d_fine_summary.png",
            det_label="Deterministic 3D (40x40x120, C++17 GMG)",
            rob_label="Robust 3D (40x40x120, C++17 GMG, Material UQ)",
        )
        generate_3d_comparison_gif(
            fine_det_h5,
            fine_rob_h5,
            anim_dir / "pinned_column_3d_fine_comparison.gif",
            example_title="3D Pinned Column (Fine 40x40x120, 192,000 H8): Deterministic vs. Robust TO",
            det_subtitle="Deterministic 3D (40x40x120)",
            rob_subtitle="Robust 3D (40x40x120, Mat UQ)",
        )

    # --- Step 3: Render coarse 10x10x30 Python 3D visuals (exterior voxel surfaces) ---
    coarse_det_h5 = res_dir / "coarse_python_det" / "pinned_column_3d_det_coarse.h5"
    coarse_rob_h5 = res_dir / "coarse_python_robust" / "pinned_column_3d_robust_coarse.h5"
    if coarse_det_h5.exists():
        generate_3d_optimization_gif(
            coarse_det_h5,
            anim_dir / "pinned_column_3d_coarse_det.gif",
            title="3D Pinned Column (Coarse 10x10x30, Python) — Deterministic TO",
            base_rgb=(0.18, 0.42, 0.78),
        )
    if coarse_rob_h5.exists():
        generate_3d_optimization_gif(
            coarse_rob_h5,
            anim_dir / "pinned_column_3d_coarse_robust.gif",
            title="3D Pinned Column (Coarse 10x10x30, Python) — Robust TO (Material UQ)",
            base_rgb=(0.78, 0.18, 0.20),
        )
    if coarse_det_h5.exists() and coarse_rob_h5.exists():
        render_3d_summary_png(
            coarse_det_h5,
            coarse_rob_h5,
            anim_dir / "pinned_column_3d_coarse_summary.png",
            det_label="Deterministic 3D (10x10x30, Python)",
            rob_label="Robust 3D (10x10x30, Python, Material UQ)",
        )
        generate_3d_comparison_gif(
            coarse_det_h5,
            coarse_rob_h5,
            anim_dir / "pinned_column_3d_coarse_comparison.gif",
            example_title="3D Pinned Column (Coarse 10x10x30, 3,000 H8): Deterministic vs. Robust TO",
            det_subtitle="Deterministic 3D (10x10x30)",
            rob_subtitle="Robust 3D (10x10x30, Mat UQ)",
        )

    # --- Step 4: Print inventory & file sizes of generated visual assets ---
    print("\nRendered visual assets:")
    for p in sorted(anim_dir.glob("*")):
        print(f"  {p.name:44s} {os.path.getsize(p)/1e6:6.2f} MB")


if __name__ == "__main__":
    main()
