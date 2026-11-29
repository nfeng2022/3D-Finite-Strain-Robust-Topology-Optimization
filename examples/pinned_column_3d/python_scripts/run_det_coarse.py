"""Main Python Script — 3D Pinned Column (Coarse Mesh, Deterministic TO)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_DIR = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "python"), str(EXAMPLE_DIR / "model_property_cards")):
    if p not in sys.path:
        sys.path.insert(0, p)

import det_property_card as card
from rto3d.optimizer import TopologyOptimizer3D
from rto3d.visualization import (
    generate_3d_comparison_gif,
    generate_3d_optimization_gif,
    render_3d_summary_png,
)


def main(mesh_file=None, max_loop=None, save_interval=None, print_every: int = 10):
    mesh, cfg = card.build_problem(mesh_file=mesh_file, max_loop=max_loop, save_interval=save_interval)
    card.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    res = TopologyOptimizer3D(mesh, cfg).run(
        output_prefix=card.RESULTS_DIR / card.CASE_NAME,
        print_every=print_every,
    )
    generate_3d_optimization_gif(
        res.h5_path,
        card.ANIM_DIR / "pinned_column_3d_coarse_det.gif",
        title="3D Pinned Column (Coarse 10x10x30) — Deterministic TO",
        base_rgb=(0.18, 0.42, 0.78),
    )
    rob_h5 = EXAMPLE_DIR / "results" / "coarse_python_robust" / "pinned_column_3d_robust_coarse.h5"
    if rob_h5.exists():
        try:
            render_3d_summary_png(
                res.h5_path, rob_h5, card.ANIM_DIR / "pinned_column_3d_coarse_summary.png",
                det_label="Deterministic 3D (10x10x30)",
                rob_label="Robust 3D (10x10x30, Material UQ)",
            )
            generate_3d_comparison_gif(
                res.h5_path, rob_h5, card.ANIM_DIR / "pinned_column_3d_coarse_comparison.gif",
                example_title="3D Pinned Column (Coarse 10x10x30): Deterministic vs. Robust TO",
            )
        except OSError:
            pass
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Coarse 3D Pinned Column Deterministic TO (Python)")
    parser.add_argument("--mesh-file", type=str, default=None)
    parser.add_argument("--max-loop", type=int, default=None)
    parser.add_argument("--save-interval", type=int, default=None)
    args = parser.parse_args()
    main(args.mesh_file, args.max_loop, args.save_interval)
