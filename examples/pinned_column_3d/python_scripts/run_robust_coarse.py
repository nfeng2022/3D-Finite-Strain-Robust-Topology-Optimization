"""Main Python Script — 3D Pinned Column (Coarse Mesh, Robust TO).

Loads material-UQ parameters from ``robust_property_card.py``, runs the 3D robust
finite-strain topology optimizer (2nd-order perturbation UQ + coupled adjoints),
writes HDF5/XDMF + ``.log`` outputs, and renders GIF / PNG comparison visuals.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# ==============================================================================
# MODULE PATH SETUP & IMPORTS
# ==============================================================================

REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_DIR = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "python"), str(EXAMPLE_DIR / "model_property_cards")):
    if p not in sys.path:
        sys.path.insert(0, p)

import robust_property_card as card
from rto3d.optimizer import TopologyOptimizer3D
from rto3d.visualization import (
    generate_3d_comparison_gif,
    generate_3d_optimization_gif,
    render_3d_summary_png,
)


# ==============================================================================
# MAIN OPTIMIZATION & POST-PROCESSING PIPELINE
# ==============================================================================

def main(mesh_file=None, max_loop=None, save_interval=None, print_every: int = 10):
    """Run robust 3D pinned-column optimization and render visual summaries."""
    # --- Sub-step 1: Build FE mesh and robust ProblemConfig3D from property card ---
    mesh, cfg = card.build_problem(mesh_file=mesh_file, max_loop=max_loop, save_interval=save_interval)
    card.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Sub-step 2: Execute 3D robust topology optimization and stream HDF5/XDMF + .log ---
    res = TopologyOptimizer3D(mesh, cfg).run(
        output_prefix=card.RESULTS_DIR / card.CASE_NAME,
        print_every=print_every,
    )

    # --- Sub-step 3: Render standalone robust GIF and paired Det-vs-Robust visuals ---
    generate_3d_optimization_gif(
        res.h5_path,
        card.ANIM_DIR / "pinned_column_3d_coarse_robust.gif",
        title="3D Pinned Column (Coarse 10x10x30) — Robust TO (Material UQ)",
        base_rgb=(0.78, 0.18, 0.20),
    )
    det_h5 = EXAMPLE_DIR / "results" / "coarse_python_det" / "pinned_column_3d_det_coarse.h5"
    if det_h5.exists():
        render_3d_summary_png(
            det_h5, res.h5_path, card.ANIM_DIR / "pinned_column_3d_coarse_summary.png",
            det_label="Deterministic 3D (10x10x30)",
            rob_label="Robust 3D (10x10x30, Material UQ)",
        )
        generate_3d_comparison_gif(
            det_h5, res.h5_path, card.ANIM_DIR / "pinned_column_3d_coarse_comparison.gif",
            example_title="3D Pinned Column (Coarse 10x10x30): Deterministic vs. Robust TO",
        )
    return res


# ==============================================================================
# COMMAND-LINE INTERFACE
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Coarse 3D Pinned Column Robust TO (Python)")
    parser.add_argument("--mesh-file", type=str, default=None)       # Override path to FEAP .txt mesh (default: 10x10x30)
    parser.add_argument("--max-loop", type=int, default=None)        # Override maximum MMA iterations (default: 280)
    parser.add_argument("--save-interval", type=int, default=None)   # Override HDF5 snapshot stride (default: every 5 iters)
    args = parser.parse_args()
    main(args.mesh_file, args.max_loop, args.save_interval)
