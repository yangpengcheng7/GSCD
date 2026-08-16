#!/usr/bin/env python3
"""Regenerate the frozen STARmap all-type panel used with Figure 6.

Seed 22 was selected before plotting as the median-JSD seed (rank 3/5).
The eL6 and Oligo examples are illustrative neuronal/glial examples; they are
not claimed to be objectively representative or best-performing selections.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FROZEN_SEED = 22


def parse_xy(index: pd.Index) -> tuple[np.ndarray, np.ndarray]:
    xy = index.to_series().str.extract(r"__x(-?\d+)_y(-?\d+)$")
    if xy.isna().any().any():
        raise ValueError("spot IDs must end with __x<integer>_y<integer>")
    return xy[0].astype(float).to_numpy(), xy[1].astype(float).to_numpy()


def map_panel(ax, frame: pd.DataFrame, cell_type: str, title: str, vmax: float) -> None:
    x, y = parse_xy(frame.index)
    ax.scatter(x, -y, c=frame[cell_type], s=14, marker="s", linewidths=0,
               cmap="viridis", vmin=0, vmax=vmax, rasterized=True)
    ax.set_title(title, fontsize=8)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=ROOT / "results" / "starmap_all_type_pcc.tsv")
    parser.add_argument("--prediction", type=Path, help="Frozen seed-22 prediction CSV[.gz]")
    parser.add_argument("--truth", type=Path, help="Frozen aligned truth CSV[.gz]")
    parser.add_argument("--seed", type=int, default=FROZEN_SEED)
    parser.add_argument("--output", type=Path, default=ROOT / "figures" / "generated" / "figure6_starmap.png")
    args = parser.parse_args()
    if args.seed != FROZEN_SEED:
        raise ValueError("Figure 6 is frozen to seed 22 (median-JSD rank 3/5)")

    frame = pd.read_csv(args.summary, sep="\t").sort_values("mean_PCC")
    colors = ["#b84b4b" if value < 0 else "#3b78a8" for value in frame.mean_PCC]
    if bool(args.prediction) != bool(args.truth):
        raise ValueError("provide both --prediction and --truth, or neither")
    if args.prediction:
        pred = pd.read_csv(args.prediction, index_col=0)
        truth = pd.read_csv(args.truth, index_col=0)
        pred = pred.loc[truth.index, truth.columns]
        fig = plt.figure(figsize=(10, 5.4), constrained_layout=True)
        grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.25])
        for row, cell_type in enumerate(["eL6", "Oligo"]):
            vmax = max(float(np.quantile(np.r_[truth[cell_type], pred[cell_type]], 0.98)), 1e-4)
            map_panel(fig.add_subplot(grid[row, 0]), truth, cell_type, f"{cell_type} truth", vmax)
            map_panel(fig.add_subplot(grid[row, 1]), pred, cell_type, f"{cell_type} GSCD (seed 22)", vmax)
        ax = fig.add_subplot(grid[:, 2])
    else:
        fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.barh(frame.cell_type, frame.mean_PCC, xerr=frame.SD_across_seeds, color=colors, alpha=0.9)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("PCC (mean across five seeds; error bar = SD)")
    ax.set_ylabel("STARmap harmonized cell type")
    ax.set_title("All evaluated STARmap types")
    if not args.prediction:
        fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    print(args.output)


if __name__ == "__main__":
    main()
