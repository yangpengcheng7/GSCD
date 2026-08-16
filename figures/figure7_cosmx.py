#!/usr/bin/env python3
"""Verify the frozen truth-only FOV selection and plot its source summary.

Among tumor-containing FOVs, selection minimizes distance from the median
ground-truth tumor fraction; ties use lexicographic FOV ID. No prediction,
method metric, baseline comparison, or visual judgment enters selection.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FROZEN_SEED = 44
FROZEN_FOV = "LUAD-13__FOV16"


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


def select_fov(frame: pd.DataFrame) -> pd.Series:
    eligible = frame.loc[frame.truth_tumor_fraction > 0].copy()
    median = eligible.truth_tumor_fraction.median()
    eligible["distance"] = (eligible.truth_tumor_fraction - median).abs()
    eligible = eligible.sort_values(["distance", "FOV"], kind="mergesort")
    return eligible.iloc[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-table", type=Path, default=ROOT / "results" / "cosmx_figure7_fov_selection.tsv")
    parser.add_argument("--prediction", type=Path, help="Frozen seed-44 prediction CSV[.gz]")
    parser.add_argument("--truth", type=Path, help="Frozen conditional truth CSV[.gz]")
    parser.add_argument("--spot-metadata", type=Path, help="CSV/TSV indexed by spot with a sample_id column")
    parser.add_argument("--patient-table", type=Path, default=ROOT / "results" / "cosmx_neutrophil_sensitivity_patient.tsv")
    parser.add_argument("--seed", type=int, default=FROZEN_SEED)
    parser.add_argument("--output", type=Path, default=ROOT / "figures" / "generated" / "figure7_cosmx_selection.png")
    args = parser.parse_args()
    if args.seed != FROZEN_SEED:
        raise ValueError("Figure 7 is frozen to seed 44 (median dataset-level JSD rank 3/5)")

    frame = pd.read_csv(args.selection_table, sep="\t")
    selected = select_fov(frame)
    if selected.FOV != FROZEN_FOV:
        raise AssertionError(f"truth-only selection returned {selected.FOV}, expected {FROZEN_FOV}")
    official = frame.loc[frame.selected.astype(str).str.lower().eq("true")]
    if len(official) != 1 or official.iloc[0].FOV != FROZEN_FOV:
        raise AssertionError("frozen source table selection flag is inconsistent")

    supplied = [args.prediction, args.truth, args.spot_metadata]
    if any(supplied) and not all(supplied):
        raise ValueError("full Figure 7 requires --prediction, --truth, and --spot-metadata together")
    if all(supplied):
        pred = pd.read_csv(args.prediction, index_col=0)
        truth = pd.read_csv(args.truth, index_col=0)
        sep = "\t" if args.spot_metadata.suffix.lower() in {".tsv", ".txt"} else ","
        meta = pd.read_csv(args.spot_metadata, sep=sep, index_col=0)
        spot_ids = meta.index[meta.sample_id.astype(str) == FROZEN_FOV]
        spot_ids = spot_ids.intersection(pred.index).intersection(truth.index)
        fig = plt.figure(figsize=(9, 5.8), constrained_layout=True)
        grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.2])
        for row, cell_type in enumerate(["Tumor", "Macrophage"]):
            vmax = max(float(np.quantile(np.r_[truth.loc[spot_ids, cell_type], pred.loc[spot_ids, cell_type]], 0.98)), 1e-4)
            map_panel(fig.add_subplot(grid[row, 0]), truth.loc[spot_ids], cell_type, f"{cell_type} conditional truth", vmax)
            map_panel(fig.add_subplot(grid[row, 1]), pred.loc[spot_ids], cell_type, f"{cell_type} GSCD (seed 44)", vmax)
        ax = fig.add_subplot(grid[:, 2])
        patient = pd.read_csv(args.patient_table, sep="\t")
        order = patient.groupby("method").conditional_JSD.mean().sort_values().index
        colors = {"GSCD": "#0072B2", "cell2location": "#6B7280", "DestVI": "#9CA3AF", "Tangram": "#C7CDD4"}
        rng = np.random.default_rng(20260816)
        for xval, method in enumerate(order):
            values = patient.loc[patient.method == method, "conditional_JSD"].to_numpy()
            ax.scatter(np.full(len(values), xval) + rng.uniform(-0.07, 0.07, len(values)), values,
                       s=28, color=colors[method], edgecolor="black", linewidth=0.3)
            ax.hlines(values.mean(), xval - 0.22, xval + 0.22, colors="black", linewidth=1.3)
        ax.set_xticks(range(len(order)), order, rotation=25, ha="right")
        ax.set_ylabel("Patient-level conditional JSD")
        ax.set_title("Five patients; five-seed means", fontsize=9)
    else:
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        plot = frame.sort_values("truth_tumor_fraction").reset_index(drop=True)
        ax.scatter(plot.index + 1, plot.truth_tumor_fraction, s=10, alpha=0.45, label="eligible FOV")
        idx = int(plot.index[plot.FOV == FROZEN_FOV][0]) + 1
        ax.scatter([idx], [selected.truth_tumor_fraction], s=65, color="#b84b4b", label=FROZEN_FOV)
        ax.axhline(frame.loc[frame.truth_tumor_fraction > 0, "truth_tumor_fraction"].median(), color="black", linestyle="--", linewidth=0.8)
        ax.set_xlabel("Tumor-containing FOV ordered by truth tumor fraction")
        ax.set_ylabel("Ground-truth tumor fraction")
        ax.set_title("Figure 7 deterministic truth-only FOV selection")
        ax.legend(frameon=False)
        fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    print(f"{args.output}\nselected={FROZEN_FOV}; seed={FROZEN_SEED}")


if __name__ == "__main__":
    main()
