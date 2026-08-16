#!/usr/bin/env python3
"""Plot frozen CosMx conditional versus full-truth missing-type sensitivity."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=ROOT / "results" / "cosmx_neutrophil_sensitivity.tsv")
    parser.add_argument("--output", type=Path, default=ROOT / "figures" / "generated" / "supplementary_figure_s2.png")
    args = parser.parse_args()
    frame = pd.read_csv(args.table, sep="\t")
    labels = {"CURRENT_CONDITIONAL": "Conditional", "FULL_TRUTH_PENALIZED": "Full truth + zero neutrophil prediction"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, metric in zip(axes, ["JSD", "Hellinger"]):
        wide = frame.pivot(index="method", columns="evaluation_definition", values=metric)
        wide = wide[["CURRENT_CONDITIONAL", "FULL_TRUTH_PENALIZED"]].rename(columns=labels)
        wide.plot.bar(ax=ax, color=["#3b78a8", "#d18b47"])
        ax.set_ylabel(metric)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=25)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("CosMx missing-neutrophil sensitivity (all frozen methods)")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    print(args.output)


if __name__ == "__main__":
    main()
