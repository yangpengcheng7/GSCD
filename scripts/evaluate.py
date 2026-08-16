#!/usr/bin/env python3
"""Evaluate a frozen prediction table against aligned composition truth."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from evaluation.metrics import metric_tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", required=True, type=Path)
    parser.add_argument("--truth", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--coverage",
        type=Path,
        help="Optional one-column retained-mass table; rows with coverage <= 0 are excluded.",
    )
    args = parser.parse_args()

    pred = pd.read_csv(args.prediction, index_col=0)
    truth = pd.read_csv(args.truth, index_col=0)
    common_spots = pred.index.intersection(truth.index)
    common_types = [x for x in pred.columns if x in truth.columns]
    pred = pred.loc[common_spots, common_types]
    truth = truth.loc[common_spots, common_types]
    if args.coverage:
        coverage = pd.read_csv(args.coverage, index_col=0).iloc[:, 0]
        keep = coverage.reindex(common_spots).fillna(0) > 0
        pred, truth = pred.loc[keep], truth.loc[keep]

    overall, spot, per_type = metric_tables(pred, truth)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics_overall.json").write_text(
        json.dumps(overall, indent=2) + "\n", encoding="utf-8"
    )
    spot.to_csv(args.output_dir / "metrics_per_spot.tsv", sep="\t")
    per_type.to_csv(args.output_dir / "metrics_per_celltype.tsv", sep="\t", index=False)
    print(json.dumps(overall, indent=2))


if __name__ == "__main__":
    main()
