#!/usr/bin/env python3
"""Prepare the public STARmap V1 h5ad using its provided fine annotation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import pandas as pd

from build_pseudospots import aggregate_grid, deterministic_reference_mask


SCALES_SOURCE_UNITS = {"small": 250.0, "visium_like": 500.0, "large": 1000.0}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--annotation", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--ideal-reference-fraction", type=float, default=0.20)
    parser.add_argument("--split-seed", type=int, default=20260814)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    data = ad.read_h5ad(args.h5ad)
    annot = pd.read_csv(args.annotation, sep="\t", index_col=0)
    annot = annot.reindex(data.obs_names)
    if annot["Annotation"].isna().any():
        raise ValueError("STARmap annotation does not cover all cells")
    obs = pd.DataFrame(
        {
            "cell_id": data.obs_names.astype(str),
            "x": data.obsm["spatial"][:, 0],
            "y": data.obsm["spatial"][:, 1],
            "cell_type": annot["Annotation"].astype(str).to_numpy(),
            "sample_id": "STARmap_BY3_1k",
        }
    )
    ref_mask = deterministic_reference_mask(obs["cell_id"], args.ideal_reference_fraction, args.split_seed)
    ref_obs = obs.loc[ref_mask].set_index("cell_id")[["cell_type", "sample_id"]]
    ad.AnnData(X=data.X[ref_mask], obs=ref_obs, var=data.var.copy()).write_h5ad(
        output / "ideal_reference_20pct_same_dataset.h5ad"
    )
    target_obs = obs.loc[~ref_mask].reset_index(drop=True)
    target_matrix = data.X[~ref_mask]
    summaries = []
    for name, size in SCALES_SOURCE_UNITS.items():
        summaries.append(
            aggregate_grid(target_matrix, target_obs, data.var_names, size, output / name, name)
        )
    metadata = {
        "source": "Zenodo 10698912, derived STARmap mouse visual cortex",
        "reference_class": "ideal_same_dataset_disjoint_cells",
        "same_cell_leakage": False,
        "split_seed": args.split_seed,
        "coordinate_unit": "source unit; physical scale not asserted",
        "predefined_scales": SCALES_SOURCE_UNITS,
        "all_scales": summaries,
    }
    (output / "preprocessing_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
