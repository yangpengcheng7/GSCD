#!/usr/bin/env python3
"""Prepare the verified CosMx NSCLC h5ad as a G2 pseudo-spot benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from build_pseudospots import aggregate_grid, deterministic_reference_mask


SCALES_SOURCE_UNITS = {"small": 150.0, "visium_like": 300.0, "large": 600.0}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-h5ad", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--ideal-reference-fraction", type=float, default=0.20)
    parser.add_argument("--split-seed", type=int, default=20260814)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    data = ad.read_h5ad(args.input_h5ad)
    required_obs = {"sample", "fov", "patient", "cell_type"}
    if not required_obs.issubset(data.obs.columns):
        raise ValueError(f"missing obs columns: {sorted(required_obs - set(data.obs.columns))}")
    if "spatial" not in data.obsm or "counts" not in data.layers:
        raise ValueError("CosMx h5ad must contain obsm['spatial'] and layers['counts']")
    if data.obs_names.duplicated().any() or data.var_names.duplicated().any():
        raise ValueError("duplicate cell or gene identifiers")
    if not np.isfinite(data.obsm["spatial"]).all():
        raise ValueError("non-finite spatial coordinates")
    cells = pd.DataFrame({
        "cell_id": data.obs_names.astype(str),
        "x": data.obsm["spatial"][:, 0],
        "y": data.obsm["spatial"][:, 1],
        "cell_type": data.obs["cell_type"].astype(str).to_numpy(),
        "sample_id": (data.obs["sample"].astype(str) + "__FOV" + data.obs["fov"].astype(str)).to_numpy(),
    })
    ref_mask = deterministic_reference_mask(cells["cell_id"], args.ideal_reference_fraction, args.split_seed)
    ref_obs = data.obs.loc[ref_mask, ["sample", "fov", "patient", "cell_type"]].copy()
    ref_obs["sample_id"] = ref_obs["sample"].astype(str) + "__FOV" + ref_obs["fov"].astype(str)
    ad.AnnData(X=data.layers["counts"][ref_mask], obs=ref_obs, var=data.var.copy()).write_h5ad(
        output / "ideal_reference_20pct_same_dataset.h5ad", compression="gzip"
    )
    summaries = []
    for name, grid_size in SCALES_SOURCE_UNITS.items():
        summaries.append(
            aggregate_grid(data.layers["counts"][~ref_mask], cells.loc[~ref_mask].reset_index(drop=True),
                           data.var_names, grid_size, output / name, name)
        )
    report = {
        "source": "Figshare 25976224 v2 derivative of He et al. CosMx NSCLC",
        "source_cells": int(data.n_obs), "genes": int(data.n_vars),
        "patients": int(data.obs["patient"].nunique()), "sections": int(data.obs["sample"].nunique()),
        "fovs": int((data.obs["sample"].astype(str) + "__" + data.obs["fov"].astype(str)).nunique()),
        "cell_types": int(data.obs["cell_type"].nunique()),
        "expression_layer": "counts", "reference_class": "ideal_same_dataset_disjoint_cells",
        "same_cell_leakage": False, "split_seed": args.split_seed,
        "predefined_scales": SCALES_SOURCE_UNITS, "all_scales": summaries,
        "evidence_boundary": "G2 only until an independent NSCLC scRNA reference is harmonized and passes leakage QA.",
    }
    (output / "preprocessing_metadata.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# GOLD010 INGESTION QA", "",
        f"- Cells: {data.n_obs:,}", f"- Genes: {data.n_vars:,}",
        f"- Patients: {report['patients']}", f"- Sections: {report['sections']}",
        f"- FOV groups: {report['fovs']}", f"- Cell types: {report['cell_types']}",
        "- Raw count layer used: PASS", "- Spatial coordinates finite: PASS", "- Cell IDs unique: PASS", "",
        "Evidence class remains G2 because the current reference is a disjoint cell split from the same CosMx object.", "",
    ]
    (output / "GOLD010_INGESTION_QA.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
