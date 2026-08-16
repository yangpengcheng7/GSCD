#!/usr/bin/env python3
"""Aggregate cell-resolved spatial expression into auditable pseudo-spots.

The adapter uses a fixed axis-aligned grid and writes both pseudo-ST expression
and exact cell-count composition. Grid scales must be declared before running;
the script never selects a scale from deconvolution performance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def _stable_uniform(value: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{value}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def deterministic_reference_mask(cell_ids: pd.Series, fraction: float, seed: int) -> np.ndarray:
    if not 0 <= fraction < 1:
        raise ValueError("reference_fraction must be in [0, 1)")
    return np.array([_stable_uniform(str(x), seed) < fraction for x in cell_ids], dtype=bool)


def aggregate_grid(
    expression: sparse.spmatrix | np.ndarray,
    cells: pd.DataFrame,
    genes: pd.Index,
    grid_size: float,
    output_dir: Path,
    scale_name: str,
) -> dict:
    if grid_size <= 0:
        raise ValueError("grid_size must be positive")
    required = {"cell_id", "x", "y", "cell_type", "sample_id"}
    missing = sorted(required - set(cells.columns))
    if missing:
        raise ValueError(f"Missing cell metadata columns: {missing}")
    if len(cells) != expression.shape[0]:
        raise ValueError("Cell metadata and expression row counts differ")
    if cells["cell_id"].duplicated().any():
        raise ValueError("Duplicate cell_id values")

    cells = cells.reset_index(drop=True).copy()
    x0 = cells["x"].min()
    y0 = cells["y"].min()
    cells["grid_x"] = np.floor((cells["x"] - x0) / grid_size).astype(int)
    cells["grid_y"] = np.floor((cells["y"] - y0) / grid_size).astype(int)
    cells["spot_id"] = (
        cells["sample_id"].astype(str)
        + "__"
        + scale_name
        + "__x"
        + cells["grid_x"].astype(str)
        + "_y"
        + cells["grid_y"].astype(str)
    )

    spot_codes, spot_ids = pd.factorize(cells["spot_id"], sort=True)
    n_spots = len(spot_ids)
    assignment = sparse.csr_matrix(
        (np.ones(len(cells), dtype=np.float32), (spot_codes, np.arange(len(cells)))),
        shape=(n_spots, len(cells)),
    )
    expr = expression if sparse.issparse(expression) else sparse.csr_matrix(expression)
    spot_expression = (assignment @ expr).tocsr()

    types = pd.Index(sorted(cells["cell_type"].astype(str).unique()), name="cell_type")
    type_codes = types.get_indexer(cells["cell_type"].astype(str))
    cell_type_onehot = sparse.csr_matrix(
        (np.ones(len(cells), dtype=np.int32), (np.arange(len(cells)), type_codes)),
        shape=(len(cells), len(types)),
    )
    counts = (assignment @ cell_type_onehot).toarray().astype(int)
    totals = counts.sum(axis=1)
    composition = counts / totals[:, None]

    grouped = cells.groupby("spot_id", sort=True, observed=True)
    spot_meta = grouped.agg(
        sample_id=("sample_id", "first"),
        x=("x", "mean"),
        y=("y", "mean"),
        n_cells=("cell_id", "size"),
        n_cell_types=("cell_type", "nunique"),
    ).reindex(spot_ids)
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -(composition * np.log(np.clip(composition, 1e-12, 1))).sum(axis=1)
    spot_meta["composition_entropy"] = entropy
    spot_meta["grid_size"] = grid_size
    spot_meta["scale"] = scale_name

    output_dir.mkdir(parents=True, exist_ok=True)
    obs = spot_meta.copy()
    obs.index = pd.Index(spot_ids.astype(str), name="spot_id")
    var = pd.DataFrame(index=pd.Index(genes.astype(str), name="gene"))
    adata = ad.AnnData(X=spot_expression, obs=obs, var=var)
    adata.obsm["spatial"] = obs[["x", "y"]].to_numpy()
    adata.uns["pseudo_spot_definition"] = {
        "geometry": "axis_aligned_square_grid",
        "grid_size": float(grid_size),
        "scale": scale_name,
        "scale_selection": "predefined_before_model_evaluation",
    }
    adata.write_h5ad(output_dir / "pseudo_st.h5ad")

    pd.DataFrame(composition, index=obs.index, columns=types).to_csv(output_dir / "true_composition.csv")
    pd.DataFrame(counts, index=obs.index, columns=types).to_csv(output_dir / "true_cell_counts.csv")
    cells[["cell_id", "spot_id", "sample_id", "cell_type", "x", "y"]].to_csv(
        output_dir / "cell_to_spot.csv", index=False
    )
    spot_meta.to_csv(output_dir / "spot_metadata.csv")

    summary = {
        "scale": scale_name,
        "grid_size": float(grid_size),
        "n_cells": int(len(cells)),
        "n_spots": int(n_spots),
        "n_genes": int(len(genes)),
        "n_cell_types": int(len(types)),
        "mean_cells_per_spot": float(spot_meta["n_cells"].mean()),
        "median_cells_per_spot": float(spot_meta["n_cells"].median()),
        "mean_types_per_spot": float(spot_meta["n_cell_types"].mean()),
        "mean_entropy": float(spot_meta["composition_entropy"].mean()),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-h5ad", required=True)
    parser.add_argument("--celltype-column", default="cell_type")
    parser.add_argument("--sample-column", default="sample_id")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--scale", action="append", required=True, help="NAME:GRID_SIZE")
    args = parser.parse_args()

    adata = ad.read_h5ad(args.input_h5ad)
    cells = pd.DataFrame(
        {
            "cell_id": adata.obs_names.astype(str),
            "x": adata.obsm["spatial"][:, 0],
            "y": adata.obsm["spatial"][:, 1],
            "cell_type": adata.obs[args.celltype_column].astype(str).to_numpy(),
            "sample_id": adata.obs[args.sample_column].astype(str).to_numpy(),
        }
    )
    summaries = []
    for spec in args.scale:
        name, raw_size = spec.split(":", 1)
        summaries.append(
            aggregate_grid(adata.X, cells, adata.var_names, float(raw_size), Path(args.output_dir) / name, name)
        )
    Path(args.output_dir, "all_scales_summary.json").write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    main()
