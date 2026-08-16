#!/usr/bin/env python3
"""Build a balanced external VISp reference from official GSE115746 files."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse


def stable_key(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def target_genes(paths: list[str]) -> dict[str, str]:
    genes: dict[str, str] = {}
    for raw in paths:
        path = Path(raw)
        if path.suffix == ".loom":
            with h5py.File(path, "r") as h:
                values = h["row_attrs"]["Gene"][:]
                names = [x.decode() if isinstance(x, bytes) else str(x) for x in values]
        elif path.suffix == ".h5ad":
            names = list(ad.read_h5ad(path, backed="r").var_names.astype(str))
        elif path.name == "cortex_svz_expression.txt":
            names = pd.read_csv(path, sep=r"\s+", usecols=[0], header=None, skiprows=1).iloc[:, 0].astype(str).tolist()
        elif path.name.endswith("merFISH_3D_data_expression.txt.gz"):
            names = pd.read_csv(path, sep=r"\s+", usecols=[0], header=None, skiprows=1).iloc[:, 0].astype(str).str.strip('"').tolist()
        else:
            raise ValueError(f"Unsupported target gene source: {path}")
        for name in names:
            genes.setdefault(name.lower(), name)
    return genes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--counts", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--target-gene-source", action="append", required=True)
    parser.add_argument("--output-h5ad", required=True)
    parser.add_argument("--max-cells-per-subclass", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20260814)
    args = parser.parse_args()

    genes_needed = target_genes(args.target_gene_source)
    metadata = pd.read_csv(args.metadata)
    keep = (
        (metadata["organism"] == "Mus musculus")
        & (metadata["dissected_region"] == "VISp")
        & (metadata["sequencing_qc_pass_fail"] == "Pass")
        & metadata["cell_subclass"].notna()
        & ~metadata["cell_class"].isin(["Low Quality", "No Class"])
    )
    metadata = metadata.loc[keep].copy()
    with gzip.open(args.counts, "rt", newline="") as handle:
        count_header = next(csv.reader(handle))
    available_cells = set(count_header[1:])
    metadata = metadata.loc[metadata["sample_name"].astype(str).isin(available_cells)].copy()
    metadata["_key"] = [stable_key(args.seed, x) for x in metadata["sample_name"].astype(str)]
    metadata = (
        metadata.sort_values(["cell_subclass", "_key"])
        .groupby("cell_subclass", observed=True, group_keys=False)
        .head(args.max_cells_per_subclass)
        .drop(columns="_key")
    )
    wanted_cells = set(metadata["sample_name"].astype(str))

    rows: list[np.ndarray] = []
    gene_names: list[str] = []
    with gzip.open(args.counts, "rt", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        positions = [i for i, cell_id in enumerate(header[1:], start=1) if cell_id in wanted_cells]
        selected_ids = [header[i] for i in positions]
        if len(selected_ids) != len(wanted_cells):
            missing = wanted_cells - set(selected_ids)
            raise ValueError(f"Selected metadata cells missing after header filtering: {len(missing)}")
        for row in reader:
            gene = row[0]
            if gene.lower() not in genes_needed:
                continue
            rows.append(np.fromiter((int(float(row[i])) for i in positions), dtype=np.int32, count=len(positions)))
            gene_names.append(gene)

    if not rows:
        raise ValueError("No target genes found in GSE115746 count matrix")
    matrix = sparse.csr_matrix(np.vstack(rows).T)
    obs = metadata.set_index("sample_name").loc[selected_ids]
    obs = obs[["donor_id", "donor_sex", "dissected_region", "dissected_layer", "cell_class", "cell_subclass", "cell_cluster", "GEO_Sample"]]
    var = pd.DataFrame(index=pd.Index(gene_names, name="gene"))
    output = Path(args.output_h5ad)
    output.parent.mkdir(parents=True, exist_ok=True)
    result = ad.AnnData(X=matrix, obs=obs, var=var)
    result.uns["reference_provenance"] = {
        "accession": "GSE115746",
        "reference_independence": "external study and assay",
        "region": "VISp",
        "sampling": f"deterministic max {args.max_cells_per_subclass} cells per cell_subclass",
        "seed": args.seed,
        "target_truth_used": False,
    }
    result.write_h5ad(output)
    summary = {
        "n_cells": int(result.n_obs),
        "n_genes": int(result.n_vars),
        "n_subclasses": int(result.obs["cell_subclass"].nunique()),
        "accession": "GSE115746",
        "region": "VISp",
        "target_gene_sources": args.target_gene_source,
    }
    output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
