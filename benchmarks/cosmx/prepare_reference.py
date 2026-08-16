#!/usr/bin/env python3
"""Convert a GEO gene-by-cell dense text matrix to a sparse reference h5ad.

Rows are streamed in chunks so large zero-dominated matrices are never loaded
as one dense array. A biological cell-type column is mandatory; datasets with
only subtype scores or clinical classes must not pass as deconvolution refs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def make_unique(labels: list[str]) -> tuple[pd.Index, list[str]]:
    seen: dict[str, int] = {}
    unique = []
    source = []
    for raw in labels:
        raw = str(raw)
        source.append(raw)
        count = seen.get(raw, 0)
        unique.append(raw if count == 0 else f"{raw}-{count}")
        seen[raw] = count + 1
    return pd.Index(unique, name="gene"), source


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--matrix-sep", default="\t")
    parser.add_argument("--metadata-sep", default="\t")
    parser.add_argument("--metadata-id-column", required=True)
    parser.add_argument("--celltype-column", required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--chunksize", type=int, default=128)
    args = parser.parse_args()

    metadata = pd.read_csv(args.metadata, sep=args.metadata_sep, low_memory=False)
    if args.metadata_id_column not in metadata.columns:
        raise ValueError(f"Metadata lacks ID column {args.metadata_id_column}: {metadata.columns.tolist()}")
    if args.celltype_column not in metadata.columns:
        raise ValueError(
            f"Metadata lacks required biological cell-type column {args.celltype_column}; available={metadata.columns.tolist()}"
        )
    metadata[args.metadata_id_column] = metadata[args.metadata_id_column].astype(str)
    if metadata[args.metadata_id_column].duplicated().any():
        raise ValueError("Duplicate metadata cell IDs")
    metadata = metadata.set_index(args.metadata_id_column)

    blocks = []
    source_genes: list[str] = []
    cell_ids: pd.Index | None = None
    integer_like = True
    for chunk in pd.read_csv(
        args.matrix,
        sep=args.matrix_sep,
        index_col=0,
        chunksize=args.chunksize,
        low_memory=False,
    ):
        current_cells = pd.Index(chunk.columns.astype(str), name="cell_id")
        if cell_ids is None:
            cell_ids = current_cells
        elif not cell_ids.equals(current_cells):
            raise ValueError("Cell columns changed between matrix chunks")
        values = chunk.to_numpy(dtype=np.float32, copy=False)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite values in count matrix")
        integer_like = integer_like and bool(np.allclose(values, np.rint(values)))
        blocks.append(sparse.csr_matrix(values.T))
        source_genes.extend(chunk.index.astype(str).tolist())

    if cell_ids is None or not blocks:
        raise ValueError("No matrix rows were read")
    missing_meta = cell_ids.difference(metadata.index)
    extra_meta = metadata.index.difference(cell_ids)
    if len(missing_meta):
        raise ValueError(f"{len(missing_meta)} matrix cells lack metadata; first={missing_meta[:5].tolist()}")
    obs = metadata.loc[cell_ids].copy()
    labels = obs[args.celltype_column]
    annotation_coverage = float(labels.notna().mean())
    if annotation_coverage < 0.95:
        raise ValueError(f"Cell-type annotation coverage {annotation_coverage:.3f} < 0.95")
    if labels.dropna().nunique() < 2:
        raise ValueError("Fewer than two cell-type labels")

    matrix = sparse.hstack(blocks, format="csr")
    var_index, original_genes = make_unique(source_genes)
    var = pd.DataFrame({"source_gene": original_genes}, index=var_index)
    data = ad.AnnData(X=matrix, obs=obs, var=var)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    data.write_h5ad(output, compression="gzip")
    summary = {
        "dataset_id": args.dataset_id,
        "cells": int(data.n_obs),
        "genes": int(data.n_vars),
        "nnz": int(data.X.nnz),
        "density": float(data.X.nnz / (data.n_obs * data.n_vars)),
        "cell_types": int(labels.nunique(dropna=True)),
        "celltype_column": args.celltype_column,
        "annotation_coverage": annotation_coverage,
        "integer_like_counts": integer_like,
        "duplicate_source_genes": int(pd.Index(original_genes).duplicated().sum()),
        "metadata_only_cells": int(len(extra_meta)),
        "output": str(output),
    }
    (output.parent / "INGESTION_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output.parent / f"{args.dataset_id}_INGESTION_QA.md").write_text(
        "\n".join(
            [
                f"# {args.dataset_id} external reference ingestion QA",
                "",
                f"- Cells: {summary['cells']}",
                f"- Genes: {summary['genes']}",
                f"- Non-zero entries: {summary['nnz']}",
                f"- Biological cell-type labels: {summary['cell_types']}",
                f"- Annotation coverage: {summary['annotation_coverage']:.3f}",
                f"- Integer-like counts: {'PASS' if summary['integer_like_counts'] else 'FAIL'}",
                f"- Matrix/metadata ID alignment: {'PASS' if not len(missing_meta) else 'FAIL'}",
                "",
                "This technical QA does not approve target-to-reference cell-type merging; ambiguous biological mappings remain behind the human-decision firewall.",
                "",
            ]
        )
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
