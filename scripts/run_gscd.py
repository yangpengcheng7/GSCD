#!/usr/bin/env python3
"""Run the frozen GSCD public benchmark adapter for STARmap-MVC or CosMx-NSCLC.

The script never edits the GSCD source tree. It imports the existing package,
patches the ST graph-builder only in this Python process so independent FOVs are
not connected, and writes outputs outside the source repository.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import resource
import sys
import time
import traceback
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent


def find_default_project_root() -> Path:
    """Return the repository-local data directory."""
    return REPO_ROOT / "data"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["starmap", "cosmx"], required=True)
    p.add_argument("--scale", choices=["small", "visium_like", "large"], required=True)
    p.add_argument("--reference", choices=["external"], default="external")
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--gscd-code", type=Path, default=REPO_ROOT)
    p.add_argument(
        "--output-root",
        type=Path,
        default=REPO_ROOT / "results" / "runs",
    )
    p.add_argument("--mapping", type=Path, default=REPO_ROOT / "configs" / "frozen_mappings.json")
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--max-ref-cells-per-type", type=int, default=500)
    p.add_argument("--max-spots", type=int, default=0)
    p.add_argument("--marker-top-n", type=int, default=0)
    p.add_argument("--arc-s", type=float, default=16.0)
    p.add_argument("--arc-m", type=float, default=0.3)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--smooth-alpha", type=float, default=1.0)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--group-key", default="sample_id")
    p.add_argument("--preflight-only", action="store_true")
    return p.parse_args()


def configure_gscd(code_root: Path):
    if not (code_root / "gscd" / "train.py").is_file():
        raise FileNotFoundError(f"GSCD source not found at {code_root}")
    sys.path.insert(0, str(code_root))
    import gscd.train as gtrain
    from evaluation.metrics import metric_tables
    from gscd.deconv import cosine_softmax_deconv, smooth_deconv
    from gscd.process import graph_alpha

    return gtrain, metric_tables, cosine_softmax_deconv, smooth_deconv, graph_alpha


def dataset_paths(project_root: Path, dataset: str, scale: str) -> dict[str, Path]:
    standardized = project_root / dataset / "processed"
    external = {
        "starmap": project_root / "references" / "gse115746" / "reference.h5ad",
        "cosmx": project_root / "references" / "gse131907" / "reference.h5ad",
    }[dataset]
    return {
        "target": standardized / scale / "pseudo_st.h5ad",
        "truth": standardized / scale / "true_composition.csv",
        "external": external,
    }


def require_inputs(paths: dict[str, Path], reference_mode: str) -> None:
    required = [paths["target"], paths["truth"], paths[reference_mode]]
    missing = [str(p) for p in required if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise FileNotFoundError("Missing input(s): " + ", ".join(missing))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def map_reference_obs(
    ref_backed: ad.AnnData, dataset: str, mapping: dict
) -> pd.Series:
    cfg = mapping[dataset]
    source_col = cfg["reference_column"]
    if source_col not in ref_backed.obs:
        raise KeyError(f"Reference column {source_col!r} is absent")
    labels = ref_backed.obs[source_col].astype(str).map(cfg["reference"])

    # The STARmap external reference stores Microglia at cluster level while its
    # subclass is the broader Macrophage label. Apply explicit prefix rules.
    prefixes = cfg.get("reference_cluster_prefix", {})
    if prefixes:
        if "cell_cluster" not in ref_backed.obs:
            raise KeyError("cell_cluster is required by reference_cluster_prefix")
        clusters = ref_backed.obs["cell_cluster"].astype(str)
        for prefix, common in prefixes.items():
            labels.loc[clusters.str.startswith(prefix)] = common
    return labels


def sample_reference_indices(labels: pd.Series, cap: int, seed: int) -> np.ndarray:
    valid = labels.notna().to_numpy()
    positions = np.flatnonzero(valid)
    if cap <= 0:
        return positions
    rng = np.random.default_rng(seed)
    label_values = labels.to_numpy(dtype=object)
    chosen: list[np.ndarray] = []
    for label in sorted(pd.unique(labels.dropna().astype(str))):
        idx = np.flatnonzero(valid & (label_values == label))
        if len(idx) > cap:
            idx = np.sort(rng.choice(idx, size=cap, replace=False))
        chosen.append(idx)
    return np.sort(np.concatenate(chosen)) if chosen else np.array([], dtype=int)


def load_reference(
    path: Path,
    dataset: str,
    mode: str,
    mapping: dict,
    cap: int,
    seed: int,
) -> tuple[ad.AnnData, dict]:
    backed = ad.read_h5ad(path, backed="r")
    if mode == "ideal":
        if "cell_type" not in backed.obs:
            raise KeyError("Ideal reference lacks obs['cell_type']")
        labels = backed.obs["cell_type"].astype(str)
    else:
        labels = map_reference_obs(backed, dataset, mapping)

    idx = sample_reference_indices(labels, cap=cap, seed=seed)
    if len(idx) == 0:
        raise RuntimeError("No reference cells remain after mapping")
    selected_labels = labels.iloc[idx].astype(str).to_numpy()
    ref = backed[idx, :].to_memory()
    ref.obs["_gscd_label"] = pd.Categorical(selected_labels)
    label_counts = ref.obs["_gscd_label"].value_counts().sort_index().to_dict()
    return ref, {
        "reference_cells_before": int(backed.n_obs),
        "reference_cells_after": int(ref.n_obs),
        "reference_label_counts": {str(k): int(v) for k, v in label_counts.items()},
    }


def map_truth(truth: pd.DataFrame, dataset: str, mode: str, mapping: dict):
    truth = truth.astype(float)
    original_row_sum = truth.sum(axis=1)
    if mode == "ideal":
        mapped = truth.copy()
    else:
        target_map = mapping[dataset]["target"]
        keep = [c for c in truth.columns if c in target_map]
        if not keep:
            raise RuntimeError("No target truth columns are present in the mapping")
        mapped = truth[keep].rename(columns=target_map)
        mapped = mapped.T.groupby(level=0, sort=True).sum().T
    retained = mapped.sum(axis=1)
    coverage = retained / original_row_sum.replace(0, np.nan)
    mapped = mapped.div(retained.replace(0, np.nan), axis=0).fillna(0.0)
    return mapped, coverage


def subset_target(
    target: ad.AnnData, truth: pd.DataFrame, max_spots: int, seed: int
) -> tuple[ad.AnnData, pd.DataFrame]:
    common = target.obs_names.intersection(truth.index)
    if len(common) != target.n_obs:
        target = target[common].copy()
        truth = truth.loc[common].copy()
    if max_spots > 0 and target.n_obs > max_spots:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(target.n_obs, size=max_spots, replace=False))
        target = target[idx].copy()
        truth = truth.loc[target.obs_names].copy()
    return target, truth


def normalize_and_select_genes(
    target: ad.AnnData,
    ref: ad.AnnData,
    marker_top_n: int,
) -> tuple[ad.AnnData, ad.AnnData, dict]:
    target.var_names_make_unique()
    ref.var_names_make_unique()
    common = target.var_names.intersection(ref.var_names)
    if len(common) < 10:
        raise RuntimeError(f"Only {len(common)} shared genes")
    target = target[:, common].copy()
    ref = ref[:, common].copy()

    sc.pp.normalize_total(target, target_sum=1e4)
    sc.pp.log1p(target)
    sc.pp.normalize_total(ref, target_sum=1e4)
    sc.pp.log1p(ref)

    genes_before_markers = int(len(common))
    if marker_top_n > 0:
        sc.tl.rank_genes_groups(
            ref,
            groupby="_gscd_label",
            method="wilcoxon",
            n_genes=min(marker_top_n, ref.n_vars),
        )
        names = ref.uns["rank_genes_groups"]["names"]
        marker_union = sorted({str(g) for group in names.dtype.names for g in names[group]})
        marker_union = [g for g in marker_union if g in target.var_names]
        if len(marker_union) < 10:
            raise RuntimeError("Marker selection retained fewer than 10 genes")
        target = target[:, marker_union].copy()
        ref = ref[:, marker_union].copy()

    return target, ref, {
        "shared_genes": genes_before_markers,
        "genes_after_marker_selection": int(target.n_vars),
    }


def make_grouped_process_st(graph_alpha, group_key: str):
    def grouped_process_st(st_adata: ad.AnnData):
        from gscd.process import add_contrastive_label

        coords = np.asarray(st_adata.obsm["spatial"])
        n = st_adata.n_obs
        if group_key and group_key in st_adata.obs:
            groups = st_adata.obs[group_key].astype(str).to_numpy()
        else:
            groups = np.repeat("all", n)

        rows: list[np.ndarray] = []
        cols: list[np.ndarray] = []
        data: list[np.ndarray] = []
        for group in pd.unique(groups):
            idx = np.flatnonzero(groups == group)
            if len(idx) < 2:
                continue
            local = graph_alpha(coords[idx], n_neighbors=min(10, len(idx) - 1)).tocoo()
            if local.nnz:
                rows.append(idx[local.row])
                cols.append(idx[local.col])
                data.append(np.asarray(local.data, dtype=np.float32))
        if rows:
            sadj = sp.coo_matrix(
                (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                shape=(n, n),
                dtype=np.float32,
            )
        else:
            sadj = sp.coo_matrix((n, n), dtype=np.float32)

        neigh = sadj.tocsr() + sp.eye(n, format="csr", dtype=np.float32)
        coo = neigh.tocoo()
        indices = torch.from_numpy(np.vstack((coo.row, coo.col)).astype(np.int64))
        values = torch.from_numpy(coo.data.astype(np.float32, copy=False))
        graph_neigh = torch.sparse_coo_tensor(
            indices, values, torch.Size([n, n])
        ).coalesce()
        if "label_CSL" not in st_adata.obsm:
            add_contrastive_label(st_adata)
        label_csl = torch.as_tensor(st_adata.obsm["label_CSL"], dtype=torch.float32)
        return sadj, graph_neigh, label_csl

    return grouped_process_st


def json_ready(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    return value


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(json_ready(payload), indent=2, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    project_root = args.data_root or find_default_project_root()
    paths = dataset_paths(project_root, args.dataset, args.scale)
    require_inputs(paths, args.reference)
    mapping = json.loads(args.mapping.read_text())

    out = (
        args.output_root
        / args.dataset
        / args.scale
        / args.reference
        / f"seed_{args.seed}"
    )
    out.mkdir(parents=True, exist_ok=True)
    metadata = {
        "status": "STARTED",
        "dataset": args.dataset,
        "scale": args.scale,
        "reference_mode": args.reference,
        "mapping_status": mapping.get("_meta", {}).get("status"),
        "arguments": vars(args),
        "paths": paths,
        "existing_gscd_source_untouched": True,
    }
    write_json(out / "RUN_METADATA.json", metadata)

    try:
        target = ad.read_h5ad(paths["target"])
        truth_raw = pd.read_csv(paths["truth"], index_col=0)
        truth, coverage = map_truth(truth_raw, args.dataset, args.reference, mapping)
        target, truth = subset_target(target, truth, args.max_spots, args.seed)
        coverage = coverage.loc[target.obs_names]
        ref, ref_meta = load_reference(
            paths[args.reference],
            args.dataset,
            args.reference,
            mapping,
            args.max_ref_cells_per_type,
            args.seed,
        )
        common_types = sorted(set(truth.columns) & set(ref.obs["_gscd_label"].astype(str)))
        if len(common_types) < 2:
            raise RuntimeError(f"Only {len(common_types)} common mapped cell types")
        truth = truth[common_types]
        truth = truth.div(truth.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
        ref = ref[ref.obs["_gscd_label"].astype(str).isin(common_types)].copy()

        preflight = {
            "target_shape_before_gene_alignment": [int(target.n_obs), int(target.n_vars)],
            "reference_shape_before_gene_alignment": [int(ref.n_obs), int(ref.n_vars)],
            "common_cell_types": common_types,
            "n_common_cell_types": len(common_types),
            "mean_truth_mass_retained_by_mapping": float(coverage.mean()),
            "min_truth_mass_retained_by_mapping": float(coverage.min()),
            **ref_meta,
            "target_groups": int(target.obs[args.group_key].nunique())
            if args.group_key in target.obs
            else 1,
        }
        write_json(out / "PREFLIGHT.json", preflight)
        print(json.dumps(preflight, indent=2, ensure_ascii=False))
        if args.preflight_only:
            metadata.update({"status": "PREFLIGHT_PASS", **preflight})
            write_json(out / "RUN_METADATA.json", metadata)
            return 0

        target, ref, gene_meta = normalize_and_select_genes(
            target, ref, args.marker_top_n
        )
        preflight.update(gene_meta)
        write_json(out / "PREFLIGHT.json", preflight)

        gtrain, evaluate, cosine_deconv, smooth_deconv, graph_alpha = configure_gscd(
            args.gscd_code
        )
        gtrain.process_st = make_grouped_process_st(graph_alpha, args.group_key)

        if args.device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = args.device
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        start = time.perf_counter()
        emb_st, emb_sc, sadj = gtrain.train_gscd(
            target,
            ref,
            "_gscd_label",
            device,
            epochs=args.epochs,
            arc_s=args.arc_s,
            arc_m=args.arc_m,
            seed=args.seed,
        )
        prop_raw = cosine_deconv(
            emb_sc,
            emb_st,
            ref,
            target,
            "_gscd_label",
            temperature=args.temperature,
        )
        prop = smooth_deconv(prop_raw, sadj, alpha=args.smooth_alpha)
        elapsed = time.perf_counter() - start

        truth = truth.loc[prop.index, prop.columns]
        eval_mask = coverage.loc[prop.index] > 0
        if int(eval_mask.sum()) == 0:
            raise RuntimeError("No evaluable spots retain mapped truth mass")
        # Spots composed only of target types absent from the external
        # reference (for example neutrophil-only CosMx spots) cannot be
        # evaluated on the conditional common-label simplex.
        metrics, spot_metrics, per_type_metrics = evaluate(
            prop.loc[eval_mask], truth.loc[eval_mask]
        )
        metrics["n_evaluable_spots"] = int(eval_mask.sum())
        metrics["n_zero_coverage_spots_excluded"] = int((~eval_mask).sum())
        prop_raw.to_csv(out / "prop_GSCD_raw.csv.gz")
        prop.to_csv(out / "prop_GSCD.csv.gz")
        truth.to_csv(out / "truth_aligned.csv.gz")
        spot_metrics.to_csv(out / "metrics_per_spot.tsv", sep="\t")
        per_type_metrics.to_csv(out / "metrics_per_celltype.tsv", sep="\t", index=False)
        pd.DataFrame({"retained_truth_mass": coverage}).to_csv(
            out / "truth_mapping_coverage.csv.gz"
        )

        run_stats = {
            "status": "PASS",
            "elapsed_seconds": elapsed,
            "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated())
            if device == "cuda"
            else 0,
            "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "device": device,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "metrics": metrics,
            **preflight,
        }
        write_json(out / "metrics.json", metrics)
        write_json(out / "RUN_STATS.json", run_stats)
        metadata.update(run_stats)
        write_json(out / "RUN_METADATA.json", metadata)
        print(json.dumps(run_stats, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        failure = {
            "status": "FAILED",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        metadata.update(failure)
        write_json(out / "RUN_METADATA.json", metadata)
        write_json(out / "FAILURE.json", failure)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
