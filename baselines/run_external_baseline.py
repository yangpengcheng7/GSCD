#!/usr/bin/env python3
"""Run the frozen external-baseline wrappers for STARmap-MVC or CosMx-NSCLC.

The script is additive and never edits the installed core source tree or source datasets.
Target truth is loaded only after inference has finished.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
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
sys.path.insert(0, str(REPO_ROOT))
from scripts import run_gscd as pa

MAPPING_PATH = REPO_ROOT / "configs" / "frozen_mappings.json"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["starmap", "cosmx"], required=True)
    p.add_argument("--method", choices=["tangram", "cell2location", "destvi"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--scale", default="visium_like", choices=["small", "visium_like", "large"])
    p.add_argument("--reference-cap", type=int, default=500)
    p.add_argument("--marker-top-n", type=int, default=50)
    p.add_argument("--max-spots", type=int, default=0, help="Nonzero values create a separate smoke-test run")
    p.add_argument("--tangram-epochs", type=int, default=1000)
    p.add_argument("--cell2location-epochs", type=int, default=1500)
    p.add_argument("--destvi-reference-epochs", type=int, default=300)
    p.add_argument("--destvi-spatial-epochs", type=int, default=1000)
    p.add_argument("--posterior-samples", type=int, default=100)
    p.add_argument("--data-root", type=Path, default=REPO_ROOT / "data")
    p.add_argument("--mapping", type=Path, default=MAPPING_PATH)
    p.add_argument("--output-root", type=Path, default=REPO_ROOT / "results" / "baseline_runs")
    p.add_argument("--protocol-name", default="external_baseline_confirmatory_v1")
    return p.parse_args()


def json_ready(value):
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    return value


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_ready(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        import scvi

        scvi.settings.seed = seed
    except Exception:
        pass


def ensure_csr_float32(adata: ad.AnnData) -> ad.AnnData:
    if sp.issparse(adata.X):
        adata.X = sp.csr_matrix(adata.X, dtype=np.float32)
    else:
        adata.X = sp.csr_matrix(np.asarray(adata.X, dtype=np.float32))
    return adata


def select_reference_markers(ref: ad.AnnData, common_genes: pd.Index, top_n: int) -> list[str]:
    marker_ref = ref[:, common_genes].copy()
    sc.pp.normalize_total(marker_ref, target_sum=1e4)
    sc.pp.log1p(marker_ref)
    sc.tl.rank_genes_groups(
        marker_ref,
        groupby="_baseline_label",
        method="wilcoxon",
        n_genes=min(top_n, marker_ref.n_vars),
    )
    names = marker_ref.uns["rank_genes_groups"]["names"]
    genes = sorted({str(g) for group in names.dtype.names for g in names[group]})
    genes = [g for g in genes if g in common_genes]
    if len(genes) < 10:
        raise RuntimeError(f"Marker selection retained only {len(genes)} genes")
    return genes


def deterministic_spot_subset(target: ad.AnnData, max_spots: int, seed: int) -> ad.AnnData:
    if max_spots <= 0 or target.n_obs <= max_spots:
        return target
    rng = np.random.default_rng(seed)
    if "sample_id" not in target.obs:
        idx = np.sort(rng.choice(target.n_obs, size=max_spots, replace=False))
        return target[idx].copy()
    groups = target.obs["sample_id"].astype(str)
    chosen = []
    for _, group_idx in groups.groupby(groups).groups.items():
        arr = np.asarray([target.obs_names.get_loc(x) for x in group_idx], dtype=int)
        n = max(1, int(round(max_spots * len(arr) / target.n_obs)))
        chosen.extend(rng.choice(arr, size=min(n, len(arr)), replace=False).tolist())
    chosen = np.asarray(sorted(set(chosen)), dtype=int)
    if len(chosen) > max_spots:
        chosen = np.sort(rng.choice(chosen, size=max_spots, replace=False))
    elif len(chosen) < max_spots:
        remaining = np.setdiff1d(np.arange(target.n_obs), chosen)
        add = rng.choice(remaining, size=min(max_spots - len(chosen), len(remaining)), replace=False)
        chosen = np.sort(np.concatenate([chosen, add]))
    return target[chosen].copy()


def prepare_inputs(args: argparse.Namespace):
    project = args.data_root
    mapping = json.loads(args.mapping.read_text(encoding="utf-8"))
    paths = pa.dataset_paths(project, args.dataset, args.scale)
    pa.require_inputs(paths, "external")
    target = ad.read_h5ad(paths["target"])
    target.var_names_make_unique()
    target = deterministic_spot_subset(target, args.max_spots, args.seed)
    ref, ref_meta = pa.load_reference(
        paths["external"], args.dataset, "external", mapping, args.reference_cap, args.seed
    )
    ref.var_names_make_unique()
    ref.obs["_baseline_label"] = pd.Categorical(ref.obs["_gscd_label"].astype(str))
    mapped_target_types = set(mapping[args.dataset]["target"].values())
    base_types = sorted(mapped_target_types & set(ref.obs["_baseline_label"].astype(str)))
    if len(base_types) < 2:
        raise RuntimeError(f"Only {len(base_types)} common mapped cell types")
    ref = ref[ref.obs["_baseline_label"].astype(str).isin(base_types)].copy()
    ref.obs["_baseline_label"] = pd.Categorical(ref.obs["_baseline_label"].astype(str), categories=base_types)
    common = target.var_names.intersection(ref.var_names)
    if len(common) < 10:
        raise RuntimeError(f"Only {len(common)} shared genes")
    markers = select_reference_markers(ref, common, args.marker_top_n)
    target = ensure_csr_float32(target[:, markers].copy())
    ref = ensure_csr_float32(ref[:, markers].copy())
    if (target.X.data < 0).any() or (ref.X.data < 0).any():
        raise RuntimeError("Raw-count inputs contain negative values")
    n_cells = int(max(1, round(float(pd.to_numeric(target.obs.get("n_cells", 10), errors="coerce").median()))))
    meta = {
        "dataset": args.dataset,
        "scale": args.scale,
        "target_shape": list(target.shape),
        "reference_shape": list(ref.shape),
        "cell_types": base_types,
        "marker_genes": markers,
        "shared_genes_before_markers": int(len(common)),
        "N_cells_per_location": n_cells,
        "sample_count": int(target.obs["sample_id"].nunique()) if "sample_id" in target.obs else 1,
        **ref_meta,
        "target_path": str(paths["target"]),
        "truth_path": str(paths["truth"]),
        "reference_path": str(paths["external"]),
    }
    return target, ref, base_types, paths, mapping, meta


def normalize_prediction(pred: pd.DataFrame, target_names, cell_types) -> pd.DataFrame:
    pred = pred.copy()
    pred.index = pred.index.astype(str)
    pred.columns = pred.columns.astype(str)
    pred = pred.reindex(index=pd.Index(target_names).astype(str), columns=cell_types, fill_value=0.0)
    arr = pred.to_numpy(dtype=float)
    arr[~np.isfinite(arr)] = 0.0
    arr = np.clip(arr, 0.0, None)
    sums = arr.sum(axis=1, keepdims=True)
    zero = sums[:, 0] <= 0
    if zero.any():
        arr[zero] = 1.0 / len(cell_types)
        sums = arr.sum(axis=1, keepdims=True)
    arr /= sums
    return pd.DataFrame(arr, index=pd.Index(target_names).astype(str), columns=cell_types)


def run_tangram(target: ad.AnnData, ref: ad.AnnData, cell_types, epochs: int, seed: int) -> pd.DataFrame:
    import tangram as tg

    st = target.copy()
    sc_ref = ref.copy()
    sc.pp.normalize_total(st, target_sum=1e4)
    sc.pp.log1p(st)
    sc.pp.normalize_total(sc_ref, target_sum=1e4)
    sc.pp.log1p(sc_ref)
    tg.pp_adatas(sc_ref, st, genes=list(st.var_names))
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    ad_map = tg.map_cells_to_space(
        sc_ref,
        st,
        mode="clusters",
        cluster_label="_baseline_label",
        density_prior="rna_count_based",
        num_epochs=epochs,
        device=device,
        random_state=seed,
        verbose=False,
    )
    matrix = ad_map.X.toarray() if sp.issparse(ad_map.X) else np.asarray(ad_map.X)
    if matrix.shape == (len(cell_types), st.n_obs):
        if "_baseline_label" not in ad_map.obs:
            raise RuntimeError(f"Tangram cluster labels absent; obs columns={list(ad_map.obs.columns)}")
        columns = ad_map.obs["_baseline_label"].astype(str).tolist()
        pred = pd.DataFrame(matrix.T, index=[str(x) for x in ad_map.var_names], columns=columns)
    elif matrix.shape == (st.n_obs, len(cell_types)):
        pred = pd.DataFrame(matrix, index=st.obs_names.astype(str), columns=cell_types)
    else:
        raise RuntimeError(f"Unexpected Tangram mapping shape {matrix.shape}")
    return normalize_prediction(pred, target.obs_names, cell_types)


def reference_signatures(ref: ad.AnnData, cell_types) -> pd.DataFrame:
    cols = {}
    labels = ref.obs["_baseline_label"].astype(str).to_numpy()
    for cell_type in cell_types:
        subset = ref.X[labels == cell_type]
        cols[cell_type] = np.asarray(subset.mean(axis=0)).ravel()
    return pd.DataFrame(cols, index=ref.var_names.astype(str)).clip(lower=1e-8)


def run_cell2location(
    target: ad.AnnData,
    ref: ad.AnnData,
    cell_types,
    epochs: int,
    posterior_samples: int,
    n_cells_per_location: int,
) -> pd.DataFrame:
    from cell2location.models import Cell2location

    st = target.copy()
    signatures = reference_signatures(ref, cell_types).loc[st.var_names]
    Cell2location.setup_anndata(st)
    model = Cell2location(
        st,
        cell_state_df=signatures,
        N_cells_per_location=n_cells_per_location,
        detection_alpha=20,
    )
    batch_size = min(4096, st.n_obs)
    model.train(
        max_epochs=epochs,
        batch_size=batch_size,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        device=1 if torch.cuda.is_available() else "auto",
        enable_progress_bar=False,
    )
    st = model.export_posterior(
        st,
        sample_kwargs={"num_samples": posterior_samples, "batch_size": batch_size},
    )
    key = next(
        (k for k in ["means_cell_abundance_w_sf", "q05_cell_abundance_w_sf"] if k in st.obsm),
        None,
    )
    if key is None:
        raise RuntimeError(f"Cell2location abundance output absent; obsm keys={list(st.obsm.keys())}")
    abundance = st.obsm[key]
    if isinstance(abundance, pd.DataFrame):
        pred = abundance.copy()
        renamed = {}
        for col in pred.columns:
            name = str(col)
            for cell_type in cell_types:
                if name == cell_type or name.endswith(cell_type):
                    renamed[col] = cell_type
                    break
        pred = pred.rename(columns=renamed)
    else:
        factor_names = list(getattr(model, "factor_names_", cell_types))
        pred = pd.DataFrame(np.asarray(abundance), index=st.obs_names, columns=factor_names)
    return normalize_prediction(pred, target.obs_names, cell_types)


def run_destvi(
    target: ad.AnnData,
    ref: ad.AnnData,
    cell_types,
    reference_epochs: int,
    spatial_epochs: int,
) -> pd.DataFrame:
    import scvi
    from scvi.model import CondSCVI, DestVI

    sc_ref = ref.copy()
    st = target.copy()
    sc_ref.obs["_baseline_label"] = pd.Categorical(sc_ref.obs["_baseline_label"].astype(str), categories=cell_types)
    CondSCVI.setup_anndata(sc_ref, labels_key="_baseline_label")
    sc_model = CondSCVI(sc_ref, n_hidden=128, n_latent=5, n_layers=2)
    sc_model.train(
        max_epochs=reference_epochs,
        batch_size=min(512, sc_ref.n_obs),
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        enable_progress_bar=False,
    )
    DestVI.setup_anndata(st)
    spatial_model = DestVI.from_rna_model(st, sc_model)
    spatial_model.train(
        max_epochs=spatial_epochs,
        batch_size=min(2048, st.n_obs),
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        enable_progress_bar=False,
    )
    pred = spatial_model.get_proportions()
    if not isinstance(pred, pd.DataFrame):
        pred = pd.DataFrame(np.asarray(pred), index=st.obs_names, columns=cell_types)
    return normalize_prediction(pred, target.obs_names, cell_types)


def metric_tables(pred: pd.DataFrame, truth: pd.DataFrame):
    eps = 1e-12
    pp = np.clip(pred.to_numpy(dtype=float), eps, None)
    qq = np.clip(truth.to_numpy(dtype=float), eps, None)
    pp /= pp.sum(axis=1, keepdims=True)
    qq /= qq.sum(axis=1, keepdims=True)
    diff = pp - qq
    mid = 0.5 * (pp + qq)
    spot = pd.DataFrame(
        {
            "RMSE": np.sqrt(np.mean(diff**2, axis=1)),
            "MAE": np.mean(np.abs(diff), axis=1),
            "JSD": 0.5 * np.sum(pp * np.log(pp / mid), axis=1) + 0.5 * np.sum(qq * np.log(qq / mid), axis=1),
            "Hellinger": np.sqrt(0.5 * np.sum((np.sqrt(pp) - np.sqrt(qq)) ** 2, axis=1)),
        },
        index=pred.index,
    )
    per_type = []
    for j, cell_type in enumerate(pred.columns):
        x, y = pp[:, j], qq[:, j]
        pcc = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else np.nan
        per_type.append(
            {
                "cell_type": cell_type,
                "RMSE": float(np.sqrt(np.mean((x - y) ** 2))),
                "MAE": float(np.mean(np.abs(x - y))),
                "PCC": pcc,
            }
        )
    per_type = pd.DataFrame(per_type)
    overall = {column: float(spot[column].mean()) for column in spot.columns}
    overall["PCC_per_type_mean"] = float(per_type.PCC.mean(skipna=True))
    return overall, spot, per_type


def evaluate_after_inference(pred, target, paths, mapping, dataset, cell_types):
    truth_raw = pd.read_csv(paths["truth"], index_col=0)
    truth_mapped, coverage = pa.map_truth(truth_raw, dataset, "external", mapping)
    common = pred.index.intersection(truth_mapped.index)
    pred = pred.loc[common, cell_types]
    truth = truth_mapped.loc[common, cell_types].astype(float)
    truth = truth.div(truth.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    coverage = coverage.loc[common]
    mask = (coverage > 0) & (truth.sum(axis=1) > 0)
    pred_eval = pred.loc[mask]
    truth_eval = truth.loc[mask]
    overall, spot, per_type = metric_tables(pred_eval, truth_eval)
    overall.update(
        {
            "n_evaluable_spots": int(mask.sum()),
            "n_zero_coverage_spots_excluded": int((~mask).sum()),
            "mean_truth_mass_retained": float(coverage.mean()),
            "mapping_status": "FROZEN_PHASE2A",
        }
    )
    return pred, truth, coverage, mask, overall, spot, per_type


def config_for(args: argparse.Namespace) -> dict:
    config = {
        "protocol": args.protocol_name,
        "dataset": args.dataset,
        "scale": args.scale,
        "reference": "external",
        "method": args.method,
        "seed": args.seed,
        "reference_cap": args.reference_cap,
        "marker_top_n": args.marker_top_n,
        "max_spots": args.max_spots,
        "tangram_epochs": args.tangram_epochs,
        "cell2location_epochs": args.cell2location_epochs,
        "destvi_reference_epochs": args.destvi_reference_epochs,
        "destvi_spatial_epochs": args.destvi_spatial_epochs,
        "posterior_samples": args.posterior_samples,
        "truth_use": "evaluation_only_after_inference",
        "mapping_status": "FROZEN_PHASE2A",
    }
    if args.method == "tangram":
        config["adapter_revision"] = "cluster_label_obs_v2"
    return config


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def task_root(args: argparse.Namespace) -> Path:
    branch = "smoke" if args.max_spots else "results"
    return args.output_root / branch / args.dataset / args.method / f"seed_{args.seed}"


def choose_attempt(root: Path, expected_hash: str):
    root.mkdir(parents=True, exist_ok=True)
    for attempt in sorted(root.glob("attempt_*")):
        marker = attempt / "RUN_COMPLETE.json"
        if marker.exists():
            try:
                payload = json.loads(marker.read_text())
                if payload.get("status") == "PASS" and payload.get("config_hash") == expected_hash:
                    return attempt, True
            except Exception:
                pass
    nums = []
    for p in root.glob("attempt_*"):
        try:
            nums.append(int(p.name.rsplit("_", 1)[1]))
        except ValueError:
            pass
    attempt = root / f"attempt_{max(nums, default=0) + 1:02d}"
    attempt.mkdir(parents=True, exist_ok=False)
    return attempt, False


def package_versions() -> dict:
    packages = ["tangram-sc", "cell2location", "scvi-tools", "torch", "scanpy", "anndata", "numpy", "pandas"]
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    versions.update({"python": platform.python_version(), "cuda": torch.version.cuda})
    return versions


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    config = config_for(args)
    run_hash = config_hash(config)
    attempt, complete = choose_attempt(task_root(args), run_hash)
    if complete:
        print("SKIP_MATCHING_COMPLETE", attempt)
        return 0
    started = time.time()
    try:
        target, ref, cell_types, paths, mapping, input_meta = prepare_inputs(args)
        save_json(attempt / "resolved_config.json", config)
        save_json(attempt / "input_audit.json", input_meta)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        if args.method == "tangram":
            pred = run_tangram(target, ref, cell_types, args.tangram_epochs, args.seed)
        elif args.method == "cell2location":
            pred = run_cell2location(
                target,
                ref,
                cell_types,
                args.cell2location_epochs,
                args.posterior_samples,
                input_meta["N_cells_per_location"],
            )
        else:
            pred = run_destvi(
                target,
                ref,
                cell_types,
                args.destvi_reference_epochs,
                args.destvi_spatial_epochs,
            )

        pred, truth, coverage, mask, overall, spot, per_type = evaluate_after_inference(
            pred, target, paths, mapping, args.dataset, cell_types
        )
        if not np.isfinite(pred.to_numpy()).all():
            raise RuntimeError("Prediction contains NaN/Inf")
        if not np.allclose(pred.sum(axis=1).to_numpy(), 1.0, atol=1e-5):
            raise RuntimeError("Prediction rows do not sum to one")
        pred.to_csv(attempt / "prediction.csv.gz")
        truth.to_csv(attempt / "truth_aligned.csv.gz")
        pd.DataFrame({"retained_truth_mass": coverage, "evaluable": mask.astype(int)}).to_csv(
            attempt / "coverage.csv.gz"
        )
        spot.to_csv(attempt / "metrics_per_spot.csv.gz")
        per_type.to_csv(attempt / "metrics_per_celltype.csv", index=False)
        metadata_columns = [c for c in ["sample_id", "x", "y"] if c in target.obs]
        target.obs[metadata_columns].to_csv(attempt / "spot_metadata.csv.gz")
        save_json(attempt / "metrics_overall.json", overall)
        save_json(attempt / "celltype_order.json", {"cell_types": cell_types})
        save_json(attempt / "versions.json", package_versions())
        elapsed = time.time() - started
        save_json(
            attempt / "resource_usage.json",
            {
                "elapsed_seconds": elapsed,
                "max_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
                "device": "cuda" if torch.cuda.is_available() else "cpu",
            },
        )
        save_json(
            attempt / "RUN_COMPLETE.json",
            {
                "status": "PASS",
                "config_hash": run_hash,
                "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "method": args.method,
                "dataset": args.dataset,
                "seed": args.seed,
            },
        )
        print("PASS", attempt, json.dumps(overall, ensure_ascii=False))
        return 0
    except Exception as exc:
        failure = {
            "status": "FAILED",
            "config_hash": run_hash,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "failed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "elapsed_seconds": time.time() - started,
        }
        save_json(attempt / "RUN_FAILED.json", failure)
        print(json.dumps(failure, ensure_ascii=False, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
