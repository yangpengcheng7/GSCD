"""Paired training and readout comparisons on the manuscript grids.
Use paper/igscd.py with the table1 series to validate field groups before fitting.
The preprocessing functions and numerical operations are from the cited source.
"""
import argparse
from pathlib import Path
import json
import anndata as ad
import pandas as pd
import torch

from scripts import run_gscd as pa

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
CFG = json.loads((PAPER / "paper_protocol.json").read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=CFG["benchmarks"])
    ap.add_argument("--seed", required=True, type=int, choices=CFG["seeds"])
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--output-root", type=Path, required=True)
    args = ap.parse_args()
    seed, ds, opts = args.seed, args.dataset, CFG["fixed_flags"]
    ref_mode, scale = opts["reference"], opts["scale"]
    destination = args.output_root / ds / scale / ref_mode / f"seed_{seed}"
    pa.set_seed(seed)
    paths = pa.dataset_paths(args.data_root, ds, scale)
    pa.require_inputs(paths, ref_mode)
    mapping = json.loads((ROOT / "configs/frozen_mappings.json").read_text(encoding="utf-8"))
    target = ad.read_h5ad(paths["target"])
    if opts["group-key"] not in target.obs:
        raise KeyError("A sample_id separating fields is required")
    if target.n_obs != CFG["benchmarks"][ds]["input"]:
        raise ValueError("Check grid scale and field aggregation")
    truth, coverage = pa.map_truth(pd.read_csv(paths["truth"], index_col=0), ds, ref_mode, mapping)
    target, truth = pa.subset_target(target, truth, 0, seed)
    ref, _ = pa.load_reference(paths[ref_mode], ds, ref_mode, mapping, opts["max-ref-cells-per-type"], seed)
    label = "_gscd_label"
    types = sorted(set(truth.columns) & set(ref.obs[label].astype(str)))
    if len(types) != CFG["benchmarks"][ds]["types"]:
        raise ValueError("Use the ordered inputs and harmonized labels specified in S2.1")
    ref = ref[ref.obs[label].astype(str).isin(types)].copy()
    truth = truth[types]
    truth = truth.div(truth.sum(axis=1).replace(0, float("nan")), axis=0).fillna(0)
    target, ref, _ = pa.normalize_and_select_genes(target, ref, opts["marker-top-n"])
    train, score, cosine, smooth, graph = pa.configure_gscd(ROOT)
    from gscd.deconv import plsr_centroid_deconv as plsr
    train.process_st = pa.make_grouped_process_st(graph, opts["group-key"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = target.obs_names
    mask = (coverage.loc[rows] > 0) & (truth.loc[rows].sum(axis=1) > 0)
    if int(mask.sum()) != CFG["benchmarks"][ds]["scored"]:
        raise ValueError("Mapped count coverage does not match S2.1")
    destination.mkdir(exist_ok=False, parents=True)
    kwargs = dict(epochs=opts["epochs"], seed=seed, verbose=False)
    nll = train.train_clpls_baseline(target, ref, label, device, **kwargs)
    arc = train.train_gscd(target, ref, label, device, arc_s=opts["arc-s"], arc_m=opts["arc-m"], **kwargs)
    # Each tuple has spot embeddings, cell embeddings and the spatial adjacency.
    nll_inputs = (nll[1], nll[0], ref, target, label)
    arc_inputs = (arc[1], arc[0], ref, target, label)
    results = {"NLL+PLSR": plsr(*nll_inputs),
               "NLL+Cosine": cosine(*nll_inputs, temperature=opts["temperature"]),
               "Arc+PLSR": plsr(*arc_inputs),
               "Arc+Cosine": cosine(*arc_inputs, temperature=opts["temperature"])}
    results["IGSCD"] = smooth(results["Arc+Cosine"], arc[2], alpha=opts["smooth-alpha"])
    metrics = {}
    for name, output in results.items():
        out = output.loc[rows, types]
        out.to_csv(destination / CFG["table_columns"][name])
        metrics[name] = score(out.loc[mask], truth.loc[rows].loc[mask])[0]
    pa.write_json(destination / "table1_metrics.json", metrics)


if __name__ == "__main__":
    main()
