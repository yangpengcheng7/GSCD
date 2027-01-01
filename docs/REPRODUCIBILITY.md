# Reproducibility notes

For the IGSCD manuscript, start with the [paper entry point](../paper/README.md). The [optional extension](IGSCD.md) has its own training and evaluation procedures.

## Frozen analysis decisions

- Seeds: 11, 22, 33, 44, 55; 400 training epochs for the new public benchmarks.
- Reference sampling: deterministic cap of 500 cells per mapped type in formal public runs.
- Marker selection: 50 reference-derived markers per type in the frozen baseline protocol; target truth is not used.
- Normalization: library-size normalization to 10,000 followed by `log1p` for GSCD/Tangram inputs. cell2location and DestVI wrappers validate and use raw integer-like counts.
- In the two external-reference benchmarks, cosine softmax at `tau=0.1` gives `prop_GSCD_raw.csv.gz`. Spatial averaging at `alpha=1` gives the primary IGSCD estimate, `prop_GSCD.csv.gz`.
- The single-estimator and paired series are separate fits. Match outputs by dataset, field, reference, series, seed and readout. The paper launcher fixes `--marker-top-n 50` and checks `sample_id` before fitting.

## Metrics

Prediction and truth rows are clipped at `1e-12` and normalized to unit sum. RMSE, MAE, natural-log Jensen-Shannon divergence, and Hellinger distance are computed per spot and then arithmetically averaged. PCC is computed per cell type across spots and then averaged while skipping undefined constant-vector PCC values.

For CosMx conditional evaluation, truth is retained over the 15 mapped types and renormalized by its mapped mass. Spots with mapped mass zero are excluded (450/55,448). Prediction is unit sum over those 15 types. The full-truth sensitivity adds a zero prediction for neutrophil and evaluates all 55,448 spots; neutrophil PCC remains undefined.

## Patient statistics

Metrics are computed within each patient from spot-level rows, then averaged across computational seeds. Patient-balanced summaries average the five patient values. The descriptive 95% interval samples patients with replacement 10,000 times, uses RNG seed 20260815, and reports the 2.5/97.5 percentiles (not BCa). No claim of an independent inferential test is made.

## Reproduction boundary

Syntax, import, CLI, metric, mapping, and figure-source checks can run without training. Full result recomputation needs the public source data and significant compute. Exact regeneration of the frozen aggregate tables from already-generated predictions needs the separately archived frozen prediction matrices, which are intentionally not stored on GitHub.
