# Data provenance

No third-party raw or processed biological dataset is distributed in this candidate.

| Benchmark component | Public source | Role | Redistributed? |
|---|---|---|---|
| STARmap-MVC | Zenodo 10698912 | cell-resolved spatial target and annotations | No |
| Tasic mouse VISp | GEO GSE115746 | independent scRNA reference | No |
| CosMx-NSCLC | figshare 25976224 v2 | cell-resolved spatial target and annotations | No |
| NSCLC scRNA atlas | GEO GSE131907 | independent external reference | No |

The preprocessing adapters build repository-local h5ad/pseudo-spot artifacts under `data/`, which is excluded by `.gitignore`. Pseudo-spot expression uses summed source counts/expression and exact cell-resolved-derived composition. Aggregation is sample-aware and does not cross CosMx FOVs. `visium_like` names an aggregation density, not a Visium measurement.

Small result tables in `results/` are derivatives of formal predictions and contain only aggregate metrics/source data, not participant-level clinical data or raw expression.
