# Public code extraction review

| Source file | Paper-used functions | Other content | Packaging decision |
|---|---|---|---|
| `gscd/model.py` | shared `GraphEncoder`, local readout/discriminator, paper GSCD model | manuscript MLP ablation class | copied because the ablation is reported, not an unpublished extension |
| `gscd/arcface.py` | normalized ArcFace layer | none identified | copied unchanged |
| `gscd/train.py` | graph construction, shared-encoder training, `L_arc + 0.1 L_graph` | CLPLS/NLL manuscript ablation trainer | copied because it is a reported ablation |
| `gscd/deconv.py` | prototype, cosine-softmax, Laplacian smoothing | PLSR manuscript ablation | copied because it is a reported ablation |
| `gscd/process.py` | normalization, row-shuffle corruption, graph utilities | none identified | copied unchanged |
| public benchmark runner | target/reference alignment, FOV-safe graph patch, frozen evaluation | legacy server-specific paths/names | path/CLI names changed only; algorithmic behavior retained |
| pseudo-spot adapters | deterministic split and sample-aware grid aggregation | ideal-reference diagnostic output | copied; external-reference runner remains the public formal mode |
| external baseline wrapper | original Tangram/cell2location/DestVI orchestration | server paths and legacy dataset names | paths/names changed only; third-party source not copied |

Scanned source areas named `experimental`, `future`, `new_method`, `gold007`, `test_new`, `prototype`, `unpublished`, `abandoned`, and `debug` were not included. GOLD007 and other non-manuscript datasets are absent. No core mathematical implementation was re-created from prose.
