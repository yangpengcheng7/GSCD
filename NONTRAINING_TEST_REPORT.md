# Non-training test report

All tests were executed in the formal server Python 3.10.8 environment without loading full benchmark data and without training any model or baseline.

| Check | Result |
|---|---|
| Parse every public Python file with `ast.parse` | PASS (29 files at test time) |
| Import core encoder, graph discriminator/readout, ArcFace, deconvolution, smoothing, corruption, metrics, and sensitivity modules | PASS |
| Frozen mapping cardinality and exclusions | PASS: STARmap 13, CosMx 15, HPC/neutrophil exclusions present |
| Tiny deterministic RMSE/MAE/JSD/Hellinger/PCC calculation | PASS |
| Full-truth zero-neutrophil sensitivity | PASS; constant neutrophil prediction produced undefined PCC (`NaN`), not zero |
| `scripts/run_gscd.py --help` | PASS |
| `scripts/evaluate.py --help` | PASS |
| baseline wrapper `--help` | PASS; no baseline run |
| STARmap/CosMx preparation `--help` | PASS |
| Figure 6 frozen-summary rendering | PASS |
| Figure 7 selection validation/rendering | PASS; selected `LUAD-13__FOV16`, seed 44 |
| Supplementary Figure S2 rendering | PASS |

Not executed by design: formal 55,448-spot analysis, any 400-epoch GSCD run, any baseline run, or any full result recomputation.
