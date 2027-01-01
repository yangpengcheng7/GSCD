# IGSCD

Interpretable geometry-consistent cell-type deconvolution (IGSCD) estimates the cell-type fractions in each spatial transcriptomic spot using an annotated single-cell reference and a spatial graph.

A shared graph encoder learns representations of the two datasets. Angular supervision acts on the reference cells. At inference, IGSCD averages the reference embeddings within each type and normalizes each mean to form a prototype. A fixed-temperature cosine softmax yields the initial fractions. Spatial averaging on the tissue graph gives the **final IGSCD estimates**.

## Choose an output

| Question | Output | Definition |
| --- | --- | --- |
| What fractions does IGSCD estimate at each spot? | **`prop_GSCD.csv.gz`** | Final estimate after the graph solve |
| What did the cosine scores predict before averaging? | `prop_GSCD_raw.csv.gz` | Initial estimate from the same fit |
| What changes with optional joint calibration? | `joint.csv` in the [extension](igscd/README.md) | Separate estimate learned from synthetic neighbourhoods |

The file stem `GSCD` and the package name `gscd` come from the [original implementation](https://github.com/yangpengcheng7/GSCD/tree/4cf71fe0782e18acf3038f05fb2b1070e3bed903). The manuscript reports the first row as IGSCD. Joint calibration runs separately and supplies no input to that estimate.

## Reproduce the primary method

From the repository root, use Python 3.10 or later to check the sources and inspect the two study protocols. These commands use the standard library and start no fits.

```bash
python -B paper/igscd.py check
python -B paper/igscd.py plan --dataset starmap --seed 11
python -B paper/igscd.py plan --dataset cosmx --series table1 --seed 11
```

The [paper guide](paper/README.md) covers input validation, training, file names and the two experimental series. Use `full` for a single IGSCD fit and `table1` for the paired training and readout comparison. The two series have separate output directories even when the seed labels match.

- [STARmap mouse visual cortex](benchmarks/starmap/README.md) and [CosMx lung tumors](benchmarks/cosmx/README.md)
- [Data sources](docs/DATA_PROVENANCE.md), [label mapping](docs/MAPPING_NOTES.md) and [metrics](docs/REPRODUCIBILITY.md)
- [External method adapters](baselines/README.md), [archived summaries](results/README.md) and [figure scripts](figures/README.md)

## Optional joint calibration

The [standalone extension](igscd/README.md) combines central and spatial responses. Its CPU example uses synthetic data, a stored encoder and a separate environment. Read the [interpretation guide](docs/IGSCD.md) before comparing its outputs with the primary estimator. The [17.0 release](https://github.com/yangpengcheng7/GSCD/tree/igscd-v17.0/igscd) preserves the original calibration software and example.

## Reproducibility and license

The [release scope](docs/PUBLIC_RELEASE_SCOPE.md) lists included software and data. Use the cited revision and version-specific output definitions when reporting results. Software is distributed under the [MIT license](LICENSE). Study data follow their source terms.
