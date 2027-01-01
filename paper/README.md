# Reproducing IGSCD

The manuscript defines one primary estimate. The [fixed protocol](paper_protocol.json) here covers its two external-reference benchmarks. It does not prescribe parameters for other studies.

## From a spot to its estimated composition

1. The shared graph encoder represents target spots and reference cells. Angular supervision uses reference labels. The trained classifier weights and the empirical prototypes have different roles.
2. Average the unnormalized reference embeddings within each type, then normalize each mean. Compare the unit spot embedding with the resulting type directions. The softmax of cosine scores divided by `0.1` gives the initial fractions `P0`.
3. For the symmetric spatial graph with combinatorial Laplacian `L`, solve `(I + L) P = P0`. The code clips numerical negatives and normalizes each row. **The matrix P is the IGSCD output.** The initial estimate already contains spatial information from the encoder.

The [encoder](../gscd/train.py), [inference and averaging functions](../gscd/deconv.py) and [benchmark adapter](../scripts/run_gscd.py) use the [pinned core](https://github.com/yangpengcheng7/GSCD/tree/4cf71fe0782e18acf3038f05fb2b1070e3bed903). The [joint calibration software](../igscd/README.md) has its own command, training procedure and output.

## Inspect the protocol without fitting

Run from the repository root. The following commands need only Python 3.10 or later.

```bash
python -B paper/igscd.py check
python -B paper/igscd.py plan --dataset starmap --seed 11
python -B paper/igscd.py plan --dataset cosmx --series table1 --seed 11
python -B -m unittest discover -s paper -p 'test_protocol.py' -v
```

`check` verifies [source checksums](manifest.sha256), required counts and output names. `plan` prints the selected driver, parameters and destination without opening study data. The paired driver reads the fixed flags directly. Source checks establish file identity and protocol consistency. Regenerating estimates requires the prepared data and fitting environment.

## Prepare and validate the inputs

Use a POSIX environment with the versions in [requirements.txt](../requirements.txt) or [environment.yml](../environment.yml). Follow the data and access instructions for [STARmap](../benchmarks/starmap/README.md) and [CosMx](../benchmarks/cosmx/README.md). For each benchmark, supply the prepared target files and its corresponding external reference under a common data root.

```text
starmap/processed/visium_like/pseudo_st.h5ad
starmap/processed/visium_like/true_composition.csv
references/gse115746/reference.h5ad
cosmx/processed/visium_like/pseudo_st.h5ad
cosmx/processed/visium_like/true_composition.csv
references/gse131907/reference.h5ad
```

| Benchmark | Spatial groups | Input spots | Evaluated spots | Mapped types |
| --- | ---: | ---: | ---: | ---: |
| STARmap | 1 | 339 | 336 | 13 |
| CosMx | 232 | 55,448 | 54,998 | 15 |

The public grid builder prefixes each spot ID with its `sample_id`. CosMx uses the sample and field together. Graphs respect these boundaries. Spots without mapped target mass stay in the graph and are omitted from the conditional score. See the [metric definitions](../docs/REPRODUCIBILITY.md).

The next commands check that the three files exist, verify one-to-one target and annotation IDs, inspect target coordinates and check each grid ID against its field. They do not fit a model or validate the biological interpretation of labels.

```bash
python -B paper/igscd.py validate --dataset starmap --data-root /data/igscd
python -B paper/igscd.py validate --dataset cosmx --data-root /data/igscd
```

## Fit a benchmark

Only `run` starts training. Replace the example data root with your prepared directory and choose a fresh output location.

```bash
python -B paper/igscd.py run --dataset starmap --series full --seed 11 --data-root /data/igscd
python -B paper/igscd.py run --dataset cosmx --series table1 --seed 11 --data-root /data/igscd
```

Both datasets support both series and seeds 11, 22, 33, 44 and 55. The launcher fixes 400 epochs, an external reference capped at 500 cells per type, 50 reference markers per type, angular scale 16, margin 0.3, temperature 0.1 and smoothing weight 1. Calling the underlying adapter with its defaults skips marker ranking. Use the launcher for these settings.

- `full` fits the angular model and returns the initial and final fractions.
- `table1` uses the [paired driver](table1_driver.py). The two training configurations share the reference draw and selected features. Regression and cosine inference use the same embeddings within each configuration. Only the angular cosine estimates enter the final graph solve.

Outputs are stored under `<output-root>/<series>/<dataset>/visium_like/external/seed_<seed>/`. The default output root is `results/runs/paper`. A matching seed across series does not identify the same fitted weights.

| Estimate | File | Series |
| --- | --- | --- |
| Complete IGSCD | `prop_GSCD.csv.gz` | Both |
| Initial angular cosine | `prop_GSCD_raw.csv.gz` | Both |
| Multilayer classifier with regression | `nll_plsr.csv.gz` | Paired only |
| Multilayer classifier with cosine inference | `nll_cosine.csv.gz` | Paired only |
| Angular classifier with regression | `angular_plsr.csv.gz` | Paired only |

The regression comparison uses an internal implementation. Comparisons read from published figures have different provenance. The software release excludes private data and historical prediction matrices.
