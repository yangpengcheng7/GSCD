# IGSCD 17.0 · Optional joint calibration

The manuscript uses the [primary IGSCD workflow](https://github.com/yangpengcheng7/GSCD/tree/main/paper) for its default fractions. In this standalone extension, `raw.csv` contains the initial cosine estimate and `joint.csv` contains the calibrated estimate. The primary workflow writes its spatially averaged fractions to `prop_GSCD.csv.gz`.

The extension estimates cell-type proportions at each spatial location. The central and spatial scores use one graph encoder and one set of reference prototypes. The joint model combines both sets of scores before conversion to fractions. It learns this conversion on synthetic reference mixtures. Each new tissue section requires a new fit.

## Run the CPU example

Extract this folder and run commands from the directory containing `run.py`. In a fresh Python 3.12 environment install the four numerical dependencies once. All example commands then run offline.

```text
python -m pip install -r requirements.txt
python run.py demo --out demo
python -m unittest discover -s tests -v
```

The example contains 240 synthetic reference cells of four types, 240 genes and 144 synthetic locations. The demo loads the matching encoder and graphs, recalculates the reference prototypes, encodes the same counts with and without spatial edges, generates 2,800 ten-cell reference mixtures and fits the calibrations. It checks all eight output matrices against `expected/`. Its main output is `demo/joint.csv`. The tests cover duplicate IDs and genes, zero or negative entries, label alignment, rank ties, projection, mixtures and the separate diagnostic. The synthetic example has no bearing on the reported tissue accuracy.

Check that `run.json` reports 144 spots, 198 markers, rank 4 and four types. Each row in `joint.csv` sums to one. Small floating point differences across libraries are expected. The frozen example check uses an absolute tolerance of 0.0005 per entry. Use a fresh output folder for each run.

## Train on RNA counts

In a separate Python 3.10 environment, install the training dependencies. The Linux test environment used Python 3.10.8 and PyTorch 2.1.2. The CPU command below works without a graphics card. For CUDA, use the corresponding PyTorch wheel index and change the training flag to `--device cuda`.

```text
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-train.txt
python run.py fit example --seed 11 --device cpu --out trained
python run.py replay example --encoder trained/encoder.npz --out replayed
```

For another section, replace `example` with a directory containing the four CSVs below. The data are dense and the first column of every table contains distinct row identifiers. Header names must also be distinct. Use UTF-8. Supply the intended reference sample and gene panel. To match a study panel exactly, use the corresponding selection and filtering code in Additional file 5 before running this command.

| File | Rows | Columns after the ID |
|---|---|---|
| reference.csv | Reference cells | Nonnegative integer counts, one column per gene |
| labels.csv | The same reference cell IDs | One column named type, at least 10 cells per type |
| spatial.csv | Spatial spots | Nonnegative integer counts, one column per gene |
| coordinates.csv | The same spatial spot IDs | x and y, in the same scale, one unique pair per spot |

The software aligns labels and coordinates by ID and matches genes by name in reference order. It requires at least 50 shared genes, two cell types and 11 spots. Each library must have positive counts on the matched panel. The output order follows the spatial table and the order of first appearance of each reference type. Supply one section at a time to avoid connecting unrelated coordinate systems.

The fit uses the published 400-epoch shared encoder with the angular loss, 128 and 50 channels and the separate permutation stream. It uses the union of the first 50 Wilcoxon markers per type after library-size normalization and log transformation. The spatial graph comes from the alpha complex. The method uses the RNA and coordinates of the unlabelled target section during training. The saved encoder and two graphs can be replayed on the same inputs. Input digests prevent unintended replay on another section. New fits may differ across platforms.

## Read the outputs

| File | Interpretation |
|---|---|
| joint.csv | Joint calibration using projected central and spatial information |
| raw.csv | Fixed-temperature cosine predictions, temperature 0.1 |
| central.csv, spatial.csv | Separately calibrated single-input predictions |
| mean.csv | Arithmetic mean of those two probability vectors |
| temperature.csv | One temperature fitted on the reference mixtures |
| central_response.csv, spatial_response.csv | Cosines by spot and class before calibration |
| coefficients.npz | Prototype matrix U, projector P, rank, marker names, coefficient matrices and inverse temperature |
| encoder.npz | Produced by fit. Includes graph edges, the two-layer encoder and the training history |
| run.json | Seed, class order, dimensions, input fingerprint and elapsed time |

The software returns all classes and no spatial post-smoothing. For study endpoints defined on a subset of classes, normalize the selected columns of each distribution before comparing. In the four-group cortex comparison, the average is taken **after** conditioning each of the two single-input predictions. The all-class mean file is intended for full-composition use. The outcome-informed optimal weight in the paper is an evaluation benchmark and is absent from the prediction path.

## Evaluate ordering where observations exist

```text
python run.py diagnose --raw demo/raw.csv --joint demo/joint.csv --observed example/observed.csv --out diagnostic
```

Provide observed **fractions** with the same spot IDs, cell-type labels and denominator. The command aligns labels, checks probability sums and reports mean natural-log Jensen–Shannon divergences in `summary.json` and location-specific results in `loss_by_spot.csv`. A positive `order_gain_at_projected_values` indicates better agreement after assigning the same fraction sizes according to the joint ranking. Expected demo values are about 0.09036 for raw, 0.01811 for projected joint and 0.02549 for this order gain. The symmetric order and value components in the same file are a separate decomposition. Tied assignments are averaged over their permutations. Observations are read only by this command. Prediction does not identify which calibration is most accurate for a new unlabelled section.

To recreate the synthetic inputs, run `python make_example.py regenerated`. Source notices and the scope of the MIT licence appear in NOTICE.md. Research-data access follows the manuscript and the source studies.

