# GSCD and IGSCD

Use [IGSCD 17.0](igscd/README.md) to estimate cell-type fractions from a spot and its neighbours.
The joint calibration learns from synthetic neighbourhoods with known cell fractions at the centre.
The [original GSCD implementation](#original-gscd) uses fixed-temperature cosine scores.

## Try IGSCD

Use a fresh Python 3.12 environment. From the root of this repository, run

    cd igscd
    python -m pip install -r requirements.txt
    python run.py demo --out demo

The example uses synthetic counts and a stored encoder. It runs on a CPU and checks eight output tables
against [expected values](igscd/expected/). The main result is a table of fractions in
`demo/joint.csv` with 144 spots and four cell types. Use a new output directory for every run.

- [Inputs, fitting, replay and tests](igscd/README.md)
- [How to interpret the estimates and compare the two readouts](docs/IGSCD.md)
- [Release contents and source notices](igscd/NOTICE.md) and [MIT license](igscd/LICENSE)
- [IGSCD 17.0 source](https://github.com/yangpengcheng7/GSCD/tree/igscd-v17.0/igscd) and [GSCD baseline](https://github.com/yangpengcheng7/GSCD/tree/4cf71fe0782e18acf3038f05fb2b1070e3bed903)

## Original GSCD

**GSCD: Geometry-consistent Spatial Cell Deconvolution via Hyperspherical Representation Alignment**

The following commands reproduce the original GSCD benchmarks. Run them from the repository root in a separate environment. The GSCD scripts and the IGSCD command line use different sets of dependencies.

## What is included

- The paper-used shared two-layer GCN, DGI-inspired local graph contrastive objective, direct ArcFace classifier, prototype construction, cosine-softmax inference, and optional Laplacian smoothing.
- Public adapters and frozen mappings for STARmap-MVC and CosMx-NSCLC.
- The manuscript metric definitions, patient-level aggregation, percentile bootstrap, and missing-neutrophil sensitivity code.
- Frozen configurations, seeds, small manuscript-level result tables, and Figure 6/7 and Supplementary Figure S1/S2 scripts.
- Original-project wrappers for Tangram, cell2location, and DestVI; third-party implementations are installed from their own packages and are not vendored here.

## Method scope

The shared encoder has two graph-convolution layers (input to 128 dimensions, then 50 dimensions) with shared weights across reference and spatial inputs. The target branch uses row-shuffle corruption, local neighborhood readout, and a bilinear discriminator. The training loss is

`L = L_ArcFace + 0.1 L_graph`,

with ArcFace scale `s=16` and margin `m=0.3`. Reference prototypes are used for cosine-softmax inference with `tau=0.1`; Laplacian smoothing with `alpha=1` is optional spatial regularization.

## Environment

```bash
conda env create -f environment.yml
conda activate gscd-submission
```

The exact compact pip alternative is in `requirements.txt`; optional baseline packages are in `requirements-baselines.txt`.

## Data and preprocessing

Third-party data are not redistributed. Download them from the sources listed in the benchmark READMEs and place them under `data/downloads/`. Example commands using the real CLIs are:

```bash
python benchmarks/starmap/prepare_source.py --help
python benchmarks/starmap/prepare_reference.py --help
python benchmarks/cosmx/prepare_source.py --help
python benchmarks/cosmx/prepare_reference.py --help
```

The intended prepared layout is:

```text
data/starmap/processed/{small,visium_like,large}/
data/cosmx/processed/{small,visium_like,large}/
data/references/gse115746/reference.h5ad
data/references/gse131907/reference.h5ad
```

Each scale directory contains `pseudo_st.h5ad` and `true_composition.csv`. See the benchmark READMEs for complete schema requirements and example preprocessing calls.

## Run GSCD

First perform a non-training preflight:

```bash
python scripts/run_gscd.py --dataset starmap --scale visium_like --reference external --preflight-only
python scripts/run_gscd.py --dataset cosmx --scale visium_like --reference external --preflight-only
```

Formal public-benchmark runs use five fixed seeds and 400 epochs:

```bash
python scripts/run_gscd.py --dataset starmap --scale visium_like --reference external --seed 22 --epochs 400
python scripts/run_gscd.py --dataset cosmx --scale visium_like --reference external --seed 44 --epochs 400
```

Run the other seeds listed in `configs/seeds.yaml` identically. Outputs are written to `results/runs/`; this directory is ignored because full prediction matrices are large.

## Evaluate and regenerate figures

```bash
python scripts/evaluate.py --prediction prediction.csv --truth truth.csv --output-dir results/evaluation
python figures/figure6_starmap.py
python figures/figure7_cosmx.py
python figures/supplementary_figure_s1.py --output figures/generated/supplementary_figure_s1.png
python figures/supplementary_figure_s2.py
```

The CosMx primary estimand is conditional composition over 15 mapped types. Truth is renormalized within retained mapped mass; the 450 of 55,448 zero-coverage spots are excluded. JSD is the natural-log Jensen-Shannon **divergence**, not SciPy's square-root distance. The full-truth sensitivity appends a zero neutrophil prediction, evaluates all 55,448 spots, and leaves neutrophil PCC undefined.

## Reproducibility boundary

Frozen small tables reproduce the reported manuscript-level values without distributing multi-gigabyte predictions. Recomputing those tables from predictions requires the separately archived frozen prediction matrices. Downloading public data and running the commands above reproduces the analysis from preprocessing onward, but it is computationally substantial. See `docs/REPRODUCIBILITY.md` and `docs/PUBLIC_RELEASE_SCOPE.md`.

## License

MIT; the `LICENSE` file is retained from the existing public repository.
