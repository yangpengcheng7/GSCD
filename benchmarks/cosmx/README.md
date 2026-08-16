# CosMx-NSCLC public benchmark

## Sources

- Cell-resolved CosMx NSCLC target: [figshare item 25976224, version 2](https://figshare.com/articles/dataset/25976224/2).
- Independent NSCLC single-cell reference: [GEO GSE131907](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE131907).

No source data are included. Place downloaded files under `data/downloads/cosmx/` and `data/downloads/gse131907/`.

The target record provides the h5ad used by the adapter:

```bash
curl -L 'https://ndownloader.figshare.com/files/46841842' \
  -o data/downloads/cosmx/cosmx_human_nsclc_clustered.h5ad
```

## Required standardized target schema

`prepare_source.py` accepts an h5ad whose observations contain `sample`, `fov`, `patient`, and `cell_type`; `obsm['spatial']` contains finite coordinates and `layers['counts']` contains raw counts. The adapter deliberately validates this schema and does not pretend that arbitrary figshare layouts are interchangeable. Conversion from the downloaded record to this schema must preserve the original count matrix, identifiers, annotations, and coordinates.

```bash
python benchmarks/cosmx/prepare_source.py --help
python benchmarks/cosmx/prepare_source.py \
  --input-h5ad data/downloads/cosmx/cosmx_human_nsclc_clustered.h5ad \
  --output-dir data/cosmx/processed
```

Pseudo-spots are built independently within each sample/FOV; no FOV is crossed. Grid sizes are 150, 300, and 600 source-coordinate units. `visium_like` describes aggregation density only and is not native Visium.

## External reference

The generic ingestion adapter reads a genes-by-cells raw-count table plus cell metadata:

```bash
python benchmarks/cosmx/prepare_reference.py --help
python benchmarks/cosmx/prepare_reference.py \
  --matrix data/downloads/gse131907/GSE131907_Lung_Cancer_raw_UMI_matrix.txt.gz \
  --metadata data/downloads/gse131907/GSE131907_Lung_Cancer_cell_annotation.txt.gz \
  --metadata-id-column Index \
  --celltype-column Cell_subtype \
  --dataset-id GSE131907 \
  --output data/references/gse131907/reference.h5ad
```

Column names and separators must match the downloaded representation; use the CLI separator flags when needed. The script checks matrix/metadata alignment, annotation coverage, and integer-like counts.

## Frozen estimand

Fifteen modeled types are evaluated. GSE131907 raw annotations have no explicit neutrophil population, so neutrophil is excluded from model space. Memory CD4/CD8 types are mapped to broad CD4/CD8 T categories, mDC to broad Dendritic cell, and pDC remains separate. Primary truth is renormalized within mapped mass; 450/55,448 pure-neutrophil zero-coverage spots are excluded. The separate full-truth sensitivity assigns every method zero predicted neutrophil and evaluates all spots.
