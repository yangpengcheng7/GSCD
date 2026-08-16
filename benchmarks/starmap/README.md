# STARmap-MVC public benchmark

## Sources

- STARmap source: [Zenodo record 10698912](https://zenodo.org/records/10698912).
- Independent mouse VISp single-cell reference: [GEO GSE115746](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE115746).

No source data are included in this repository. Place downloaded files under `data/downloads/starmap/` and `data/downloads/gse115746/`.

```bash
curl -L 'https://zenodo.org/records/10698912/files/STARmap_mouse_visual_cortex.zip?download=1' \
  -o data/downloads/starmap/STARmap_mouse_visual_cortex.zip
unzip data/downloads/starmap/STARmap_mouse_visual_cortex.zip -d data/downloads/starmap/
```

## Frozen target/reference harmonization

The evaluated target space contains 13 types. HPC is excluded because no defensible hippocampal counterpart exists in the VISp reference. Target `Smc` is paired with reference `SMC` (the stored final output label remains `Smc`). `Lamp5` and `Sncg` are merged into broad `Reln`; target `eL6-1/eL6-2` and reference `L6 IT/L6 CT/L6b` are merged into broad `eL6`. These broad-category relations are not exact-synonym claims.

## Preparation

Inspect exact arguments first:

```bash
python benchmarks/starmap/prepare_source.py --help
python benchmarks/starmap/prepare_reference.py --help
```

Then provide the downloaded STARmap h5ad and fine-annotation TSV:

```bash
python benchmarks/starmap/prepare_source.py \
  --h5ad data/downloads/starmap/STARmap_mouse_visual_cortex/STARmap_20180505_BY3_1k.h5ad \
  --annotation data/downloads/starmap/STARmap_mouse_visual_cortex/gt/Annotation_STARmap_20180505_BY3_1k.txt \
  --output-dir data/starmap/processed
```

Prepare the external reference from the GSE115746 count matrix and metadata. `--target-gene-source` may be repeated and must point to a target h5ad or a text file containing target genes:

```bash
python benchmarks/starmap/prepare_reference.py \
  --counts data/downloads/gse115746/GSE115746_cells_exon_counts.csv.gz \
  --metadata data/downloads/gse115746/GSE115746_complete_metadata_28706-cells.csv.gz \
  --target-gene-source data/starmap/processed/visium_like/pseudo_st.h5ad \
  --output-h5ad data/references/gse115746/reference.h5ad
```

The target constructor aggregates non-overlapping cells independently within the STARmap sample and sums expression/counts. `small`, `visium_like`, and `large` are source-coordinate grid scales (250, 500, and 1000); `visium_like` describes aggregation density and is not a native Visium assay.
