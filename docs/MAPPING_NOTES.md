# Frozen mapping notes

Only the Phase 2A frozen mappings are used. The JSON dictionaries are functionally identical to the mappings used by the frozen predictions; packaging adds only status and exclusion metadata.

## STARmap-MVC

- 13 evaluated final types.
- HPC is excluded: no defensible hippocampal counterpart exists in the VISp GSE115746 reference.
- Target `Smc` pairs with reference `SMC`; the implementation's final column label is `Smc`.
- Reference `Lamp5 + Sncg` maps to broad `Reln` (`BROAD_CATEGORY`).
- Target `eL6-1 + eL6-2` and reference `L6 IT + L6 CT + L6b` map to broad `eL6`.
- These broad/many-to-one relations are not exact synonyms.

## CosMx-NSCLC

- 15 modeled types.
- Neutrophil is excluded because the GSE131907 raw annotation contains no explicit neutrophil population.
- Memory CD4 maps to broad CD4 T; memory CD8 maps to broad CD8 T.
- mDC maps to broad Dendritic cell; pDC remains a separate pDC type.

No mapping was optimized or changed for this public package.
