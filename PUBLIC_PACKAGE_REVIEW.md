# Public package review

1. **Core GSCD model included?** YES — the actual shared two-layer encoder and training path are present.
2. **ArcFace included?** YES — normalized embeddings/weights, scale 16, margin 0.3.
3. **Graph objective included?** YES — row-shuffle corruption, local neighborhood readout, bilinear discriminator, and weight 0.1.
4. **Cosine-softmax included?** YES — prototype inference with frozen temperature 0.1.
5. **Smoothing included?** YES — optional Laplacian smoothing with frozen alpha 1.
6. **STARmap mapping correct?** YES — Phase 2A functional mapping, 13 types, HPC excluded, and broad Reln/eL6 semantics retained.
7. **CosMx mapping correct?** YES — Phase 2A functional mapping, 15 types, neutrophil excluded for missing explicit reference annotation, broad CD4/CD8/DC rules retained, pDC separate.
8. **Metrics manuscript-consistent?** YES — per-spot RMSE/MAE/natural-log JSD divergence/Hellinger and per-type PCC with undefined PCC skipped.
9. **Patient aggregation included?** YES — metric within patient, seed metrics averaged afterward, five-patient balanced mean, 10,000-replicate with-replacement percentile bootstrap.
10. **Figure 6/7 reproducible?** YES — frozen seed/FOV rules and source tables are public; full spatial panels accept separately archived frozen prediction/truth inputs. Non-training default render checks pass.
11. **Any credential included?** NO.
12. **Any private absolute path included?** NO; public code uses repository-relative paths. Provenance uses logical source aliases.
13. **GOLD007 included?** NO; its name appears only in explicit scope-exclusion documentation.
14. **Any unpublished extension included?** NO. Included alternate functions are manuscript-reported ablations, documented in the extraction review.
15. **Any third-party raw data copied?** NO.
16. **Package size?** 618,347 bytes (603.9 KiB; 0.590 MiB), excluding ignored runtime caches and Git metadata.
17. **File count?** 76 public files, comprising source, configuration, compact TSVs, documentation, checksums, and three generated QA figures.
18. **Suitable as a submission-stage public package?** YES — within the stated scope and subject to human review before push.

## Verification boundary

The candidate passed syntax, imports, real CLI `--help`, tiny metric/missing-type tests, mapping assertions, and deterministic figure-source rendering. Formal model training and baseline reruns were prohibited and were not performed. Large frozen prediction matrices are not in GitHub; exact aggregate-table regeneration from those predictions requires their separate archive.

## Verdict

**SAFE_TO_UPLOAD**
