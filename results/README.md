# Archived benchmark tables

Use the [paper protocol](../paper/README.md) to distinguish the single-estimator and paired fits. The tables here retain their original file names and numbering. Match a result to its series before comparing seeds.

These compact tables are frozen derivatives of the formal predictions and Phase 2A review. They are included for transparency; large prediction matrices and checkpoints are not included.

- `starmap_all_type_pcc.tsv`: all 13 STARmap types, including low and negative PCC values.
- `starmap_figure6_seed_rank.tsv`: five-seed JSD ranking; seed 22 is median (rank 3/5).
- `cosmx_overall_metrics.tsv`: four-method conditional, spot-pooled metrics.
- `cosmx_patient_metrics.tsv`: patient-balanced method summaries and 10,000-draw percentile intervals.
- `cosmx_neutrophil_sensitivity.tsv`: conditional and full-truth overall sensitivity.
- `cosmx_neutrophil_sensitivity_patient.tsv`: patient-level conditional/full-truth sensitivity.
- `cosmx_figure7_fov_selection.tsv`: truth-only FOV selection source data.
- `frozen_result_manifest.tsv`: provenance and freeze status.

JSD values are natural-log Jensen-Shannon divergence. Computational-seed variation is not biological replication. CosMx has five patient units; the STARmap external benchmark has one tissue/sample.
