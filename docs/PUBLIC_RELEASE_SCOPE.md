# Public release scope

## Primary IGSCD workflow

The [paper directory](../paper/README.md) identifies the primary estimator, validates the two benchmark grids and provides a paired comparison using the existing source functions. Its manifest records the pinned core files and the manuscript drivers. It contains no tissue measurements, new trained weights or new benchmark results.

## Optional joint calibration, release 17.0

The `igscd/` directory is the standalone software distribution. It includes the joint calibration
code, tests, a synthetic example, its small frozen encoder and expected output tables.
Its [manifest](../igscd/MANIFEST.sha256) covers the other 38 files in that directory.
No human or animal tissue measurements are included in the IGSCD example.

## Original GSCD release

- core GSCD implementation;
- public STARmap-MVC and CosMx-NSCLC benchmark adapters;
- Phase 2A frozen mappings;
- metric, patient aggregation, bootstrap, and missing-type sensitivity implementations;
- figure scripts and frozen configurations/seeds;
- manuscript-level frozen result tables;
- original-project baseline wrappers/configuration (without third-party package source).

## Outside the original GSCD release

- unrelated, unused, failed, or debug experiments;
- unpublished extensions and GOLD007;
- large intermediate embeddings, checkpoints, and prediction matrices;
- third-party raw datasets;
- private server/project metadata and credentials.

The excluded materials are not required to understand the implemented GSCD method; large third-party or intermediate artifacts are omitted from GitHub and may be archived separately when appropriate.
