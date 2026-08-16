# External baseline wrappers

This directory contains the project-authored wrapper used for Tangram, cell2location, and DestVI. It does not redistribute third-party source code. The wrapper prepares the same target spots, reference cells, reference-only marker genes, 15-type order, and positive-coverage mask used by GSCD.

Frozen CosMx budgets are documented in the three YAML files. The confirmatory runner uses raw integer-like `.X` for cell2location and DestVI; Tangram receives library-size-normalized, log1p-transformed copies. Install each third-party method according to its upstream license and version constraints before use.

Example (not executed during release packaging):

```bash
python baselines/run_external_baseline.py --dataset cosmx --method tangram --seed 11
python baselines/run_external_baseline.py --dataset cosmx --method cell2location --seed 11
python baselines/run_external_baseline.py --dataset cosmx --method destvi --seed 11
```

The Phase R1 audit runs only `--help`, syntax/import checks, and tiny metric smoke tests; it does not rerun these baselines.
