# Archived figure scripts

The figure numbers below refer to the original benchmark release. For the current output names and the difference between the single-estimator and paired fits, see the [paper guide](../paper/README.md).

These scripts consume frozen, small result/source-data tables. They do not train a model or select a panel using model performance.

- `figure6_starmap.py`: seed 22 is fixed as the median-JSD seed (rank 3/5); the public plot includes all 13 evaluated types. With frozen `--prediction` and `--truth` tables it also renders the illustrative eL6/Oligo spatial panels.
- `figure7_cosmx.py`: seed 44 is fixed as the median dataset-level-JSD seed; `LUAD-13__FOV16` is verified by the truth-tumor-fraction median rule. With frozen prediction, truth, and spot metadata it renders the Tumor/Macrophage spatial and patient-JSD panels.
- `supplementary_figure_s1.py`: complete STARmap type summary.
- `supplementary_figure_s2.py`: conditional versus full-truth neutrophil sensitivity.

Run each script with `--help` for repository-relative defaults and optional output locations.
