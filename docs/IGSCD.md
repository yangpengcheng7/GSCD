# Optional joint calibration for IGSCD

The [primary estimate](../paper/README.md) uses fixed-temperature cosine fractions and spatial averaging.
This page describes the optional 17.0 software. The joint estimate has no additional averaging step.
When reporting a comparison, specify the fitted series, reference, type set and output file.

[Software and setup](../igscd/README.md) · [License](../igscd/LICENSE) · [Citation](../igscd/CITATION.cff)

## From prototype scores to fractions

The same trained encoder represents each spot twice. A pass with self-loops gives the central response,
and a pass with spatial edges gives the spatial response. Both use the same reference prototypes.
The calibration uses simulated neighbourhoods whose central cell fractions are known.
It fits the two responses together before converting the scores to fractions.
Each change in prototype similarity can affect the estimated fraction of more than one cell type.

For a new section, the encoder uses unlabelled target counts and coordinates together with labelled
reference cells. Fit one section at a time. Use the [input specification](../igscd/README.md#train-on-rna-counts)
for the four count, label and coordinate files. The training command requires the training environment.
The synthetic example includes a stored encoder, so the demo can run in a smaller CPU environment.

## Which table answers which question?

| File | Estimate | What changes |
| --- | --- | --- |
| `raw.csv` | Original cosine estimate | Spatial scores at temperature 0.1 |
| `temperature.csv` | Fitted temperature | A single scale for the spatial scores preserves the ranking at any positive temperature |
| `central.csv` | Central response | Calibration uses the isolated spot |
| `spatial.csv` | Spatial response | Calibration uses the spot on the spatial graph |
| `mean.csv` | Equal average | Each separately calibrated table contributes half the estimate |
| `joint.csv` | Joint calibration | The model uses both responses and can change the ordering of cell types |

All six estimates use the same encoder within a fit. The output tables describe the full set of
reference types. When evaluating a subset, normalize each distribution over the retained types
before comparison. If averaging two conditional estimates, normalize each one first.

## What changes when the order changes?

The [diagnostic](../igscd/README.md#evaluate-ordering-where-observations-exist) uses observed fractions.
It takes the fraction values from one prediction and assigns them to types in the order given by the other.
The resulting change in Jensen–Shannon divergence quantifies the effect of reassignment for those values.
The symmetric summary averages over the two choices of fraction values.

The diagnostic requires observations at the same locations with the same cell-type definitions.
Where independent cell counts are unavailable, differences between the two estimates identify locations
that depend on the choice of calibration. Their size alone cannot establish which estimate is more accurate.

## Reproducible versions

- The [17.0 tag](https://github.com/yangpengcheng7/GSCD/tree/igscd-v17.0/igscd) preserves the original 39-file distribution. The current branch clarifies the role of the extension in its README and updates its checksum.
- [GSCD at 4cf71fe](https://github.com/yangpengcheng7/GSCD/tree/4cf71fe0782e18acf3038f05fb2b1070e3bed903) provides the encoder, cosine readout and spatial solver. The paper entry point fixes the smoothing weight to 1 for the primary benchmark output.
- [Tests](../igscd/tests/) and [expected outputs](../igscd/expected/) use synthetic data. The example checks the software independently of the tissue studies.

To check the files in a release downloaded from GitHub, use a clean checkout. On systems with GNU coreutils,
run the following commands from the project root.

    cd igscd
    sha256sum -c MANIFEST.sha256

See [the package README](../igscd/README.md) for the commands to fit, replay and test the model.
