# IGSCD 17.0

The example and command line implement the projected readout used for the joint calibration analyses. The original GSCD modules remain under gscd/. Reference sampling for each published cohort and manuscript-specific comparisons remain in the accompanying analysis archives.

## Included in this release

- A fitting command accepts four labelled CSV tables, learns the original two-layer encoder and saves its weights and graphs.
- A numerical replay uses both the isolated and graph-encoded versions of each spatial location. It holds the encoder fixed, simulates labelled reference mixtures and fits the proportion models.
- Output tables distinguish raw cosine, projected joint calibration, separate central and spatial calibrations, their arithmetic average and a scalar temperature fitted on the same mixtures.
- The evaluation command checks measured fractions and reports the changes from reassigning estimated fractions to cell types.
- An offline example includes synthetic counts, the corresponding fitted encoder, expected matrices and tests. The example may be shared under the MIT license.

