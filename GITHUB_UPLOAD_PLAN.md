# GitHub upload plan

Target remote after human approval: `https://github.com/yangpengcheng7/GSCD`.

Proposed branch: `submission-reproducibility-20260816`.

## Updated existing public paths

- `README.md`: replace placeholder with truthful submission-stage scope and reproduction instructions.
- `.gitignore`: add data, prediction, checkpoint, cache, and credential exclusions.

## Content-unchanged existing public path

- `LICENSE`: existing MIT text/copyright retained; line endings normalized to LF only.

## New paths

- core `gscd/` implementation and stable public facades;
- benchmark adapters/frozen mapping/configuration under `benchmarks/`;
- `scripts/`, `evaluation/`, `figures/`, `configs/`, `baselines/`;
- compact frozen tables under `results/`;
- environment files, provenance, security/testing reports, and documentation.

## Excluded paths/artifacts

- `data/`, third-party raw/processed matrices, full predictions, model checkpoints, embeddings, caches;
- GOLD007 and non-manuscript/unpublished/failed/debug experiments;
- private server paths, credentials, and internal research metadata.

## Staging state

The candidate was initialized as an empty local Git repository on branch `submission-reproducibility-20260816`, with `origin` set to the public remote only as metadata. `git status --short` showed 76 paths staged as added and no unstaged tracked changes. This all-added presentation is expected because the candidate is an isolated staging repository; relative to the existing public remote, README and `.gitignore` are updates and LICENSE is unchanged as classified above.

The cached diff summary contains 76 files: 73 text/source/configuration/result paths and three generated binary QA PNGs. Runtime `__pycache__` files created during local checks are ignored and not staged. No commit, push, force-push, release, remote-history rewrite, or GitHub API mutation occurred or is authorized in Phase R1.
