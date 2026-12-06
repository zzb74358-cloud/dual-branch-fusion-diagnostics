# Release checklist

Last updated: 2026-12-06

## Confirmed decisions

- Visibility: **private** GitHub repository until the author approves public release.
- License: **MIT**, `Copyright (c) 2026 Hongbing Wang and Zhibo Zhu`.
- Title: *Error Geometry and Identifiability of Scalar Fusion in Two-Branch Time-Series Forecasters*.
- Authors: Hongbing Wang; Zhibo Zhu.
- Scope: MixLinear, TimeMixer (`alpha_fusion=2` wrapper), DLinear. **FreqMi excluded.**
- Raw datasets and model checkpoints are not redistributed.

## Included and verified

- [x] NumPy-only diagnostics (`src/dbd/`): separate-U decomposition, bootstrap CI,
      seed pairings, alpha-MSE law, alpha*, G/D/N, gamma*, covariance-sign screen.
- [x] Unit tests: `python -m unittest discover -s tests` → **12 tests, OK**.
- [x] Derived data under `data/derived/` and optional JSON under `data/raw_optional/`.
- [x] Main figure scripts regenerate: Fig. 1, Fig. 2, Fig. 3, Fig. S1, Fig. S3.
- [x] `scripts/reproduce_si_tables.py` regenerates Tables III/S7/S9/S10/S11.
- [x] Numeric audit: `docs/TABLE_AUDIT.csv` → **925 MATCH, 0 MISMATCH, 12 MISSING**.
- [x] DLinear patch, `DLinearAlpha.py`, and `analyze_dlinear.py` synchronized
      from the evaluation environment (that checkout has no git metadata).
- [x] No server paths, tokens, checkpoints, raw datasets, or FreqMi files.

## Missing / blocked

| Item | Why | Impact | Action |
|---|---|---|---|
| `--pairing` collector | The local `collect_planb.py` does not implement seed permutations; the released pairing CSV/JSON were produced by a later internal version | Pairing results are shipped as derived CSV/JSON, not regenerable from this file alone | Provide the later collector, or document derived-only |
| Table S8 sampling/family | The paper hard-codes sampling frequency and dataset family; no CSV source | 12 MISSING cells in `TABLE_AUDIT.csv`; channels are verified | None; record as hard-coded |
| `gh` CLI | Not installed on this server | Cannot create/push the private GitHub repository automatically | Install `gh`, or create the repo manually and push |

The DLinear files previously missing from this candidate have been synchronized:
`scripts/eval_model_specific/dlinear/analyze_dlinear.py` and
`scripts/dlinear_alpha/{apply.sh,revert.sh,dlinear_alpha.patch,DLinearAlpha.py}`.
The upstream LTSF-Linear checkout has no git metadata, so no commit hash is
recorded.

No evaluation-server IP address, username, or absolute internal path is written
to this repository.

## Pre-publication steps

1. Review `docs/TABLE_AUDIT.csv` (all MATCH except the 12 recorded MISSING cells).
2. Review `docs/DATA_MANIFEST.csv`.
3. Create a **private** GitHub repository and push this directory.
4. After author approval, change visibility to public if desired.