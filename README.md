# dual-branch-fusion-diagnostics

Code and derived data for:

> **Error Geometry and Identifiability of Scalar Fusion in Two-Branch Time-Series Forecasters**
> Hongbing Wang, Zhibo Zhu
> School of Big Data and Computer Science, Guizhou Normal University, Guiyang, China
> IEEE Transactions on Signal Processing (under review), 2026

This repository accompanies the paper and contains the **NumPy-only
diagnostics** plus the **derived CSV/JSON statistics** needed to audit its
figures and tables. It intentionally does **not** contain FreqMi code or data.

> **Status:** private release candidate. The numeric audit
> (`docs/TABLE_AUDIT.csv`) reports **925 MATCH, 0 MISMATCH, 12 MISSING**; the
> MISSING cells are the hard-coded sampling frequency and dataset family in
> Table S8. See `docs/RELEASE_CHECKLIST.md`.

## Scope

| Item | Included |
|---|---|
| MixLinear | yes |
| TimeMixer (`alpha_fusion=2` wrapper) | yes |
| DLinear | yes |
| FreqMi | **no** |
| Raw benchmark datasets | no (download from the original sources) |
| Model checkpoints | no |
| Derived per-configuration statistics | yes |
| Alpha-sweep NPZ files | no (only derived CSV/JSON) |

Datasets: ETTh1, ETTh2, ETTm1, ETTm2, Weather, Electricity.
Horizons: 96, 192, 336, 720. Seeds: 2025, 2026, 2027.

## Installation

The diagnostic library only needs NumPy:

```bash
python -m pip install -e .
# tests (standard library unittest; pytest also works if installed)
python -m unittest discover -s tests
```

The model-specific collection scripts in `scripts/eval_model_specific/`
additionally require PyTorch and the corresponding upstream repositories; they
are not needed to reproduce the released tables.

## Quick start

```python
import numpy as np
from dbd import decompose, alpha_star, gdn, gamma_metrics

# e_a, e_b: (n_seeds, n_windows, n_elements) branch errors
out = decompose(e_a, e_b, n_boot=1000, seed=12345)
print(out["shared_frac_A"], out["rhoU"], out["rhoV"])

astar = alpha_star(a, b, c)          # closed-form optimum of the MSE parabola
print(gdn(0.9, 0.4, 0.9, 1.0, 0.44, 0.38))
print(gamma_metrics(a, b, c, mean_a, mean_b, centered=False))
```

## Repository layout

```
src/dbd/                       NumPy-only diagnostics
  decomposition.py             separate-U decomposition, bootstrap CI, pairings
  fusion.py                    alpha-MSE law, alpha*, G/D/N, gamma*
  diagnostics.py               covariance-sign screen and reliability flags
  io.py                        CSV/JSON loaders
scripts/
  reproduce_main_figures.py    main-text figures from derived data
  reproduce_si_tables.py       supplementary tables from derived data
  eval_model_specific/         per-model collection scripts (need PyTorch)
data/derived/main/             main-text tables and figures data
data/derived/supplementary/    supplementary tables and figures data
data/derived/analysis/         seed-dispersion and auxiliary analyses
data/raw_optional/             small pairing JSONs (optional provenance)
docs/                          data manifest, audit, reproduction, environment
tests/                         NumPy-only unit tests
```

## Reproduce the paper artifacts

```bash
# 12 unit/regression tests, including published-number checks
python -m unittest discover -s tests

# Tables III/S7/S9/S10/S11 -> reproduced_tables/
python scripts/reproduce_si_tables.py

# Main figures (requires matplotlib) -> scripts/figures/*.pdf
python scripts/reproduce_main_figures.py

# Cell-by-cell audit against the final manuscript (needs the paper source)
python scripts/audit_tables.py --paper /path/to/TSP_paper \
  --mat2 /path/to/TSP素材2 --mat3 /path/to/TSP素材3 \
  --mat4 /path/to/TSP素材4 --mat5 /path/to/TSP素材5 \
  --out docs/TABLE_AUDIT.csv
```

## Data provenance

The release is assembled from internal experiment material packs
(`MAT2`–`MAT5`). Only derived statistics are redistributed: per-configuration
decompositions, gamma/gauge summaries, pairing summaries, and table-ready CSVs.
No raw benchmark time series and no model checkpoints are included.

See `docs/DATA_MANIFEST.csv` for the file-by-file mapping and
`docs/REPRODUCE.md` for the computation pipeline.

## Known limitations

- The TimeMixer branch pair is defined by the paper's `alpha_fusion=2` wrapper;
  wrapper outputs at `alpha=0.5` are close to, but not identical with, the
  native TimeMixer sum. Cross-architecture conclusions are therefore
  wrapper-relative.
- DLinear uses the `2S/2T` convention: at `alpha=0.5` it reproduces the original
  sum, and its negative `rho_U` is a structural mirror-cancellation property,
  not an estimation failure.
- MixLinear has three degenerate configurations (ETTh1-192, Electricity-336,
  Electricity-720) where the shared variance is near zero; they are excluded
  from U-dominant medians but retained in validity counts.
- The DLinear single-branch protocol uses a reversible patch in
  `scripts/dlinear_alpha/` plus `scripts/eval_model_specific/dlinear/analyze_dlinear.py`;
  both are included here. The upstream LTSF-Linear checkout has no git
  metadata, so a commit hash cannot be recorded.

## License and citation

MIT. See `LICENSE` and `CITATION.cff`.