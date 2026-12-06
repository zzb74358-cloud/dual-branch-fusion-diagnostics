# Environment

## Verified on the release server

- Python 3.9.25
- NumPy 1.23.5
- OS: Linux

The NumPy-only diagnostics run with this environment. The model-specific
collection scripts require PyTorch and the corresponding upstream codebases.

## Upstream repositories

| Architecture | Upstream repository | Commit used |
|---|---|---|
| MixLinear | `https://github.com/aitianma/MixLinear` | `71b5db62e38b1cb108faa1e1d4687287b4568f3b` |
| TimeMixer | `https://github.com/kwuking/TimeMixer` | `e24610583b36fdd8c76cc17a8df4e65759a5f460` |
| DLinear | LTSF-Linear (upstream) | not a git checkout; commit unavailable. The reversible patch is in `scripts/dlinear_alpha/`. |

The DLinear evaluation uses a reversible `DLinearAlpha` patch and
`scripts/eval_model_specific/dlinear/analyze_dlinear.py`; both are included.
Apply the patch with `scripts/dlinear_alpha/apply.sh <LTSF-Linear repo>`.

## Optional: PyTorch collection environment

To regenerate the per-window statistics from checkpoints, install PyTorch and
the three upstream repositories, then point the collection scripts at them via
command-line arguments. Exact `conda env export` dumps and PyTorch/CUDA
versions will be added here once the final environment is confirmed.

## Random seeds

All runs use seeds 2025, 2026, 2027. Bootstrap intervals use 1000 resamples with
the recorded random seed in the analysis configuration.