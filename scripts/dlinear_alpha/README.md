# DLinearAlpha (single-branch protocol) — reversible

Adds `models/DLinearAlpha.py`, registers it in `exp/exp_main.py`, and adds a
`--alpha` argument to `run_longExp.py`. The baseline files are modified only by
the patch, so the change is reversible.

```
out(alpha) = 2 * [alpha * seasonal_output + (1 - alpha) * trend_output]
```

- `alpha=0.5`: bit-identical to the original DLinear sum `S + T` (verified).
- `alpha=1 / 0`: seasonal / trend single branch (unused branch zero gradient).

Usage from the upstream LTSF-Linear repository:

```bash
bash scripts/dlinear_alpha/apply.sh /path/to/LTSF-Linear
# ... train/evaluate ...
bash scripts/dlinear_alpha/revert.sh /path/to/LTSF-Linear
```

Without an argument the scripts use the current working directory, which must
be the LTSF-Linear repository root. The upstream project is linked in the top
level README; this directory contains only the patch and the added model file.