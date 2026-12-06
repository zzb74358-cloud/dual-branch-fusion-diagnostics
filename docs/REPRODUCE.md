# Reproduction guide

This document records the pipeline from the upstream model repositories to the
derived statistics shipped in `data/derived/`. It uses repository-relative
paths only.

> **Status:** the commands below are the intended pipeline. The exact
> `argparse` flags must be re-checked against the final scripts when the input
> package is uploaded. In particular, the locally available
> `planb_elementwise.py` does **not** expose `--pairing`; the version that
> produced the pairing results is not in this repository yet.

## 0. Layout

```
MIX=path/to/MixLinear
TM=path/to/TimeMixer
DL=path/to/LTSF-Linear        # with the DLinearAlpha patch applied
PAPER=path/to/paper           # main.tex + supplementary/
OUT=out/                      # generated statistics (not committed)
```

## 1. MixLinear

```bash
cd "$MIX"
python scripts/eval_alpha_sweep_mixlinear.py --all
python scripts/summarize_alpha_sweep_mixlinear.py
python scripts/analyze_mixlinear.py
python scripts/analyze_mixlinear_extra.py
python scripts/plot_mixlinear_analysis.py
```

## 2. TimeMixer (alpha_fusion=2 wrapper)

```bash
cd "$TM"
python scripts/alpha_fusion/eval_alpha_sweep_timemixer.py \
  --ckpt_glob 'checkpoints/*AF2a05*' --splits val,test --bootstrap 1000
python scripts/alpha_fusion/summarize_alpha_sweep_timemixer.py
python scripts/alpha_fusion/analyze_timemixer.py
python scripts/alpha_fusion/plot_timemixer_analysis.py
```

## 3. DLinear

```bash
cd "$DL"
# Apply the DLinearAlpha patch first (MISSING from this release candidate).
python scripts/eval_alpha_sweep_dlinear.py --all \
  --out_dir logs/dlinear_alpha_sweep_v2 --splits test,val
python scripts/analyze_dlinear.py
```

## 4. Separate-U decomposition and pairing

```bash
cd "$REPO"
python scripts/eval_model_specific/collect_planb.py \
  --arch mixlinear --mode joint --repo "$MIX" --out_dir "$OUT/joint_mixlinear"
python scripts/eval_model_specific/collect_planb.py \
  --arch mixlinear --mode indep --repo "$MIX" --out_dir "$OUT/indep_mixlinear"
python scripts/eval_model_specific/collect_planb.py \
  --arch timemixer --mode joint --repo "$TM" --out_dir "$OUT/joint_timemixer"
python scripts/eval_model_specific/collect_planb.py \
  --arch dlinear --mode joint --repo "$DL" --out_dir "$OUT/joint_dlinear"
```

Pairing robustness (`--pairing other`) requires the version of the collection
script that implements seed permutations; mark it as **MISSING** until that
script is provided.

## 5. Gamma / gauge and seed dispersion

```bash
python "$PAPER/analysis/gamma_gauge_analysis.py" ...
python MAT4/03_reproduce/verify_gamma_star.py ...
python "$PAPER/analysis/local_evidence_2026-12-05.py"
```

These require `PAPER/analysis/`, which is not yet uploaded.

## 6. Figures and tables

```bash
python scripts/reproduce_main_figures.py --data data/derived --out figures/
python scripts/reproduce_si_tables.py --data data/derived --out tables/
```

The final scripts must be checked against `$PAPER/figures/regen_*.py` once the
input package is available.

## 7. Validation

```bash
python -m pytest
```

Expected: all NumPy-only unit tests pass. The published-number regression tests
are added after `TABLE_AUDIT.csv` is completed.