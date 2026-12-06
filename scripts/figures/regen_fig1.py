#!/usr/bin/env python3
"""Regenerate Fig. 1 (alpha-MSE curves) at full-text width with readable fonts.

Reads the per-config moment summary (a,b,c) and reconstructs
MSE(alpha)/MSE(0.5) from the exact quadratic law.  Averaged over four horizons.
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, NullFormatter

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
SRC = BASE / "data" / "derived" / "supplementary" / "MixLinear_summary_alpha_sweep.csv"
OUT = HERE / "fig_alpha_curves_main.pdf"

DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "weather", "Electricity"]
LABEL = {"ETTh1": "ETTh1", "ETTh2": "ETTh2", "ETTm1": "ETTm1",
         "ETTm2": "ETTm2", "weather": "Weather", "Electricity": "ECL"}

rows = [r for r in csv.DictReader(open(SRC))
        if r["split"] in ("test", "val")
        and abs(float(r["alpha_train"]) - 0.5) < 1e-9]
by = defaultdict(list)
for r in rows:
    by[(r["dataset"], r["split"])].append(r)

alpha = np.linspace(-0.2, 1.2, 141)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
})

fig, axes = plt.subplots(2, 3, figsize=(7.2, 2.7), sharex=True)
for ax, ds in zip(axes.ravel(), DATASETS):
    curves = {}
    for split, ls in (("test", "-"), ("val", "--")):
        ys = []
        for r in by[(ds, split)]:
            a, b, c = float(r["a"]), float(r["b"]), float(r["c"])
            mse = alpha**2 * a + (1 - alpha)**2 * b + 2 * alpha * (1 - alpha) * c
            ref = 0.25 * a + 0.25 * b + 0.5 * c
            ys.append(mse / ref)
        if ys:
            curves[split] = np.mean(ys, axis=0)
    for split, ls in (("test", "-"), ("val", "--")):
        if split in curves:
            ax.plot(alpha, curves[split], ls, color="#1f4e79", lw=1.3,
                    label="%s (n=12)" % split)
    ax.axvline(0.5, color="k", lw=0.5, ls=":")
    ax.set_title(LABEL[ds], fontsize=9)
    ax.set_yscale("log")
    ax.set_ylim(1, 10)
    ax.set_yticks([1, 2, 5, 10])
    ax.set_yticklabels(["1", "2", "5", "10"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    if ds not in ("ETTh1", "ETTm2"):
        ax.tick_params(labelleft=False)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_xlim(-0.2, 1.2)
    ax.grid(axis="y", which="major", alpha=0.18, lw=0.4)
    ax.tick_params(axis="both", labelsize=8, direction="out", length=3, width=0.7)
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)

fig.supylabel(r"$\mathrm{MSE}(\alpha)/\mathrm{MSE}(1/2)$", fontsize=9.5, x=0.01)
fig.supxlabel(r"Fusion weight $\alpha$", fontsize=9.5, y=0.01)
fig.tight_layout(rect=[0.035, 0.045, 1, 1], pad=0.25, w_pad=0.7, h_pad=0.35)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
print("wrote", OUT)