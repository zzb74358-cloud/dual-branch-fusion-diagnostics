#!/usr/bin/env python3
"""Regenerate the SI val-vs-test alpha* figure at full width with readable fonts."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
SRC = BASE / "data" / "derived" / "main" / "valtest_shift.csv"
OUT = HERE / "fig_valtest_shift.pdf"

LABEL = {"ETTh1": "ETTh1", "ETTh2": "ETTh2", "ETTm1": "ETTm1",
         "ETTm2": "ETTm2", "weather": "Weather", "Electricity": "ECL",
         "ECL": "ECL"}
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]
ORDER = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "weather", "Electricity"]

rows = list(csv.DictReader(open(SRC)))
by = defaultdict(list)
for r in rows:
    by[r["dataset"]].append(r)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.5,
})

fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
ax = axes[0]
deltas = []
for i, ds in enumerate(ORDER):
    v = [float(r["alpha_star_val"]) for r in by[ds]]
    t = [float(r["alpha_star_test"]) for r in by[ds]]
    deltas += [b - a for a, b in zip(v, t)]
    ax.scatter(v, t, s=22, color=COLORS[i], alpha=0.85,
               label=LABEL[ds], zorder=3)
ax.plot([0.3, 0.75], [0.3, 0.75], "k--", lw=0.7)
ax.set_xlim(0.3, 0.75); ax.set_ylim(0.3, 0.75)
ax.set_xlabel(r"$\alpha^\star$ on validation")
ax.set_ylabel(r"$\alpha^\star$ on test")
ax.grid(alpha=0.25, lw=0.4)
ax.legend(loc="upper left", frameon=False, ncol=2, handletextpad=0.2,
          columnspacing=0.7)

ax = axes[1]
ax.hist(deltas, bins=np.arange(-0.2, 0.21, 0.02), color="#4C72B0",
        edgecolor="k", lw=0.4)
ax.axvline(0, color="k", lw=0.7)
ax.set_xlabel(r"$\alpha^\star_{\mathrm{test}}-\alpha^\star_{\mathrm{val}}$")
ax.set_ylabel("count")
ax.grid(alpha=0.25, lw=0.4)

fig.tight_layout(pad=0.3, w_pad=1.0)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.02)
print("wrote", OUT)