#!/usr/bin/env python3
"""Regenerate the DLinear dilution figure at SI full width with readable fonts."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
SRC = BASE / "data" / "derived" / "supplementary" / "DLinear_table_dilution.csv"
OUT = HERE / "fig_dilution_dlinear.pdf"

LABEL = {"ETTh1": "ETTh1", "ETTh2": "ETTh2", "ETTm1": "ETTm1",
         "ETTm2": "ETTm2", "weather": "Weather", "electricity": "ECL",
         "ECL": "ECL"}
ORDER = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "weather", "electricity"]

rows = list(csv.DictReader(open(SRC)))
by = defaultdict(list)
for r in rows:
    by[r["dataset"]].append(r)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.5,
})

fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
x = np.arange(len(ORDER))
w = 0.26
ax = axes[0]
ax.bar(x - w, [np.mean([float(r["season(indep)"]) for r in by[d]]) for d in ORDER],
       w, label="independent season", color="#4C72B0")
ax.bar(x, [np.mean([float(r["trend(indep)"]) for r in by[d]]) for d in ORDER],
       w, label="independent trend", color="#DD8452")
ax.bar(x + w, [np.mean([float(r["fusion_a05"]) for r in by[d]]) for d in ORDER],
       w, label=r"fusion ($\alpha=1/2$)", color="#55A868")
ax.set_xticks(x); ax.set_xticklabels([LABEL[d] for d in ORDER])
ax.set_ylabel("test MSE")
ax.set_title("Independent branches vs joint fusion", fontsize=8)
ax.legend(frameon=False, ncol=1)
ax.grid(axis="y", alpha=0.25, lw=0.4)

ax = axes[1]
ax.bar(x - w / 2, [np.mean([float(r["endpoint_a1"]) for r in by[d]]) for d in ORDER],
       w, label="joint endpoint a=1 (season)", color="#4C72B0")
ax.bar(x + w / 2, [np.mean([float(r["endpoint_a0"]) for r in by[d]]) for d in ORDER],
       w, label="joint endpoint a=0 (trend)", color="#DD8452")
ax.set_xticks(x); ax.set_xticklabels([LABEL[d] for d in ORDER])
ax.set_ylabel("test MSE")
ax.set_title("Forced joint endpoints", fontsize=8)
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.25, lw=0.4)

fig.tight_layout(pad=0.3, w_pad=1.0)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.02)
print("wrote", OUT)