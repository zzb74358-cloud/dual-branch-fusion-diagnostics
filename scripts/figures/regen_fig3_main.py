#!/usr/bin/env python3
"""Compact single-panel DLinear dilution figure for the main text."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
SRC = BASE / "data" / "derived" / "supplementary" / "DLinear_table_dilution.csv"
OUT = HERE / "fig_dilution_main.pdf"

LABEL = {"ETTh1": "ETTh1", "ETTh2": "ETTh2", "ETTm1": "ETTm1",
         "ETTm2": "ETTm2", "weather": "Weather", "electricity": "ECL"}
ORDER = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "weather", "electricity"]

by = defaultdict(list)
for r in csv.DictReader(open(SRC)):
    by[r["dataset"]].append(r)

def m(d, col):
    return float(np.mean([float(r[col]) for r in by[d]]))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 9.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
})

fig, ax = plt.subplots(figsize=(3.3, 2.25))
y = np.arange(len(ORDER)); h = 0.26
ax.barh(y - h, [m(d, "best_indep") for d in ORDER], h,
        label="independent", color="#4C72B0")
ax.barh(y, [m(d, "fusion_a05") for d in ORDER], h,
        label="fusion", color="#55A868")
ax.barh(y + h, [m(d, "best_endpoint") for d in ORDER], h,
        label="joint endpoint", color="#DD8452")
ax.xaxis.set_major_locator(MultipleLocator(0.5))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
ax.set_xlim(0, 3.0)
ax.set_yticks(y); ax.set_yticklabels([LABEL[d] for d in ORDER])
ax.set_xlabel("Test MSE")
ax.set_ylabel("Dataset")
ax.grid(axis="x", alpha=0.25, lw=0.4)
ax.set_ylim(-0.6, len(ORDER) - 0.4)
ax.invert_yaxis()
fig.tight_layout(pad=0.2)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.02)
print("wrote", OUT)