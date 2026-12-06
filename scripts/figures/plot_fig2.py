#!/usr/bin/env python3
"""Rebuild Fig. 2 (normalized shared covariance for MixLinear).

Run from the paper source directory:
    python3 figures/plot_fig2.py
Input:  data/table_main_MixLinear.csv (test split, seed-averaged)
Output: figures/fig_shared_error_mixlinear_cov.pdf
"""
import csv
import collections

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INPUT = "data/table_main_MixLinear.csv"
OUTPUT = "figures/fig_shared_error_mixlinear_cov.pdf"

ORDER = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "weather", "Electricity"]
LABELS = {
    "ETTh1": "ETTh1", "ETTh2": "ETTh2", "ETTm1": "ETTm1",
    "ETTm2": "ETTm2", "weather": "Weather", "Electricity": "ECL",
}

rows = [r for r in csv.DictReader(open(INPUT)) if r["split"] == "test"]
by = collections.defaultdict(list)
for r in rows:
    u = float(r["VarU"])
    vt = float(r["V_time"])
    vf = float(r["V_freq"])
    mse = float(r["mse_a05"])
    den = u + vt + vf
    by[r["dataset"]].append((u / den, vt / den, vf / den, u / mse))

datasets = [LABELS[d] for d in ORDER]
x = np.arange(len(ORDER))

us, vts, vfs = [], [], []
us_err, vt_err, vf_err = [], [], []
cm, pts = [], []
for d in ORDER:
    v = by[d]
    u = np.array([z[0] for z in v])
    vt = np.array([z[1] for z in v])
    vf = np.array([z[2] for z in v])
    c = np.array([z[3] for z in v])
    us.append(u.mean()); vts.append(vt.mean()); vfs.append(vf.mean())
    us_err.append(u.std(ddof=1)); vt_err.append(vt.std(ddof=1)); vf_err.append(vf.std(ddof=1))
    cm.append(c.mean()); pts.append(c)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
})

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
ax = axes[0]
w = 0.26
ax.bar(x - w, us, w, yerr=us_err, capsize=3, color="#4C72B0",
       label=r"Cov($e_A,e_B$)")
ax.bar(x, vts, w, yerr=vt_err, capsize=3, color="#DD8452",
       label=r"Var($V_{time}$)")
ax.bar(x + w, vfs, w, yerr=vf_err, capsize=3, color="#55A868",
       label=r"Var($V_{freq}$)")
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(datasets, rotation=25, ha="right")
ax.set_ylabel("Normalized shared covariance")
ax.set_title("Mean ± std over horizons (seed-averaged, α=0.5, test)")
ax.legend(frameon=True, fontsize=10)
ax.grid(axis="y", alpha=0.3)

ax = axes[1]
ax.bar(x, cm, 0.55, color="#4C72B0")
offsets = [-0.06, -0.02, 0.02, 0.06]
for i, c in enumerate(pts):
    ax.scatter([i + o for o in offsets], c, s=16, color="gray", alpha=0.75, zorder=3)
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(datasets, rotation=25, ha="right")
ax.set_ylabel(r"Cov($e_A,e_B$)/MSE($\alpha$=0.5)")
ax.set_title("Normalized shared covariance (negative = complementary)")
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()
fig.savefig(OUTPUT, bbox_inches="tight")
print("wrote", OUTPUT)