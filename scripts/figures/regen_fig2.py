#!/usr/bin/env python3
"""Regenerate Fig. 2 (rho_U vs rho_V) at column width with readable fonts."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
SRC = BASE / "data" / "derived" / "main" / "planb_joint_by_dataset.csv"
OUT = HERE / "fig_structure_rho.pdf"

rows = list(csv.DictReader(open(SRC)))
STYLE = {
    "mixlinear": ("MixLinear", "#4C72B0", "o"),
    "timemixer": ("TimeMixer", "#C44E52", "s"),
    "dlinear": ("DLinear", "#55A868", "^"),
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
})

fig, ax = plt.subplots(figsize=(3.3, 2.15))
for arch, (label, color, marker) in STYLE.items():
    pts = [r for r in rows if r["arch"] == arch]
    x = [float(r["rhoU_median"]) for r in pts]
    y = [float(r["rhoV_median"]) for r in pts]
    ax.scatter(x, y, s=24, color=color, marker=marker, label=label, zorder=3)
ax.axhline(0, color="k", lw=0.6)
ax.axvline(0, color="k", lw=0.6)
ax.set_xlabel(r"Systematic $\rho_U$")
ax.set_ylabel(r"Branch-specific $\rho_V$")
ax.set_xlim(-0.85, 1.08)
ax.set_ylim(-1.03, 0.38)
ax.grid(alpha=0.25, lw=0.4)
fig.subplots_adjust(left=0.30, right=0.98, bottom=0.22, top=0.95)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.05)
fig.savefig(OUT.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.05)
print("wrote", OUT)