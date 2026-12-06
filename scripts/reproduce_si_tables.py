#!/usr/bin/env python3
"""Recompute the aggregated SI tables from the released derived data.

Inputs are the per-configuration and per-horizon CSVs under ``data/derived``.
Outputs are written to ``reproduced_tables/`` and mirror Tables S7, S9, S10,
S11 and the dataset-level part of Table III.
"""
from __future__ import annotations

import csv
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "derived"
OUT = ROOT / "reproduced_tables"


def load(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for row in rows:
        rec = {}
        for key, value in row.items():
            text = value.strip() if isinstance(value, str) else value
            if text == "":
                rec[key] = None
            else:
                try:
                    rec[key] = float(text)
                except (TypeError, ValueError):
                    rec[key] = text
        out.append(rec)
    return out


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", path, f"({len(rows)} rows)")


def spearman(x, y):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        out = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                out[order[k]] = avg
            i = j + 1
        return out
    rx, ry = rank(x), rank(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((p - mx) * (q - my) for p, q in zip(rx, ry))
    den = math.sqrt(sum((p - mx) ** 2 for p in rx) * sum((q - my) ** 2 for q in ry))
    return num / den if den else float("nan")


def table_iii():
    rows = []
    files = {"MixLinear": "mixlinear_per_horizon_dilution.csv",
             "TimeMixer": "timemixer_per_horizon_dilution.csv",
             "DLinear": "dlinear_per_horizon_dilution.csv"}
    for arch, name in files.items():
        groups = defaultdict(list)
        for rec in load(DATA / "supplementary" / name):
            groups[rec["dataset"]].append(rec)
        for ds, recs in groups.items():
            g = st.mean(r["mse_endpoint"] - r["mse_fusion_a05"] for r in recs)
            d = st.mean(r["mse_endpoint"] - r["mse_best_independent"] for r in recs)
            n = st.mean(r["N"] for r in recs)
            rows.append({"arch": arch, "dataset": ds, "G": f"{g:.6f}",
                         "D": f"{d:.6f}", "N": f"{n:.6f}"})
    write("tableIII_dilution_dataset.csv", rows)


def table_s7():
    val = load(DATA / "supplementary/validation_diagnostics_per_dataset.csv")
    ident = load(DATA / "supplementary/identifiability_per_config.csv")
    regime = load(DATA / "supplementary/regime_per_dataset.csv")
    dilution = {
        "MixLinear": load(DATA / "main/dilution_MixLinear.csv"),
        "TimeMixer": load(DATA / "main/dilution_TimeMixer.csv"),
        "DLinear": load(DATA / "main/dilution_DLinear.csv"),
    }
    rows = []
    for arch in ("MixLinear", "TimeMixer", "DLinear"):
        vr = [r for r in val if r["architecture"] == arch]
        ir = [r for r in ident if r["arch"] == arch]
        rr = [r for r in regime if r["arch"] == arch]
        dr = dilution[arch]
        rows.append({
            "architecture": arch,
            "n": 72,
            "mean_d": f"{st.mean(r['mean_d'] for r in vr):.4f}",
            "alpha_star_CI_width": f"{st.mean(r['alpha_star_CI_width'] for r in vr):.4f}",
            "gain_CI_width": f"{st.mean(r['gain_CI_width'] for r in vr):.4f}",
            "val_penalty_pct": f"{st.mean(r['val_penalty_pct'] for r in vr):.3f}",
            "alpha_star_gain_pct": f"{st.mean(r['alpha_star_gain_pct'] for r in vr):.3f}",
            "G": f"{st.mean(r['G'] for r in dr):.4f}",
            "D": f"{st.mean(r['D'] for r in dr):.4f}",
            "N": f"{st.mean(r['G'] - r['D'] for r in dr):+.4f}",
            "rho": f"{spearman([r['alpha_star_ci_width'] for r in ir], [1.0 / (r['d'] * math.sqrt(r['n_windows'])) for r in ir]):.4f}",
            "Cov<0": f"{int(sum(r['cov_negative'] for r in rr))}/72",
        })
    write("tableS7_architecture.csv", rows)


def table_s9():
    rows = []
    for arch in ("TimeMixer", "DLinear", "MixLinear"):
        recs = load(DATA / "analysis" / f"pairing_{arch.lower()}_other.csv")
        inside = sum(r["rhoV_perm_min"] <= r["rhoV_same"] <= r["rhoV_perm_max"]
                     for r in recs)
        rows.append({"model": arch, "inside": f"{inside}/{len(recs)}",
                     "outside": f"{len(recs) - inside}/{len(recs)}"})
    write("tableS9_pairing.csv", rows)


def table_s10():
    alpha = load(DATA / "analysis/alpha_seed_dispersion.csv")
    gain = load(DATA / "analysis/gain_seed_dispersion.csv")
    nseed = load(DATA / "analysis/dlinear_N_seed.csv")
    groups = defaultdict(list)
    for rec in nseed:
        groups[(rec["dataset"], rec["H"])].append(rec["N"])
    n_mixed = sum(1 for v in groups.values() if min(v) < 0 < max(v))
    rows = []
    for arch in ("MixLinear", "TimeMixer", "DLinear"):
        ar = [r for r in alpha if r["arch"] == arch]
        gr = [r for r in gain if r["arch"] == arch]
        rows.append({
            "model": arch,
            "alpha_star_median_sd": f"{st.median(r['sd'] for r in ar):.4f}",
            "alpha_star_max_sd": f"{max(r['sd'] for r in ar):.4f}",
            "alpha_star_range_gt_0.05": f"{sum(r['range'] > 0.05 for r in ar)}/24",
            "G_sign_stable": f"{sum(str(r['sign_consistent']).lower() == 'yes' for r in gr)}/24",
            "N_mixed": f"{n_mixed}/24" if arch == "DLinear" else "--",
        })
    write("tableS10_seed_dispersion.csv", rows)


def table_s11():
    data = load(DATA / "analysis/timemixer_wrapper_sensitivity.csv")
    ordered = sorted(data, key=lambda r: r["gap_abs"])
    median = st.median(r["gap_abs"] for r in ordered)
    groups = [("High gap", [r for r in ordered if r["gap_abs"] >= median]),
              ("Low gap", [r for r in ordered if r["gap_abs"] < median])]
    rows = []
    for name, grp in groups:
        rows.append({
            "group": name, "n": len(grp),
            "mean_abs_gap_pct": f"{st.mean(r['gap_abs'] for r in grp):.2f}",
            "alpha_star": f"{st.mean(r['alpha'] for r in grp):.4f}",
            "N": f"{st.mean(r['N'] for r in grp):+.4f}",
            "rhoV": f"{st.mean(r['rhoV'] for r in grp):+.3f}",
            "G": f"{st.mean(r['within_gain'] for r in grp):.4f}",
        })
    write("tableS11_wrapper_sensitivity.csv", rows)


def main():
    table_iii()
    table_s7()
    table_s9()
    table_s10()
    table_s11()


if __name__ == "__main__":
    main()