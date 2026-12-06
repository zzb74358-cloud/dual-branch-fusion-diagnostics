#!/usr/bin/env python3
"""Collect planb_elementwise --pairing JSONs into one CSV.

Usage:
  python summarize_pairing.py --dir <out_dir> --out pairing_summary.csv
"""
import argparse
import csv
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    rows = []
    for f in sorted(Path(a.dir).glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        rows.append({
            "arch": d.get("arch"),
            "mode": d.get("mode"),
            "dataset": d.get("dataset"),
            "H": d.get("pred_len"),
            "pairing": d.get("pairing"),
            "rhoV_same": d.get("rhoV"),
            "rhoV_perm_mean": d.get("rhoV_perm_mean"),
            "rhoV_perm_min": d.get("rhoV_perm_min"),
            "rhoV_perm_max": d.get("rhoV_perm_max"),
            "p_lower": d.get("rhoV_perm_p_lower"),
            "p_two": d.get("rhoV_perm_p_two"),
            "n_seeds": d.get("n_seeds"),
            "var_Vf": d.get("var_Vf"),
            "var_Vg": d.get("var_Vg"),
            "cov_VfVg": d.get("cov_VfVg"),
        })

    cols = ["arch", "mode", "dataset", "H", "pairing", "rhoV_same",
            "rhoV_perm_mean", "rhoV_perm_min", "rhoV_perm_max",
            "p_lower", "p_two", "n_seeds", "var_Vf", "var_Vg", "cov_VfVg"]
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print("wrote %s (%d rows)" % (a.out, len(rows)))
    if rows:
        inside = sum(1 for r in rows
                     if r["rhoV_perm_min"] is not None
                     and r["rhoV_same"] is not None
                     and r["rhoV_perm_min"] <= r["rhoV_same"] <= r["rhoV_perm_max"])
        print("same-seed inside the permutation range: %d/%d" % (inside, len(rows)))


if __name__ == "__main__":
    main()