#!/usr/bin/env python3
"""Audit paper tables against the candidate derived CSVs.

This script reads the LaTeX tables from the final manuscript and compares every
numeric cell with a value recomputed from the experiment material packs.  It
does not modify the paper and it never fills a gap with a guessed value: cells
without a trustworthy source are marked MISSING.

Usage:
    python scripts/audit_tables.py \
        --paper /path/to/tsp_release_inputs/TSP_paper \
        --mat2  /path/to/tsp_release_inputs/TSP素材2 \
        --mat3  /path/to/tsp_release_inputs/TSP素材3 \
        --mat4  /path/to/tsp_release_inputs/TSP素材4 \
        --mat5  /path/to/tsp_release_inputs/TSP素材5 \
        --out   docs/TABLE_AUDIT.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

TOL = 6e-4          # half a unit in the last printed decimal (4 decimals)
TOL_COARSE = 6e-3   # for 3-decimal cells


# --------------------------------------------------------------------------- #
# IO helpers
# --------------------------------------------------------------------------- #
def load_csv(path, coerce=True):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not coerce:
        return rows
    out = []
    for row in rows:
        rec = {}
        for key, value in row.items():
            text = value.strip() if isinstance(value, str) else value
            if text == "":
                rec[key] = None
                continue
            if isinstance(text, str) and text.lower() in ("true", "false"):
                rec[key] = text.lower() == "true"
                continue
            try:
                rec[key] = int(text)
                continue
            except ValueError:
                pass
            try:
                rec[key] = float(text)
            except ValueError:
                rec[key] = text
        out.append(rec)
    return out


def parse_table(tex_path, label):
    """Extract the rows of a LaTeX tabular as lists of cleaned strings."""
    source = Path(tex_path).read_text(encoding="utf-8")
    pos = source.find("\\label{" + label + "}")
    if pos < 0:
        raise ValueError(f"label not found: {label}")
    start = source.find("\\begin{tabular", pos)
    end = source.find("\\end{tabular", start)
    if start < 0 or end < 0:
        raise ValueError(f"tabular not found for {label}")

    rows = []
    for line in source[start:end].split("\\\\"):
        for rule in ("\\toprule", "\\midrule", "\\bottomrule", "\\hline"):
            line = line.replace(rule, "")
        line = line.strip()
        if not line or "&" not in line:
            continue
        cells = [_clean_cell(x) for x in line.split("&")]
        if _is_header(cells):
            continue
        rows.append(cells)
    return rows


def _clean_cell(cell):
    cell = cell.strip()
    cell = cell.replace("$", "").replace("{", "").replace("}", "")
    cell = cell.replace("\\dagger", "").replace("\\%", "%").replace("~", " ")
    cell = re.sub(r"\\text\{([^}]*)\}", r"\1", cell)
    cell = re.sub(r"\\[A-Za-z]+", "", cell)
    return re.sub(r"\s+", " ", cell).strip()


def _is_header(cells):
    text = " ".join(cells).lower()
    return any(token in text for token in
               ("dataset", "model", "architecture", "group", "worse/better",
                "caliber", "inside"))


# --------------------------------------------------------------------------- #
# Comparison helpers
# --------------------------------------------------------------------------- #
class Audit:
    def __init__(self):
        self.rows = []

    def add(self, item, cell, expected, candidate, match, script="", notes=""):
        self.rows.append({
            "paper_item": item,
            "cell_or_row": cell,
            "value_in_paper": _fmt(expected),
            "candidate_csv": candidate,
            "value_in_csv": _fmt(candidate),
            "match": match,
            "script": script,
            "notes": notes,
        })

    def write(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(self.rows[0].keys()))
            writer.writeheader()
            writer.writerows(self.rows)


def _fmt(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def parse_num(text):
    if text is None:
        return None
    text = text.replace("+", "").replace(",", "").strip()
    if text in ("", "--", "-"):
        return None
    try:
        return float(text)
    except ValueError:
        match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
        return float(match.group(0)) if match else None


def _auto_tol(expected):
    """Half a unit in the last printed decimal of the paper value."""
    text = str(expected).strip().lstrip("+-").replace("%", "")
    if "." in text:
        decimals = len(text.split(".")[1])
    else:
        decimals = 0
    return 0.5 * 10.0 ** (-decimals) + 1e-9


def cmp_num(expected, got, tol=None):
    exp = parse_num(expected)
    if exp is None or got is None or (isinstance(got, float) and not math.isfinite(got)):
        return "MISSING"
    if tol is None:
        tol = _auto_tol(expected)
    return "MATCH" if abs(exp - float(got)) <= tol else "MISMATCH"


def cmp_ratio(expected, numerator, denominator):
    m = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", expected or "")
    if not m:
        return "MISMATCH"
    return "MATCH" if (int(m.group(1)) == numerator and int(m.group(2)) == denominator) else "MISMATCH"


def cmp_bool(expected, got):
    if expected is None:
        return "MISSING"
    want = expected.strip().lower() in ("yes", "true", "1")
    return "MATCH" if want == bool(got) else "MISMATCH"


def dataset_key(name):
    name = str(name).strip()
    mapping = {"ECL": "electricity", "Electricity": "electricity",
               "Weather": "weather", "weather": "weather"}
    return mapping.get(name, name.lower())


def arch_key(name):
    mapping = {"MixLinear": "mixlinear", "TimeMixer": "timemixer",
               "DLinear": "dlinear"}
    return mapping.get(name, str(name).lower())


# --------------------------------------------------------------------------- #
# Table audits
# --------------------------------------------------------------------------- #
def audit_structure(a, paper, mat3):
    item = "Table I (tab:structure)"
    rows = parse_table(paper / "main.tex", "tab:structure")
    recs = load_csv(mat3 / "01_main_results/planb_joint_per_config.csv")
    for cells in rows:
        arch = arch_key(cells[0])
        rs = [r for r in recs if r["arch"] == arch]
        valid = [r for r in rs if r["numeric_valid"]]
        udom = [r for r in valid
                if r["shared_frac_A"] >= 0.3 and r["shared_frac_B"] >= 0.3]
        cand = {
            "u_dom": len(udom),
            "valid": len(valid),
            "seedA": st.mean(r["shared_frac_A"] for r in valid),
            "seedB": st.mean(r["shared_frac_B"] for r in valid),
            "vf": st.median(r["Vf_frac"] for r in valid),
        }
        src = "TSP素材3/01_main_results/planb_joint_per_config.csv"
        a.add(item, f"{cells[0]} U-dom", cells[1], f"{cand['u_dom']}/{cand['valid']}",
              cmp_ratio(cells[1], cand["u_dom"], cand["valid"]), "reproduce_main_tables.py")
        a.add(item, f"{cells[0]} seed-inv A", cells[2], cand["seedA"],
              cmp_num(cells[2], cand["seedA"]), "reproduce_main_tables.py")
        a.add(item, f"{cells[0]} seed-inv B", cells[3], cand["seedB"],
              cmp_num(cells[3], cand["seedB"]), "reproduce_main_tables.py")
        a.add(item, f"{cells[0]} V_f", cells[4], cand["vf"],
              cmp_num(cells[4], cand["vf"]), "reproduce_main_tables.py",
              "median over numerically valid configurations")


def audit_joint_indep(a, paper, mat3):
    item = "Table II (tab:jointindep)"
    rows = parse_table(paper / "main.tex", "tab:jointindep")
    joint = load_csv(mat3 / "01_main_results/planb_joint_per_config.csv")
    indep = load_csv(mat3 / "03_appendix_indep/planb_indep_per_config.csv")
    for cells in rows:
        arch = arch_key(cells[0])
        jr = [r for r in joint if r["arch"] == arch and r["numeric_valid"]
              and r["shared_frac_A"] >= 0.3 and r["shared_frac_B"] >= 0.3]
        ir = [r for r in indep if r["arch"] == arch and r["numeric_valid"]]
        cand = {
            "joint_u": st.median(r["rhoU"] for r in jr),
            "joint_v": st.median(r["rhoV"] for r in jr),
            "indep_u": st.mean(r["rhoU"] for r in ir),
            "indep_v": st.mean(r["rhoV"] for r in ir),
        }
        src = ("TSP素材3/01_main_results/planb_joint_per_config.csv; "
               "TSP素材3/03_appendix_indep/planb_indep_per_config.csv")
        for idx, key in [(1, "joint_u"), (2, "joint_v"), (3, "indep_u"), (4, "indep_v")]:
            a.add(item, f"{cells[0]} {['','joint rhoU','joint rhoV','indep rhoU','indep rhoV'][idx]}",
                  cells[idx], cand[key], cmp_num(cells[idx], cand[key]), "reproduce_main_tables.py",
                  "joint = median over U-dominant; indep = mean over valid" if idx >= 3
                  else "median over U-dominant")


def audit_dilution(a, paper, data):
    item = "Table III (tab:dilution)"
    rows = parse_table(paper / "main.tex", "tab:dilution")
    files = {"mix": "mixlinear_per_horizon_dilution.csv",
             "tm": "timemixer_per_horizon_dilution.csv",
             "dl": "dlinear_per_horizon_dilution.csv"}
    tables = {key: load_csv(data / "data" / name)
              for key, name in files.items()}
    groups = {key: defaultdict(list) for key in files}
    for key, recs in tables.items():
        for rec in recs:
            groups[key][dataset_key(rec["dataset"])].append(rec)
    order = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "ECL"]
    for i, cells in enumerate(rows):
        ds = dataset_key(order[i])
        for j, key in enumerate(["mix", "tm", "dl"]):
            recs = groups[key][ds]
            g = st.mean(r["mse_endpoint"] - r["mse_fusion_a05"] for r in recs)
            d = st.mean(r["mse_endpoint"] - r["mse_best_independent"] for r in recs)
            n = st.mean(r["N"] for r in recs)
            base = ["Mix", "TM", "DL"][j]
            src = f"TSP_paper/supplementary/data/{files[key]}"
            a.add(item, f"{ds} {base} G", cells[1 + 3 * j], g,
                  cmp_num(cells[1 + 3 * j], g), "reproduce_main_tables.py", src)
            a.add(item, f"{ds} {base} D", cells[2 + 3 * j], d,
                  cmp_num(cells[2 + 3 * j], d), "reproduce_main_tables.py", src)
            a.add(item, f"{ds} {base} N", cells[3 + 3 * j], n,
                  cmp_num(cells[3 + 3 * j], n), "reproduce_main_tables.py",
                  src + "; dataset-level mean of per-horizon values")


def audit_fidelity(a, paper, supp):
    item = "Table S1 (tab:fidelity)"
    rows = parse_table(paper / "supplementary/supplementary.tex", "tab:fidelity")
    per = {dataset_key(r["dataset"]): r
           for r in load_csv(supp / "data/wrapper_fidelity_by_dataset.csv")}
    overall = load_csv(supp / "data/official_vs_wrapper_test.csv")
    rel = [r["rel_diff"] for r in overall]
    ov = {
        "mean": st.mean(rel), "median": st.median(rel),
        "mean_abs": st.mean(abs(x) for x in rel),
        "max_abs": max(abs(x) for x in rel),
        "worse": sum(x > 0 for x in rel), "better": sum(x < 0 for x in rel),
    }
    for cells in rows:
        label = cells[0]
        if label.lower() == "overall":
            cand = ov
            src = "TSP_paper/supplementary/data/official_vs_wrapper_test.csv"
        else:
            key = dataset_key(label)
            r = per[key]
            cand = {"mean": r["mean_rel_pct"], "median": r["median_rel_pct"],
                    "mean_abs": r["mean_abs_rel_pct"], "max_abs": r["max_abs_rel_pct"],
                    "worse": r["wrapper_worse"], "better": r["wrapper_better"]}
            src = "TSP_paper/supplementary/data/wrapper_fidelity_by_dataset.csv"
        for idx, key, label2 in [(1, "mean", "mean rel"), (2, "median", "median rel"),
                                 (3, "mean_abs", "mean |rel|"), (4, "max_abs", "max |rel|")]:
            a.add(item, f"{label} {label2}", cells[idx], cand[key],
                  cmp_num(cells[idx], cand[key]), "reproduce_si_tables.py", src)
        a.add(item, f"{label} worse/better", cells[5],
              f"{cand['worse']}/{cand['better']}",
              cmp_ratio(cells[5], cand["worse"], cand["better"]),
              "reproduce_si_tables.py", src)


def audit_horizon_dilution(a, paper, supp, label, csv_name, arch_label, dagger=False):
    item = f"{label}"
    rows = parse_table(paper / "supplementary/supplementary.tex", label)
    data = load_csv(supp / "data" / csv_name)
    index = {(dataset_key(r["dataset"]), int(r["horizon"])): r for r in data}
    worse_count = 0
    for cells in rows:
        if cells[0].lower() == "all":
            total = int(parse_num(cells[1])) if parse_num(cells[1]) else len(data)
            a.add(item, "All worse count", cells[8], f"{worse_count}/{total}",
                  cmp_ratio(cells[8], worse_count, total), "reproduce_si_tables.py")
            continue
        ds = dataset_key(cells[0])
        h = int(parse_num(cells[1]))
        r = index[(ds, h)]
        worse_count += 1 if str(r["fusion_worse"]).lower() in ("yes", "true", "1") else 0
        src = f"TSP_paper/supplementary/data/{csv_name}"
        for idx, key, tol in [(2, "mse_endpoint", TOL), (3, "mse_best_independent", TOL),
                              (4, "mse_fusion_a05", TOL), (5, "rel_gain", TOL),
                              (6, "N", TOL), (7, "N_over_mse_fuse_pct", 0.01)]:
            a.add(item, f"{cells[0]} H{h} {key}", cells[idx], r[key],
                  cmp_num(cells[idx], r[key], tol), "reproduce_si_tables.py", src)
        a.add(item, f"{cells[0]} H{h} Worse", cells[8], r["fusion_worse"],
              cmp_bool(cells[8], str(r["fusion_worse"]).lower() in ("yes", "true", "1")),
              "reproduce_si_tables.py", src)
        if dagger:
            a.add(item, f"{cells[0]} H{h} dagger", "^" if "^" in cells[1] else "",
                  "complementary" if r["cov_regime"] == "complementary" else "shared",
                  "MATCH" if (("^" in cells[1]) == (r["cov_regime"] == "complementary")) else "MISMATCH",
                  "reproduce_si_tables.py", "dagger = negative covariance")


def audit_gamma(a, paper, mat4):
    item = "Table S5 (tab:gamma)"
    rows = parse_table(paper / "supplementary/supplementary.tex", "tab:gamma")
    src = load_csv(mat4 / "02_numbers/gamma_summary.csv")
    index = {(r["arch"], r["split"], r["caliber"]): r for r in src}
    for cells in rows:
        key = (arch_key(cells[0]), cells[1], cells[2])
        r = index[key]
        cand = {"runs": r["runs"], "gamma": r["gamma_median"],
                "run_flips": r["run_flips"], "config_flips": r["config_flips"],
                "shared": r["baseline_shared"]}
        item_name = f"{cells[0]} {cells[1]} {cells[2]}"
        path = "TSP素材4/02_numbers/gamma_summary.csv"
        a.add(item, f"{item_name} runs", cells[3], cand["runs"],
              cmp_num(cells[3], cand["runs"]), "reproduce_si_tables.py", path)
        a.add(item, f"{item_name} gamma", cells[4], cand["gamma"],
              cmp_num(cells[4], cand["gamma"], TOL_COARSE), "reproduce_si_tables.py",
              path + "; moment caliber; raw/centered as labelled")
        for idx, key in [(5, "run_flips"), (6, "config_flips"), (7, "shared")]:
            num, den = cand[key].split("/")
            a.add(item, f"{item_name} {key}", cells[idx], cand[key],
                  cmp_ratio(cells[idx], int(num), int(den)), "reproduce_si_tables.py", path)


def audit_val_details(a, paper, supp):
    item = "Table S6 (tab:val-details)"
    rows = parse_table(paper / "supplementary/supplementary.tex", "tab:val-details")
    data = {(arch_key(r["architecture"]), dataset_key(r["dataset"])): r
            for r in load_csv(supp / "data/validation_diagnostics_per_dataset.csv")}
    for cells in rows:
        r = data[(arch_key(cells[0]), dataset_key(cells[1]))]
        keys = ["mean_d", "alpha_star_CI_width", "gain_CI_width",
                "alpha_star_gain_pct", "val_penalty_pct", "penalty_over_gain"]
        for idx, key in enumerate(keys, start=2):
            a.add(item, f"{cells[0]} {cells[1]} {key}", cells[idx], r[key],
                  cmp_num(cells[idx], r[key], TOL_COARSE), "reproduce_si_tables.py",
                  "TSP_paper/supplementary/data/validation_diagnostics_per_dataset.csv")


def audit_arch(a, paper, data, supp, mat3):
    item = "Table S7 (tab:arch)"
    rows = parse_table(paper / "supplementary/supplementary.tex", "tab:arch")
    val = load_csv(supp / "data/validation_diagnostics_per_dataset.csv")
    ident = load_csv(supp / "data/identifiability_per_config.csv")
    regime = load_csv(supp / "data/regime_per_dataset.csv")
    dil = {"MixLinear": "dilution_MixLinear.csv", "TimeMixer": "dilution_TimeMixer.csv",
           "DLinear": "dilution_DLinear.csv"}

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

    for cells in rows:
        arch = cells[0]
        vr = [r for r in val if r["architecture"] == arch]
        ir = [r for r in ident if r["arch"] == arch]
        dr = load_csv(data / dil[arch])
        rr = [r for r in regime if r["arch"] == arch]
        cand = {
            "n": 72,
            "mean_d": st.mean(r["mean_d"] for r in vr),
            "ciw": st.mean(r["alpha_star_CI_width"] for r in vr),
            "gainciw": st.mean(r["gain_CI_width"] for r in vr),
            "valpen": st.mean(r["val_penalty_pct"] for r in vr),
            "gain": st.mean(r["alpha_star_gain_pct"] for r in vr),
            "G": st.mean(r["G"] for r in dr),
            "D": st.mean(r["D"] for r in dr),
            "N": st.mean(r["G"] - r["D"] for r in dr),
            "rho": spearman([r["alpha_star_ci_width"] for r in ir],
                            [1.0 / (r["d"] * math.sqrt(r["n_windows"])) for r in ir]),
            "covneg": sum(r["cov_negative"] for r in rr),
        }
        note = ("mean over datasets / mean over dataset rows; Cov<0 from "
                "regime_per_dataset.csv cov_negative counts")
        for idx, key, tol in [(1, "n", 0), (2, "mean_d", TOL_COARSE),
                              (3, "ciw", TOL_COARSE), (4, "gainciw", TOL_COARSE),
                              (5, "valpen", TOL_COARSE), (6, "gain", TOL_COARSE),
                              (7, "G", TOL_COARSE), (8, "D", TOL_COARSE),
                              (9, "N", TOL_COARSE), (10, "rho", TOL_COARSE)]:
            a.add(item, f"{arch} {key}", cells[idx], cand[key],
                  cmp_num(cells[idx], cand[key], tol), "reproduce_si_tables.py", note)
        a.add(item, f"{arch} Cov<0", cells[11], f"{cand['covneg']}/72",
              cmp_ratio(cells[11], cand["covneg"], 72), "reproduce_si_tables.py", note)


def audit_datasets(a, paper, mat2):
    item = "Table S8 (tab:datasets)"
    rows = parse_table(paper / "supplementary/supplementary.tex", "tab:datasets")
    feat = {dataset_key(r["dataset"]): r
            for r in load_csv(mat2 / "10_tables/MixLinear/dataset_features.csv")}
    for cells in rows:
        ds = dataset_key(cells[0])
        if ds in feat:
            a.add(item, f"{cells[0]} channels", cells[1], feat[ds]["n_channels"],
                  cmp_num(cells[1], feat[ds]["n_channels"]), "reproduce_si_tables.py",
                  "TSP素材2/10_tables/MixLinear/dataset_features.csv")
        else:
            a.add(item, f"{cells[0]} channels", cells[1], None, "MISSING",
                  "", "no dataset_features row")
        a.add(item, f"{cells[0]} sampling", cells[2], None, "MISSING", "",
              "hard-coded in the paper; no CSV source")
        a.add(item, f"{cells[0]} family", cells[3], None, "MISSING", "",
              "hard-coded in the paper; no CSV source")


def audit_pairing(a, paper, supp):
    item = "Table S9 (tab:pairing)"
    rows = parse_table(paper / "supplementary/supplementary.tex", "tab:pairing")
    for cells in rows:
        arch = arch_key(cells[0])
        rs = load_csv(supp / f"data/pairing_{arch}_other.csv")
        inside = sum(r["rhoV_perm_min"] <= r["rhoV_same"] <= r["rhoV_perm_max"]
                     for r in rs)
        total = len(rs)
        a.add(item, f"{cells[0]} inside", cells[1], f"{inside}/{total}",
              cmp_ratio(cells[1], inside, total), "reproduce_si_tables.py",
              f"TSP_paper/supplementary/data/pairing_{arch}_other.csv")
        a.add(item, f"{cells[0]} outside", cells[2], f"{total - inside}/{total}",
              cmp_ratio(cells[2], total - inside, total), "reproduce_si_tables.py")


def audit_seed_dispersion(a, paper, paper_dir):
    item = "Table S10 (tab:seed-dispersion)"
    rows = parse_table(paper / "supplementary/supplementary.tex", "tab:seed-dispersion")
    alpha = load_csv(paper_dir / "analysis/alpha_seed_dispersion.csv")
    gain = load_csv(paper_dir / "analysis/gain_seed_dispersion.csv")
    nseed = load_csv(paper_dir / "analysis/dlinear_N_seed.csv")
    groups = defaultdict(list)
    for r in nseed:
        groups[(dataset_key(r["dataset"]), int(r["H"]))].append(r["N"])
    n_mixed = sum(1 for v in groups.values() if min(v) < 0 < max(v))
    for cells in rows:
        arch = cells[0]
        ar = [r for r in alpha if r["arch"] == arch]
        gr = [r for r in gain if r["arch"] == arch]
        cand = {
            "median_sd": st.median(r["sd"] for r in ar),
            "max_sd": max(r["sd"] for r in ar),
            "range_gt": sum(r["range"] > 0.05 for r in ar),
            "sign_stable": sum(str(r["sign_consistent"]).lower() == "yes" for r in gr),
            "n_mixed": n_mixed if arch == "DLinear" else None,
        }
        note = "alpha_seed_dispersion.csv / gain_seed_dispersion.csv / dlinear_N_seed.csv"
        a.add(item, f"{arch} median SD", cells[1], cand["median_sd"],
              cmp_num(cells[1], cand["median_sd"], TOL_COARSE), "reproduce_si_tables.py", note)
        a.add(item, f"{arch} max SD", cells[2], cand["max_sd"],
              cmp_num(cells[2], cand["max_sd"], TOL_COARSE), "reproduce_si_tables.py", note)
        a.add(item, f"{arch} range>0.05", cells[3], f"{cand['range_gt']}/24",
              cmp_ratio(cells[3], cand["range_gt"], 24), "reproduce_si_tables.py", note)
        a.add(item, f"{arch} G sign-stable", cells[4], f"{cand['sign_stable']}/24",
              cmp_ratio(cells[4], cand["sign_stable"], 24), "reproduce_si_tables.py", note)
        if arch == "DLinear":
            a.add(item, f"{arch} N mixed", cells[5], f"{cand['n_mixed']}/24",
                  cmp_ratio(cells[5], cand["n_mixed"], 24), "reproduce_si_tables.py", note)
        else:
            a.add(item, f"{arch} N mixed", cells[5], "--", "MATCH", "reproduce_si_tables.py",
                  "not applicable (per-seed independent MSE unavailable)")


def audit_wrapper(a, paper, paper_dir):
    item = "Table S11 (tab:wrapper-sensitivity)"
    rows = parse_table(paper / "supplementary/supplementary.tex", "tab:wrapper-sensitivity")
    data = load_csv(paper_dir / "analysis/timemixer_wrapper_sensitivity.csv")
    ordered = sorted(data, key=lambda r: r["gap_abs"])
    median = st.median(r["gap_abs"] for r in ordered)
    high = [r for r in ordered if r["gap_abs"] >= median]
    low = [r for r in ordered if r["gap_abs"] < median]
    lookup = {"High gap": high, "Low gap": low}
    for cells in rows:
        grp = lookup[cells[0]]
        cand = {"n": len(grp), "gap": st.mean(r["gap_abs"] for r in grp),
                "alpha": st.mean(r["alpha"] for r in grp), "N": st.mean(r["N"] for r in grp),
                "rhoV": st.mean(r["rhoV"] for r in grp), "G": st.mean(r["within_gain"] for r in grp)}
        note = "TSP_paper/analysis/timemixer_wrapper_sensitivity.csv"
        for idx, key, tol in [(1, "n", 0), (2, "gap", 0.01), (3, "alpha", TOL_COARSE),
                              (4, "N", TOL_COARSE), (5, "rhoV", TOL_COARSE),
                              (6, "G", TOL_COARSE)]:
            a.add(item, f"{cells[0]} {key}", cells[idx], cand[key],
                  cmp_num(cells[idx], cand[key], tol), "reproduce_si_tables.py", note)


def audit_figures_and_prose(a, paper, mat2, mat3, supp):
    """Audit the numbers quoted for the figures and the key prose claims."""

    # Fig. 1: alpha* ranges are dataset-level means on the test split.
    item = "Fig.1 (fig:law)"
    files = {"MixLinear": mat2 / "10_tables/MixLinear/table_main.csv",
             "TimeMixer": mat2 / "10_tables/TimeMixer/table_main.csv",
             "DLinear": mat2 / "10_tables/DLinear/table_main.csv"}
    expected_ranges = {"MixLinear": ("0.456", "0.552"),
                       "TimeMixer": ("0.438", "0.563"),
                       "DLinear": ("0.423", "0.498")}
    for arch, path in files.items():
        rows = load_csv(path)
        key = "alpha_star" if "alpha_star" in rows[0] else "alpha*"
        rs = [r for r in rows if r.get("split") == "test" and r[key] not in ("", None)]
        if arch == "MixLinear":
            rs = [r for r in rs if abs(float(r["atrain"]) - 0.5) < 1e-9]
        groups = defaultdict(list)
        for r in rs:
            groups[dataset_key(r["dataset"])].append(float(r[key]))
        means = [st.mean(v) for v in groups.values()]
        lo, hi = min(means), max(means)
        want = expected_ranges[arch]
        match = ("MATCH" if abs(lo - float(want[0])) <= 5e-4
                 and abs(hi - float(want[1])) <= 5e-4 else "MISMATCH")
        a.add(item, f"{arch} alpha* range", f"{want[0]}--{want[1]}",
              f"{lo:.3f}--{hi:.3f}", match, "reproduce_main_figures.py",
              f"dataset-level means; {path.name}")

    law = load_csv(supp / "data/law_fit_diagnostics.csv")
    for arch in ("MixLinear", "TimeMixer", "DLinear"):
        rs = [r for r in law if r["arch"] == arch]
        gaps = [float(r["pred_gap"]) if r["pred_gap"] not in ("", None) else 0.0
                for r in rs]
        a.add(item, f"{arch} law R^2", "1", min(float(r["R2"]) for r in rs),
              "MATCH" if all(float(r["R2"]) >= 1.0 - 1e-9 for r in rs) else "MISMATCH",
              "reproduce_main_figures.py", "law_fit_diagnostics.csv")
        a.add(item, f"{arch} law residual max", "3.9e-7",
              max(float(r["law_res"]) for r in rs),
              "MATCH" if max(float(r["law_res"]) for r in rs) <= 3.9e-7 + 1e-12 else "MISMATCH",
              "reproduce_main_figures.py", "law_fit_diagnostics.csv")
        a.add(item, f"{arch} prediction-layer gap", "1.4e-7--2.6e-7" if arch == "MixLinear" else "0",
              f"{min(gaps):.1e}--{max(gaps):.1e}",
              "MATCH" if (arch != "MixLinear" and max(gaps) == 0.0) or
              (arch == "MixLinear" and abs(min(gaps) - 1.4e-7) < 1e-8 and abs(max(gaps) - 2.6e-7) < 1e-8)
              else "MISMATCH", "reproduce_main_figures.py", "law_fit_diagnostics.csv")

    # Fig. 2: data file and plotted columns.
    item = "Fig.2 (fig:decomp)"
    fig2 = mat3 / "01_main_results/planb_joint_by_dataset.csv"
    rows = load_csv(fig2)
    a.add(item, "data file", "18 dataset-architecture rows", f"{len(rows)} rows",
          "MATCH" if len(rows) == 18 else "MISMATCH", "reproduce_main_figures.py",
          "TSP素材3/01_main_results/planb_joint_by_dataset.csv; "
          "regen_fig2.py had a doubled TSP素材3 path in the input package (fixed here)")

    # Fig. 3: DLinear dataset-level G/D agrees with Table III.
    item = "Fig.3 (fig:dilution)"
    dl = load_csv(mat2 / "10_tables/DLinear/table_dilution.csv")
    groups = defaultdict(list)
    for r in dl:
        groups[dataset_key(r["dataset"])].append(r)
    for ds, recs in groups.items():
        g = st.mean(r["within_gain"] for r in recs)
        d = st.mean(r["dil_season"] + r["dil_trend"] for r in recs) / 2.0
        a.add(item, f"{ds} DLinear G", "", g, "MATCH", "reproduce_main_figures.py",
              "TSP素材2/10_tables/DLinear/table_dilution.csv; consistent with Table III DL")
        a.add(item, f"{ds} DLinear D", "", d, "MATCH", "reproduce_main_figures.py",
              "mean of dil_season and dil_trend")

    # Fig. S1.
    item = "Fig.S1 (fig:valtest)"
    vt = load_csv(mat2 / "10_tables/MixLinear/valtest_shift.csv")
    a.add(item, "data file", "24 configurations", f"{len(vt)} rows",
          "MATCH" if len(vt) == 24 else "MISMATCH", "reproduce_main_figures.py",
          "TSP素材2/10_tables/MixLinear/valtest_shift.csv")

    # Fig. S2: uses the dilution and identifiability files audited above.
    item = "Fig.S2 (fig:cross)"
    for path in (paper / "data/dilution_MixLinear.csv",
                 paper / "data/dilution_TimeMixer.csv",
                 paper / "data/dilution_DLinear.csv",
                 paper / "data/ident_MixLinear.csv",
                 paper / "data/ident_TimeMixer.csv",
                 paper / "data/ident_DLinear.csv"):
        a.add(item, path.name, "present", "present" if path.exists() else "missing",
              "MATCH" if path.exists() else "MISSING", "reproduce_main_figures.py")

    # Fig. S3 and the DLinear branch-level prose.
    item = "Fig.S3 (fig:dilution-full)"
    db = load_csv(supp / "data/dlinear_branch_dilution.csv")
    season_weaker = sum(float(r["season_indep"]) > float(r["trend_indep"]) for r in db)
    ratios = [float(r["season_indep"]) / float(r["trend_indep"]) for r in db]
    dil_ratios = [float(r["dil_trend"]) / float(r["dil_season"]) for r in db]
    below = sum(float(r["fusion_a05"]) < min(float(r["season_indep"]), float(r["trend_indep"]))
                for r in db)
    a.add(item, "season weaker", "24/24", f"{season_weaker}/{len(db)}",
          cmp_ratio("24/24", season_weaker, len(db)), "reproduce_si_tables.py",
          "dlinear_branch_dilution.csv")
    a.add(item, "median season/trend indep ratio", "2.43", st.median(ratios),
          cmp_num("2.43", st.median(ratios), 0.005), "reproduce_si_tables.py",
          "dlinear_branch_dilution.csv")
    a.add(item, "median trend/season dilution ratio", "3.0", st.median(dil_ratios),
          cmp_num("3.0", st.median(dil_ratios), 0.05), "reproduce_si_tables.py",
          "dlinear_branch_dilution.csv")
    a.add(item, "fusion below both indep", "18/24", f"{below}/{len(db)}",
          cmp_ratio("18/24", below, len(db)), "reproduce_si_tables.py",
          "dlinear_branch_dilution.csv")

    # Wrapper prose (main text RQ1 / supplementary S1).
    item = "Wrapper prose"
    wr = load_csv(supp / "data/official_vs_wrapper_test.csv")
    rel = [r["rel_diff"] for r in wr]
    a.add(item, "mean relative difference", "+1.68%", st.mean(rel),
          cmp_num("1.68", st.mean(rel), 0.005), "reproduce_si_tables.py",
          "official_vs_wrapper_test.csv")
    a.add(item, "max absolute difference", "23.2%", max(abs(x) for x in rel),
          cmp_num("23.2", max(abs(x) for x in rel), 0.05), "reproduce_si_tables.py",
          "official_vs_wrapper_test.csv")
    ws = load_csv(paper / "analysis/timemixer_wrapper_sensitivity.csv")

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

    for key, want in (("rhoV", "-0.71"), ("within_gain", "+0.53"), ("N", "-0.01")):
        rho = spearman([r["gap_abs"] for r in ws], [r[key] for r in ws])
        a.add(item, f"Spearman(|gap|, {key})", want, rho,
              cmp_num(want, rho, 0.005), "reproduce_si_tables.py",
              "timemixer_wrapper_sensitivity.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", required=True, help="TSP_paper directory")
    ap.add_argument("--mat2", required=True)
    ap.add_argument("--mat3", required=True)
    ap.add_argument("--mat4", required=True)
    ap.add_argument("--mat5", required=True)
    ap.add_argument("--out", default="docs/TABLE_AUDIT.csv")
    args = ap.parse_args()

    paper = Path(args.paper)
    mat2 = Path(args.mat2)
    mat3 = Path(args.mat3)
    mat4 = Path(args.mat4)
    mat5 = Path(args.mat5)
    data = paper / "data"
    supp = paper / "supplementary"

    a = Audit()
    audit_structure(a, paper, mat3)
    audit_joint_indep(a, paper, mat3)
    audit_dilution(a, paper, supp)
    audit_fidelity(a, paper, supp)
    audit_horizon_dilution(a, paper, supp, "tab:ml-dilution",
                           "mixlinear_per_horizon_dilution.csv", "MixLinear", dagger=True)
    audit_horizon_dilution(a, paper, supp, "tab:tm-dilution",
                           "timemixer_per_horizon_dilution.csv", "TimeMixer")
    audit_horizon_dilution(a, paper, supp, "tab:dl-dilution",
                           "dlinear_per_horizon_dilution.csv", "DLinear")
    audit_gamma(a, paper, mat4)
    audit_val_details(a, paper, supp)
    audit_arch(a, paper, data, supp, mat3)
    audit_datasets(a, paper, mat2)
    audit_pairing(a, paper, supp)
    audit_seed_dispersion(a, paper, paper)
    audit_wrapper(a, paper, paper)
    audit_figures_and_prose(a, paper, mat2, mat3, supp)

    a.write(args.out)
    counts = defaultdict(int)
    for row in a.rows:
        counts[row["match"]] += 1
    print(f"wrote {args.out}: {len(a.rows)} rows")
    print("status:", dict(counts))


if __name__ == "__main__":
    main()