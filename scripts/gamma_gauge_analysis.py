#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gamma-gauge analysis for two-branch fusion diagnostics.

Input: per-window sufficient statistics from an alpha sweep, stored in .npz:
    {split}_win_a      = e_A^2          (per window)
    {split}_win_b      = e_B^2          (per window)
    {split}_win_ab     = e_A * e_B      (per window)
    {split}_win_mean_a = e_A            (optional, per window)
    {split}_win_mean_b = e_B            (optional, per window)
    {split}_alphas, {split}_n_win, {split}_n_el  (optional)

Reconstruction.  Let M=(A+B)/2, D=(A-B)/2.  The paper's pair is (A,B); the
gamma family is A_g = M + g*D, B_g = M - g*D, with g=1 the paper and g=0 the
degenerate M.  For every g, alpha=1/2 predicts M, so MSE(1/2) is invariant.

Per window, with r = M - y = (e_A+e_B)/2 and D = (e_A-e_B)/2:
    E[r^2]  = ((E[e_A^2]+E[e_B^2])/2 + E[e_A e_B]) / 2
    E[D^2]  = ((E[e_A^2]+E[e_B^2])/2 - E[e_A e_B]) / 2
    E[rD]   = (E[e_A^2] - E[e_B^2]) / 4
For any g:
    a_g = E[r^2] + 2g E[rD] + g^2 E[D^2]
    b_g = E[r^2] - 2g E[rD] + g^2 E[D^2]
    c_g = E[r^2] - g^2 E[D^2]
    Cov_g(centered) = Var(r) - g^2 Var(D)
    d_g = a_g + b_g - 2 c_g = 4 g^2 E[D^2]
    alpha*_g = (b_g - c_g) / d_g          (unconstrained plug-in)
    MSE_g(1/2) = E[r^2]                    (invariant)
    G_g(1/2) = min(a_g,b_g) - E[r^2]
    rel_gain_g = G_g / min(a_g,b_g)
    bias_gain + var_gain = G_g             (exact decomposition at alpha=1/2)

The centered covariance uses means; if means are missing, the regime is marked
NA and the raw covariance sign is reported as a fallback.

Usage:
    python gamma_gauge_analysis.py --self-test
    python gamma_gauge_analysis.py --arch DLinear \
        --npz-dir /path/to/dlinear_alpha_sweep_v2 \
        --out-dir results/gamma_dlinear --split test
    python gamma_gauge_analysis.py --arch mixlinear \
        --npz-dir /path/to/mixlinear_alpha_sweep \
        --out-dir results/gamma_mixlinear --split test \
        --means-json-dir /path/to/alpha_sweep_all

Outputs (in --out-dir):
    per_config.csv      one row per npz
    per_gamma.csv       one row per (npz, gamma)
    summary.md          paper-ready summary tables
    gamma_representative.png, gamma_star_vs_bias.png  (if matplotlib)

Only numpy is required; matplotlib is optional.
"""

import argparse
import csv
import json
import math
import re
import sys
import warnings
from pathlib import Path

import numpy as np

DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2",
            "Weather", "ECL", "Electricity", "exchange",
            "Traffic", "ILI"]


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------

def _as_vec(x, name, alphas=None, alpha_target=0.5, label=""):
    """Return a 1-D per-window vector.  Handles (n,) and (n_alpha, n_win)."""
    if x is None:
        return None
    x = np.asarray(x, dtype=float)
    if x.ndim == 0:
        return x.reshape(1)
    if x.ndim == 1:
        return x
    if x.ndim == 2:
        if x.shape[0] == 1 or x.shape[1] == 1:
            return x.reshape(-1)
        rows = x
        # Prefer rows as (n_alpha, n_win) if alphas matches the first dimension.
        if alphas is not None and len(np.ravel(alphas)) == rows.shape[0]:
            pass
        elif alphas is not None and len(np.ravel(alphas)) == rows.shape[1]:
            rows = rows.T
        # If rows are identical (fixed branch outputs), take the first.
        if rows.shape[0] > 1 and np.allclose(rows, rows[0:1], rtol=1e-7, atol=1e-12):
            return rows[0]
        # Otherwise pick the row nearest alpha_target.
        if alphas is not None and len(np.ravel(alphas)) == rows.shape[0]:
            a = np.ravel(alphas).astype(float)
            idx = int(np.argmin(np.abs(a - alpha_target)))
            warnings.warn(f"{label}:{name} varies across alphas; using row {idx}")
            return rows[idx]
        warnings.warn(f"{label}:{name} is 2-D and not constant; using row 0")
        return rows[0]
    return x.reshape(-1)


def _find_key(obj, needles):
    """Recursively search a JSON object for a key containing one of needles."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if any(n in kl for n in needles) and np.isscalar(v):
                return float(v)
        for v in obj.values():
            got = _find_key(v, needles)
            if got is not None:
                return got
    elif isinstance(obj, list):
        for v in obj:
            got = _find_key(v, needles)
            if got is not None:
                return got
    return None


def _json_means(path, means_json_dir=None):
    cand = path.with_suffix(".json")
    if not cand.exists() and means_json_dir is not None:
        cand = Path(means_json_dir) / path.with_suffix(".json").name
    if not cand.exists():
        return None, None
    try:
        with open(cand, "r") as f:
            j = json.load(f)
    except Exception:
        return None, None
    ma = _find_key(j, ["mean_err_a", "mean_a", "err_mean_a"])
    mb = _find_key(j, ["mean_err_b", "mean_b", "err_mean_b"])
    return ma, mb


def load_npz(path, split="test", means_json_dir=None):
    with np.load(path, allow_pickle=True) as d:
        keys = set(d.files)
        alphas = np.asarray(d[f"{split}_alphas"]).ravel() if f"{split}_alphas" in keys else None

        def get(k):
            return np.asarray(d[k]) if k in keys else None

        wa = get(f"{split}_win_a")
        wb = get(f"{split}_win_b")
        wab = get(f"{split}_win_ab")
        if wa is None or wb is None or wab is None:
            raise KeyError(f"{path.name}: missing {split}_win_a/b/ab")

        wa = _as_vec(wa, "win_a", alphas, label=path.name)
        wb = _as_vec(wb, "win_b", alphas, label=path.name)
        wab = _as_vec(wab, "win_ab", alphas, label=path.name)

        ma = _as_vec(get(f"{split}_win_mean_a"), "win_mean_a", alphas, label=path.name)
        mb = _as_vec(get(f"{split}_win_mean_b"), "win_mean_b", alphas, label=path.name)
        n_win = get(f"{split}_n_win")
        n_el = get(f"{split}_n_el")

    means_source = "npz"
    if ma is None or mb is None:
        jm_a, jm_b = _json_means(path, means_json_dir)
        if jm_a is not None and jm_b is not None:
            ma = np.asarray([jm_a], dtype=float)
            mb = np.asarray([jm_b], dtype=float)
            means_source = "json"
        else:
            ma = mb = None
            means_source = "missing"

    return dict(win_a=wa, win_b=wb, win_ab=wab,
                mean_a=ma, mean_b=mb,
                alphas=alphas,
                n_win=int(np.ravel(n_win)[0]) if n_win is not None else wa.size,
                n_el=int(np.ravel(n_el)[0]) if n_el is not None else None,
                means_source=means_source)


# ----------------------------------------------------------------------------
# Core analysis
# ----------------------------------------------------------------------------

def moments(stats):
    """Aggregate sufficient statistics into (r^2, D^2, rD, mr, mD, has_means)."""
    Ea2 = float(np.mean(stats["win_a"]))
    Eb2 = float(np.mean(stats["win_b"]))
    Eab = float(np.mean(stats["win_ab"]))

    r2 = ((Ea2 + Eb2) / 2.0 + Eab) / 2.0
    D2 = ((Ea2 + Eb2) / 2.0 - Eab) / 2.0
    rD = (Ea2 - Eb2) / 4.0

    has_means = stats["mean_a"] is not None and stats["mean_b"] is not None
    if has_means:
        mA = float(np.mean(stats["mean_a"]))
        mB = float(np.mean(stats["mean_b"]))
    else:
        mA = mB = float("nan")
    mr = (mA + mB) / 2.0 if has_means else float("nan")
    mD = (mA - mB) / 2.0 if has_means else float("nan")

    return dict(Ea2=Ea2, Eb2=Eb2, Eab=Eab, r2=r2, D2=D2, rD=rD,
                mA=mA, mB=mB, mr=mr, mD=mD, has_means=has_means)


def at_gamma(mom, g):
    """All quantities at gamma=g for the family A_g=M+gD, B_g=M-gD."""
    r2, D2, rD = mom["r2"], mom["D2"], mom["rD"]
    mr, mD = mom["mr"], mom["mD"]
    has_means = mom["has_means"]

    a = r2 + 2.0 * g * rD + g * g * D2
    b = r2 - 2.0 * g * rD + g * g * D2
    c = r2 - g * g * D2
    d = a + b - 2.0 * c
    alpha = (b - c) / d if d > 1e-15 else float("nan")
    alpha_clip = min(1.0, max(0.0, alpha)) if np.isfinite(alpha) else float("nan")

    def mse(al):
        return al * al * a + (1 - al) * (1 - al) * b + 2 * al * (1 - al) * c

    mse_half = mse(0.5)
    mse_star = mse(alpha) if np.isfinite(alpha) else float("nan")
    mse_star_clip = mse(alpha_clip) if np.isfinite(alpha_clip) else float("nan")
    best = min(a, b)
    is_A_best = a <= b

    G_half = best - mse_half
    rel_half = G_half / best if best > 0 else float("nan")
    G_star = best - mse_star if np.isfinite(mse_star) else float("nan")
    rel_star = G_star / best if best > 0 and np.isfinite(G_star) else float("nan")
    gain_vs_half = (mse_half - mse_star) / mse_half if mse_half > 0 and np.isfinite(mse_star) else float("nan")

    Cov_raw = float("nan")
    if has_means:
        mA_g = mr + g * mD
        mB_g = mr - g * mD
        varA = a - mA_g * mA_g
        varB = b - mB_g * mB_g
        Cov = c - mA_g * mB_g
        Cov_formula = (r2 - mr * mr) - g * g * (D2 - mD * mD)
    else:
        # Raw fallback: c is E[e_A e_B], not centered, so the regime is NA.
        mA_g = mB_g = varA = varB = Cov = Cov_formula = float("nan")
        Cov_raw = c

    if has_means:
        var_r = r2 - mr * mr
        var_D = D2 - mD * mD
        if Cov > 1e-12:
            regime = "shared"
        elif Cov < -1e-12:
            regime = "complementary"
        else:
            regime = "boundary"
        strict = (Cov >= -1e-12) and (Cov <= min(varA, varB) + 1e-12)
        # Bias/variance at alpha=1/2.
        bias_fuse = mr
        var_fuse = var_r
        if is_A_best:
            bias_ep, var_ep = mA_g, varA
        else:
            bias_ep, var_ep = mB_g, varB
        bias_gain = bias_ep * bias_ep - bias_fuse * bias_fuse
        var_gain = var_ep - var_fuse
        bias_share = bias_gain / G_half if abs(G_half) > 1e-15 else float("nan")
    else:
        var_r = var_D = float("nan")
        strict = False
        bias_fuse = var_fuse = bias_ep = var_ep = float("nan")
        bias_gain = var_gain = bias_share = float("nan")
        regime = "NA"
        Cov_raw = c

    cov_over_mse = (Cov / mse_half) if has_means and mse_half > 0 else float("nan")

    return dict(gamma=g, a=a, b=b, c=c, d=d,
                alpha_star=alpha, alpha_star_clipped=alpha_clip,
                mse_half=mse_half, mse_star=mse_star, mse_star_clipped=mse_star_clip,
                best_endpoint=best, is_A_best=is_A_best,
                G_half=G_half, rel_gain_half=rel_half,
                G_star=G_star, rel_gain_star=rel_star,
                gain_vs_half=gain_vs_half,
                mA=mA_g, mB=mB_g, varA=varA, varB=varB,
                Cov=Cov, Cov_formula=Cov_formula, cov_over_mse=cov_over_mse,
                Cov_raw=Cov_raw if not has_means else float("nan"),
                regime=regime, strict_ident=strict,
                var_r=var_r, var_D=var_D,
                bias_fuse=bias_fuse, var_fuse=var_fuse,
                bias_ep=bias_ep, var_ep=var_ep,
                bias_gain=bias_gain, var_gain=var_gain,
                bias_share=bias_share)


def gamma_star(mom):
    """Return (centered, raw) gamma at which Cov changes sign."""
    if mom["has_means"]:
        vr = mom["r2"] - mom["mr"] ** 2
        vd = mom["D2"] - mom["mD"] ** 2
        if vd > 1e-15 and vr > 0:
            gs_c = math.sqrt(vr / vd)
        elif vd > 1e-15 and vr <= 0:
            gs_c = 0.0
        elif vd <= 1e-15 and vr > 0:
            gs_c = float("inf")
        else:
            gs_c = float("nan")
    else:
        gs_c = float("nan")
    if mom["D2"] > 1e-15 and mom["r2"] > 0:
        gs_raw = math.sqrt(mom["r2"] / mom["D2"])
    elif mom["D2"] > 1e-15:
        gs_raw = 0.0
    elif mom["D2"] <= 1e-15 and mom["r2"] > 0:
        gs_raw = float("inf")
    else:
        gs_raw = float("nan")
    return gs_c, gs_raw


# ----------------------------------------------------------------------------
# Per-file driver
# ----------------------------------------------------------------------------

def parse_id(stem):
    ds = ""
    for d in DATASETS:
        if d.lower() in stem.lower():
            ds = d
            break
    m = re.search(r"(?:H|h|horizon[_-]?)?(96|192|336|720)(?!\d)", stem)
    h = m.group(1) if m else ""
    s = re.search(r"(?:seed|random)[_-]?(\d+)", stem, re.I)
    if s is None:
        s = re.search(r"(?:^|[_-])s(\d{3,4})(?!\d)", stem, re.I)
    seed = s.group(1) if s else ""
    return ds, h, seed


def analyze_file(path, split, gammas, means_json_dir=None, aggregate="mean"):
    st = load_npz(path, split, means_json_dir)
    if aggregate == "element" and st["n_el"]:
        # Only if win_* store sums over elements.  Means are left as means.
        # Ratio-based quantities (regime, gamma*, relative gain) are invariant
        # to a common scale; this option matters only for absolute MSE.
        for k in ("win_a", "win_b", "win_ab"):
            st[k] = st[k] / float(st["n_el"])
    mom = moments(st)
    gs_c, gs_raw = gamma_star(mom)
    ds, h, seed = parse_id(path.stem)
    def make_row(g):
        return dict(file=path.name, dataset=ds, horizon=h, seed=seed,
                    n_win=st["n_win"], means_source=st["means_source"],
                    Ea2=mom["Ea2"], Eb2=mom["Eb2"], Eab=mom["Eab"],
                    r2=mom["r2"], D2=mom["D2"], rD=mom["rD"],
                    gamma_star_centered=gs_c, gamma_star_raw=gs_raw,
                    **at_gamma(mom, g))
    rows = [make_row(g) for g in gammas]
    # Add the exact sign-flip point when it is inside the sampled range and
    # not already on the grid; this makes rel_gain_boundary exact.
    if (np.isfinite(gs_c) and 0.0 <= gs_c <= 1.0
            and all(abs(gs_c - g) > 1e-9 for g in gammas)):
        rows.append(make_row(gs_c))
    return rows


# ----------------------------------------------------------------------------
# Self-test
# ----------------------------------------------------------------------------

def self_test():
    rng = np.random.default_rng(0)
    n = 20000
    r = rng.normal(0.0, 0.5, n)
    D = rng.normal(0.0, 1.0, n)
    mA_true, mB_true = 0.3, -0.2
    eA = mA_true + r + D
    eB = mB_true + r - D
    # The reconstruction uses r_tot=(eA+eB)/2 and D_tot=(eA-eB)/2, which
    # absorb the branch-mean shift (mA-mB)/2; compare against those, not the
    # zero-mean noise variables.
    r_tot = (eA + eB) / 2.0
    D_tot = (eA - eB) / 2.0

    st = dict(win_a=eA ** 2, win_b=eB ** 2, win_ab=eA * eB,
              mean_a=eA, mean_b=eB, alphas=None, n_win=n, n_el=n,
              means_source="npz")
    mom = moments(st)
    ok = True

    def check(name, got, want, tol=1e-2):
        nonlocal ok
        good = abs(got - want) <= tol * max(1.0, abs(want))
        print(f"  {'OK ' if good else 'FAIL'} {name}: got {got:.6g}, want {want:.6g}")
        ok = ok and good

    print("Self-test: moments")
    check("E[r^2]", mom["r2"], np.mean(r_tot ** 2), tol=1e-10)
    check("E[D^2]", mom["D2"], np.mean(D_tot ** 2), tol=1e-10)
    check("E[rD]", mom["rD"], np.mean(r_tot * D_tot), tol=1e-10)
    check("m_r", mom["mr"], np.mean(r_tot))
    check("m_D", mom["mD"], np.mean(D_tot))

    print("Self-test: gamma=1")
    q = at_gamma(mom, 1.0)
    check("a_1", q["a"], np.mean(eA ** 2))
    check("b_1", q["b"], np.mean(eB ** 2))
    check("c_1", q["c"], np.mean(eA * eB))
    check("Cov_1", q["Cov"], np.cov(eA, eB, bias=True)[0, 1], tol=1e-2)
    check("alpha*_1", q["alpha_star"], (np.mean(eB ** 2) - np.mean(eA * eB)) /
          (np.mean(eA ** 2) + np.mean(eB ** 2) - 2 * np.mean(eA * eB)))
    check("bias+var", q["bias_gain"] + q["var_gain"], q["G_half"], tol=1e-6)

    # Numeric argmin check over a fine grid.
    grid = np.linspace(-1.5, 2.5, 40001)
    mse = q["a"] * grid ** 2 + q["b"] * (1 - grid) ** 2 + 2 * q["c"] * grid * (1 - grid)
    check("alpha*_1 numeric", q["alpha_star"], grid[int(np.argmin(mse))], tol=1e-2)

    print("Self-test: gamma* and invariance")
    gs_c, gs_raw = gamma_star(mom)
    check("gamma*_centered", gs_c, math.sqrt(np.var(r_tot) / np.var(D_tot)), tol=1e-8)
    check("gamma*_raw", gs_raw,
          math.sqrt(np.mean(r_tot ** 2) / np.mean(D_tot ** 2)), tol=1e-8)
    mse_half_vals = [at_gamma(mom, g)["mse_half"] for g in (0.0, 0.25, 0.5, 1.0, 2.0)]
    check("MSE(1/2) invariant", max(mse_half_vals) - min(mse_half_vals), 0.0, tol=1e-12)
    for g in (0.25, 0.5, 1.0):
        q = at_gamma(mom, g)
        check(f"Cov formula g={g}", q["Cov"], q["Cov_formula"], tol=1e-8)

    print("\nSelf-test:", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------

def fmt(x, nd=4):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "NA"
    return f"{x:.{nd}f}"


def write_csv(path, rows, columns):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def summarize(rows, arch):
    """rows: per-gamma rows (all configs).  Produce a markdown summary."""
    # Per-config rows at gamma=1 and the gamma* values.
    by_file = {}
    for r in rows:
        by_file.setdefault(r["file"], []).append(r)

    cfg = []
    for fn, rs in by_file.items():
        rs = sorted(rs, key=lambda z: z["gamma"])
        g1 = [z for z in rs if abs(z["gamma"] - 1.0) < 1e-9]
        g1 = g1[0] if g1 else rs[-1]
        # Labels at selected gammas.
        def near(g):
            return min(rs, key=lambda z: abs(z["gamma"] - g))
        gs = near(0.5)
        g08 = near(0.8)
        g025 = near(0.25)
        gs_c = g1["gamma_star_centered"]
        # Relative gain at the boundary (Cov=0).  Only defined when the flip
        # lies inside the sampled gamma range [0,1]; otherwise NaN.
        if np.isfinite(gs_c) and 0.0 <= gs_c <= 1.0:
            gbound = near(gs_c)
            rel_gain_boundary = gbound["rel_gain_half"]
            bias_share_boundary = gbound["bias_share"]
        else:
            rel_gain_boundary = float("nan")
            bias_share_boundary = float("nan")
        cfg.append(dict(
            file=fn, dataset=g1["dataset"], horizon=g1["horizon"], seed=g1["seed"],
            gamma_star_centered=gs_c, gamma_star_raw=g1["gamma_star_raw"],
            regime_g1=g1["regime"], regime_g08=g08["regime"],
            regime_g05=gs["regime"], regime_g025=g025["regime"],
            alpha_g1=g1["alpha_star"], d_g1=g1["d"],
            rel_gain_g1=g1["rel_gain_half"],
            cov_over_mse_g1=g1["cov_over_mse"],
            bias_share_g1=g1["bias_share"],
            rel_gain_boundary=rel_gain_boundary,
            bias_share_boundary=bias_share_boundary,
            g1_is_A_best=g1["is_A_best"],
            means_source=g1["means_source"],
        ))

    def med(key, sub):
        vals = [c[key] for c in sub if np.isfinite(c[key]) and not (isinstance(c[key], float) and math.isinf(c[key]))]
        return float(np.median(vals)) if vals else float("nan")

    def rng(key, sub):
        vals = [c[key] for c in sub if np.isfinite(c[key]) and not (isinstance(c[key], float) and math.isinf(c[key]))]
        return (min(vals), max(vals)) if vals else (float("nan"), float("nan"))

    def frac(key, sub, pred):
        vals = [c[key] for c in sub]
        return sum(1 for v in vals if pred(v)) / len(vals) if vals else float("nan")

    lines = []
    lines.append(f"# Gamma-gauge summary: {arch}\n")
    lines.append(f"Files: {len(cfg)}.  Split: see command line.  "
                 f"Gamma* is the sign-flip point of the centered covariance "
                 f"(Cov_g = Var(r) - g^2 Var(D)); g=1 is the paper's pair.\n")

    def table(sub, label):
        if not sub:
            return
        gsc = [c["gamma_star_centered"] for c in sub if np.isfinite(c["gamma_star_centered"])]
        gsr = [c["gamma_star_raw"] for c in sub if np.isfinite(c["gamma_star_raw"])]
        gsc_valid = [c["gamma_star_centered"] for c in sub
                     if not (isinstance(c["gamma_star_centered"], float)
                             and math.isnan(c["gamma_star_centered"]))]
        rb_valid = [c["rel_gain_boundary"] for c in sub
                    if np.isfinite(c["rel_gain_boundary"])]

        def frac_vals(vals, pred):
            return sum(1 for v in vals if pred(v)) / len(vals) if vals else float("nan")
        lines.append(f"\n## {label} (n={len(sub)})\n")
        lines.append("| metric | value |")
        lines.append("|---|---:|")
        lines.append(f"| median gamma* (centered) | {fmt(np.median(gsc) if gsc else float('nan'))} |")
        lines.append(f"| range gamma* (centered) | {fmt(min(gsc) if gsc else float('nan'))} – {fmt(max(gsc) if gsc else float('nan'))} |")
        lines.append(f"| median gamma* (raw) | {fmt(np.median(gsr) if gsr else float('nan'))} |")
        lines.append(f"| range gamma* (raw) | {fmt(min(gsr) if gsr else float('nan'))} – {fmt(max(gsr) if gsr else float('nan'))} |")
        lines.append(f"| fraction gamma* < 0.5 | {frac_vals(gsc_valid, lambda v: v < 0.5):.3f} |")
        lines.append(f"| fraction gamma* < 0.8 | {frac_vals(gsc_valid, lambda v: v < 0.8):.3f} |")
        lines.append(f"| fraction never flips (gamma* > 1 or inf) | "
                     f"{frac_vals(gsc_valid, lambda v: (v == float('inf')) or v > 1.0):.3f} |")
        n_inf = sum(1 for c in sub if c["gamma_star_centered"] == float("inf"))
        lines.append(f"| count gamma* = inf | {n_inf} |")
        lines.append(f"| regime at g=1: shared / comp / boundary | "
                     f"{sum(1 for c in sub if c['regime_g1'] == 'shared')} / "
                     f"{sum(1 for c in sub if c['regime_g1'] == 'complementary')} / "
                     f"{sum(1 for c in sub if c['regime_g1'] == 'boundary')} |")
        lines.append(f"| regime at g=0.5: shared / comp / boundary | "
                     f"{sum(1 for c in sub if c['regime_g05'] == 'shared')} / "
                     f"{sum(1 for c in sub if c['regime_g05'] == 'complementary')} / "
                     f"{sum(1 for c in sub if c['regime_g05'] == 'boundary')} |")
        lines.append(f"| median rel_gain at g=1 | {fmt(med('rel_gain_g1', sub))} |")
        lines.append(f"| median rel_gain at gamma* (Cov=0) | {fmt(med('rel_gain_boundary', sub))} |")
        lines.append(f"| fraction rel_gain > 0.5 at g=1 | {frac('rel_gain_g1', sub, lambda v: np.isfinite(v) and v > 0.5):.3f} |")
        lines.append(f"| fraction rel_gain > 0.5 at gamma* (among flips) | {frac_vals(rb_valid, lambda v: v > 0.5):.3f} |")
        lines.append(f"| median bias share of gain at g=1 | {fmt(med('bias_share_g1', sub))} |")
        lines.append(f"| median alpha* at g=1 | {fmt(med('alpha_g1', sub))} |")
        lines.append("")

    table(cfg, "ALL")
    dsets = sorted(set(c["dataset"] for c in cfg if c["dataset"]))
    for ds in dsets:
        table([c for c in cfg if c["dataset"] == ds], ds)

    # Per-config table, sorted by gamma*.
    lines.append("\n## Per-config\n")
    lines.append("| file | dataset | horizon | seed | gamma* | regime g=1 | regime g=0.5 | rel_gain g=1 | rel_gain at gamma* | bias share g=1 |")
    lines.append("|---|---|---|---|---:|---|---|---:|---:|---:|")
    for c in sorted(cfg, key=lambda z: (z["dataset"], z["horizon"], z["file"])):
        lines.append(f"| {c['file']} | {c['dataset']} | {c['horizon']} | {c['seed']} | "
                     f"{fmt(c['gamma_star_centered'], 3)} | {c['regime_g1']} | {c['regime_g05']} | "
                     f"{fmt(c['rel_gain_g1'], 3)} | {fmt(c['rel_gain_boundary'], 3)} | {fmt(c['bias_share_g1'], 3)} |")

    return "\n".join(lines), cfg


def make_figures(cfg, rows, out_dir, arch):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    # Representative: config with median gamma*.
    vals = [(c["gamma_star_centered"], c["file"]) for c in cfg if np.isfinite(c["gamma_star_centered"])]
    if not vals:
        return
    vals.sort()
    _, fn = vals[len(vals) // 2]
    rs = sorted([r for r in rows if r["file"] == fn], key=lambda z: z["gamma"])
    g = np.array([r["gamma"] for r in rs])
    cov = np.array([r["Cov"] for r in rs])
    mse = np.array([r["mse_half"] for r in rs])
    rel = np.array([r["rel_gain_half"] for r in rs])
    gs = rs[0]["gamma_star_centered"]

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(g, cov / mse, "k-")
    ax[0].axhline(0, color="gray", lw=0.8)
    ax[0].axvline(1.0, color="C0", ls="--", lw=1, label="paper g=1")
    if np.isfinite(gs):
        ax[0].axvline(gs, color="C3", ls=":", lw=1, label=f"g*={gs:.2f}")
    ax[0].set_xlabel("gamma")
    ax[0].set_ylabel("Cov$_{centered}$ / MSE(1/2)")
    ax[0].legend(fontsize=7)
    ax[0].set_title("Regime vs gamma", fontsize=9)

    ax[1].plot(g, rel, "k-")
    ax[1].axhline(0.5, color="gray", lw=0.8, ls="--")
    ax[1].axvline(1.0, color="C0", ls="--", lw=1)
    if np.isfinite(gs):
        ax[1].axvline(gs, color="C3", ls=":", lw=1)
    ax[1].set_xlabel("gamma")
    ax[1].set_ylabel("endpoint-relative gain at alpha=1/2")
    ax[1].set_title("Gain vs gamma", fontsize=9)
    fig.suptitle(f"{arch}: {fn}", fontsize=9)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "gamma_representative.png", dpi=160)
    plt.close(fig)

    # Scatter gamma* vs bias share.
    xs, ys = [], []
    for c in cfg:
        if np.isfinite(c["gamma_star_centered"]) and np.isfinite(c["bias_share_g1"]):
            xs.append(c["gamma_star_centered"])
            ys.append(c["bias_share_g1"])
    if xs:
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        ax.scatter(xs, ys, s=12, alpha=0.7)
        ax.axvline(1.0, color="C0", ls="--", lw=1)
        ax.set_xlabel("gamma* (centered)")
        ax.set_ylabel("bias share of G at g=1")
        ax.set_title(f"{arch}: gamma* vs bias share", fontsize=9)
        fig.tight_layout()
        fig.savefig(Path(out_dir) / "gamma_star_vs_bias.png", dpi=160)
        plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Gamma-gauge analysis for two-branch fusion.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--arch", default="")
    ap.add_argument("--npz-dir", default="")
    ap.add_argument("--out-dir", default="results/gamma")
    ap.add_argument("--split", default="test")
    ap.add_argument("--gammas", default="0,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,"
                                       "0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95,1.0")
    ap.add_argument("--means-json-dir", default=None)
    ap.add_argument("--pattern", default="*.npz",
                    help="glob under --npz-dir (default *.npz)")
    ap.add_argument("--aggregate", choices=["mean", "element"], default="mean",
                    help="mean of per-window stats, or sum/n_el if stats are sums")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    if not args.npz_dir:
        ap.error("--npz-dir is required unless --self-test")
    npz_dir = Path(args.npz_dir)
    files = sorted(npz_dir.glob(args.pattern)) if npz_dir.is_dir() else [npz_dir]
    if not files:
        ap.error(f"no .npz files in {npz_dir}")

    gammas = [float(x) for x in args.gammas.split(",") if x.strip()]
    arch = args.arch or npz_dir.name
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    errors = []
    for fp in files:
        try:
            rows = analyze_file(fp, args.split, gammas, args.means_json_dir, args.aggregate)
            all_rows.extend(rows)
        except Exception as e:
            errors.append(f"{fp.name}: {e}")
            print(f"[warn] {fp.name}: {e}", file=sys.stderr)

    if not all_rows:
        print("No rows produced.", file=sys.stderr)
        return 1

    per_config_cols = ["file", "dataset", "horizon", "seed", "n_win", "means_source",
                       "Ea2", "Eb2", "Eab", "r2", "D2", "rD", "mA", "mB",
                       "gamma_star_centered", "gamma_star_raw", "gamma",
                       "a", "b", "c", "d", "alpha_star", "alpha_star_clipped",
                       "mse_half", "mse_star", "mse_star_clipped",
                       "best_endpoint", "is_A_best", "G_half", "rel_gain_half",
                       "G_star", "rel_gain_star", "gain_vs_half",
                       "Cov", "Cov_formula", "cov_over_mse", "Cov_raw", "regime",
                       "strict_ident", "var_r", "var_D", "bias_gain", "var_gain",
                       "bias_share"]

    write_csv(out_dir / "per_gamma.csv", all_rows, per_config_cols)

    # One row per config: the gamma=1 slice (with gamma* columns).
    cfg_rows = [r for r in all_rows if abs(r["gamma"] - 1.0) < 1e-9]
    cfg_cols = ["file", "dataset", "horizon", "seed", "n_win", "means_source",
                "Ea2", "Eb2", "Eab", "r2", "D2", "rD",
                "gamma_star_centered", "gamma_star_raw",
                "alpha_star", "d", "mse_half", "mse_star", "best_endpoint",
                "G_half", "rel_gain_half", "G_star", "rel_gain_star",
                "Cov", "Cov_formula", "regime", "strict_ident",
                "bias_gain", "var_gain", "bias_share"]
    write_csv(out_dir / "per_config.csv", cfg_rows, cfg_cols)

    summary, cfg = summarize(all_rows, arch)
    cfg_cols = ["file", "dataset", "horizon", "seed",
                "gamma_star_centered", "gamma_star_raw",
                "regime_g1", "regime_g08", "regime_g05", "regime_g025",
                "alpha_g1", "d_g1", "rel_gain_g1", "cov_over_mse_g1", "bias_share_g1",
                "rel_gain_boundary", "bias_share_boundary",
                "g1_is_A_best", "means_source"]
    write_csv(out_dir / "per_config_summary.csv", cfg, cfg_cols)
    if errors:
        summary += "\n## Errors\n\n" + "\n".join(f"- {e}" for e in errors) + "\n"
    (out_dir / "summary.md").write_text(summary, encoding="utf-8")

    if not args.no_figures:
        make_figures(cfg, all_rows, out_dir, arch)

    print(summary)
    print(f"\nWrote: {out_dir/'per_config.csv'}, {out_dir/'per_gamma.csv'}, {out_dir/'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())