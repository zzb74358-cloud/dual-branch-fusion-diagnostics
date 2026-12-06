#!/usr/bin/env python3
"""Verify gamma* (gauge zero-crossing) numbers from alpha-sweep NPZ files.

Definition (moment estimator, matching the alpha-MSE law):
    e_A, e_B are the endpoint errors at alpha=1 and alpha=0.
    a = E[e_A^2], b = E[e_B^2], c = E[e_A e_B]     (per-window moments, averaged)
    m_A = E[e_A], m_B = E[e_B]
    r = -(e_A+e_B)/2,  D = (e_A-e_B)/2
    raw:      Var(r) = (a+b+2c)/4,          Var(D) = (a+b-2c)/4
    centered: Var(r) = raw - ((m_A+m_B)/2)^2
              Var(D) = raw - ((m_A-m_B)/2)^2
    gamma* = sqrt(Var(r)/Var(D))
    Cov(gamma) = Var(r) - gamma^2 Var(D)   (shared iff >0)
    flip = label(gamma=1) != label(gamma=0.5)

Usage:
  python verify_gamma_star.py --arch mixlinear --npz_dir <dir> [--split test] [--out_csv x.csv]
"""
import argparse
import csv
import glob
import math
import os
import re
import statistics as st

import numpy as np


def parse_key(arch, name):
    if arch == 'mixlinear':
        m = re.match(r'([^_]+)_(\d+)_(\d+)_MixLinear', name)
        a = re.search(r'_test_(0\.\d+)_', name)
        if m:
            return (m.group(1), m.group(3), a.group(1) if a else '?')
    elif arch == 'timemixer':
        d = re.search(r'long_term_forecast_([^_]+)_', name)
        m = re.search(r'_sl(\d+)_pl(\d+)', name)
        if d and m:
            return (d.group(1), m.group(2))
    elif arch == 'dlinear':
        m = re.match(r'([^_]+)_(\d+)_(\d+)_seed', name)
        if m:
            return (m.group(1), m.group(3))
    return (name,)


def metrics(z, split, centered):
    a = float(np.mean(z[split + '_win_a']))
    b = float(np.mean(z[split + '_win_b']))
    c = float(np.mean(z[split + '_win_ab']))
    ma = float(np.mean(z[split + '_win_mean_a']))
    mb = float(np.mean(z[split + '_win_mean_b']))
    if centered:
        vr = (a + b + 2 * c) / 4 - ((ma + mb) / 2) ** 2
        vd = (a + b - 2 * c) / 4 - ((ma - mb) / 2) ** 2
    else:
        vr = (a + b + 2 * c) / 4
        vd = (a + b - 2 * c) / 4
    if vd <= 0:
        return None
    g = math.sqrt(vr / vd)
    c1 = vr - vd
    c05 = vr - 0.25 * vd
    return g, c1 > 0, c05 > 0, (c1 > 0) != (c05 > 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', required=True, choices=['mixlinear', 'timemixer', 'dlinear'])
    ap.add_argument('--npz_dir', required=True)
    ap.add_argument('--split', default='test', choices=['test', 'val'])
    ap.add_argument('--out_csv', default='')
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.npz_dir, '*.npz')))
    rows = []
    for f in files:
        z = np.load(f)
        kr = metrics(z, args.split, False)
        kc = metrics(z, args.split, True)
        if kr is None or kc is None:
            continue
        rows.append(dict(
            arch=args.arch, split=args.split, file=os.path.basename(f),
            config='|'.join(parse_key(args.arch, os.path.basename(f))),
            gamma_raw=kr[0], gamma_centered=kc[0],
            shared_at_g1_raw=int(kr[1]), shared_at_g05_raw=int(kr[2]), flip_raw=int(kr[3]),
            shared_at_g1_centered=int(kc[1]), shared_at_g05_centered=int(kc[2]),
            flip_centered=int(kc[3]),
        ))

    for cal in ['raw', 'centered']:
        g = [r['gamma_' + cal] for r in rows]
        flips = sum(r['flip_' + cal] for r in rows)
        base = sum(r['shared_at_g1_' + cal] for r in rows)
        groups = {}
        for r in rows:
            groups.setdefault(r['config'], []).append(r['gamma_' + cal])
        gflips = sum((st.median(v) > 1) != (st.median(v) > 0.5) for v in groups.values())
        print('%-7s %-6s %-8s runs=%d gamma*_median=%.4f run_flips=%d/%d '
              'configs=%d config_flips=%d/%d baseline_shared=%d' % (
                  args.arch, args.split, cal, len(rows), st.median(g), flips,
                  len(rows), len(groups), gflips, len(groups), base))

    if args.out_csv:
        with open(args.out_csv, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print('wrote', args.out_csv)


if __name__ == '__main__':
    main()