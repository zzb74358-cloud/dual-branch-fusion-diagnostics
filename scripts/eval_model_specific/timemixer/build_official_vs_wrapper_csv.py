#!/usr/bin/env python3
"""Merge official (alpha_fusion=0) and wrapper (alpha=0.5) test MSEs.

Inputs
  --sweep_dir : JSONs from eval_alpha_sweep_timemixer.py run with
                --official_mse --drop_last 1 on official0 checkpoints.
                The JSON stores the alpha_fusion=0 MSE under
                splits.<split>.official.mse and the alpha-grid MSEs under
                splits.<split>.per_alpha.
  --summary   : run.py's logs/alpha_fusion/official0/summary.csv, used only
                as a cross-check column (mse_official_runpy).

Output columns (one row per dataset x horizon x seed):
  dataset,H,seed,mse_official,mse_wrapper,rel_diff,mse_official_runpy
where rel_diff = (mse_wrapper - mse_official) / mse_official * 100 (percent).
"""
import argparse
import csv
import glob
import json
import os


def read_runpy_summary(path):
    out = {}
    if not path or not os.path.isfile(path):
        return out
    with open(path, newline='') as f:
        for row in csv.reader(f):
            if len(row) < 4 or row[0] == 'dataset':
                continue
            try:
                out[(row[0], int(row[1]), int(row[2]))] = float(row[3])
            except (ValueError, IndexError):
                continue
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sweep_dir', default='logs/alpha_sweep_timemixer_official0')
    p.add_argument('--summary', default='logs/alpha_fusion/official0/summary.csv')
    p.add_argument('--split', default='test')
    p.add_argument('--alpha_wrapper', type=float, default=0.5)
    p.add_argument('--out', default='logs/alpha_fusion/official0/official_vs_wrapper_test.csv')
    cli = p.parse_args()

    runpy = read_runpy_summary(cli.summary)
    rows = []
    missing = 0
    for path in sorted(glob.glob(os.path.join(cli.sweep_dir, '*.json'))):
        with open(path) as f:
            rec = json.load(f)
        cfg = rec.get('config', {})
        ds = cfg.get('dataset')
        H = cfg.get('pred_len')
        seed = cfg.get('seed')
        split = rec.get('splits', {}).get(cli.split, {})
        off = split.get('official') or {}
        mse_off = off.get('mse')
        per = split.get('per_alpha') or []
        mse_wrap = None
        for r in per:
            if abs(float(r.get('alpha', -999)) - cli.alpha_wrapper) < 1e-9:
                mse_wrap = r.get('mse')
                break
        if ds is None or H is None or seed is None or mse_off is None or mse_wrap is None:
            missing += 1
            continue
        rel = (mse_wrap - mse_off) / mse_off * 100.0
        rows.append(dict(dataset=ds, H=int(H), seed=int(seed),
                         mse_official=mse_off, mse_wrapper=mse_wrap,
                         rel_diff=rel,
                         mse_official_runpy=runpy.get((ds, int(H), int(seed)), '')))

    rows.sort(key=lambda r: (r['dataset'], r['H'], r['seed']))
    os.makedirs(os.path.dirname(cli.out) or '.', exist_ok=True)
    header = ['dataset', 'H', 'seed', 'mse_official', 'mse_wrapper',
              'rel_diff', 'mse_official_runpy']
    with open(cli.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow({k: (('%.10f' % r[k]) if isinstance(r[k], float) else r[k])
                        for k in header})
    print('wrote %s rows to %s (skipped %d incomplete JSONs)'
          % (len(rows), cli.out, missing))


if __name__ == '__main__':
    main()