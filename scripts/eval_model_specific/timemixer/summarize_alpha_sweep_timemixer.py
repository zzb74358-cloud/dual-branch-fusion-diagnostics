#!/usr/bin/env python3
"""Aggregate TimeMixer mode2 alpha-sweep JSONs into tables."""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np


def f(x, d=6):
    return '{:.{}f}'.format(x, d) if x is not None and np.isfinite(x) else 'nan'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sweep_dir', default='./logs/alpha_sweep_timemixer')
    p.add_argument('--out_prefix', default='./logs/alpha_sweep_timemixer/summary_alpha_sweep')
    args = p.parse_args()
    files = sorted(glob.glob(os.path.join(args.sweep_dir, '*.json')))
    groups = defaultdict(list)
    for fn in files:
        with open(fn) as fh:
            r = json.load(fh)
        c = r['config']
        groups[(c['dataset'], c['pred_len'])].append(r)

    rows = []
    for (ds, pl) in sorted(groups):
        recs = groups[(ds, pl)]
        for split in ('val', 'test'):
            if not all(split in r['splits'] for r in recs):
                continue
            ep = [r['splits'][split]['endpoint'] for r in recs]
            law = [r['splits'][split]['error_law'] for r in recs]
            oob = [r['splits'][split]['window_alpha_star']['out_of_bounds_fraction'] for r in recs]
            ci = [r['splits'][split]['bootstrap']['alpha_star_moment_ci95'] for r in recs]
            plin = [r['splits'][split]['prediction_linearity']['max_gap_relmax'] for r in recs]

            def ms(name):
                v = np.array([e[name] for e in ep], float)
                return float(np.nanmean(v)), float(np.nanstd(v))
            a_m, a_s = ms('a_moment'); b_m, b_s = ms('b_moment'); c_m, c_s = ms('c_moment')
            ast_m, ast_s = ms('alpha_star_moment'); astc_m, _ = ms('alpha_star_covariance')
            vu_m, _ = ms('var_shared_u'); vfa_m, _ = ms('var_specific_a'); vfb_m, _ = ms('var_specific_b')
            ident = float(np.mean([bool(e['identification_ok']) for e in ep]))
            mse05 = np.mean([e['a_moment'] * 0.25 + e['b_moment'] * 0.25
                             + 2 * e['c_moment'] * 0.25 for e in ep])
            mse_ast = np.mean([e['a_moment'] * e['alpha_star_moment'] ** 2
                               + e['b_moment'] * (1 - e['alpha_star_moment']) ** 2
                               + 2 * e['c_moment'] * e['alpha_star_moment'] * (1 - e['alpha_star_moment'])
                               for e in ep])
            rel = (mse05 - mse_ast) / mse05 if mse05 > 0 else float('nan')
            rows.append(dict(dataset=ds, pred_len=pl, split=split, n=len(recs),
                             a=a_m, b=b_m, c=c_m, alpha_star=ast_m, alpha_star_std=ast_s,
                             astar_ci_lo=float(np.mean([x[0] for x in ci])),
                             astar_ci_hi=float(np.mean([x[1] for x in ci])),
                             alpha_star_cov=astc_m, var_u=vu_m,
                             var_spec_a=vfa_m, var_spec_b=vfb_m,
                             ident_ok_frac=ident, oob_frac=float(np.mean(oob)),
                             mse_at_0p5=float(mse05), mse_at_alpha_star=float(mse_ast),
                             rel_gain=float(rel),
                             law_res_max=max(e['law_max_abs_residual'] for e in law),
                             quad_r2_min=min(e['quad_fit_r2'] for e in law),
                             pred_gap_max=max(plin)))
    os.makedirs(os.path.dirname(args.out_prefix) or '.', exist_ok=True)
    cols = list(rows[0].keys())
    with open(args.out_prefix + '.csv', 'w') as fh:
        fh.write(','.join(cols) + '\n')
        for r in rows:
            fh.write(','.join('{:.6g}'.format(r[c]) if isinstance(r[c], float) else str(r[c])
                              for c in cols) + '\n')
    md = ['# TimeMixer mode2 alpha sweep summary (seeds aggregated)', '',
          'alpha=1 season, alpha=0 trend; alpha=0.5 = 0.5(A+B). '
          'rel_gain=(MSE(0.5)-MSE(alpha*))/MSE(0.5).', '',
          '| dataset | H | split | n | alpha* | CI95 | alpha*_cov | a | b | c | VarU | VarSP_a | VarSP_b | ident | OOB | MSE@0.5 | rel_gain | law_res | R2 | pred_gap |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        md.append('| {dataset} | {pred_len} | {split} | {n} | {ast} | [{lo},{hi}] | {astc} | {a} | {b} | {c} | {vu} | {va} | {vb} | {ident} | {oob} | {m0} | {rg} | {lr} | {r2} | {pg} |'.format(
            dataset=r['dataset'], pred_len=r['pred_len'], split=r['split'], n=r['n'],
            ast=f(r['alpha_star'], 4), lo=f(r['astar_ci_lo'], 4), hi=f(r['astar_ci_hi'], 4),
            astc=f(r['alpha_star_cov'], 4), a=f(r['a'], 4), b=f(r['b'], 4), c=f(r['c'], 4),
            vu=f(r['var_u'], 4), va=f(r['var_spec_a'], 4), vb=f(r['var_spec_b'], 4),
            ident=f(r['ident_ok_frac'], 2), oob=f(r['oob_frac'], 3),
            m0=f(r['mse_at_0p5'], 4), rg=f(r['rel_gain'], 5),
            lr='{:.1e}'.format(r['law_res_max']), r2=f(r['quad_r2_min'], 6),
            pg='{:.1e}'.format(r['pred_gap_max'])))
    with open(args.out_prefix + '.md', 'w') as fh:
        fh.write('\n'.join(md) + '\n')
    # dataset-level test
    agg = defaultdict(list)
    for r in rows:
        if r['split'] == 'test':
            agg[r['dataset']].append(r)
    lines = ['', '| dataset | n_cfg | alpha* | VarU/MSE | rel_gain% | ident | MSE@0.5 |',
             '|---|---|---|---|---|---|---|']
    for ds in sorted(agg):
        rs = agg[ds]
        vu_ratio = np.mean([r['var_u'] / r['mse_at_0p5'] for r in rs])
        lines.append('| %s | %d | %.4f | %.1f%% | %.3f%% | %d/%d | %.4f |' % (
            ds, len(rs), np.mean([r['alpha_star'] for r in rs]), 100 * vu_ratio,
            100 * np.mean([r['rel_gain'] for r in rs]),
            sum(int(round(r['ident_ok_frac'] * r['n'])) for r in rs),
            sum(r['n'] for r in rs), np.mean([r['mse_at_0p5'] for r in rs])))
    with open(args.out_prefix + '.md', 'a') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('[summary] %d ckpts -> %d groups -> %d rows' % (len(files), len(groups), len(rows)))
    print('wrote', args.out_prefix + '.csv')
    print('wrote', args.out_prefix + '.md')


if __name__ == '__main__':
    main()