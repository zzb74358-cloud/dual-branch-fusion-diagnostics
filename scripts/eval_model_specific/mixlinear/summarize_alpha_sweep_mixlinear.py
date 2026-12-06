#!/usr/bin/env python3
"""Aggregate MixLinear inference-time alpha-sweep JSONs into tables.

Reads every *.json in --sweep_dir (one per checkpoint, produced by
eval_alpha_sweep_mixlinear.py), groups by (dataset, pred_len, trained alpha),
and reports mean/std over seeds for the moment terms, alpha*, decomposition,
identification flags, error-law residuals and the predicted MSE at the trained
alpha. Writes a CSV plus a markdown table.
"""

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
    p.add_argument('--sweep_dir', default='./logs/alpha_sweep_mixlinear')
    p.add_argument('--out_prefix', default='./logs/alpha_sweep_mixlinear/summary_alpha_sweep')
    args = p.parse_args()

    files = sorted(glob.glob(os.path.join(args.sweep_dir, '*.json')))
    groups = defaultdict(list)
    for fn in files:
        with open(fn) as fh:
            r = json.load(fh)
        cfg = r['config']
        key = (cfg['model_id'].split('_')[0], cfg['pred_len'], round(cfg['alpha0'], 4))
        groups[key].append(r)

    rows = []
    for key in sorted(groups):
        ds, pl, a0 = key
        recs = groups[key]
        for split in ('val', 'test'):
            if not all(split in r['splits'] for r in recs):
                continue
            ep = [r['splits'][split]['endpoint'] for r in recs]
            law = [r['splits'][split]['error_law'] for r in recs]
            oob = [r['splits'][split]['window_alpha_star']['out_of_bounds_fraction'] for r in recs]
            ci = [r['splits'][split]['bootstrap']['alpha_star_moment_ci95'] for r in recs]

            def ms(name):
                v = np.array([e[name] for e in ep], dtype=float)
                return float(np.nanmean(v)), float(np.nanstd(v))

            a_m, a_s = ms('a_moment'); b_m, b_s = ms('b_moment'); c_m, c_s = ms('c_moment')
            ast_m, ast_s = ms('alpha_star_moment')
            astc_m, astc_s = ms('alpha_star_covariance')
            vu_m, _ = ms('var_shared_u')
            vfa_m, _ = ms('var_specific_a'); vfb_m, _ = ms('var_specific_b')
            ident = float(np.mean([bool(e['identification_ok']) for e in ep]))
            # predicted MSE at the trained alpha, from the moment error law
            mse_a0 = np.mean([e['a_moment'] * a0 ** 2 + e['b_moment'] * (1 - a0) ** 2
                              + 2 * e['c_moment'] * a0 * (1 - a0) for e in ep])
            mse_ast = np.mean([e['a_moment'] * e['alpha_star_moment'] ** 2
                               + e['b_moment'] * (1 - e['alpha_star_moment']) ** 2
                               + 2 * e['c_moment'] * e['alpha_star_moment'] * (1 - e['alpha_star_moment'])
                               for e in ep])
            rel_gain = (mse_a0 - mse_ast) / mse_a0 if mse_a0 > 0 else float('nan')
            law_res = max(e['law_max_abs_residual'] for e in law)
            r2 = min(e['quad_fit_r2'] for e in law)
            ci_lo = float(np.mean([c[0] for c in ci])); ci_hi = float(np.mean([c[1] for c in ci]))

            rows.append(dict(
                dataset=ds, pred_len=pl, alpha_train=a0, split=split, n=len(recs),
                a=a_m, a_std=a_s, b=b_m, b_std=b_s, c=c_m, c_std=c_s,
                alpha_star=ast_m, alpha_star_std=ast_s, astar_ci_lo=ci_lo, astar_ci_hi=ci_hi,
                alpha_star_cov=astc_m,
                var_u=vu_m, var_spec_a=vfa_m, var_spec_b=vfb_m,
                ident_ok_frac=ident, oob_frac=float(np.mean(oob)),
                mse_at_alpha_train=float(mse_a0), mse_at_alpha_star=float(mse_ast),
                rel_gain=float(rel_gain),
                law_res_max=law_res, quad_r2_min=r2))

    os.makedirs(os.path.dirname(args.out_prefix) or '.', exist_ok=True)
    csv_path = args.out_prefix + '.csv'
    cols = list(rows[0].keys()) if rows else []
    with open(csv_path, 'w') as fh:
        fh.write(','.join(cols) + '\n')
        for r in rows:
            fh.write(','.join('{:.6g}'.format(r[c]) if isinstance(r[c], float) else str(r[c])
                              for c in cols) + '\n')

    # markdown: test split only, compact
    md = ['# MixLinear alpha sweep summary (per config, seeds aggregated)', '',
          'MSE law: MSE(a)=a*x^2+b*(1-x)^2+2c*x*(1-x). alpha_train = fused model weight.',
          'rel_gain = (MSE(alpha_train)-MSE(alpha*))/MSE(alpha_train).', '',
          '| dataset | H | a_train | split | n | alpha* | CI95 | alpha*_cov | a | b | c | VarU | VarSP_a | VarSP_b | ident | OOB | MSE@atrain | rel_gain | law_res | R2 |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        md.append('| {dataset} | {pred_len} | {alpha_train} | {split} | {n} | {ast} | [{lo},{hi}] | {astc} | {a} | {b} | {c} | {vu} | {va} | {vb} | {ident} | {oob} | {m0} | {rg} | {lr} | {r2} |'.format(
            dataset=r['dataset'], pred_len=r['pred_len'], alpha_train=r['alpha_train'], split=r['split'], n=r['n'],
            ast=f(r['alpha_star'], 4), lo=f(r['astar_ci_lo'], 4), hi=f(r['astar_ci_hi'], 4),
            astc=f(r['alpha_star_cov'], 4), a=f(r['a'], 4), b=f(r['b'], 4), c=f(r['c'], 4),
            vu=f(r['var_u'], 4), va=f(r['var_spec_a'], 4), vb=f(r['var_spec_b'], 4),
            ident=f(r['ident_ok_frac'], 2), oob=f(r['oob_frac'], 3),
            m0=f(r['mse_at_alpha_train'], 4), rg=f(r['rel_gain'], 4),
            lr='{:.1e}'.format(r['law_res_max']), r2=f(r['quad_r2_min'], 6)))
    md_path = args.out_prefix + '.md'
    with open(md_path, 'w') as fh:
        fh.write('\n'.join(md) + '\n')

    print('[summary] {} checkpoints -> {} groups -> {} rows'.format(len(files), len(groups), len(rows)))
    print('[summary] wrote {}\n[summary] wrote {}'.format(csv_path, md_path))
    print('\n# test split: trained alpha -> alpha* (mean over seeds)')
    for r in rows:
        if r['split'] == 'test':
            print('  %-11s H=%-4s atrain=%-5s -> astar=%s (cov %s)  rel_gain=%s  ident=%s OOB=%s' % (
                r['dataset'], r['pred_len'], r['alpha_train'],
                f(r['alpha_star'], 4), f(r['alpha_star_cov'], 4),
                f(r['rel_gain'], 4), f(r['ident_ok_frac'], 2), f(r['oob_frac'], 3)))


if __name__ == '__main__':
    main()