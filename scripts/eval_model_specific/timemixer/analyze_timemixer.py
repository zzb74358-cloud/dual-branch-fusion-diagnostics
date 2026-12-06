#!/usr/bin/env python3
"""Full TimeMixer mode2 analysis.

Reads:
  logs/alpha_sweep_timemixer/*.json|.npz   inference alpha sweeps (72 ckpt)
  logs/alpha_fusion/single/summary_a{1.0,0.0}.csv  independent single branches

Writes under logs/analysis_timemixer/ and logs/figures_timemixer/.
Alpha convention: alpha=1 season, alpha=0 trend; alpha=0.5 = 0.5(A+B).
"""
import collections
import csv
import glob
import json
import math
import os

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get('MODEL_REPO', os.path.dirname(os.path.dirname(HERE)))
SWEEP = os.path.join(REPO, 'logs', 'alpha_sweep_timemixer')
OUT = os.path.join(REPO, 'logs', 'analysis_timemixer')
FIG = os.path.join(REPO, 'logs', 'figures_timemixer')
SINGLE = os.path.join(REPO, 'logs', 'alpha_fusion', 'single')
DATASETS = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'weather', 'Electricity']
LABEL = {'Electricity': 'ECL', 'weather': 'Weather'}
SPLITS = ('val', 'test')
N_BOOT = 1000
RNG = np.random.default_rng(20261130)
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)


def fmt(x, d=4):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    return ('{:.%df}' % d).format(x) if np.isfinite(x) else 'nan'


def mean(xs):
    xs = np.asarray([x for x in xs if x is not None and np.isfinite(x)], float)
    return float(xs.mean()) if xs.size else float('nan')


def std(xs):
    xs = np.asarray([x for x in xs if x is not None and np.isfinite(x)], float)
    return float(xs.std(ddof=0)) if xs.size else float('nan')


def pct(x):
    return 100.0 * x if np.isfinite(x) else float('nan')


def write(basename, header, rows, title, note=''):
    with open(os.path.join(OUT, basename + '.csv'), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)
    with open(os.path.join(OUT, basename + '.md'), 'w') as fh:
        fh.write('# %s\n\n' % title)
        if note:
            fh.write(note.strip() + '\n\n')
        fh.write('| ' + ' | '.join(header) + ' |\n')
        fh.write('|' + '---|' * len(header) + '\n')
        for r in rows:
            fh.write('| ' + ' | '.join(str(x) for x in r) + ' |\n')


def load_sweep():
    groups = collections.defaultdict(list)
    for fn in sorted(glob.glob(os.path.join(SWEEP, '*.json'))):
        with open(fn) as fh:
            r = json.load(fh)
        c = r['config']
        groups[(c['dataset'], c['pred_len'])].append((fn[:-5] + '.npz', r))
    for k in groups:
        groups[k].sort(key=lambda t: t[1]['config']['seed'])
    return groups


def load_single():
    """The single-branch driver writes headerless rows:
    dataset,H,seed,alpha,mse,mae,log ; FAIL rows have an empty mse."""
    out = {}
    for fn in ('summary_a1.0.csv', 'summary_a0.0.csv'):
        path = os.path.join(SINGLE, fn)
        if not os.path.isfile(path):
            continue
        for row in csv.reader(open(path)):
            if len(row) < 5:
                continue
            try:
                ds, H, seed, a, mse = row[0], int(row[1]), int(row[2]), row[3], float(row[4])
            except (ValueError, IndexError):
                continue
            out[(ds, H, seed, a)] = mse
    return out


def mse_at(rec, split, alpha):
    for row in rec['splits'][split]['per_alpha']:
        if abs(row['alpha'] - alpha) < 1e-9:
            return row['mse']
    return float('nan')


def law(rec, split, alpha):
    e = rec['splits'][split]['endpoint']
    return (e['a_moment'] * alpha ** 2 + e['b_moment'] * (1 - alpha) ** 2
            + 2 * e['c_moment'] * alpha * (1 - alpha))


def config_stats(recs, split):
    ep = [r['splits'][split]['endpoint'] for _, r in recs]
    mses = [mse_at(r, split, 0.5) for _, r in recs]
    m05 = mean(mses)
    astars = [e['alpha_star_moment'] for e in ep]
    ast = mean(astars)
    rel = []
    for (_, r), a in zip(recs, astars):
        rel.append((m05 - law(r, split, a)) / m05 if m05 > 0 else float('nan'))
    vu_ratio = [e['var_shared_u'] / m for (_, r), e, m in zip(recs, ep, mses)]
    cis = [r['splits'][split]['bootstrap']['alpha_star_moment_ci95'] for _, r in recs]
    lawr = [r['splits'][split]['error_law'] for _, r in recs]
    pl = [r['splits'][split]['prediction_linearity'] for _, r in recs]
    oob = [r['splits'][split]['window_alpha_star']['out_of_bounds_fraction'] for _, r in recs]
    best = mean([r['splits'][split]['per_alpha'][
        int(np.argmin([x['mse'] for x in r['splits'][split]['per_alpha']]))]['alpha']
        for _, r in recs])
    return dict(n=len(recs), mse05=m05, astar=ast, astar_sd=std(astars),
                astar_cov=mean([e['alpha_star_covariance'] for e in ep]),
                ci_lo=mean([c[0] for c in cis]), ci_hi=mean([c[1] for c in cis]),
                ident=sum(bool(e['identification_ok']) for e in ep),
                oob=mean(oob), vu=mean([e['var_shared_u'] for e in ep]),
                vf=mean([e['var_specific_a'] for e in ep]),
                vg=mean([e['var_specific_b'] for e in ep]),
                vu_ratio=mean(vu_ratio), rel=mean(rel),
                law_res=mean([x['law_max_abs_residual'] for x in lawr]),
                r2=mean([x['quad_fit_r2'] for x in lawr]),
                gap=mean([x['max_gap_relmax'] for x in pl]), best_alpha=best)


def build_main(groups):
    header = ['dataset', 'H', 'split', 'n', 'alpha*', 'alpha*_sd', 'CI95',
              'alpha*_cov', 'ident', 'OOB', 'VarU', 'VarU/MSE', 'V_season',
              'V_trend', 'MSE@0.5', 'rel_gain%', 'law_res', 'R2', 'pred_gap']
    rows, agg = [], collections.defaultdict(list)
    for (ds, H) in sorted(groups, key=lambda k: (DATASETS.index(k[0]), k[1])):
        for split in SPLITS:
            s = config_stats(groups[(ds, H)], split)
            rows.append([ds, H, split, s['n'], fmt(s['astar']), fmt(s['astar_sd']),
                         '[%s,%s]' % (fmt(s['ci_lo']), fmt(s['ci_hi'])),
                         fmt(s['astar_cov']), '%d/%d' % (s['ident'], s['n']),
                         fmt(s['oob'], 3), fmt(s['vu'], 5), fmt(pct(s['vu_ratio']), 2),
                         fmt(s['vf'], 5), fmt(s['vg'], 5), fmt(s['mse05']),
                         fmt(pct(s['rel']), 3), '%.1e' % s['law_res'],
                         fmt(s['r2'], 6), '%.1e' % s['gap']])
            if split == 'test':
                agg[ds].append(s)
    write('table_main', header, rows, 'TimeMixer mode2: per config (seeds aggregated)',
          'alpha=1 season, alpha=0 trend; alpha=0.5 = 0.5(A+B). '
          'VarU=Cov(e_season,e_trend); VarU/MSE uses MSE@0.5. '
          'rel_gain% = (MSE@0.5 - MSE(alpha*))/MSE@0.5.')
    return agg


def build_dataset(agg):
    header = ['dataset', 'n_cfg', 'n_seeds', 'alpha*', 'alpha*_val', 'd_alpha*',
              'VarU/MSE', 'rel_gain%', 'ident', 'OOB', 'MSE@0.5', 'pred_gap']
    rows = []
    for ds in DATASETS:
        ss = agg.get(ds, [])
        if not ss:
            continue
        val_ast = mean([config_stats(groups_by_ds[ds][h], 'val')['astar']
                        for h in groups_by_ds[ds]])
        d = mean([abs(config_stats(groups_by_ds[ds][h], 'test')['astar']
                      - config_stats(groups_by_ds[ds][h], 'val')['astar'])
                  for h in groups_by_ds[ds]])
        rows.append([ds, len(ss), sum(s['n'] for s in ss),
                     fmt(mean([s['astar'] for s in ss])), fmt(val_ast), fmt(d),
                     fmt(pct(mean([s['vu_ratio'] for s in ss])), 2),
                     fmt(pct(mean([s['rel'] for s in ss])), 3),
                     '%d/%d' % (sum(s['ident'] for s in ss), sum(s['n'] for s in ss)),
                     fmt(mean([s['oob'] for s in ss]), 3),
                     fmt(mean([s['mse05'] for s in ss])), '%.1e' % mean([s['gap'] for s in ss])])
    write('table_dataset', header, rows, 'TimeMixer dataset-level means (4 horizons x 3 seeds)')
    return rows


def build_dilution(groups, single):
    header = ['dataset', 'H', 'season(indep)', 'trend(indep)', 'endpoint_a1',
              'endpoint_a0', 'fusion_a05', 'best_indep', 'best_endpoint',
              'within_gain', 'fusion_vs_best_indep', 'dil_season', 'dil_trend']
    rows = []
    for (ds, H) in sorted(groups, key=lambda k: (DATASETS.index(k[0]), k[1])):
        s = config_stats(groups[(ds, H)], 'test')
        fi = mean([single.get((ds, H, seed, '1.0')) for _, r in groups[(ds, H)]
                   for seed in [r['config']['seed']]])
        ti = mean([single.get((ds, H, seed, '0.0')) for _, r in groups[(ds, H)]
                   for seed in [r['config']['seed']]])
        if not np.isfinite(fi) or not np.isfinite(ti):
            continue
        # endpoints: alpha=1 -> a_moment, alpha=0 -> b_moment
        ea1 = mean([r['splits']['test']['endpoint']['a_moment'] for _, r in groups[(ds, H)]])
        ea0 = mean([r['splits']['test']['endpoint']['b_moment'] for _, r in groups[(ds, H)]])
        best_i, best_e = min(fi, ti), min(ea1, ea0)
        rows.append([ds, H, fmt(fi), fmt(ti), fmt(ea1), fmt(ea0), fmt(s['mse05']),
                     fmt(best_i), fmt(best_e), '%+.4f' % (best_e - s['mse05']),
                     '%+.4f' % (s['mse05'] - best_i), '%+.4f' % (ea1 - fi),
                     '%+.4f' % (ea0 - ti)])
    write('table_dilution', header, rows, 'Table B (TimeMixer): independent branches vs alpha=0.5 fusion',
          'fused/endpoints from the alpha=0.5 checkpoints; independent columns from '
          'alpha=1 (season) / alpha=0 (trend) training. within_gain = best endpoint - '
          'fusion (positive = fusion helps). fusion_vs_best_indep = fusion - best '
          'independent (negative = fusion beats independent).')
    return rows


def block_bootstrap(diff, block, n_boot=N_BOOT):
    n = len(diff); nb = int(math.ceil(n / block)); vals = np.empty(n_boot)
    for i in range(n_boot):
        st = RNG.integers(0, n, nb)
        idx = np.concatenate([(s + np.arange(block)) % n for s in st])[:n]
        vals[i] = diff[idx].mean()
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi), float(np.mean(vals <= 0))


def build_stats(groups):
    cons = []
    for (ds, H) in sorted(groups, key=lambda k: (DATASETS.index(k[0]), k[1])):
        for npz_path, rec in groups[(ds, H)]:
            z = np.load(npz_path)
            alphas = z['test_alphas']
            wa, wb, wab = z['test_win_a'], z['test_win_b'], z['test_win_ab']
            m = {a: a ** 2 * wa + (1 - a) ** 2 * wb + 2 * a * (1 - a) * wab
                 for a in alphas}
            means = {a: float(m[a].mean()) for a in alphas}
            e = 0.0 if means[0.0] <= means[1.0] else 1.0
            gain = m[e] - m[0.5]
            orc = min(alphas, key=lambda a: means[a])
            g, lo, hi, p = block_bootstrap(gain, rec['config']['pred_len'])
            cons.append(dict(ds=ds, H=H, seed=rec['config']['seed'], e=e,
                             gain=g, lo=lo, hi=hi, p=p,
                             oracle=orc, gain_or=float((m[e] - m[orc]).mean()),
                             m05=means[0.5], rel=g / means[0.5]))
    header = ['dataset', 'H', 'seed', 'endpoint', 'gain@0.5', 'CI95', 'p',
              'oracle_alpha', 'gain@oracle', 'rel_gain%']
    rows = [[c['ds'], c['H'], c['seed'], fmt(c['e'], 1), '%+.6f' % c['gain'],
             '[%+.6f,%+.6f]' % (c['lo'], c['hi']), fmt(c['p'], 4),
             fmt(c['oracle'], 2), '%+.6f' % c['gain_or'], fmt(pct(c['rel']), 3)]
            for c in cons]
    write('stats_gain', header, rows, 'Paired gain statistics (test windows)',
          'gain@0.5 = MSE(best endpoint) - MSE(0.5), per-window block bootstrap '
          '(block=pred_len, 1000 reps); p one-sided for gain > 0.')
    h2 = ['dataset', 'n', 'mean_gain', 'mean_rel%', 'n_pos', 'wilcoxon_p', 'holm_p']
    ps = []
    for ds in DATASETS:
        g = np.asarray([c['gain'] for c in cons if c['ds'] == ds])
        if g.size < 5:
            continue
        try:
            p = float(wilcoxon(g, alternative='greater').pvalue)
        except ValueError:
            p = float('nan')
        ps.append((ds, g, p))
    # Holm
    order = np.argsort([p for _, _, p in ps]); m = len(ps); holm = np.empty(m); run = 0
    for rank, idx in enumerate(order):
        v = min(1.0, (m - rank) * ps[idx][2]); run = max(run, v); holm[idx] = run
    rows2 = []
    for (ds, g, p), ph in zip(ps, holm):
        rows2.append([ds, g.size, '%+.6f' % g.mean(),
                      fmt(pct(g.mean() / mean([c['m05'] for c in cons if c['ds'] == ds])), 3),
                      '%d/%d' % (int((g > 0).sum()), g.size), fmt(p, 4), fmt(ph, 4)])
    write('stats_dataset', h2, rows2, 'Dataset-level gain test (Wilcoxon, Holm)')


def build_shift(groups):
    header = ['dataset', 'H', 'alpha*_val', 'alpha*_test', 'delta', 'ident_val',
              'ident_test', 'OOB_val', 'OOB_test']
    rows = []
    for (ds, H) in sorted(groups, key=lambda k: (DATASETS.index(k[0]), k[1])):
        sv = config_stats(groups[(ds, H)], 'val'); st = config_stats(groups[(ds, H)], 'test')
        rows.append([ds, H, fmt(sv['astar']), fmt(st['astar']),
                     '%+.4f' % (st['astar'] - sv['astar']),
                     '%d/%d' % (sv['ident'], sv['n']), '%d/%d' % (st['ident'], st['n']),
                     fmt(sv['oob'], 3), fmt(st['oob'], 3)])
    write('valtest_shift', header, rows, 'Val->test alpha* shift and identification')


def build_per_seed(groups):
    header = ['dataset', 'H', 'seed', 'split', 'MSE@0', 'MSE@0.5', 'MSE@1',
              'alpha*', 'ident', 'OOB']
    rows = []
    for (ds, H) in sorted(groups, key=lambda k: (DATASETS.index(k[0]), k[1])):
        for _, r in groups[(ds, H)]:
            for sp in SPLITS:
                e = r['splits'][sp]['endpoint']
                rows.append([ds, H, r['config']['seed'], sp,
                             fmt(mse_at(r, sp, 0.0)), fmt(mse_at(r, sp, 0.5)),
                             fmt(mse_at(r, sp, 1.0)), fmt(e['alpha_star_moment']),
                             'Y' if e['identification_ok'] else 'N',
                             fmt(r['splits'][sp]['window_alpha_star']['out_of_bounds_fraction'], 3)])
    write('appendix_per_seed', header, rows, 'Per-config x seed appendix')


def build_ident(groups):
    rows = []
    for ds in DATASETS:
        for sp in SPLITS:
            ok = n = 0
            for (d, H) in groups:
                if d != ds:
                    continue
                for _, r in groups[(d, H)]:
                    n += 1; ok += bool(r['splits'][sp]['endpoint']['identification_ok'])
            rows.append([ds, sp, ok, n])
    write('ident_audit', ['dataset', 'split', 'pass', 'n'], rows,
          'Identification audit (24 configs x 3 seeds)')




# lazy globals for build_dataset
groups_by_ds = {}


def main():
    global groups_by_ds
    groups = load_sweep()
    single = load_single()
    groups_by_ds = collections.defaultdict(dict)
    for (ds, H) in groups:
        groups_by_ds[ds][H] = groups[(ds, H)]
    print('configs', len(groups), 'ckpts', sum(len(v) for v in groups.values()),
          'single', len(single))
    agg = build_main(groups)
    build_dataset(agg)
    build_dilution(groups, single)
    build_stats(groups)
    build_shift(groups)
    build_per_seed(groups)
    build_ident(groups)
    with open(os.path.join(OUT, 'analysis_summary.md'), 'w') as fh:
        fh.write('# TimeMixer analysis index\n\n')
        fh.write('Generated from 72 alpha=0.5 checkpoints (mode2) + 144 single-branch runs.\n\n')
        fh.write('| file | content |\n|---|---|\n')
        for fn, desc in [('table_main', 'per config (val/test)'),
                         ('table_dataset', 'dataset-level means'),
                         ('table_dilution', 'Table B independent vs fusion'),
                         ('stats_gain', 'paired block bootstrap per config'),
                         ('stats_dataset', 'Wilcoxon/Holm dataset-level'),
                         ('valtest_shift', 'alpha* val->test, ident/OOB'),
                         ('appendix_per_seed', 'per seed appendix'),
                         ('ident_audit', 'identification audit'),
                         ]:
            fh.write('| `%s.csv` / `.md` | %s |\n' % (fn, desc))
        fh.write('\n- alpha=1 season, alpha=0 trend; alpha=0.5 = 0.5(A+B)\n')
        fh.write('- VarU=Cov(e_season,e_trend); negative values = complementary regime\n')
    print('wrote', OUT)


if __name__ == '__main__':
    main()