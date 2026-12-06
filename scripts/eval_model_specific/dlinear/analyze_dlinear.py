#!/usr/bin/env python3
"""Full DLinear analysis (analogous to MixLinear/TimeMixer pipelines).

Reads from the LTSF-Linear working directory:
  logs/dlinear_alpha_sweep_v2/*.json|.npz   (test+val, per-window)
  results/single_branch_summary.csv         (partial: 138/144 when run)
Writes:
  logs/analysis_dlinear/  tables
  logs/figures_dlinear/   figures

Alpha convention: alpha=1 season, alpha=0 trend; alpha=0.5 = sum.
"""
import argparse
import collections
import csv
import glob
import json
import math
import os

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.environ.get('MODEL_REPO', os.getcwd())
SWEEP = os.path.join(ROOT, 'logs', 'dlinear_alpha_sweep_v2')
OUT = os.path.join(ROOT, 'logs', 'analysis_dlinear')
FIG = os.path.join(ROOT, 'logs', 'figures_dlinear')
SINGLE = os.path.join(ROOT, 'results', 'single_branch_summary.csv')
DATASETS = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'weather', 'electricity']
LABEL = {'electricity': 'ECL'}
SPLITS = ('val', 'test')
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
        groups[(r['dataset'], r['pred_len'])].append((fn[:-5] + '.npz', r))
    for k in groups:
        groups[k].sort(key=lambda t: t[1]['seed'])
    return groups


def load_single():
    out = {}
    if not os.path.isfile(SINGLE):
        return out
    for r in csv.DictReader(open(SINGLE)):
        if r.get('status') != 'ok':
            continue
        try:
            out[(r['dataset'], int(r['pred_len']), int(r['seed']), r['alpha'])] = float(r['mse'])
        except (ValueError, KeyError):
            pass
    return out


def mse_at(rec, split, alpha):
    for row in rec['splits'][split]['per_alpha']:
        if abs(row['alpha'] - alpha) < 1e-9:
            return row['mse']
    return float('nan')


def law(rec, split, alpha):
    e = rec['splits'][split]
    a, b, c = e['a_moment'], e['b_moment'], e['c_moment']
    return a * alpha ** 2 + b * (1 - alpha) ** 2 + 2 * c * alpha * (1 - alpha)


def window_arrays(npz_path, split):
    z = np.load(npz_path)
    return z[split + '_win_a'], z[split + '_win_b'], z[split + '_win_ab'], z[split + '_alphas']


def astar_window(wa, wb, wab):
    den = wa + wb - 2 * wab
    with np.errstate(divide='ignore', invalid='ignore'):
        a = (wb - wab) / den
    valid = den > 1e-15
    return a, valid


def bootstrap_astar(wa, wb, wab, n=300):
    nw = len(wa)
    vals = []
    for _ in range(n):
        idx = RNG.integers(0, nw, nw)
        A, B, C = wa[idx].mean(), wb[idx].mean(), wab[idx].mean()
        den = A + B - 2 * C
        if den > 1e-15:
            vals.append((B - C) / den)
    if not vals:
        return [float('nan'), float('nan')]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def config_stats(recs, split):
    ep = [r['splits'][split] for _, r in recs]
    m05 = mean([mse_at(r, split, 0.5) for _, r in recs])
    ast = mean([e['alpha_star'] for e in ep])
    asts = [e['alpha_star'] for e in ep]
    rel = []
    for (_, r), e in zip(recs, ep):
        rel.append((m05 - law(r, split, e['alpha_star'])) / m05 if m05 > 0 else float('nan'))
    vu_ratio = [e['cov'] / mse_at(r, split, 0.5) for (_, r), e in zip(recs, ep)]
    ci_lo, ci_hi = [], []
    oob = []
    for npz, r in recs:
        wa, wb, wab, _ = window_arrays(npz, split)
        a, valid = astar_window(wa, wb, wab)
        if valid.any():
            oob.append(float(np.mean((a[valid] < 0) | (a[valid] > 1))))
        lo, hi = bootstrap_astar(wa, wb, wab)
        ci_lo.append(lo); ci_hi.append(hi)
    ident_strict = sum(1 for e in ep if e['ident_ok'])
    ident_cov = sum(1 for e in ep if e['cov'] <= min(e['var_a'], e['var_b']) + 1e-12)
    return dict(n=len(recs), mse05=m05, astar=ast, astar_sd=std(asts),
                ci_lo=mean(ci_lo), ci_hi=mean(ci_hi),
                astar_cov=mean([e['alpha_star_cov'] for e in ep]),
                ident_strict=ident_strict, ident_cov=ident_cov,
                oob=mean(oob), vu=mean([e['cov'] for e in ep]),
                vf=mean([e['var_spec_a'] for e in ep]),
                vg=mean([e['var_spec_b'] for e in ep]),
                vu_ratio=mean(vu_ratio), rel=mean(rel),
                law_res=mean([e['quad_max_resid'] for e in ep]),
                r2=mean([e['quad_r2'] for e in ep]))


def build_main(groups):
    header = ['dataset', 'H', 'split', 'n', 'alpha*', 'alpha*_sd', 'CI95',
              'alpha*_cov', 'ident_strict', 'ident_cov', 'OOB', 'VarU',
              'VarU/MSE', 'V_season', 'V_trend', 'MSE@0.5', 'rel_gain%',
              'law_res', 'R2']
    rows = []
    for (ds, H) in sorted(groups, key=lambda k: (DATASETS.index(k[0]), k[1])):
        for split in SPLITS:
            s = config_stats(groups[(ds, H)], split)
            rows.append([ds, H, split, s['n'], fmt(s['astar']), fmt(s['astar_sd']),
                         '[%s,%s]' % (fmt(s['ci_lo']), fmt(s['ci_hi'])),
                         fmt(s['astar_cov']), '%d/%d' % (s['ident_strict'], s['n']),
                         '%d/%d' % (s['ident_cov'], s['n']), fmt(s['oob'], 3),
                         fmt(s['vu'], 5), fmt(pct(s['vu_ratio']), 2),
                         fmt(s['vf'], 5), fmt(s['vg'], 5), fmt(s['mse05']),
                         fmt(pct(s['rel']), 3), '%.1e' % s['law_res'], fmt(s['r2'], 6)])
    write('table_main', header, rows, 'DLinear: per config (seeds aggregated)',
          'alpha=1 season, alpha=0 trend; alpha=0.5 = sum. ident_strict: 0<=Cov<=min(Var); '
          'ident_cov: Cov<=min(Var) (trivially true for negative Cov).')
    # dataset-level
    agg = collections.defaultdict(list)
    for (ds, H) in groups:
        agg[ds].append(config_stats(groups[(ds, H)], 'test'))
    header2 = ['dataset', 'n_cfg', 'n_seeds', 'alpha*', 'alpha*_val', 'd_alpha*',
               'VarU/MSE', 'rel_gain%', 'ident_strict', 'ident_cov', 'MSE@0.5']
    rows2 = []
    for ds in DATASETS:
        ss = agg[ds]
        val = mean([config_stats(groups[(ds, H)], 'val')['astar'] for H in
                    sorted({k[1] for k in groups if k[0] == ds})])
        d = mean([abs(config_stats(groups[(ds, H)], 'test')['astar']
                      - config_stats(groups[(ds, H)], 'val')['astar']) for H in
                  sorted({k[1] for k in groups if k[0] == ds})])
        rows2.append([ds, len(ss), sum(s['n'] for s in ss),
                      fmt(mean([s['astar'] for s in ss])), fmt(val), fmt(d),
                      fmt(pct(mean([s['vu_ratio'] for s in ss])), 2),
                      fmt(pct(mean([s['rel'] for s in ss])), 3),
                      '%d/%d' % (sum(s['ident_strict'] for s in ss), sum(s['n'] for s in ss)),
                      '%d/%d' % (sum(s['ident_cov'] for s in ss), sum(s['n'] for s in ss)),
                      fmt(mean([s['mse05'] for s in ss]))])
    write('table_dataset', header2, rows2, 'DLinear dataset-level means (4 horizons x 3 seeds)')
    return agg


def build_dilution(groups, single):
    header = ['dataset', 'H', 'season(indep)', 'trend(indep)', 'endpoint_a1',
              'endpoint_a0', 'fusion_a05', 'best_indep', 'best_endpoint',
              'within_gain', 'fusion_vs_best_indep', 'dil_season', 'dil_trend',
              'n_indep_season', 'n_indep_trend']
    rows = []
    for (ds, H) in sorted(groups, key=lambda k: (DATASETS.index(k[0]), k[1])):
        s = config_stats(groups[(ds, H)], 'test')
        seasons = [single.get((ds, H, r['seed'], '1.0')) for _, r in groups[(ds, H)]]
        trends = [single.get((ds, H, r['seed'], '0.0')) for _, r in groups[(ds, H)]]
        fi, ti = mean(seasons), mean(trends)
        nf, nt = sum(x is not None for x in seasons), sum(x is not None for x in trends)
        ea1 = mean([r['splits']['test']['a_moment'] for _, r in groups[(ds, H)]])
        ea0 = mean([r['splits']['test']['b_moment'] for _, r in groups[(ds, H)]])
        best_i = min(fi, ti) if np.isfinite(fi) and np.isfinite(ti) else float('nan')
        best_e = min(ea1, ea0)
        rows.append([ds, H, fmt(fi), fmt(ti), fmt(ea1), fmt(ea0), fmt(s['mse05']),
                     fmt(best_i), fmt(best_e), '%+.4f' % (best_e - s['mse05']),
                     ('%+.4f' % (s['mse05'] - best_i)) if np.isfinite(best_i) else 'nan',
                     ('%+.4f' % (ea1 - fi)) if np.isfinite(fi) else 'nan',
                     ('%+.4f' % (ea0 - ti)) if np.isfinite(ti) else 'nan', nf, nt])
    write('table_dilution', header, rows,
          'Table B (DLinear): independent branches vs alpha=0.5 fusion',
          'alpha=1 season / alpha=0 trend. Independent columns are partial when the '
          'single-branch training was still running (n_indep < 3).')


def block_bootstrap(diff, block, n_boot=500):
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
        for npz, rec in groups[(ds, H)]:
            wa, wb, wab, alphas = window_arrays(npz, 'test')
            m = {a: a ** 2 * wa + (1 - a) ** 2 * wb + 2 * a * (1 - a) * wab for a in alphas}
            means = {a: float(m[a].mean()) for a in alphas}
            e = 0.0 if means[0.0] <= means[1.0] else 1.0
            gain = m[e] - m[0.5]
            orc = min(alphas, key=lambda a: means[a])
            g, lo, hi, p = block_bootstrap(gain, rec['pred_len'])
            cons.append(dict(ds=ds, H=H, seed=rec['seed'], e=e, gain=g, lo=lo, hi=hi,
                             p=p, oracle=orc, gain_or=float((m[e] - m[orc]).mean()),
                             m05=means[0.5], rel=g / means[0.5]))
    header = ['dataset', 'H', 'seed', 'endpoint', 'gain@0.5', 'CI95', 'p',
              'oracle_alpha', 'gain@oracle', 'rel_gain%']
    rows = [[c['ds'], c['H'], c['seed'], fmt(c['e'], 1), '%+.6f' % c['gain'],
             '[%+.6f,%+.6f]' % (c['lo'], c['hi']), fmt(c['p'], 4),
             fmt(c['oracle'], 2), '%+.6f' % c['gain_or'], fmt(pct(c['rel']), 3)] for c in cons]
    write('stats_gain', header, rows, 'Paired gain statistics (test windows)',
          'gain@0.5 = MSE(best endpoint) - MSE(0.5), block bootstrap (block=pred_len).')
    h2 = ['dataset', 'n', 'mean_gain', 'mean_rel%', 'n_pos', 'wilcoxon_p', 'holm_p']
    ps = []
    for ds in DATASETS:
        g = np.asarray([c['gain'] for c in cons if c['ds'] == ds])
        try:
            p = float(wilcoxon(g, alternative='greater').pvalue)
        except ValueError:
            p = float('nan')
        ps.append((ds, g, p))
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
    header = ['dataset', 'H', 'alpha*_val', 'alpha*_test', 'delta',
              'ident_strict_val', 'ident_strict_test', 'ident_cov_val',
              'ident_cov_test', 'OOB_val', 'OOB_test']
    rows = []
    for (ds, H) in sorted(groups, key=lambda k: (DATASETS.index(k[0]), k[1])):
        sv = config_stats(groups[(ds, H)], 'val'); st = config_stats(groups[(ds, H)], 'test')
        rows.append([ds, H, fmt(sv['astar']), fmt(st['astar']),
                     '%+.4f' % (st['astar'] - sv['astar']),
                     '%d/%d' % (sv['ident_strict'], sv['n']),
                     '%d/%d' % (st['ident_strict'], st['n']),
                     '%d/%d' % (sv['ident_cov'], sv['n']),
                     '%d/%d' % (st['ident_cov'], st['n']),
                     fmt(sv['oob'], 3), fmt(st['oob'], 3)])
    write('valtest_shift', header, rows, 'Val->test alpha* shift and identification')


def build_per_seed(groups):
    header = ['dataset', 'H', 'seed', 'split', 'MSE@0', 'MSE@0.5', 'MSE@1',
              'alpha*', 'ident_strict', 'ident_cov', 'OOB']
    rows = []
    for (ds, H) in sorted(groups, key=lambda k: (DATASETS.index(k[0]), k[1])):
        for npz, r in groups[(ds, H)]:
            for sp in SPLITS:
                e = r['splits'][sp]
                wa, wb, wab, _ = window_arrays(npz, sp)
                aw, valid = astar_window(wa, wb, wab)
                oob = float(np.mean((aw[valid] < 0) | (aw[valid] > 1))) if valid.any() else float('nan')
                rows.append([ds, H, r['seed'], sp,
                             fmt(mse_at(r, sp, 0.0)), fmt(mse_at(r, sp, 0.5)),
                             fmt(mse_at(r, sp, 1.0)), fmt(e['alpha_star']),
                             'Y' if e['ident_ok'] else 'N',
                             'Y' if (e['cov'] <= min(e['var_a'], e['var_b']) + 1e-12) else 'N',
                             fmt(oob, 3)])
    write('appendix_per_seed', header, rows, 'Per-config x seed appendix')


def build_ident(groups):
    rows = []
    for ds in DATASETS:
        for sp in SPLITS:
            n = strict = covok = 0
            for (d, H) in groups:
                if d != ds:
                    continue
                for _, r in groups[(d, H)]:
                    e = r['splits'][sp]; n += 1
                    strict += bool(e['ident_ok'])
                    covok += bool(e['cov'] <= min(e['var_a'], e['var_b']) + 1e-12)
            rows.append([ds, sp, strict, covok, n])
    write('ident_audit', ['dataset', 'split', 'strict_0<=Cov<=min', 'Cov<=min', 'n'], rows,
          'Identification audit (24 configs x 3 seeds)',
          'strict is the nonnegative shared-error criterion; Cov<=min is trivially true for Cov<0.')


def plot_all(groups, single):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ds_list = DATASETS
    # alpha curves
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2), sharex=True)
    for ax, ds in zip(axes.ravel(), ds_list):
        keys = [k for k in groups if k[0] == ds]
        for split, ls in (('test', '-'), ('val', '--')):
            cs = []
            for k in keys:
                for _, r in groups[k]:
                    per = r['splits'][split]['per_alpha']
                    ref = next(x['mse'] for x in per if abs(x['alpha'] - 0.5) < 1e-9)
                    cs.append([x['mse'] / ref for x in per])
            if cs:
                xs = [x['alpha'] for x in groups[keys[0]][0][1]['splits'][split]['per_alpha']]
                ax.plot(xs, np.mean(cs, axis=0), ls, lw=1.8, label=split)
        ax.axvline(0.5, color='k', lw=.6, ls=':')
        ax.set_title(LABEL.get(ds, ds)); ax.set_yscale('log'); ax.grid(alpha=.25); ax.legend(fontsize=7)
        ax.set_xlabel('alpha (1=season, 0=trend)'); ax.set_ylabel('MSE(alpha)/MSE(0.5)')
    fig.suptitle('DLinear: alpha=0.5, mean over 4 horizons x 3 seeds', fontsize=11)
    fig.tight_layout()
    for ext in ('pdf', 'png'): fig.savefig(os.path.join(FIG, 'fig_alpha_curves_dlinear.' + ext), dpi=160 if ext == 'png' else None)
    plt.close(fig)
    # valtest shift
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]; dl = []
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    for i, ds in enumerate(ds_list):
        v, t = [], []
        for k in [k for k in groups if k[0] == ds]:
            for _, r in groups[k]:
                v.append(r['splits']['val']['alpha_star']); t.append(r['splits']['test']['alpha_star'])
                dl.append(t[-1] - v[-1])
        ax.scatter(v, t, s=24, color=colors[i], alpha=.8, label=LABEL.get(ds, ds))
    ax.plot([0, 1], [0, 1], 'k--', lw=.8); ax.set_xlabel('alpha*_val'); ax.set_ylabel('alpha*_test')
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=.25); ax.set_title('val vs test alpha*')
    ax = axes[1]; ax.hist(dl, bins=np.arange(-0.4, 0.41, 0.04), edgecolor='k', lw=.4)
    ax.axvline(0, color='k', lw=.8); ax.grid(alpha=.25); ax.set_xlabel('alpha*_test - alpha*_val')
    ax.set_title('shift mean=%+.3f, mean|.|=%.3f' % (np.mean(dl), np.mean(np.abs(dl))))
    fig.tight_layout()
    for ext in ('pdf', 'png'): fig.savefig(os.path.join(FIG, 'fig_valtest_shift_dlinear.' + ext), dpi=160 if ext == 'png' else None)
    plt.close(fig)
    # dilution
    rows = []
    for ds in ds_list:
        fi, ti, e1, e0, fu = [], [], [], [], []
        for k in [k for k in groups if k[0] == ds]:
            s = config_stats(groups[k], 'test')
            seasons = [single.get((ds, k[1], r['seed'], '1.0')) for _, r in groups[k]]
            trends = [single.get((ds, k[1], r['seed'], '0.0')) for _, r in groups[k]]
            fi.append(mean(seasons)); ti.append(mean(trends))
            e1.append(mean([r['splits']['test']['a_moment'] for _, r in groups[k]]))
            e0.append(mean([r['splits']['test']['b_moment'] for _, r in groups[k]]))
            fu.append(s['mse05'])
        rows.append((ds, mean(fi), mean(ti), mean(fu), mean(e1), mean(e0)))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    x = np.arange(len(rows)); w = .26
    ax = axes[0]
    ax.bar(x - w, [r[1] for r in rows], w, label='independent season (a=1)')
    ax.bar(x, [r[2] for r in rows], w, label='independent trend (a=0)')
    ax.bar(x + w, [r[3] for r in rows], w, label='fusion (a=0.5)')
    ax.set_xticks(x); ax.set_xticklabels([LABEL.get(r[0], r[0]) for r in rows])
    ax.set_ylabel('test MSE'); ax.legend(fontsize=8); ax.grid(axis='y', alpha=.25)
    ax.set_title('Independent branches vs joint fusion')
    ax = axes[1]
    ax.bar(x - w / 2, [r[4] for r in rows], w, label='joint endpoint a=1 (season)')
    ax.bar(x + w / 2, [r[5] for r in rows], w, label='joint endpoint a=0 (trend)')
    ax.set_xticks(x); ax.set_xticklabels([LABEL.get(r[0], r[0]) for r in rows])
    ax.set_ylabel('test MSE'); ax.legend(fontsize=8); ax.grid(axis='y', alpha=.25)
    ax.set_title('Forcing the joint alpha=0.5 model to one branch')
    fig.tight_layout()
    for ext in ('pdf', 'png'): fig.savefig(os.path.join(FIG, 'fig_dilution_dlinear.' + ext), dpi=160 if ext == 'png' else None)
    plt.close(fig)
    # VarU
    fig, ax = plt.subplots(figsize=(8, 3.8))
    vals = [mean([r['splits']['test']['cov'] / mse_at(r, 'test', 0.5)
                  for _, r in groups[k] if k[0] == ds]) for ds in ds_list]
    ax.bar(range(len(ds_list)), [100 * v for v in vals], color='#4c72b0')
    ax.axhline(0, color='k', lw=.8); ax.set_xticks(range(len(ds_list)))
    ax.set_xticklabels([LABEL.get(d, d) for d in ds_list]); ax.set_ylabel('Var(U)/MSE (%)')
    ax.set_title('DLinear: complementary regime (negative VarU)', fontsize=10)
    ax.grid(axis='y', alpha=.25); fig.tight_layout()
    for ext in ('pdf', 'png'): fig.savefig(os.path.join(FIG, 'fig_varu_dlinear.' + ext), dpi=160 if ext == 'png' else None)
    plt.close(fig)


def main():
    groups = load_sweep(); single = load_single()
    print('configs', len(groups), 'ckpts', sum(len(v) for v in groups.values()), 'single', len(single))
    build_main(groups); build_dilution(groups, single); build_stats(groups)
    build_shift(groups); build_per_seed(groups); build_ident(groups)
    plot_all(groups, single)
    with open(os.path.join(OUT, 'analysis_summary.md'), 'w') as fh:
        fh.write('# DLinear analysis index\n\n')
        fh.write('Generated from logs/dlinear_alpha_sweep_v2 (72 ckpt, test+val+NPZ) '
                 'and results/single_branch_summary.csv (partial at build time).\n\n')
        fh.write('| file | content |\n|---|---|\n')
        for fn, desc in [('table_main', 'per config (val/test)'),
                         ('table_dataset', 'dataset-level means'),
                         ('table_dilution', 'Table B independent vs fusion'),
                         ('stats_gain', 'block bootstrap per config'),
                         ('stats_dataset', 'Wilcoxon/Holm'),
                         ('valtest_shift', 'alpha* val/test, ident/OOB'),
                         ('appendix_per_seed', 'per seed appendix'),
                         ('ident_audit', 'strict vs Cov<=min identification')]:
            fh.write('| `%s.csv` / `.md` | %s |\n' % (fn, desc))
    print('wrote', OUT, FIG)


if __name__ == '__main__':
    main()