#!/usr/bin/env python3
"""Full downstream analysis for the MixLinear alpha experiments.

Reads (read-only):
  logs/alpha_sweep_mixlinear/*.json|.npz   inference-time alpha sweeps (144 ckpt)
  result.txt                                training/test metrics (single branches)
  result.txt                                training/test metrics (single branches)

Writes under logs/analysis_mixlinear/:
  table_main.csv / .md             Group-1 (balanced alpha=0.5) quantitative table
  table_dataset.csv / .md          Group-1 dataset-level means
  table_official.csv / .md         Group-2 (native alpha) descriptive table
  table_dilution.csv / .md         independent branches vs joint fusion (Table B)
  stats_gain.csv / .md             paired block-bootstrap + Wilcoxon/Holm
  valtest_shift.csv / .md          val->test alpha* shift and identification
    analysis_summary.md              index + key numbers

Alpha convention: alpha=1 -> TIME branch (TLinear), alpha=0 -> FREQ branch
(FLinear).  MixLinear fuses at the output, so the error law and
prediction-linearity checks are exact identities (residual ~1e-7).
"""

import collections
import csv
import glob
import json
import math
import os

import numpy as np
from scipy.stats import wilcoxon

REPO = os.environ.get(
    'MODEL_REPO',
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SWEEP = os.path.join(REPO, 'logs', 'alpha_sweep_mixlinear')
RESULT = os.path.join(REPO, 'result.txt')
OUT = os.path.join(REPO, 'logs', 'analysis_mixlinear')
DATASETS = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'weather', 'Electricity']
DS_LABEL = {'Electricity': 'ECL', 'weather': 'Weather'}
SPLITS = ('val', 'test')
N_BOOT = 2000
RNG = np.random.default_rng(20261128)

os.makedirs(OUT, exist_ok=True)


# ----------------------------------------------------------------------------
# loaders
# ----------------------------------------------------------------------------
def load_sweep():
    groups = collections.defaultdict(list)
    for fn in sorted(glob.glob(os.path.join(SWEEP, '*.json'))):
        with open(fn) as fh:
            r = json.load(fh)
        cfg = r['config']
        ds = cfg['model_id'].split('_')[0]
        key = (ds, int(cfg['pred_len']), round(float(cfg['alpha0']), 4))
        groups[key].append((fn[:-5] + '.npz', r))
    for k in groups:
        groups[k].sort(key=lambda t: t[1]['config']['seed'])
    return groups


def parse_setting(name):
    """'ETTh1_720_96_MixLinear_ETTh1_ftM_sl720_pl96_test_1.0_1_0_seed2025'"""
    parts = name.split('_')
    if 'MixLinear' not in parts:
        return None
    idx = parts.index('MixLinear')
    rest = parts[idx + 1:]
    try:
        return dict(dataset=parts[0], pred_len=int(rest[3][2:]),
                    alpha=round(float(rest[5]), 4),
                    seed=int(rest[8][4:]))
    except (IndexError, ValueError):
        return None


def load_result():
    """name -> (mse, mae); later duplicate overwrites earlier."""
    rows = {}
    with open(RESULT) as fh:
        lines = [ln.strip() for ln in fh]
    for i in range(1, len(lines)):
        if not lines[i].startswith('mse:'):
            continue
        name = lines[i - 1]
        if not name:
            continue
        vals = {}
        for tok in lines[i].split(','):
            tok = tok.strip()
            if ':' in tok:
                k, v = tok.split(':', 1)
                vals[k] = float(v)
        if 'mse' in vals:
            rows[name] = vals
    return rows


def indep_table(results):
    """(dataset, H, alpha) -> {seed: mse} for single-branch runs."""
    out = collections.defaultdict(dict)
    for name, vals in results.items():
        p = parse_setting(name)
        if not p or p['alpha'] not in (0.0, 1.0):
            continue
        out[(p['dataset'], p['pred_len'], p['alpha'])][p['seed']] = vals['mse']
    return out


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def mean(xs):
    xs = np.asarray([x for x in xs if x is not None and np.isfinite(x)], float)
    return float(xs.mean()) if xs.size else float('nan')


def std(xs):
    xs = np.asarray([x for x in xs if x is not None and np.isfinite(x)], float)
    return float(xs.std(ddof=0)) if xs.size else float('nan')


def pct(x):
    return float('nan') if x is None or not np.isfinite(x) else 100.0 * x


def fmt(x, d=4):
    if x is None:
        return 'nan'
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    return ('{:.%df}' % d).format(x) if np.isfinite(x) else 'nan'


def mse_at(rec, split, alpha):
    for row in rec['splits'][split]['per_alpha']:
        if abs(row['alpha'] - alpha) < 1e-9:
            return row['mse']
    return float('nan')


def mse_law(rec, split, alpha):
    """Exact MSE at any alpha from the endpoint moment terms (works off-grid)."""
    e = rec['splits'][split]['endpoint']
    return (e['a_moment'] * alpha ** 2
            + e['b_moment'] * (1 - alpha) ** 2
            + 2 * e['c_moment'] * alpha * (1 - alpha))


def config_stats(recs, split, alpha0):
    """Aggregate one (dataset, H, alpha0) group over seeds."""
    ep = [r['splits'][split]['endpoint'] for _, r in recs]
    mse = {a: mean([mse_at(r, split, a) for _, r in recs])
           for a in sorted({row['alpha'] for row in recs[0][1]['splits'][split]['per_alpha']})}
    ms_at_train = mean([mse_law(r, split, alpha0) for _, r in recs])
    astars = [e['alpha_star_moment'] for e in ep]
    astar = mean(astars)
    # alpha* is off-grid: evaluate MSE at it via the exact error law.
    rel = []
    for (_, r), astar in zip(recs, astars):
        epp = r['splits'][split]['endpoint']
        m_star = (epp['a_moment'] * astar ** 2
                  + epp['b_moment'] * (1 - astar) ** 2
                  + 2 * epp['c_moment'] * astar * (1 - astar))
        m_train = mse_law(r, split, alpha0)
        rel.append((m_train - m_star) / m_train)
    vu_ratio = [e['var_shared_u'] / mse_law(r, split, alpha0)
                for (_, r), e in zip(recs, ep)]
    cis = [r['splits'][split]['bootstrap']['alpha_star_moment_ci95'] for _, r in recs]
    best_alpha = mean([r['splits'][split]['per_alpha'][
        int(np.argmin([row['mse'] for row in r['splits'][split]['per_alpha']]))]['alpha']
        for _, r in recs])
    law = [r['splits'][split]['error_law'] for _, r in recs]
    pl = [r['splits'][split]['prediction_linearity'] for _, r in recs]
    oob = [r['splits'][split]['window_alpha_star']['out_of_bounds_fraction'] for _, r in recs]
    return dict(
        n=len(recs),
        mse_a0=mse.get(0.0), mse_a05=mse.get(0.5), mse_a1=mse.get(1.0),
        mse_at_train=ms_at_train, best_alpha=best_alpha,
        alpha_star=astar, alpha_star_cov=mean([e['alpha_star_covariance'] for e in ep]),
        alpha_star_sd=std(astars),
        ci_lo=mean([c[0] for c in cis]), ci_hi=mean([c[1] for c in cis]),
        ident=sum(bool(e['identification_ok']) for e in ep),
        oob=mean(oob),
        vu=mean([e['var_shared_u'] for e in ep]),
        vf=mean([e['var_specific_a'] for e in ep]),   # time-specific
        vg=mean([e['var_specific_b'] for e in ep]),   # freq-specific
        vu_ratio=mean(vu_ratio),
        rel_gain=mean(rel),
        law_res=mean([x['law_max_abs_residual'] for x in law]),
        r2=mean([x['quad_fit_r2'] for x in law]),
        pred_gap=mean([x['max_gap_relmax'] for x in pl]),
    )


def block_bootstrap_diff(diff, block, n_boot=N_BOOT):
    """CI/p for mean(diff); circular block bootstrap over windows."""
    n = len(diff)
    nblocks = int(math.ceil(n / block))
    vals = np.empty(n_boot)
    for i in range(n_boot):
        starts = RNG.integers(0, n, size=nblocks)
        idx = np.concatenate([(s + np.arange(block)) % n for s in starts])[:n]
        vals[i] = diff[idx].mean()
    lo, hi = np.percentile(vals, [2.5, 97.5])
    p_one = float(np.mean(vals <= 0.0))   # H1: gain > 0
    return float(diff.mean()), float(lo), float(hi), p_one


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    out = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running = max(running, val)
        out[idx] = running
    return out


def write_csv_md(basename, header, rows, md_title, md_note=''):
    with open(os.path.join(OUT, basename + '.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    with open(os.path.join(OUT, basename + '.md'), 'w') as fh:
        fh.write('# %s\n\n' % md_title)
        if md_note:
            fh.write(md_note.strip() + '\n\n')
        fh.write('| ' + ' | '.join(header) + ' |\n')
        fh.write('|' + '---|' * len(header) + '\n')
        for r in rows:
            fh.write('| ' + ' | '.join(str(x) for x in r) + ' |\n')


# ----------------------------------------------------------------------------
# tables
# ----------------------------------------------------------------------------
def build_main(groups):
    header = ['dataset', 'H', 'atrain', 'split', 'n', 'mse_a0', 'mse_a05',
              'mse_a1', 'best_alpha', 'alpha_star', 'alpha_star_sd', 'CI95',
              'alpha_star_cov', 'ident', 'OOB', 'VarU', 'VarU/MSE',
              'V_time', 'V_freq', 'rel_gain%', 'law_res', 'R2', 'pred_gap']
    rows, dsagg = [], collections.defaultdict(list)
    for (ds, H, a0) in sorted(groups, key=lambda k: (DATASETS.index(k[0]), k[1], k[2])):
        if abs(a0 - 0.5) > 1e-9:
            continue
        for split in SPLITS:
            s = config_stats(groups[(ds, H, a0)], split, a0)
            rows.append([ds, H, fmt(a0, 2), split, s['n'],
                         fmt(s['mse_a0'], 6), fmt(s['mse_a05'], 6), fmt(s['mse_a1'], 6),
                         fmt(s['best_alpha'], 2), fmt(s['alpha_star'], 4),
                         fmt(s['alpha_star_sd'], 4),
                         '[%s, %s]' % (fmt(s['ci_lo'], 4), fmt(s['ci_hi'], 4)),
                         fmt(s['alpha_star_cov'], 4), '%d/%d' % (s['ident'], s['n']),
                         fmt(s['oob'], 3), fmt(s['vu'], 5), fmt(pct(s['vu_ratio']), 2),
                         fmt(s['vf'], 5), fmt(s['vg'], 5), fmt(pct(s['rel_gain']), 3),
                         '%.1e' % s['law_res'], fmt(s['r2'], 6),
                         '%.1e' % s['pred_gap']])
            if split == 'test':
                dsagg[ds].append(s)
    write_csv_md('table_main', header, rows,
                 'Group 1 (balanced alpha=0.5): per config, seeds aggregated',
                 'alpha=1 is the TIME branch, alpha=0 the FREQ branch. '
                 'VarU=Cov(e_time,e_freq); VarU/MSE uses the alpha=0.5 MSE. '
                 'rel_gain% is the within-model gain from moving to alpha*.')

    header2 = ['dataset', 'n_cfg', 'n_seeds', 'mse_a0', 'mse_a05', 'mse_a1',
               'alpha_star', 'alpha_star_val', 'd_alpha*', 'VarU/MSE',
               'rel_gain%', 'ident', 'OOB', 'pred_gap']
    rows2 = []
    for ds in DATASETS:
        ss = dsagg[ds]
        if not ss:
            continue
        vals = []
        for split in SPLITS:
            vals.append(mean([config_stats(groups[(ds, H, 0.5)], split, 0.5)['alpha_star']
                              for H in sorted({k[1] for k in groups if k[0] == ds and abs(k[2] - 0.5) < 1e-9})]))
        rows2.append([ds, len(ss), sum(s['n'] for s in ss),
                      fmt(mean([s['mse_a0'] for s in ss]), 6),
                      fmt(mean([s['mse_a05'] for s in ss]), 6),
                      fmt(mean([s['mse_a1'] for s in ss]), 6),
                      fmt(mean([s['alpha_star'] for s in ss]), 4),
                      fmt(vals[0], 4),
                      fmt(mean([abs(config_stats(groups[(ds, H, 0.5)], 'test', 0.5)['alpha_star']
                                   - config_stats(groups[(ds, H, 0.5)], 'val', 0.5)['alpha_star'])
                                for H in sorted({k[1] for k in groups
                                                 if k[0] == ds and abs(k[2] - 0.5) < 1e-9})]), 4),
                      fmt(pct(mean([s['vu_ratio'] for s in ss])), 2),
                      fmt(pct(mean([s['rel_gain'] for s in ss])), 3),
                      '%d/%d' % (sum(s['ident'] for s in ss), sum(s['n'] for s in ss)),
                      fmt(mean([s['oob'] for s in ss]), 3),
                      '%.1e' % mean([s['pred_gap'] for s in ss])])
    write_csv_md('table_dataset', header2, rows2,
                 'Group 1 dataset-level means (4 horizons x 3 seeds)',
                 'd_alpha* = mean |alpha*_test - alpha*_val| over horizons.')
    return dsagg


def build_official(groups):
    header = ['dataset', 'H', 'atrain', 'split', 'n', 'mse@atrain',
              'best_alpha', 'alpha_star', 'rel_gain%', 'law_res', 'R2',
              'pred_gap']
    rows = []
    for (ds, H, a0) in sorted(groups, key=lambda k: (DATASETS.index(k[0]), k[1], k[2])):
        if abs(a0 - 0.5) < 1e-9:
            continue
        for split in ('test',):
            s = config_stats(groups[(ds, H, a0)], split, a0)
            rows.append([ds, H, fmt(a0, 2), split, s['n'],
                         fmt(s['mse_at_train'], 6), fmt(s['best_alpha'], 2),
                         fmt(s['alpha_star'], 4), fmt(pct(s['rel_gain']), 3),
                         '%.1e' % s['law_res'], fmt(s['r2'], 6),
                         '%.1e' % s['pred_gap']])
    write_csv_md('table_official', header, rows,
                 'Group 2 (native official alpha): descriptive only',
                 'No three-way decomposition / bootstrap / dilution reported '
                 'for Group 2 (per analysis plan).')
    return rows


def build_dilution(groups, indep):
    header = ['dataset', 'H', 'freq(indep)', 'time(indep)', 'endpoint_a0',
              'endpoint_a1', 'fusion_a05', 'best_indep', 'best_endpoint',
              'within_gain', 'fusion_vs_best_indep', 'dil_freq', 'dil_time']
    rows, dsrows = [], collections.defaultdict(list)
    for (ds, H, a0) in sorted(groups, key=lambda k: (DATASETS.index(k[0]), k[1], k[2])):
        if abs(a0 - 0.5) > 1e-9:
            continue
        s = config_stats(groups[(ds, H, a0)], 'test', a0)
        fi = mean(list(indep.get((ds, H, 0.0), {}).values()))
        ti = mean(list(indep.get((ds, H, 1.0), {}).values()))
        if not np.isfinite(fi) or not np.isfinite(ti):
            continue
        best_i = min(fi, ti)
        best_e = min(s['mse_a0'], s['mse_a1'])
        row = dict(fi=fi, ti=ti, ea0=s['mse_a0'], ea1=s['mse_a1'],
                   fus=s['mse_a05'], best_i=best_i, best_e=best_e,
                   within=best_e - s['mse_a05'], vs_indep=s['mse_a05'] - best_i,
                   dil_f=s['mse_a0'] - fi, dil_t=s['mse_a1'] - ti)
        dsrows[ds].append(row)
        rows.append([ds, H, fmt(fi, 6), fmt(ti, 6), fmt(s['mse_a0'], 6),
                     fmt(s['mse_a1'], 6), fmt(s['mse_a05'], 6),
                     fmt(best_i, 6), fmt(best_e, 6),
                     '%+.4f' % row['within'], '%+.4f' % row['vs_indep'],
                     '%+.4f' % row['dil_f'], '%+.4f' % row['dil_t']])
    write_csv_md('table_dilution', header, rows,
                 'Table B (MixLinear): independent branches vs alpha=0.5 fusion',
                 '4-horizon x 3-seed means. fused/endpoints from the alpha=0.5 '
                 'checkpoints (inference-time alpha); independent columns from '
                 'alpha=1/0 training. within_gain = best endpoint - fusion '
                 '(positive = fusion helps). fusion_vs_best_indep = fusion - '
                 'best independent (negative = fusion beats independent). '
                 'dil_* = endpoint - matching independent (positive = joint '
                 'training diluted that branch).')
    return dsrows


def build_stats(groups, dsagg):
    cons = []
    for (ds, H, a0) in sorted(groups, key=lambda k: (DATASETS.index(k[0]), k[1], k[2])):
        if abs(a0 - 0.5) > 1e-9:
            continue
        for npz_path, rec in groups[(ds, H, a0)]:
            z = np.load(npz_path)
            alphas = z['test_alphas']
            names = ['test_win_mse_%.2f' % a for a in alphas]
            if not all(k in z for k in names):
                continue
            m = {a: z['test_win_mse_%.2f' % a].astype(np.float64)
                 for a in alphas}
            means = {a: float(m[a].mean()) for a in alphas}
            e = 0.0 if means[0.0] <= means[1.0] else 1.0
            gain05 = m[e] - m[0.5]
            orc = min(alphas, key=lambda a: means[a])
            gain_or = m[e] - m[orc]
            g_m, lo, hi, p = block_bootstrap_diff(gain05, rec['config']['pred_len'])
            go_m = float(gain_or.mean())
            cons.append(dict(ds=ds, H=H, seed=rec['config']['seed'], e=e,
                             gain=g_m, lo=lo, hi=hi, p=p, gain_or=go_m,
                             oracle=orc, mse05=means[0.5], rel=g_m / means[0.5]))
    header = ['dataset', 'H', 'seed', 'endpoint', 'gain@0.5', 'CI95',
              'p(one-sided)', 'oracle_alpha', 'gain@oracle', 'rel_gain%']
    rows = []
    for c in cons:
        rows.append([c['ds'], c['H'], c['seed'], fmt(c['e'], 1),
                     '%+.6f' % c['gain'],
                     '[%+.6f, %+.6f]' % (c['lo'], c['hi']), fmt(c['p'], 4),
                     fmt(c['oracle'], 2), '%+.6f' % c['gain_or'],
                     fmt(pct(c['rel']), 3)])
    write_csv_md('stats_gain', header, rows,
                 'Paired gain statistics (Group 1, test windows)',
                 'gain@0.5 = MSE(best endpoint) - MSE(0.5), per-window paired '
                 'block bootstrap (block=pred_len, 2000 reps). p is one-sided '
                 'for gain > 0. gain@oracle compares with the best grid alpha.')

    # dataset-level Wilcoxon over 12 seed-level gains
    header2 = ['dataset', 'n', 'mean_gain', 'mean_rel%', 'n_pos',
               'wilcoxon_p', 'holm_p']
    rows2, ps = [], []
    for ds in DATASETS:
        g = np.asarray([c['gain'] for c in cons if c['ds'] == ds])
        if g.size < 5:
            continue
        try:
            p = float(wilcoxon(g, alternative='greater').pvalue)
        except ValueError:
            p = float('nan')
        ps.append((ds, g, p))
    pv = holm(np.asarray([p for _, _, p in ps], float))
    for (ds, g, p), ph in zip(ps, pv):
        rows2.append([ds, g.size, '%+.6f' % g.mean(),
                      fmt(pct(g.mean() / mean([c['mse05'] for c in cons if c['ds'] == ds])), 3),
                      '%d/%d' % (int((g > 0).sum()), g.size),
                      fmt(p, 4), fmt(ph, 4)])
    write_csv_md('stats_dataset', header2, rows2,
                 'Dataset-level gain test (Wilcoxon signed-rank, Holm)',
                 '12 seed-level gains per dataset (4 horizons x 3 seeds), '
                 'one-sided H1: gain > 0; Holm across 6 datasets.')
    return cons


def build_shift(groups):
    header = ['dataset', 'H', 'alpha_star_val', 'alpha_star_test', 'delta',
              'ident_val', 'ident_test', 'OOB_val', 'OOB_test']
    rows, by_ds = [], collections.defaultdict(list)
    for (ds, H, a0) in sorted(groups, key=lambda k: (DATASETS.index(k[0]), k[1], k[2])):
        if abs(a0 - 0.5) > 1e-9:
            continue
        sv = config_stats(groups[(ds, H, a0)], 'val', a0)
        st = config_stats(groups[(ds, H, a0)], 'test', a0)
        d = st['alpha_star'] - sv['alpha_star']
        rows.append([ds, H, fmt(sv['alpha_star'], 4), fmt(st['alpha_star'], 4),
                     '%+.4f' % d, '%d/%d' % (sv['ident'], sv['n']),
                     '%d/%d' % (st['ident'], st['n']),
                     fmt(sv['oob'], 3), fmt(st['oob'], 3)])
        by_ds[ds].append(d)
    write_csv_md('valtest_shift', header, rows,
                 'Val->test alpha* shift and identification (Group 1)',
                 'Validation is used for early stopping, so val is diagnostic '
                 'only; main conclusions use test.')
    return by_ds


def main():
    groups = load_sweep()
    results = load_result()
    indep = indep_table(results)
    n_cfg = len(groups)
    n_seed = sum(len(v) for v in groups.values())
    print('loaded %d configs / %d checkpoints' % (n_cfg, n_seed))
    missing = []
    for ds in DATASETS:
        for H in (96, 192, 336, 720):
            for a in (0.0, 1.0):
                if len(indep.get((ds, H, a), {})) != 3:
                    missing.append((ds, H, a, len(indep.get((ds, H, a), {}))))
    if missing:
        print('WARNING incomplete independent branches:', missing)

    dsagg = build_main(groups)
    build_official(groups)
    build_dilution(groups, indep)
    build_stats(groups, dsagg)
    build_shift(groups)

    # index
    with open(os.path.join(OUT, 'analysis_summary.md'), 'w') as fh:
        fh.write('# MixLinear analysis index\n\n')
        fh.write('Generated by `scripts/analyze_mixlinear.py` from %d configs / '
                 '%d checkpoints and the single-branch `result.txt` rows.\n\n'
                 % (n_cfg, n_seed))
        fh.write('| file | content |\n|---|---|\n')
        for fn, desc in [
            ('table_main', 'Group 1 per-config quantitative table (val/test)'),
            ('table_dataset', 'Group 1 dataset-level means'),
            ('table_official', 'Group 2 native-alpha descriptive table'),
            ('table_dilution', 'Table B: independent vs fused, dilution'),
            ('stats_gain', 'Paired block-bootstrap gain per config'),
            ('stats_dataset', 'Wilcoxon/Holm dataset-level gain tests'),
            ('valtest_shift', 'alpha* val->test shift, identification, OOB'),
        ]:
            fh.write('| `%s.csv` / `%s.md` | %s |\n' % (fn, fn, desc))
        fh.write('\nKey reminders\n------------\n')
        fh.write('- alpha=1 is the TIME branch; alpha=0 the FREQ branch '
                 '.\n')
        fh.write('- MixLinear fuses at the output, so the error law and '
                 'prediction-linearity gaps are exact identities '
                 '(residual ~1e-7, R^2=1).\n')
        fh.write('- Group 1 (alpha=0.5) carries all quantitative conclusions; '
                 'Group 2 (native alpha) is descriptive only.\n')
        fh.write('- Val is used for early stopping; test is the primary split.\n')
    print('wrote', OUT)


if __name__ == '__main__':
    main()