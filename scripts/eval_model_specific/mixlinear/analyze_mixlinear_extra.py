#!/usr/bin/env python3
"""Extra MixLinear zero-cost analyses.

Adds the analyses that are applicable to MixLinear (no learnable alpha, no
conference ablation in this repo):

  native_vs_half   official-alpha checkpoints: MSE(native) vs MSE(0.5)
  per_seed         per-config x seed appendix (MSE@0/.5/1, alpha*, ident)
  ident_audit      identification failures for the alpha=0.5 checkpoints
  fusion_vs_indep  paired Wilcoxon: fusion vs the two independent branches
  cka_magnitudes   linear CKA between the time/freq branch outputs + magnitudes
  dataset_features dataset statistics vs alpha* / Var(U)/MSE / gain (n=6)

Read-only. Outputs under logs/analysis_mixlinear/ (+ figures).
"""

import collections
import csv
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_mixlinear as am  # noqa: E402

REPO = am.REPO
OUT = am.OUT
FIG = os.path.join(REPO, 'logs', 'figures_mixlinear')
PARSED = os.path.join(REPO, 'logs', 'alpha_sweep_mixlinear')
PY = sys.executable
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

DATASETS = am.DATASETS


def f(x, d=6):
    return am.fmt(x, d)


def write(basename, header, rows, title, note=''):
    am.write_csv_md(basename, header, rows, title, note)


# ---------------------------------------------------------------------------
def native_vs_half(groups):
    header = ['dataset', 'H', 'native_alpha', 'mse@native', 'mse@0.5',
              'delta(0.5-native)', 'rel%', 'mse@0.5(group1 weights)']
    rows, agg = [], collections.defaultdict(list)
    for (ds, H, a0) in sorted(groups, key=lambda k: (DATASETS.index(k[0]), k[1], k[2])):
        if abs(a0 - 0.5) < 1e-9:
            continue
        m_nat = am.mean([am.mse_law(r, 'test', a0) for _, r in groups[(ds, H, a0)]])
        m_half = am.mean([am.mse_at(r, 'test', 0.5) for _, r in groups[(ds, H, a0)]])
        g1 = groups.get((ds, H, 0.5))
        m_g1 = am.mean([am.mse_at(r, 'test', 0.5) for _, r in g1]) if g1 else float('nan')
        d = m_half - m_nat
        rows.append([ds, H, f(a0, 2), f(m_nat), f(m_half), '%+.6f' % d,
                     f(100 * d / m_nat, 3), f(m_g1)])
        agg[ds].append((m_nat, m_half, m_g1))
    write('native_vs_half', header, rows,
          'Official-alpha checkpoints evaluated at native alpha vs alpha=0.5',
          'Zero-training diagnostic on the same weights: how much MSE changes '
          'if the native-alpha model is re-fused at 0.5. The last column is the '
          'separately trained balanced alpha=0.5 checkpoint for reference.')
    return agg


def per_seed(groups):
    header = ['dataset', 'H', 'atrain', 'seed', 'split', 'mse_a0', 'mse_a05',
              'mse_a1', 'alpha_star', 'ident', 'OOB']
    rows = []
    for (ds, H, a0) in sorted(groups, key=lambda k: (DATASETS.index(k[0]), k[1], k[2])):
        for _, r in groups[(ds, H, a0)]:
            for split in ('val', 'test'):
                e = r['splits'][split]['endpoint']
                rows.append([ds, H, f(a0, 2), r['config']['seed'], split,
                             f(am.mse_at(r, split, 0.0)), f(am.mse_at(r, split, 0.5)),
                             f(am.mse_at(r, split, 1.0)), f(e['alpha_star_moment'], 4),
                             'Y' if e['identification_ok'] else 'N',
                             f(r['splits'][split]['window_alpha_star']['out_of_bounds_fraction'], 3)])
    write('appendix_per_seed', header, rows,
          'Per-config x seed appendix (all 48 configs)',
          'MSE at alpha=0/0.5/1 from the inference sweep; alpha* and '
          'identification are computed on the endpoint errors.')


def ident_audit(groups):
    rows, fails = [], []
    total = collections.Counter()
    for split in ('val', 'test'):
        n = ok = 0
        for (ds, H, a0) in sorted(groups, key=lambda k: (DATASETS.index(k[0]), k[1], k[2])):
            if abs(a0 - 0.5) > 1e-9:
                continue
            for _, r in groups[(ds, H, a0)]:
                e = r['splits'][split]['endpoint']
                n += 1
                ok += bool(e['identification_ok'])
                if not e['identification_ok']:
                    fails.append([ds, H, r['config']['seed'], split,
                                  '%.4f' % e['cov_err_ab'],
                                  '%.4f' % min(e['var_err_a'], e['var_err_b'])])
        total[split] = (ok, n)
    for ds in DATASETS:
        for split in ('val', 'test'):
            ns = [r for r in groups if r[0] == ds and abs(r[2] - 0.5) < 1e-9]
            n = ok = 0
            for k in ns:
                for _, r in groups[k]:
                    e = r['splits'][split]['endpoint']
                    n += 1
                    ok += bool(e['identification_ok'])
            rows.append([ds, split, ok, n])
    header = ['dataset', 'split', 'pass', 'n']
    write('ident_audit', header, rows,
          'Identification audit (Group 1, 24 configs x 3 seeds)',
          'Criterion Cov(e_time,e_freq) <= min(Var(e_time), Var(e_freq)). '
          'Overall: val %d/%d, test %d/%d.' % (
              total['val'][0], total['val'][1],
              total['test'][0], total['test'][1]))
    if fails:
        with open(os.path.join(OUT, 'ident_failures.csv'), 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['dataset', 'H', 'seed', 'split', 'cov', 'min_var'])
            w.writerows(fails)


def fusion_vs_indep(groups, indep):
    # pair (H, seed): fusion alpha=0.5 vs each independent branch
    pairs = collections.defaultdict(list)
    for (ds, H, a0) in groups:
        if abs(a0 - 0.5) > 1e-9:
            continue
        for _, r in groups[(ds, H, a0)]:
            seed = r['config']['seed']
            fus = am.mse_at(r, 'test', 0.5)
            fi = indep.get((ds, H, 0.0), {}).get(seed)
            ti = indep.get((ds, H, 1.0), {}).get(seed)
            if fi is None or ti is None:
                continue
            pairs[ds].append((H, seed, fus, fi, ti))
    header = ['dataset', 'n_pairs', 'fusion', 'freq_indep', 'time_indep',
              'fus-freq', 'p_fus_vs_freq', 'fus-time', 'p_fus_vs_time',
              'fus-best', 'n_fus_better_best', 'p_fus_vs_best']
    rows = []
    for ds in DATASETS:
        ps = pairs[ds]
        if not ps:
            continue
        fu = np.array([p[2] for p in ps])
        fi = np.array([p[3] for p in ps])
        ti = np.array([p[4] for p in ps])
        best = np.minimum(fi, ti)
        d_f, d_t, d_b = fu - fi, fu - ti, fu - best

        def pw(d):
            try:
                return float(wilcoxon(d).pvalue)
            except ValueError:
                return float('nan')
        rows.append([ds, len(ps), f(fu.mean()), f(fi.mean()), f(ti.mean()),
                     '%+.6f' % d_f.mean(), f(pw(d_f), 4),
                     '%+.6f' % d_t.mean(), f(pw(d_t), 4),
                     '%+.6f' % d_b.mean(), '%d/%d' % (int((d_b < 0).sum()), len(ps)),
                     f(pw(d_b), 4)])
    write('fusion_vs_indep', header, rows,
          'Paired test: joint fusion (alpha=0.5) vs independent single branches',
          'Pairs are (horizon, seed), 12 per dataset; two-sided Wilcoxon. '
          'Negative fus-* means fusion has lower MSE. Note: choosing the best '
          'independent branch per pair is an oracle selection.')


# ---------------------------------------------------------------------------
def linear_cka(X, Y):
    X = X - X.mean(0, keepdims=True)
    Y = Y - Y.mean(0, keepdims=True)
    xy = np.linalg.norm(X.T @ Y) ** 2
    xx = np.linalg.norm(X.T @ X)
    yy = np.linalg.norm(Y.T @ Y)
    return float(xy / (xx * yy)) if xx > 0 and yy > 0 else float('nan')


def branch_outputs(model, x):
    b = x.shape[0]
    seq_mean = x.mean(dim=1, keepdim=True)
    x = (x - seq_mean).permute(0, 2, 1)
    x = model.conv1d(x.reshape(-1, 1, model.seq_len)).reshape(-1, model.enc_in,
                                                              model.seq_len) + x
    x = x.reshape(b, model.enc_in, -1, model.period_len).permute(0, 1, 3, 2)
    x_o = torch.nn.functional.pad(
        x, (0, model.sqrt_seg_num_x ** 2 - x.shape[-1], 0, 0, 0, 0))
    x_o = x_o.reshape(b, model.enc_in, model.period_len,
                      model.sqrt_seg_num_x, model.sqrt_seg_num_x)
    x_o = model.TLinear1(x_o).permute(0, 1, 2, 4, 3)
    x_t = model.TLinear2(x_o).permute(0, 1, 2, 4, 3)
    x_t = (x_t.reshape(b, model.enc_in, model.period_len, -1)
           .permute(0, 1, 3, 2).reshape(b, model.enc_in, -1).permute(0, 2, 1))
    x_fft = torch.fft.fft(x, dim=3)[:, :, :, :model.lpf]
    x_fft = model.FLinear1(x_fft)
    x_fft = model.FLinear2(x_fft).reshape(b, model.enc_in, model.period_len, -1)
    x_rfft = torch.fft.ifft(x_fft, dim=3).float()
    x_f = (x_rfft.permute(0, 1, 3, 2).reshape(b, model.enc_in, -1)
           .permute(0, 2, 1))
    return (x_t[:, :model.pred_len], x_f[:, :model.pred_len], seq_mean)


def cka_magnitudes(groups):
    import argparse
    spec = importlib.util.spec_from_file_location(
        'ev', os.path.join(HERE, 'eval_alpha_sweep_mixlinear.py'))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    cli = argparse.Namespace(root_path=os.path.join(REPO, 'dataset/'),
                             batch_size=256, num_workers=2, use_gpu=1, gpu=0)
    rows, mags = [], collections.defaultdict(list)
    for (ds, H, a0) in sorted(groups, key=lambda k: (DATASETS.index(k[0]), k[1], k[2])):
        if abs(a0 - 0.5) > 1e-9:
            continue
        npz_path, rec = groups[(ds, H, a0)][0]  # seed 2025
        if rec['config']['seed'] != 2025:
            npz_path, rec = next((p, r) for p, r in groups[(ds, H, a0)]
                                 if r['config']['seed'] == 2025)
        tag = os.path.basename(npz_path)[:-4]
        d = ev.parse_ckpt_name(tag)
        args = ev.build_run_args(d, cli)
        model = ev.Model(args).float().to(device)
        state = torch.load(os.path.join(REPO, 'checkpoints', tag, 'checkpoint.pth'),
                           map_location=device)
        model.load_state_dict(state)
        model.eval()
        loader = ev.make_loader(args, 'test')
        Xs, Ys = [], []
        with torch.no_grad():
            for bi, batch in enumerate(loader):
                if bi >= 4:
                    break
                x = batch[0].float().to(device)
                xt, xf, _ = branch_outputs(model, x)
                Xs.append(xt.reshape(-1, xt.shape[-1]).cpu().numpy())
                Ys.append(xf.reshape(-1, xf.shape[-1]).cpu().numpy())
        X = np.concatenate(Xs)
        Y = np.concatenate(Ys)
        if X.shape[0] > 2048:
            idx = np.linspace(0, X.shape[0] - 1, 2048).astype(int)
            X, Y = X[idx], Y[idx]
        cka = linear_cka(X, Y)
        mt, mf = float(np.abs(X).mean()), float(np.abs(Y).mean())
        params = sum(p.numel() for p in model.parameters())
        rows.append([ds, H, cka, mt, mf, mf / mt if mt else float('nan'), params])
        mags['cka'].append(cka)
        mags['ratio'].append(mf / mt if mt else np.nan)
        del model
        torch.cuda.empty_cache()
    write('cka_magnitudes', ['dataset', 'H', 'linear_CKA', '|time branch|mean',
                             '|freq branch|mean', 'mag_ratio(f/t)', 'params'],
          [[r[0], r[1], f(r[2], 4), f(r[3], 4), f(r[4], 4), f(r[5], 3), r[6]]
           for r in rows],
          'Branch CKA and output magnitudes (alpha=0.5, seed 2025)',
          'Linear CKA between the time-branch and freq-branch outputs before '
          'fusion, flattened over batch*horizon positions and channels '
          '(<=2048 positions). Low CKA = branches carry complementary '
          'representations, consistent with negative error covariance.')
    # simple figure
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.8))
    dsets = [r[0] for r in rows]
    ax.bar(range(len(rows)), [r[2] for r in rows], color='#4c72b0')
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(['%s-%d' % (r[0], r[1]) for r in rows],
                       rotation=60, fontsize=7)
    ax.set_ylabel('linear CKA(time, freq)')
    ax.set_title('Branch representation similarity (alpha=0.5, seed 2025)',
                 fontsize=10)
    ax.grid(axis='y', alpha=.25)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG, 'fig_branch_cka.%s' % ext),
                    dpi=160 if ext == 'png' else None)
    plt.close(fig)
    print('wrote', os.path.join(FIG, 'fig_branch_cka.{pdf,png}'))


# ---------------------------------------------------------------------------
PERIOD = {'ETTh1': 24, 'ETTh2': 24, 'ETTm1': 96, 'ETTm2': 96,
          'weather': 144, 'Electricity': 24}
MAX_CH = 64


def load_series(ds):
    path = os.path.join(REPO, 'dataset',
                        {'Electricity': 'electricity.csv', 'weather': 'weather.csv'}.get(
                            ds, ds + '.csv'))
    df = pd.read_csv(path)
    cols = [c for c in df.columns if c.lower() != 'date']
    arr = df[cols].apply(pd.to_numeric, errors='coerce').values
    arr = pd.DataFrame(arr).ffill().bfill().values
    return arr[:int(arr.shape[0] * 0.7)]


def spectral_entropy(x):
    x = x - x.mean()
    if np.allclose(x, 0):
        return 0.0
    p = np.abs(np.fft.rfft(x)) ** 2
    p = p[1:]
    p = p / (p.sum() + 1e-12)
    ent = -(p * np.log(p + 1e-12)).sum()
    return float(ent / np.log(len(p))) if len(p) > 1 else 0.0


def seasonality_strength(x, period):
    s = pd.Series(x)
    trend = s.rolling(period, center=True, min_periods=period // 2).mean()
    detr = (s - trend).dropna().values
    if len(detr) < period * 2:
        return 0.0
    phase = np.arange(len(detr)) % period
    pattern = np.array([detr[phase == i].mean() for i in range(period)])
    resid = detr - pattern[phase]
    v = np.var(detr)
    return float(max(0.0, 1.0 - np.var(resid) / v)) if v > 0 else 0.0


def nonstationarity(x):
    h = len(x) // 2
    sd = x.std()
    return float(abs(x[h:].mean() - x[:h].mean()) / sd) if sd > 0 else 0.0


def channel_corr(x):
    if x.shape[1] < 2:
        return 0.0
    c = np.corrcoef(x.T)
    iu = np.triu_indices_from(c, k=1)
    return float(np.nanmean(np.abs(c[iu])))


def dataset_features(dsagg):
    rows = []
    for ds in DATASETS:
        arr = load_series(ds)
        n_ch = arr.shape[1]
        idx = np.linspace(0, n_ch - 1, min(n_ch, MAX_CH)).astype(int)
        sub = arr[:, idx]
        ss = dsagg[ds]
        rows.append(dict(
            dataset=ds, n_channels=n_ch, n_timesteps=arr.shape[0],
            period=PERIOD[ds],
            spectral_entropy=float(np.mean([spectral_entropy(sub[:, j])
                                            for j in range(sub.shape[1])])),
            seasonality=float(np.mean([seasonality_strength(sub[:, j], PERIOD[ds])
                                       for j in range(sub.shape[1])])),
            nonstationarity=float(np.mean([nonstationarity(sub[:, j])
                                           for j in range(sub.shape[1])])),
            channel_corr=channel_corr(sub),
            alpha_star=float(np.mean([s['alpha_star'] for s in ss])),
            varu_mse=float(np.mean([s['vu_ratio'] for s in ss])),
            rel_gain=float(np.mean([s['rel_gain'] for s in ss]))))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'dataset_features.csv'), index=False)
    feats = ['n_channels', 'spectral_entropy', 'seasonality',
             'nonstationarity', 'channel_corr']
    targets = ['alpha_star', 'varu_mse', 'rel_gain']
    lines = ['# Dataset features vs alpha* / Var(U)/MSE / gain', '',
             'Exploratory (n=6 datasets); Spearman rho with two-sided p.', '',
             '| feature | ' + ' | '.join(targets) + ' |',
             '|---|' + '---|' * len(targets)]
    for ftr in feats:
        cells = []
        for t in targets:
            rho, p = spearmanr(df[ftr], df[t])
            cells.append('%+.3f (p=%.3f)' % (rho, p))
        lines.append('| %s | %s |' % (ftr, ' | '.join(cells)))
    lines += ['', '| dataset | channels | entropy | seasonality | nonstat | '
              'chan_corr | alpha* | VarU/MSE | rel_gain% |',
              '|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        lines.append('| %s | %d | %.3f | %.3f | %.3f | %.3f | %.4f | %.1f%% | %.3f%% |'
                     % (r['dataset'], r['n_channels'], r['spectral_entropy'],
                        r['seasonality'], r['nonstationarity'], r['channel_corr'],
                        r['alpha_star'], 100 * r['varu_mse'], 100 * r['rel_gain']))
    with open(os.path.join(OUT, 'dataset_features.md'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('wrote', os.path.join(OUT, 'dataset_features.md'))


def main():
    groups = am.load_sweep()
    results = am.load_result()
    indep = am.indep_table(results)
    native_vs_half(groups)
    per_seed(groups)
    ident_audit(groups)
    fusion_vs_indep(groups, indep)
    cka_magnitudes(groups)
    dsagg = collections.defaultdict(list)
    for (ds, H, a0) in groups:
        if abs(a0 - 0.5) < 1e-9:
            dsagg[ds].append(am.config_stats(groups[(ds, H, a0)], 'test', a0))
    dataset_features(dsagg)
    print('done ->', OUT)


if __name__ == '__main__':
    main()