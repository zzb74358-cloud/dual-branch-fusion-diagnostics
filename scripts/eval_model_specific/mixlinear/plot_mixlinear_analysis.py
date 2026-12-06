#!/usr/bin/env python3
"""Figures for the MixLinear alpha analysis (read-only).

Outputs under logs/figures_mixlinear/:
  fig_alpha_curves_main.{pdf,png}       alpha curves, Group 1 (alpha=0.5), val/test
  fig_alpha_curves_official.{pdf,png}   alpha curves, Group 2 (native alpha), test
  fig_valtest_shift.{pdf,png}           alpha* val vs test scatter + delta histogram
  fig_varu_cross_arch.{pdf,png}         Var(U)/MSE: MixLinear
  fig_dilution.{pdf,png}                independent branches vs fusion vs endpoints
"""

import collections
import csv
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_mixlinear as am  # noqa: E402

OUT = os.path.join(am.REPO, 'logs', 'figures_mixlinear')
os.makedirs(OUT, exist_ok=True)

DATASETS = am.DATASETS
LABEL = {'Electricity': 'ECL', 'weather': 'Weather'}
COLORS = plt.rcParams['axes.prop_cycle'].by_key()['color']


def mse_at(rec, split, alpha):
    for row in rec['splits'][split]['per_alpha']:
        if abs(row['alpha'] - alpha) < 1e-9:
            return row['mse']
    return np.nan


def normalized_curve(rec, split, ref):
    alphas = [row['alpha'] for row in rec['splits'][split]['per_alpha']]
    denom = am.mse_law(rec, split, ref)  # exact; ref may be off the grid
    return np.asarray(alphas), np.asarray(
        [mse_at(rec, split, a) / denom for a in alphas])


def save(fig, name):
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OUT, '%s.%s' % (name, ext)),
                    dpi=160 if ext == 'png' else None)
    plt.close(fig)
    print('wrote', os.path.join(OUT, name + '.{pdf,png}'))


def plot_main_curves(groups):
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2), sharex=True)
    for ax, ds in zip(axes.ravel(), DATASETS):
        keys = [k for k in groups if k[0] == ds and abs(k[2] - 0.5) < 1e-9]
        for split, ls in (('test', '-'), ('val', '--')):
            curves = []
            for k in keys:
                for _, rec in groups[k]:
                    x, y = normalized_curve(rec, split, 0.5)
                    curves.append(y)
            if curves:
                ax.plot(x, np.mean(curves, axis=0), ls, color=COLORS[0],
                        lw=1.8, label='%s (n=%d)' % (split, sum(
                            len(groups[k]) for k in keys)))
        ax.axvline(0.5, color='k', lw=.6, ls=':')
        ax.set_title(LABEL.get(ds, ds), fontsize=10)
        ax.set_xlabel('alpha (1=time, 0=freq)')
        ax.set_ylabel('MSE(alpha) / MSE(0.5)')
        ax.set_yscale('log')
        ax.grid(alpha=.25)
        ax.legend(fontsize=7)
    fig.suptitle('Group 1: balanced alpha=0.5 checkpoints, '
                 'mean over 4 horizons x 3 seeds', fontsize=11)
    save(fig, 'fig_alpha_curves_main')


def plot_official_curves(groups):
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2), sharex=True)
    for ax, ds in zip(axes.ravel(), DATASETS):
        native = sorted({k[2] for k in groups
                         if k[0] == ds and abs(k[2] - 0.5) > 1e-9})
        for i, a0 in enumerate(native):
            keys = [k for k in groups if k[0] == ds and abs(k[2] - a0) < 1e-9]
            curves = []
            for k in keys:
                for _, rec in groups[k]:
                    x, y = normalized_curve(rec, 'test', a0)
                    curves.append(y)
            ax.plot(x, np.mean(curves, axis=0), color=COLORS[i], lw=1.8,
                    label='train alpha=%.2f' % a0)
            ax.axvline(a0, color=COLORS[i], lw=.7, ls=':')
        ax.set_title(LABEL.get(ds, ds), fontsize=10)
        ax.set_xlabel('alpha (1=time, 0=freq)')
        ax.set_ylabel('MSE(alpha) / MSE(alpha_train)')
        ax.set_yscale('log')
        ax.grid(alpha=.25)
        ax.legend(fontsize=7)
    fig.suptitle('Group 2: native official alpha (descriptive), '
                 'test, mean over 4 horizons x 3 seeds', fontsize=11)
    save(fig, 'fig_alpha_curves_official')


def plot_shift(groups):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]
    deltas = []
    for i, ds in enumerate(DATASETS):
        keys = [k for k in groups if k[0] == ds and abs(k[2] - 0.5) < 1e-9]
        v, t = [], []
        for k in keys:
            for _, rec in groups[k]:
                v.append(rec['splits']['val']['endpoint']['alpha_star_moment'])
                t.append(rec['splits']['test']['endpoint']['alpha_star_moment'])
                deltas.append(t[-1] - v[-1])
        ax.scatter(v, t, s=26, color=COLORS[i], alpha=.8,
                   label=LABEL.get(ds, ds))
    ax.plot([0, 1], [0, 1], 'k--', lw=.8)
    ax.set_xlim(0.3, 0.75)
    ax.set_ylim(0.3, 0.75)
    ax.set_xlabel('alpha* on val')
    ax.set_ylabel('alpha* on test')
    ax.set_title('Group 1: val vs test alpha* (36 runs)', fontsize=10)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=.25)

    ax = axes[1]
    ax.hist(deltas, bins=np.arange(-0.2, 0.21, 0.02), color='#4c72b0',
            edgecolor='k', lw=.4)
    ax.axvline(0, color='k', lw=.8)
    ax.set_xlabel('alpha*_test - alpha*_val')
    ax.set_ylabel('count')
    ax.set_title('shift distribution (mean=%+.3f, mean|.|=%.3f)'
                 % (np.mean(deltas), np.mean(np.abs(deltas))), fontsize=10)
    ax.grid(alpha=.25)
    save(fig, 'fig_valtest_shift')


def plot_varu_cross_arch(dsagg):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(DATASETS))
    mix = [100 * np.mean([s['vu_ratio'] for s in dsagg.get(ds, [])])
           for ds in DATASETS]
    bars = ax.bar(x, mix, .55, color='#4c72b0', label='MixLinear (group 1)')
    for b in bars:
        h = b.get_height()
        ax.annotate('%.0f%%' % h, (b.get_x() + b.get_width() / 2, h),
                    textcoords='offset points', xytext=(0, 2),
                    ha='center', fontsize=7)
    ax.axhline(0, color='k', lw=.8)
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL.get(d, d) for d in DATASETS])
    ax.set_ylabel('Var(U) / MSE (%)')
    ax.set_title('Shared-error fraction (negative = complementary branch errors)',
                 fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=.25)
    save(fig, 'fig_varu_cross_arch')


def plot_dilution(groups, indep):
    rows = []
    for ds in DATASETS:
        keys = [k for k in groups if k[0] == ds and abs(k[2] - 0.5) < 1e-9]
        fi, ti, e0, e1, fus = [], [], [], [], []
        for k in keys:
            s = am.config_stats(groups[k], 'test', 0.5)
            fi.append(np.nanmean(list(indep.get((ds, k[1], 0.0), {}).values())))
            ti.append(np.nanmean(list(indep.get((ds, k[1], 1.0), {}).values())))
            e0.append(s['mse_a0'])
            e1.append(s['mse_a1'])
            fus.append(s['mse_a05'])
        rows.append((ds, np.mean(fi), np.mean(ti), np.mean(fus),
                     np.mean(e0), np.mean(e1)))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    x = np.arange(len(DATASETS))
    w = .26
    ax = axes[0]
    ax.bar(x - w, [r[1] for r in rows], w, label='independent freq (a=0)')
    ax.bar(x, [r[2] for r in rows], w, label='independent time (a=1)')
    ax.bar(x + w, [r[3] for r in rows], w, label='fusion (a=0.5)')
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL.get(r[0], r[0]) for r in rows])
    ax.set_ylabel('test MSE')
    ax.set_title('Independent single branches vs joint fusion', fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=.25)

    ax = axes[1]
    ax.bar(x - w / 2, [r[4] for r in rows], w, label='joint endpoint a=0 (freq)')
    ax.bar(x + w / 2, [r[5] for r in rows], w, label='joint endpoint a=1 (time)')
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL.get(r[0], r[0]) for r in rows])
    ax.set_ylabel('test MSE')
    ax.set_title('Forcing the joint alpha=0.5 model to one branch '
                 '(branch-level dilution)', fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=.25)
    save(fig, 'fig_dilution')


def main():
    groups = am.load_sweep()
    results = am.load_result()
    indep = am.indep_table(results)
    dsagg = collections.defaultdict(list)
    for (ds, H, a0) in groups:
        if abs(a0 - 0.5) < 1e-9:
            dsagg[ds].append(am.config_stats(groups[(ds, H, a0)], 'test', a0))
    plot_main_curves(groups)
    plot_official_curves(groups)
    plot_shift(groups)
    plot_varu_cross_arch(dsagg)
    plot_dilution(groups, indep)


if __name__ == '__main__':
    main()