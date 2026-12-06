#!/usr/bin/env python3
"""Figures for the TimeMixer mode2 analysis."""
import csv
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_timemixer as A  # noqa: E402

OUT = A.FIG
os.makedirs(OUT, exist_ok=True)
DS = A.DATASETS
LAB = A.LABEL
COL = plt.rcParams['axes.prop_cycle'].by_key()['color']


def save(fig, name):
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OUT, '%s.%s' % (name, ext)),
                    dpi=160 if ext == 'png' else None)
    plt.close(fig)
    print('wrote', name)


def curves(groups):
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2), sharex=True)
    for ax, ds in zip(axes.ravel(), DS):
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
                ax.plot(xs, np.mean(cs, axis=0), ls, color=COL[0], lw=1.8, label=split)
        ax.axvline(0.5, color='k', lw=.6, ls=':')
        ax.set_title(LAB.get(ds, ds), fontsize=10)
        ax.set_yscale('log'); ax.grid(alpha=.25); ax.legend(fontsize=7)
        ax.set_xlabel('alpha (1=season, 0=trend)')
        ax.set_ylabel('MSE(alpha)/MSE(0.5)')
    fig.suptitle('TimeMixer mode2: alpha=0.5, mean over 4 horizons x 3 seeds', fontsize=11)
    save(fig, 'fig_alpha_curves_timemixer')


def shift(groups):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]; dl = []
    for i, ds in enumerate(DS):
        v, t = [], []
        for k in [k for k in groups if k[0] == ds]:
            for _, r in groups[k]:
                v.append(r['splits']['val']['endpoint']['alpha_star_moment'])
                t.append(r['splits']['test']['endpoint']['alpha_star_moment'])
                dl.append(t[-1] - v[-1])
        ax.scatter(v, t, s=24, color=COL[i], alpha=.8, label=LAB.get(ds, ds))
    ax.plot([0.2, 0.8], [0.2, 0.8], 'k--', lw=.8)
    ax.set_xlabel('alpha* on val'); ax.set_ylabel('alpha* on test')
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=.25)
    ax.set_title('val vs test alpha* (72 runs)', fontsize=10)
    ax = axes[1]
    ax.hist(dl, bins=np.arange(-0.25, 0.26, 0.02), color='#4c72b0', edgecolor='k', lw=.4)
    ax.axvline(0, color='k', lw=.8); ax.grid(alpha=.25)
    ax.set_xlabel('alpha*_test - alpha*_val'); ax.set_ylabel('count')
    ax.set_title('shift (mean=%+.3f, mean|.|=%.3f)' % (np.mean(dl), np.mean(np.abs(dl))),
                 fontsize=10)
    save(fig, 'fig_valtest_shift_timemixer')


def dilution(groups, single):
    rows = []
    for ds in DS:
        fi, ti, e1, e0, fu = [], [], [], [], []
        for k in [k for k in groups if k[0] == ds]:
            s = A.config_stats(groups[k], 'test')
            seeds = [r['config']['seed'] for _, r in groups[k]]
            fi.append(np.nanmean([single.get((ds, k[1], sd, '1.0')) for sd in seeds]))
            ti.append(np.nanmean([single.get((ds, k[1], sd, '0.0')) for sd in seeds]))
            e1.append(np.mean([r['splits']['test']['endpoint']['a_moment'] for _, r in groups[k]]))
            e0.append(np.mean([r['splits']['test']['endpoint']['b_moment'] for _, r in groups[k]]))
            fu.append(s['mse05'])
        rows.append((ds, np.mean(fi), np.mean(ti), np.mean(fu), np.mean(e1), np.mean(e0)))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    x = np.arange(len(rows)); w = .26
    ax = axes[0]
    ax.bar(x - w, [r[1] for r in rows], w, label='independent season (a=1)')
    ax.bar(x, [r[2] for r in rows], w, label='independent trend (a=0)')
    ax.bar(x + w, [r[3] for r in rows], w, label='fusion (a=0.5)')
    ax.set_xticks(x); ax.set_xticklabels([LAB.get(r[0], r[0]) for r in rows])
    ax.set_ylabel('test MSE'); ax.legend(fontsize=8); ax.grid(axis='y', alpha=.25)
    ax.set_title('Independent branches vs joint fusion', fontsize=10)
    ax = axes[1]
    ax.bar(x - w / 2, [r[4] for r in rows], w, label='joint endpoint a=1 (season)')
    ax.bar(x + w / 2, [r[5] for r in rows], w, label='joint endpoint a=0 (trend)')
    ax.set_xticks(x); ax.set_xticklabels([LAB.get(r[0], r[0]) for r in rows])
    ax.set_ylabel('test MSE'); ax.legend(fontsize=8); ax.grid(axis='y', alpha=.25)
    ax.set_title('Forcing the joint alpha=0.5 model to one branch', fontsize=10)
    save(fig, 'fig_dilution_timemixer')


def main():
    groups = A.load_sweep(); single = A.load_single()
    curves(groups); shift(groups); dilution(groups, single)


if __name__ == '__main__':
    main()