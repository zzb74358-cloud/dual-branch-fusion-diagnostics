#!/usr/bin/env python3
"""Inference-only alpha sweep for LTSF-Linear DLinear checkpoints (READ-ONLY).

Does NOT modify models/DLinear.py or run_longExp.py. It reproduces DLinear's two
component outputs (seasonal / trend linear maps) and forms

    out(alpha) = alpha*A + (1-alpha)*B ,   A = 2*S , B = 2*T

so that alpha=0.5 reproduces the original DLinear sum S+T exactly. Because the
fusion is linear in alpha with fixed A,B, MSE(alpha) is exactly quadratic; we
report a,b,c, alpha*, R^2, linearity gap, and MSE(0.5) (a correctness check vs
the baseline's reported test MSE).

Usage:
  python scripts/eval_alpha_sweep_dlinear.py --ckpt_dir checkpoints/<...>
  python scripts/eval_alpha_sweep_dlinear.py --all --out_dir logs/dlinear_alpha_sweep
"""
import argparse
import glob
import json
import math
import os
import re
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
os.chdir(REPO)

from data_provider.data_factory import data_provider  # noqa: E402
from models.DLinear import Model  # noqa: E402

CFG = {
    'ETTh1': dict(root='./dataset/ETT-small', data='ETTh1', path='ETTh1.csv', enc=7),
    'ETTh2': dict(root='./dataset/ETT-small', data='ETTh2', path='ETTh2.csv', enc=7),
    'ETTm1': dict(root='./dataset/ETT-small', data='ETTm1', path='ETTm1.csv', enc=7),
    'ETTm2': dict(root='./dataset/ETT-small', data='ETTm2', path='ETTm2.csv', enc=7),
    'weather': dict(root='./dataset/weather', data='custom', path='weather.csv', enc=21),
    'electricity': dict(root='./dataset/electricity', data='custom', path='electricity.csv', enc=321),
}


def parse_dir(path):
    name = os.path.basename(os.path.normpath(path))
    left = name.split('_DLinear_')[0]
    prefix = left.split('_')[0]
    seq = int(re.search(r'_sl(\d+)_', name).group(1))
    pl = int(re.search(r'_pl(\d+)_', name).group(1))
    seed = int(re.search(r'_seed(\d+)_', name).group(1)) if re.search(r'_seed(\d+)_', name) else -1
    return prefix, seq, pl, seed


def build_args(prefix, seq, pl, cli, bs):
    c = CFG[prefix]
    a = argparse.Namespace()
    a.data = c['data']; a.root_path = c['root']; a.data_path = c['path']
    a.features = 'M'; a.target = 'OT'; a.freq = 'h'; a.embed = 'timeF'
    a.seq_len = seq; a.label_len = 48; a.pred_len = pl
    a.enc_in = c['enc']; a.dec_in = c['enc']; a.c_out = c['enc']
    a.individual = False; a.batch_size = bs; a.num_workers = cli.num_workers
    a.train_only = False
    return a


def make_loader(args, split):
    ds, _ = data_provider(args, split)
    return DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                      drop_last=False, num_workers=args.num_workers)


def branches(model, x):
    seasonal, trend = model.decompsition(x)
    seasonal = seasonal.permute(0, 2, 1)          # [B,C,seq]
    trend = trend.permute(0, 2, 1)
    if model.individual:
        B, C, _ = seasonal.shape
        S = torch.zeros(B, C, model.pred_len, device=seasonal.device)
        T = torch.zeros_like(S)
        for i in range(model.channels):
            S[:, i, :] = model.Linear_Seasonal[i](seasonal[:, i, :])
            T[:, i, :] = model.Linear_Trend[i](trend[:, i, :])
    else:
        S = model.Linear_Seasonal(seasonal)        # [B,C,pl]
        T = model.Linear_Trend(trend)
    return S, T


def sweep_split(model, args, loader, alphas, device, max_batches):
    n_el = 0
    sum_se = {a: 0.0 for a in alphas}
    sum_ae = {a: 0.0 for a in alphas}
    win_mse = {a: [] for a in alphas}
    wa, wb, wab, wma, wmb = [], [], [], [], []
    model.eval()
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if max_batches and bi >= max_batches:
                break
            x = batch[0].float().to(device)
            y = batch[1].float().to(device)[:, -args.pred_len:, :]
            S, T = branches(model, x)
            A = (2.0 * S).permute(0, 2, 1)          # [B,pl,C]
            B = (2.0 * T).permute(0, 2, 1)
            eA, eB = A - y, B - y
            n_el += eA.numel()
            wa.append(eA.pow(2).mean(dim=(1, 2)).cpu().numpy())
            wb.append(eB.pow(2).mean(dim=(1, 2)).cpu().numpy())
            wab.append((eA * eB).mean(dim=(1, 2)).cpu().numpy())
            wma.append(eA.mean(dim=(1, 2)).cpu().numpy())
            wmb.append(eB.mean(dim=(1, 2)).cpu().numpy())
            for a in alphas:
                out = a * A + (1.0 - a) * B
                err = out - y
                sum_se[a] += err.pow(2).sum().item()
                sum_ae[a] += err.abs().sum().item()
                win_mse[a].append(err.pow(2).mean(dim=(1, 2)).cpu().numpy())

    wa = np.concatenate(wa); wb = np.concatenate(wb); wab = np.concatenate(wab)
    wma = np.concatenate(wma); wmb = np.concatenate(wmb)
    a_mom = float(wa.mean()); b_mom = float(wb.mean()); c_mom = float(wab.mean())
    ma = float(wma.mean()); mb = float(wmb.mean())
    var_a = a_mom - ma ** 2; var_b = b_mom - mb ** 2; cov = c_mom - ma * mb
    denom = a_mom + b_mom - 2 * c_mom
    astar = (b_mom - c_mom) / denom if denom > 1e-15 else float('nan')
    denom_c = (var_a - cov) + (var_b - cov)
    astar_cov = (var_b - cov) / denom_c if denom_c > 1e-15 else float('nan')

    per = [dict(alpha=a, mse=sum_se[a] / n_el, mae=sum_ae[a] / n_el) for a in alphas]
    xs = np.array(alphas); ys = np.array([r['mse'] for r in per])
    c2, c1, c0 = np.polyfit(xs, ys, 2)
    pred = c2 * xs ** 2 + c1 * xs + c0
    ss_res = float(np.sum((ys - pred) ** 2)); ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float('nan')
    # measured MSE at alpha=0.5 vs law
    mse_half = float(np.interp(0.5, xs, ys))
    arrays = dict(win_a=wa.astype(np.float32), win_b=wb.astype(np.float32),
                  win_ab=wab.astype(np.float32), win_mean_a=wma.astype(np.float32),
                  win_mean_b=wmb.astype(np.float32), alphas=np.asarray(alphas),
                  n_win=np.array(wa.shape[0]), n_el=np.array(n_el))
    return dict(
        n_windows=int(wa.shape[0]), n_elements=int(n_el),
        a_moment=a_mom, b_moment=b_mom, c_moment=c_mom,
        mean_a=ma, mean_b=mb, var_a=var_a, var_b=var_b, cov=cov,
        var_spec_a=var_a - cov, var_spec_b=var_b - cov,
        alpha_star=astar, alpha_star_cov=astar_cov,
        ident_ok=bool(0.0 <= cov <= min(var_a, var_b) + 1e-12),
        alpha_grid_min=float(alphas[int(np.argmin(ys))]),
        mse_alpha05=mse_half,
        quad_c2=float(c2), quad_c1=float(c1), quad_c0=float(c0),
        quad_r2=r2, quad_max_resid=float(np.max(np.abs(ys - pred))),
        per_alpha=per,
    ), arrays


def eval_one(ckpt_dir, cli, device):
    ckpt = os.path.join(ckpt_dir, 'checkpoint.pth')
    if not os.path.isfile(ckpt):
        return None
    prefix, seq, pl, seed = parse_dir(ckpt_dir)
    if prefix not in CFG:
        return None
    args = build_args(prefix, seq, pl, cli, cli.batch_size)
    model = Model(argparse.Namespace(**vars(args))).float().to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()
    rep = dict(ckpt_dir=ckpt_dir, dataset=prefix, seq_len=seq, pred_len=pl, seed=seed,
               splits={})
    npz = {}
    for split in cli.splits.split(','):
        loader = make_loader(args, split)
        stats, arrays = sweep_split(model, args, loader, cli.alphas, device, cli.max_batches)
        rep['splits'][split] = stats
        for k, v in arrays.items():
            npz['%s_%s' % (split, k)] = v
    return rep, npz


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt_dir', default=None)
    p.add_argument('--all', action='store_true')
    p.add_argument('--out_dir', default='./logs/dlinear_alpha_sweep')
    p.add_argument('--splits', default='test')
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--use_gpu', type=int, default=1)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--max_batches', type=int, default=0)
    p.add_argument('--alphas', default=','.join('{:.2f}'.format(i / 20) for i in range(21)))
    cli = p.parse_args()
    cli.alphas = [float(x) for x in cli.alphas.split(',') if x.strip()]
    device = (torch.device('cuda:{}'.format(cli.gpu))
              if cli.use_gpu and torch.cuda.is_available() else torch.device('cpu'))
    os.makedirs(cli.out_dir, exist_ok=True)

    if cli.all:
        dirs = sorted(glob.glob('checkpoints/*_DLinear_*_seed202[5-7]_*'))
        dirs = [d for d in dirs if os.path.isfile(os.path.join(d, 'checkpoint.pth'))]
    else:
        dirs = [cli.ckpt_dir]
    rows = []
    for d in dirs:
        out = eval_one(d, cli, device)
        if out is None:
            continue
        r, npz = out
        tag = os.path.basename(os.path.normpath(d))
        with open(os.path.join(cli.out_dir, tag + '.json'), 'w') as fh:
            json.dump(r, fh, indent=2)
        np.savez_compressed(os.path.join(cli.out_dir, tag + '.npz'), **npz)
        s = r['splits'].get('test') or list(r['splits'].values())[0]
        rows.append(dict(dataset=r['dataset'], pred_len=r['pred_len'], seed=r['seed'],
                         alpha_star=s['alpha_star'], alpha_grid_min=s['alpha_grid_min'],
                         a=s['a_moment'], b=s['b_moment'], c=s['c_moment'],
                         cov=s['cov'], r2=s['quad_r2'], resid=s['quad_max_resid'],
                         mse05=s['mse_alpha05'], ident=s['ident_ok']))
        print('%-11s H=%-4d seed=%d  astar=%.4f gridargmin=%.2f  R2=%.8f  mse@0.5=%.5f' % (
            r['dataset'], r['pred_len'], r['seed'], s['alpha_star'],
            s['alpha_grid_min'], s['quad_r2'], s['mse_alpha05']), flush=True)

    if rows:
        csv = os.path.join(cli.out_dir, 'summary.csv')
        cols = list(rows[0].keys())
        with open(csv, 'w') as fh:
            fh.write(','.join(cols) + '\n')
            for r in rows:
                fh.write(','.join('{:.6g}'.format(r[c]) if isinstance(r[c], float) else str(r[c])
                                  for c in cols) + '\n')
        print('wrote', csv)


if __name__ == '__main__':
    main()