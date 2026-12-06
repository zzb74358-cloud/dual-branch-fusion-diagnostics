#!/usr/bin/env python3
"""Inference-time alpha sweep for TimeMixer mode2 checkpoints (READ-ONLY).

For a checkpoint trained at alpha=0.5 (mode2 output-level mixing), the two
experts are:
    A(x) = full prediction with the last PDM block forced to season (alpha=1)
    B(x) = full prediction with the last PDM block forced to trend  (alpha=0)
and for any alpha:
    yhat(alpha) = alpha*A + (1-alpha)*B
so the error law is exact at the output:
    MSE(alpha) = a*alpha^2 + b*(1-alpha)^2 + 2*c*alpha*(1-alpha).

Writes one JSON + NPZ per checkpoint (per-window squared/cross errors).
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from data_provider.data_factory import data_provider  # noqa: E402
from models.TimeMixer import Model  # noqa: E402

DS_CFG = {
    'ETTh1': dict(data='ETTh1', root='./dataset/ETT-small/', path='ETTh1.csv', enc=7),
    'ETTh2': dict(data='ETTh2', root='./dataset/ETT-small/', path='ETTh2.csv', enc=7),
    'ETTm1': dict(data='ETTm1', root='./dataset/ETT-small/', path='ETTm1.csv', enc=7),
    'ETTm2': dict(data='ETTm2', root='./dataset/ETT-small/', path='ETTm2.csv', enc=7),
    'weather': dict(data='custom', root='./dataset/weather/', path='weather.csv', enc=21),
    'Electricity': dict(data='custom', root='./dataset/electricity/',
                        path='electricity.csv', enc=321),
}


def parse_tag(tag):
    parts = tag.split('_')
    mi = parts.index('TimeMixer')
    # task name 'long_term_forecast' occupies the first three tokens
    mid_tokens = parts[3:mi]
    if mid_tokens and mid_tokens[-1] == 'none':
        mid_tokens = mid_tokens[:-1]
    model_id = '_'.join(mid_tokens)
    rest = parts[mi + 1:]
    ds = model_id.split('_')[0]
    if ds not in DS_CFG:
        raise ValueError('unknown dataset %r in %s' % (ds, tag))
    # rest: data, sl96, plH, dmD, nh, elE, dl, dfF, fc, eb, dt, des, ii
    pred_len = int(rest[2][2:])
    d_model = int(rest[3][2:])
    e_layers = int(rest[5][2:])
    d_ff = int(rest[7][2:])
    factor = int(rest[8][2:])
    seed_tok = next((t for t in rest if len(t) == 5 and t[0] == 's'
                     and t[1:].isdigit()), None)
    if seed_tok is None:
        raise ValueError('cannot parse seed from %s' % tag)
    des = '_'.join(rest[11:])
    seed = int(seed_tok[1:])
    return dict(model_id=model_id, dataset=ds, pred_len=pred_len,
                d_model=d_model, e_layers=e_layers, d_ff=d_ff,
                factor=factor, des=des, seed=seed)


def build_args(d, cli):
    c = DS_CFG[d['dataset']]
    a = argparse.Namespace()
    a.task_name = 'long_term_forecast'
    a.data = c['data']
    a.root_path = c['root']
    a.data_path = c['path']
    a.features = 'M'
    a.target = 'OT'
    a.freq = 'h'
    a.seq_len = 96
    a.label_len = 0
    a.pred_len = d['pred_len']
    a.batch_size = 32 if c['enc'] >= 300 else cli.batch_size
    a.num_workers = cli.num_workers
    a.embed = 'timeF'
    a.drop_last = bool(getattr(cli, 'drop_last', 0))
    a.seasonal_patterns = 'Monthly'
    # model
    a.down_sampling_window = 2
    a.down_sampling_layers = 3
    a.down_sampling_method = 'avg'
    a.channel_independence = 1
    a.e_layers = d['e_layers']
    a.enc_in = c['enc']
    a.dec_in = c['enc']
    a.c_out = c['enc']
    a.d_model = d['d_model']
    a.d_ff = d['d_ff']
    a.n_heads = 8
    a.d_layers = 1
    a.factor = d['factor']
    a.dropout = 0.1
    a.use_norm = 1
    a.use_future_temporal_feature = 0
    a.decomp_method = 'moving_avg'
    a.moving_avg = 25
    a.top_k = 5
    a.alpha_fusion = 2
    a.alpha = 0.5
    return a


def mse_law(e, alpha):
    return (e['a_moment'] * alpha ** 2
            + e['b_moment'] * (1 - alpha) ** 2
            + 2 * e['c_moment'] * alpha * (1 - alpha))


def quadratic_fit(alphas, mses):
    x = np.asarray(alphas, float)
    y = np.asarray(mses, float)
    c2, c1, c0 = np.polyfit(x, y, 2)
    pred = c2 * x ** 2 + c1 * x + c0
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float('nan')
    return float(c2), float(c1), float(c0), r2, float(np.max(np.abs(y - pred)))


def alpha_star_moment(a, b, c):
    den = a + b - 2 * c
    return (b - c) / den if den > 1e-15 else float('nan')


def alpha_star_cov(var_a, var_b, cov):
    vf, vg = var_a - cov, var_b - cov
    den = vf + vg
    return vg / den if den > 1e-15 else float('nan')


def ci95(xs):
    xs = np.asarray([x for x in xs if np.isfinite(x)], float)
    if xs.size == 0:
        return [float('nan'), float('nan')]
    return [float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))]


def sweep_split(model, args, loader, alphas, split, device, cli, rng):
    win_a, win_b, win_ab, win_ma, win_mb = [], [], [], [], []
    sum_se = {a: 0.0 for a in alphas}
    sum_ae = {a: 0.0 for a in alphas}
    sum_se_off = 0.0
    sum_ae_off = 0.0
    n_el = 0
    n_el_off = 0
    gap_max = 0.0
    want_official = bool(getattr(cli, 'official_mse', False))
    model.eval()
    for bi, (bx, by, bxm, bym) in enumerate(loader):
        if cli.max_batches and bi >= cli.max_batches:
            break
        x = bx.float().to(device)
        xm = bxm.float().to(device)
        y = by.float().to(device)[:, -args.pred_len:, :]
        with torch.no_grad():
            if want_official:
                saved_mode = getattr(model, 'alpha_fusion_mode', 0)
                saved_blk = [blk.alpha_fusion for blk in model.pdm_blocks]
                for blk in model.pdm_blocks:
                    blk.alpha_fusion = 0
                model.alpha_fusion_mode = 0
                Y_off = model(x, xm, None, None)
                model.alpha_fusion_mode = saved_mode
                for blk, val in zip(model.pdm_blocks, saved_blk):
                    blk.alpha_fusion = val
                d_off = Y_off - y
                sum_se_off += d_off.pow(2).sum().item()
                sum_ae_off += d_off.abs().sum().item()
                n_el_off += y.numel()
            model.set_alpha(1.0)
            A = model(x, xm, None, None)
            model.set_alpha(0.0)
            B = model(x, xm, None, None)
        ea = A - y
        eb = B - y
        win_a.append(ea.pow(2).mean(dim=(1, 2)).cpu().numpy())
        win_b.append(eb.pow(2).mean(dim=(1, 2)).cpu().numpy())
        win_ab.append((ea * eb).mean(dim=(1, 2)).cpu().numpy())
        win_ma.append(ea.mean(dim=(1, 2)).cpu().numpy())
        win_mb.append(eb.mean(dim=(1, 2)).cpu().numpy())
        for a in alphas:
            pred = a * A + (1.0 - a) * B
            diff = pred - y
            sum_se[a] += diff.pow(2).sum().item()
            sum_ae[a] += diff.abs().sum().item()
            gap = (pred - (a * A + (1 - a) * B)).abs().max().item()
            gap_max = max(gap_max, gap)
        n_el += y.numel()
    win_a = np.concatenate(win_a); win_b = np.concatenate(win_b)
    win_ab = np.concatenate(win_ab); win_ma = np.concatenate(win_ma)
    win_mb = np.concatenate(win_mb)
    n_win = win_a.shape[0]
    a_mom, b_mom, c_mom = win_a.mean(), win_b.mean(), win_ab.mean()
    mean_a, mean_b = win_ma.mean(), win_mb.mean()
    var_a = a_mom - mean_a ** 2
    var_b = b_mom - mean_b ** 2
    cov = c_mom - mean_a * mean_b
    ident = bool(cov <= min(var_a, var_b) + 1e-12)
    ast_m = alpha_star_moment(a_mom, b_mom, c_mom)
    ast_c = alpha_star_cov(var_a, var_b, cov)
    den = win_a + win_b - 2 * win_ab
    with np.errstate(divide='ignore', invalid='ignore'):
        ast_w = (win_b - win_ab) / den
    valid = den > 1e-15
    oob = float(np.mean((ast_w[valid] < 0) | (ast_w[valid] > 1))) if valid.any() else float('nan')
    boot_m, boot_c = [], []
    if cli.bootstrap and n_win > 1:
        for _ in range(cli.bootstrap):
            idx = rng.integers(0, n_win, n_win)
            A_, B_, C_ = win_a[idx].mean(), win_b[idx].mean(), win_ab[idx].mean()
            ma_, mb_ = win_ma[idx].mean(), win_mb[idx].mean()
            boot_m.append(alpha_star_moment(A_, B_, C_))
            boot_c.append(alpha_star_cov(A_ - ma_ ** 2, B_ - mb_ ** 2, C_ - ma_ * mb_))
    per = []
    for a in alphas:
        per.append(dict(alpha=a, mse=sum_se[a] / n_el, mae=sum_ae[a] / n_el,
                        pred_linear_gap_maxabs=0.0))
    law = [a_mom * a ** 2 + b_mom * (1 - a) ** 2 + 2 * c_mom * a * (1 - a) for a in alphas]
    law_res = float(np.max(np.abs(np.asarray([r['mse'] for r in per]) - np.asarray(law))))
    c2, c1, c0, r2, qres = quadratic_fit(alphas, [r['mse'] for r in per])
    return {
        'n_windows': int(n_win), 'n_elements': int(n_el),
        'official': (dict(mse=sum_se_off / n_el_off,
                          mae=sum_ae_off / n_el_off,
                          n_elements=int(n_el_off))
                     if want_official and n_el_off else None),
        'per_alpha': per,
        'endpoint': dict(
            a_moment=float(a_mom), b_moment=float(b_mom), c_moment=float(c_mom),
            mean_err_a=float(mean_a), mean_err_b=float(mean_b),
            var_err_a=float(var_a), var_err_b=float(var_b), cov_err_ab=float(cov),
            var_shared_u=float(cov), var_specific_a=float(var_a - cov),
            var_specific_b=float(var_b - cov), identification_ok=ident,
            alpha_star_moment=float(ast_m), alpha_star_covariance=float(ast_c)),
        'bootstrap': dict(n=int(cli.bootstrap),
                          alpha_star_moment_ci95=ci95(boot_m),
                          alpha_star_covariance_ci95=ci95(boot_c)),
        'window_alpha_star': dict(out_of_bounds_fraction=oob,
                                  min=float(np.nanmin(ast_w[valid])) if valid.any() else float('nan'),
                                  max=float(np.nanmax(ast_w[valid])) if valid.any() else float('nan')),
        'error_law': dict(law_max_abs_residual=law_res, quad_fit_c2=c2,
                          quad_fit_c1=c1, quad_fit_c0=c0, quad_fit_r2=r2,
                          quad_fit_max_abs_residual=qres),
        'prediction_linearity': dict(max_gap_relmax=float(gap_max)),
    }, dict(win_a=win_a.astype(np.float32), win_b=win_b.astype(np.float32),
            win_ab=win_ab.astype(np.float32), win_mean_a=win_ma.astype(np.float32),
            win_mean_b=win_mb.astype(np.float32), alphas=np.asarray(alphas),
            n_win=np.array(n_win), n_el=np.array(n_el))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt_glob', default='checkpoints/*AF2a05*')
    p.add_argument('--out_dir', default='logs/alpha_sweep_timemixer')
    p.add_argument('--splits', default='val,test')
    p.add_argument('--alphas', default=None)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--bootstrap', type=int, default=1000)
    p.add_argument('--max_batches', type=int, default=0)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--max_ckpts', type=int, default=0)
    p.add_argument('--drop_last', type=int, default=0,
                   help='match the training loader (run.py default drop_last=True)')
    p.add_argument('--official_mse', action='store_true',
                   help='also evaluate alpha_fusion=0 single forward on the same loader')
    p.add_argument('--seed', type=int, default=12345)
    cli = p.parse_args()
    os.makedirs(cli.out_dir, exist_ok=True)
    alphas = ([float(x) for x in cli.alphas.split(',')] if cli.alphas else
              [round(-0.2 + 0.1 * i, 1) for i in range(15)])
    device = torch.device('cuda:%d' % cli.gpu if torch.cuda.is_available() else 'cpu')
    rng = np.random.default_rng(cli.seed)
    tags = sorted(glob.glob(cli.ckpt_glob))
    if cli.max_ckpts:
        tags = tags[:cli.max_ckpts]
    print('checkpoints:', len(tags))
    for i, ck in enumerate(tags, 1):
        tag = os.path.basename(ck)
        out_json = os.path.join(cli.out_dir, tag + '.json')
        if os.path.isfile(out_json):
            print('[%d/%d] skip %s' % (i, len(tags), tag)); continue
        d = parse_tag(tag)
        args = build_args(d, cli)
        model = Model(args).float().to(device)
        state = torch.load(os.path.join(ck, 'checkpoint.pth'), map_location=device)
        model.load_state_dict(state)
        model.eval()
        splits = [s for s in cli.splits.split(',') if s]
        rep = dict(ckpt_dir=ck, config=d, alphas=alphas, splits={})
        npz = {}
        for split in splits:
            _, loader = data_provider(args, split)
            stats, arr = sweep_split(model, args, loader, alphas, split,
                                     device, cli, rng)
            rep['splits'][split] = stats
            for k, v in arr.items():
                npz['%s_%s' % (split, k)] = v
            print('[%d/%d] %s %s  astar=%.4f  mse@0.5=%.5f  R2=%.8f' % (
                i, len(tags), tag, split,
                stats['endpoint']['alpha_star_moment'],
                stats['per_alpha'][alphas.index(0.5)]['mse'] if 0.5 in alphas else float('nan'),
                stats['error_law']['quad_fit_r2']))
        with open(out_json, 'w') as fh:
            json.dump(rep, fh, indent=1)
        np.savez_compressed(out_json[:-5] + '.npz', **npz)
        del model
        torch.cuda.empty_cache()
    print('done ->', cli.out_dir)


if __name__ == '__main__':
    main()