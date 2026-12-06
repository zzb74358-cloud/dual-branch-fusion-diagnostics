#!/usr/bin/env python3
"""Inference-time alpha sweep for a trained MixLinear checkpoint.

Standalone / read-only: builds the model directly, loads weights, overrides
``model.alpha`` at inference time (MixLinear stores alpha as a plain float and
fuses at the very last step), and evaluates a grid of alphas on val/test.

Key fact exploited here: for MixLinear,
    pred(alpha) = alpha*x_t + (1-alpha)*x_f + seq_mean
                = alpha*(x_t + seq_mean) + (1-alpha)*(x_f + seq_mean)
so the error is an exact convex combination of the two endpoint errors:
    pred(alpha) - y = alpha*e_A + (1-alpha)*e_B,
with e_A the time-branch (alpha=1) error and e_B the freq-branch (alpha=0)
error. Hence MSE(alpha) = a*alpha^2 + b*(1-alpha)^2 + 2*c*alpha*(1-alpha)
exactly, with a=E[e_A^2], b=E[e_B^2], c=E[e_A e_B] (moment caliber).

Reported per split:
  * MSE / MAE for every alpha on the grid;
  * endpoint moment terms a,b,c, alpha* = (b-c)/(a+b-2c);
  * centered decomposition VarU=Cov(eA,eB), VarVf=VarA-Cov, VarVg=VarB-Cov,
    plus falsifiability check Cov <= min(VarA,VarB);
  * identification / alpha* from the covariance caliber;
  * block-bootstrap CI for alpha* (moment and covariance);
  * window-level alpha* out-of-bounds fraction (alpha* not in [0,1]);
  * quadratic fit R^2 and the max deviation of the exact error law vs the
    measured MSE grid (identity residual; should be ~machine epsilon);
  * prediction-level linearity gap (should be ~0 for MixLinear).

Writes one JSON + one NPZ per checkpoint (per-window squared/cross errors so
bootstrap and decomposition can be re-run without the model).

Usage:
  python scripts/eval_alpha_sweep_mixlinear.py \
      --ckpt_dir checkpoints/ETTh1_720_96_MixLinear_ETTh1_ftM_sl720_pl96_test_0.95_1_0_seed2025
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from data_provider.data_factory import data_provider  # noqa: E402
from models.MixLinear import Model  # noqa: E402

# model_id prefix -> dataset configuration (period_len / enc_in are NOT encoded
# in the checkpoint directory name, so they must come from a table).
DATASET_CFG = {
    'ETTh1':       dict(data='ETTh1',  data_path='ETTh1.csv',       period_len=24, enc_in=7),
    'ETTh2':       dict(data='ETTh2',  data_path='ETTh2.csv',       period_len=24, enc_in=7),
    'ETTm1':       dict(data='ETTm1',  data_path='ETTm1.csv',       period_len=2,  enc_in=7),
    'ETTm2':       dict(data='ETTm2',  data_path='ETTm2.csv',       period_len=4,  enc_in=7),
    'weather':     dict(data='custom', data_path='weather.csv',     period_len=4,  enc_in=21),
    'Electricity': dict(data='custom', data_path='electricity.csv', period_len=24, enc_in=321),
    'Traffic':     dict(data='custom', data_path='traffic.csv',     period_len=24, enc_in=862),
    'traffic':     dict(data='custom', data_path='traffic.csv',     period_len=24, enc_in=862),
}


def parse_ckpt_name(name):
    """Parse a MixLinear checkpoint dir name into its run config."""
    parts = name.split('_')
    if 'MixLinear' not in parts:
        raise ValueError('not a MixLinear checkpoint dir: {}'.format(name))
    mi = parts.index('MixLinear')
    model_id = '_'.join(parts[:mi])
    rest = parts[mi + 1:]
    # rest = [data, ftM, sl720, pl96, des, alpha, lpf, iter, seedXXXX]
    prefix = model_id.split('_')[0]
    if prefix not in DATASET_CFG:
        raise ValueError('unknown dataset prefix {!r} in {}'.format(prefix, name))
    cfg = DATASET_CFG[prefix]
    return dict(
        model_id=model_id,
        data=cfg['data'],
        data_path=cfg['data_path'],
        period_len=cfg['period_len'],
        enc_in=cfg['enc_in'],
        features=rest[1][2:],          # 'ftM' -> 'M'
        seq_len=int(rest[2][2:]),      # 'sl720'
        pred_len=int(rest[3][2:]),     # 'pl96'
        des=rest[4],
        alpha0=float(rest[5]),
        lpf=int(rest[6]),
        iter=rest[7],
        seed=int(rest[8][4:]),         # 'seed2025'
    )


def build_parser():
    p = argparse.ArgumentParser(
        description='Inference-time alpha sweep for MixLinear (read-only).')
    p.add_argument('--ckpt_dir', type=str, required=True)
    p.add_argument('--out_dir', type=str, default='./logs/alpha_sweep_mixlinear')
    p.add_argument('--root_path', type=str, default='./dataset/')
    p.add_argument('--alphas', type=str, default=','.join(
        '{:.1f}'.format(-0.2 + 0.1 * i) for i in range(15)))  # -0.2 .. 1.2
    p.add_argument('--splits', type=str, default='val,test')
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--use_gpu', type=int, default=1)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--max_batches', type=int, default=0,
                   help='0 = all batches (use a small value for a smoke test)')
    p.add_argument('--bootstrap', type=int, default=1000,
                   help='number of block-bootstrap resamples for alpha* CI (0=off)')
    p.add_argument('--seed', type=int, default=12345)
    return p


def build_run_args(d, cli):
    a = argparse.Namespace()
    a.data = d['data']
    a.root_path = cli.root_path
    a.data_path = d['data_path']
    a.features = d['features']
    a.target = 'OT'
    a.freq = 'h'
    a.embed = 'learned'
    a.seq_len = d['seq_len']
    a.label_len = 0
    a.pred_len = d['pred_len']
    a.period_len = d['period_len']
    a.lpf = d['lpf']
    a.enc_in = d['enc_in']
    a.dec_in = d['enc_in']
    a.c_out = d['enc_in']
    a.alpha = d['alpha0']  # construction only; overridden by the sweep
    a.batch_size = cli.batch_size
    a.num_workers = cli.num_workers
    return a


def make_loader(args, split):
    dataset, _ = data_provider(args, split)
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                      drop_last=False, num_workers=args.num_workers)


def forward_batch(model, args, batch, device):
    batch_x, batch_y = batch[0], batch[1]
    x = batch_x.float().to(device)
    y = batch_y.float().to(device)[:, -args.pred_len:, :]
    with torch.no_grad():
        out = model(x)[:, -args.pred_len:, :]
    return out, y


def set_alpha(model, alpha):
    model.alpha = float(alpha)


def quadratic_fit(alphas, mses):
    """Fit m(alpha)=c2*a^2+c1*a+c0 and return coeffs + R^2."""
    x = np.asarray(alphas, dtype=np.float64)
    y = np.asarray(mses, dtype=np.float64)
    c2, c1, c0 = np.polyfit(x, y, 2)
    pred = c2 * x ** 2 + c1 * x + c0
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float('nan')
    return float(c2), float(c1), float(c0), r2, float(np.max(np.abs(y - pred)))


def alpha_star_moment(a, b, c):
    denom = a + b - 2.0 * c
    return (b - c) / denom if denom > 1e-15 else float('nan')


def alpha_star_cov(var_a, var_b, cov_ab):
    var_vf = var_a - cov_ab
    var_vg = var_b - cov_ab
    denom = var_vf + var_vg
    return var_vg / denom if denom > 1e-15 else float('nan')


def sweep_split(model, args, loader, alphas, split, device, max_batches,
                bootstrap, rng):
    n_el = 0
    sum_se = {a: 0.0 for a in alphas}
    sum_ae = {a: 0.0 for a in alphas}
    win_mse = {a: [] for a in alphas}
    pred_gap_sum = {a: 0.0 for a in alphas}
    pred_gap_max = {a: 0.0 for a in alphas}
    pred_scale_max = {a: 0.0 for a in alphas}

    win_a, win_b, win_ab = [], [], []
    win_mean_a, win_mean_b = [], []
    endpoints_ok = (1.0 in alphas) and (0.0 in alphas)

    model.eval()
    for bi, batch in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        outs = {}
        ea = eb = None
        tgt = None
        for a in alphas:
            set_alpha(model, a)
            out, tgt = forward_batch(model, args, batch, device)
            err = out - tgt
            se = err.pow(2)
            sum_se[a] += se.sum().item()
            sum_ae[a] += err.abs().sum().item()
            win_mse[a].append(se.mean(dim=(1, 2)).cpu().numpy())
            pred_scale_max[a] = max(pred_scale_max[a], out.abs().max().item())
            outs[a] = out
            if a == 1.0:
                ea = err
            elif a == 0.0:
                eb = err
        if not endpoints_ok or ea is None or eb is None:
            raise RuntimeError('alpha grid must contain both 0.0 and 1.0')
        out_a, out_b = outs[1.0], outs[0.0]
        for a in alphas:
            gap = outs[a] - (a * out_a + (1.0 - a) * out_b)
            pred_gap_sum[a] += gap.pow(2).sum().item()
            pred_gap_max[a] = max(pred_gap_max[a], gap.abs().max().item())

        n_el += ea.numel()
        win_a.append(ea.pow(2).mean(dim=(1, 2)).cpu().numpy())
        win_b.append(eb.pow(2).mean(dim=(1, 2)).cpu().numpy())
        win_ab.append((ea * eb).mean(dim=(1, 2)).cpu().numpy())
        win_mean_a.append(ea.mean(dim=(1, 2)).cpu().numpy())
        win_mean_b.append(eb.mean(dim=(1, 2)).cpu().numpy())

    win_a = np.concatenate(win_a)
    win_b = np.concatenate(win_b)
    win_ab = np.concatenate(win_ab)
    win_mean_a = np.concatenate(win_mean_a)
    win_mean_b = np.concatenate(win_mean_b)
    n_win = win_a.shape[0]

    a_mom = float(win_a.mean())
    b_mom = float(win_b.mean())
    c_mom = float(win_ab.mean())
    mean_a = float(win_mean_a.mean())
    mean_b = float(win_mean_b.mean())
    var_a = a_mom - mean_a ** 2
    var_b = b_mom - mean_b ** 2
    cov_ab = c_mom - mean_a * mean_b
    ident_ok = bool(cov_ab <= min(var_a, var_b) + 1e-12)

    astar_mom = alpha_star_moment(a_mom, b_mom, c_mom)
    astar_cov = alpha_star_cov(var_a, var_b, cov_ab)

    # window-level alpha* (moment caliber) for out-of-bounds diagnostics
    denom_w = win_a + win_b - 2.0 * win_ab
    with np.errstate(divide='ignore', invalid='ignore'):
        astar_w = (win_b - win_ab) / denom_w
    valid_w = denom_w > 1e-15
    oob = float(np.mean((astar_w[valid_w] < 0.0) | (astar_w[valid_w] > 1.0))) \
        if valid_w.any() else float('nan')

    # bootstrap over windows
    boot_mom, boot_cov = [], []
    if bootstrap and n_win > 1:
        for _ in range(bootstrap):
            idx = rng.integers(0, n_win, n_win)
            wa, wb, wab = win_a[idx], win_b[idx], win_ab[idx]
            wma, wmb = win_mean_a[idx], win_mean_b[idx]
            A, B, C = wa.mean(), wb.mean(), wab.mean()
            boot_mom.append(alpha_star_moment(A, B, C))
            va = wa.mean() - wma.mean() ** 2
            vb = wb.mean() - wmb.mean() ** 2
            cv = wab.mean() - wma.mean() * wmb.mean()
            boot_cov.append(alpha_star_cov(va, vb, cv))

    def ci95(xs):
        xs = np.asarray([x for x in xs if np.isfinite(x)], dtype=np.float64)
        if xs.size == 0:
            return [float('nan'), float('nan')]
        return [float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))]

    per_alpha = []
    for a in alphas:
        per_alpha.append({
            'alpha': a,
            'mse': sum_se[a] / n_el,
            'mae': sum_ae[a] / n_el,
            'pred_linear_gap_rmse': math.sqrt(pred_gap_sum[a] / n_el),
            'pred_linear_gap_relmax': (pred_gap_max[a] / pred_scale_max[a]
                                       if pred_scale_max[a] > 0 else 0.0),
        })
    law = [(a_mom * a ** 2 + b_mom * (1 - a) ** 2 + 2 * c_mom * a * (1 - a))
           for a in alphas]
    law_max_abs = float(np.max(np.abs(
        np.asarray([r['mse'] for r in per_alpha]) - np.asarray(law))))
    c2, c1, c0, r2, quad_resid = quadratic_fit(
        alphas, [r['mse'] for r in per_alpha])

    stats = {
        'n_windows': int(n_win),
        'n_elements': int(n_el),
        'per_alpha': per_alpha,
        'endpoint': {
            'a_moment': a_mom, 'b_moment': b_mom, 'c_moment': c_mom,
            'mean_err_a': mean_a, 'mean_err_b': mean_b,
            'var_err_a': var_a, 'var_err_b': var_b, 'cov_err_ab': cov_ab,
            'var_shared_u': cov_ab,
            'var_specific_a': var_a - cov_ab,
            'var_specific_b': var_b - cov_ab,
            'identification_ok': ident_ok,
            'alpha_star_moment': astar_mom,
            'alpha_star_covariance': astar_cov,
        },
        'bootstrap': {
            'n': int(bootstrap),
            'alpha_star_moment_ci95': ci95(boot_mom),
            'alpha_star_covariance_ci95': ci95(boot_cov),
        },
        'window_alpha_star': {
            'out_of_bounds_fraction': oob,
            'min': float(np.nanmin(astar_w[valid_w])) if valid_w.any() else float('nan'),
            'max': float(np.nanmax(astar_w[valid_w])) if valid_w.any() else float('nan'),
        },
        'error_law': {
            'law_max_abs_residual': law_max_abs,
            'quad_fit_c2': c2, 'quad_fit_c1': c1, 'quad_fit_c0': c0,
            'quad_fit_r2': r2, 'quad_fit_max_abs_residual': quad_resid,
        },
        'prediction_linearity': {
            'max_gap_rmse': max(r['pred_linear_gap_rmse'] for r in per_alpha),
            'max_gap_relmax': max(r['pred_linear_gap_relmax'] for r in per_alpha),
        },
    }

    arrays = {'n_el': np.array(n_el), 'n_win': np.array(n_win),
              'win_a': win_a, 'win_b': win_b, 'win_ab': win_ab,
              'win_mean_a': win_mean_a, 'win_mean_b': win_mean_b,
              'alphas': np.asarray(alphas)}
    for a in alphas:
        arrays['win_mse_{:.2f}'.format(a)] = np.concatenate(win_mse[a])
    return stats, arrays


def main():
    cli = build_parser().parse_args()
    if not os.path.isdir(cli.ckpt_dir):
        raise SystemExit('--ckpt_dir does not exist: {}'.format(cli.ckpt_dir))
    ckpt_path = os.path.join(cli.ckpt_dir, 'checkpoint.pth')
    if not os.path.isfile(ckpt_path):
        raise SystemExit('missing checkpoint.pth in {}'.format(cli.ckpt_dir))

    d = parse_ckpt_name(os.path.basename(os.path.normpath(cli.ckpt_dir)))
    args = build_run_args(d, cli)
    alphas = [float(x) for x in cli.alphas.split(',') if x.strip()]
    if 0.0 not in alphas or 1.0 not in alphas:
        raise SystemExit('alpha grid must include 0.0 and 1.0')

    device = (torch.device('cuda:{}'.format(cli.gpu))
              if cli.use_gpu and torch.cuda.is_available()
              else torch.device('cpu'))
    model = Model(args).float().to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    print('[sweep] {} | dataset={} period_len={} enc_in={} lpf={} '
          'sl={} pl={} alpha0={} seed={}'.format(
              os.path.basename(os.path.normpath(cli.ckpt_dir)), d['data'],
              d['period_len'], d['enc_in'], d['lpf'], d['seq_len'],
              d['pred_len'], d['alpha0'], d['seed']))

    rng = np.random.default_rng(cli.seed)
    splits = [s.strip() for s in cli.splits.split(',') if s.strip()]
    report = {'ckpt_dir': cli.ckpt_dir, 'config': d,
              'alphas': alphas, 'splits': {}}
    all_arrays = {}
    for split in splits:
        loader = make_loader(args, split)
        stats, arrays = sweep_split(model, args, loader, alphas, split,
                                    device, cli.max_batches, cli.bootstrap, rng)
        report['splits'][split] = stats
        for k, v in arrays.items():
            all_arrays['{}_{}'.format(split, k)] = v

        ep = stats['endpoint']
        print('\n[{}] n_windows={} n_elements={}'.format(
            split, stats['n_windows'], stats['n_elements']))
        print('  alpha     MSE        MAE')
        for r in stats['per_alpha']:
            print('  {:+.1f}   {:.6f}   {:.6f}'.format(
                r['alpha'], r['mse'], r['mae']))
        print('  a,b,c (moment)      = {:.6f}, {:.6f}, {:.6f}'.format(
            ep['a_moment'], ep['b_moment'], ep['c_moment']))
        print('  alpha* (moment)     = {:.6f}   CI95={}'.format(
            ep['alpha_star_moment'],
            ['{:.4f}'.format(x) for x in stats['bootstrap']['alpha_star_moment_ci95']]))
        print('  alpha* (covariance) = {:.6f}   CI95={}'.format(
            ep['alpha_star_covariance'],
            ['{:.4f}'.format(x) for x in stats['bootstrap']['alpha_star_covariance_ci95']]))
        print('  VarU={:.6f} VarA_spec={:.6f} VarB_spec={:.6f} ident_ok={}'.format(
            ep['var_shared_u'], ep['var_specific_a'],
            ep['var_specific_b'], ep['identification_ok']))
        print('  window alpha* OOB frac = {:.4f} (range [{:.3f}, {:.3f}])'.format(
            stats['window_alpha_star']['out_of_bounds_fraction'],
            stats['window_alpha_star']['min'], stats['window_alpha_star']['max']))
        print('  error-law max|residual| = {:.3e}  quad R2 = {:.8f}'.format(
            stats['error_law']['law_max_abs_residual'],
            stats['error_law']['quad_fit_r2']))
        print('  pred linearity max_relmax = {:.3e}'.format(
            stats['prediction_linearity']['max_gap_relmax']))

    os.makedirs(cli.out_dir, exist_ok=True)
    tag = os.path.basename(os.path.normpath(cli.ckpt_dir))
    json_path = os.path.join(cli.out_dir, tag + '.json')
    npz_path = os.path.join(cli.out_dir, tag + '.npz')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    np.savez_compressed(npz_path, **all_arrays)
    print('\n[sweep] wrote {}\n[sweep] wrote {}'.format(json_path, npz_path))


if __name__ == '__main__':
    main()