"""Separate-U decomposition of two-branch forecast errors.

The estimator follows the element-level, cross-seed definition used in the
paper and in ``planb_elementwise.py``.  For seeds ``s = 1..S`` and observation
cells ``n = 1..N`` (all windows and elements pooled), write

    e_A(s, n) = U_A(n) + V_f(s, n)
    e_B(s, n) = U_B(n) + V_g(s, n)

and estimate the seed-invariant components from cross-seed covariances:

    Var(U_A)     = mean_{s < s'} Cov_n(e_A(s), e_A(s'))
    Var(U_B)     = mean_{s < s'} Cov_n(e_B(s), e_B(s'))
    Cov(U_A,U_B) = mean_{s != s'} Cov_n(e_A(s), e_B(s'))
    Var(V_f)     = Var(e_A) - Var(U_A)
    Var(V_g)     = Var(e_B) - Var(U_B)
    Cov(V_f,V_g) = Cov(e_A,e_B) - Cov(U_A,U_B)

All functions are NumPy-only: no PyTorch, checkpoints, model code, or dataset
loaders are required.
"""

from __future__ import annotations

from itertools import permutations
from typing import Optional

import numpy as np

__all__ = [
    "window_stats",
    "components",
    "bootstrap_ci",
    "decompose",
    "make_pairings",
]


def window_stats(e_a: np.ndarray, e_b: np.ndarray) -> dict:
    """Build per-window sufficient statistics for the decomposition.

    Parameters
    ----------
    e_a, e_b : ndarray, shape (S, W, K)
        Errors of the two branches for ``S`` seeds, ``W`` windows, ``K``
        elements per window.  The two arrays must have the same shape.

    Returns
    -------
    dict
        Keys ``n_el`` (W,), ``SA_i`` (W,), ``QA_i`` (W,), ``SB_i``, ``QB_i``,
        ``X_i``, ``PAA_i_j``, ``PBB_i_j`` and ``PAB_i_j`` (i != j), matching
        the key layout used by ``planb_elementwise.py``.
    """
    e_a = np.asarray(e_a, dtype=float)
    e_b = np.asarray(e_b, dtype=float)
    if e_a.shape != e_b.shape:
        raise ValueError("e_a and e_b must have the same shape")
    if e_a.ndim != 3:
        raise ValueError("e_a and e_b must be (n_seeds, n_windows, n_elements)")

    n_seeds, n_windows, n_elems = e_a.shape
    if n_seeds < 2:
        raise ValueError("at least two seeds are required")

    st: dict = {"n_el": np.full(n_windows, n_elems, dtype=float),
                "n_seeds": n_seeds}

    for i in range(n_seeds):
        st[f"SA_{i}"] = e_a[i].sum(axis=1)
        st[f"QA_{i}"] = (e_a[i] ** 2).sum(axis=1)
        st[f"SB_{i}"] = e_b[i].sum(axis=1)
        st[f"QB_{i}"] = (e_b[i] ** 2).sum(axis=1)
        st[f"X_{i}"] = (e_a[i] * e_b[i]).sum(axis=1)

    for i in range(n_seeds):
        for j in range(i + 1, n_seeds):
            st[f"PAA_{i}_{j}"] = (e_a[i] * e_a[j]).sum(axis=1)
            st[f"PBB_{i}_{j}"] = (e_b[i] * e_b[j]).sum(axis=1)
        for j in range(n_seeds):
            if i != j:
                st[f"PAB_{i}_{j}"] = (e_a[i] * e_b[j]).sum(axis=1)

    return st


def _safe_ratio(num: float, den: float) -> float:
    if den is None or not np.isfinite(den) or den <= 0.0:
        return float("nan")
    return float(num / den)


def components(st: dict, idx: Optional[np.ndarray] = None) -> dict:
    """Compute separate-U variance components from window statistics.

    Parameters
    ----------
    st : dict
        Output of :func:`window_stats` (or the equivalent statistics produced
        by ``planb_elementwise.py``).
    idx : ndarray, optional
        Window indices used for a bootstrap resample.  Defaults to all windows.

    Returns
    -------
    dict
        Variance components, derived correlations, and reliability flags.
    """
    n_windows = len(st["n_el"])
    if idx is None:
        idx = np.arange(n_windows)
    idx = np.asarray(idx, dtype=int)

    n = np.asarray(st["n_el"], dtype=float)[idx]
    total = float(n.sum())
    if total <= 0:
        raise ValueError("empty window resample")
    n_seeds = int(st["n_seeds"])

    def mean(key: str) -> float:
        return float(np.asarray(st[key], dtype=float)[idx].sum() / total)

    means_a = [mean(f"SA_{i}") for i in range(n_seeds)]
    means_b = [mean(f"SB_{i}") for i in range(n_seeds)]

    e_a2 = float(np.mean([np.asarray(st[f"QA_{i}"], dtype=float)[idx].sum() / total
                          for i in range(n_seeds)]))
    e_b2 = float(np.mean([np.asarray(st[f"QB_{i}"], dtype=float)[idx].sum() / total
                          for i in range(n_seeds)]))
    m_a = float(np.mean(means_a))
    m_b = float(np.mean(means_b))
    var_ea = e_a2 - m_a * m_a
    var_eb = e_b2 - m_b * m_b

    ua, ub, cu = [], [], []
    for i in range(n_seeds):
        for j in range(i + 1, n_seeds):
            ua.append(np.asarray(st[f"PAA_{i}_{j}"], dtype=float)[idx].sum() / total
                      - means_a[i] * means_a[j])
            ub.append(np.asarray(st[f"PBB_{i}_{j}"], dtype=float)[idx].sum() / total
                      - means_b[i] * means_b[j])
    for i in range(n_seeds):
        for j in range(n_seeds):
            if i != j:
                cu.append(np.asarray(st[f"PAB_{i}_{j}"], dtype=float)[idx].sum() / total
                          - means_a[i] * means_b[j])

    var_u_a = float(np.mean(ua))
    var_u_b = float(np.mean(ub))
    cov_u_ab = float(np.mean(cu))
    cov_ab = float(np.mean([
        np.asarray(st[f"X_{i}"], dtype=float)[idx].sum() / total
        - means_a[i] * means_b[i]
        for i in range(n_seeds)
    ]))

    var_vf = var_ea - var_u_a
    var_vg = var_eb - var_u_b
    cov_vf_vg = cov_ab - cov_u_ab

    shared_a = _safe_ratio(var_u_a, var_ea)
    shared_b = _safe_ratio(var_u_b, var_eb)
    rho_u = _safe_ratio(cov_u_ab, np.sqrt(max(var_u_a, 0.0) * max(var_u_b, 0.0)))
    rho_v = _safe_ratio(cov_vf_vg, np.sqrt(max(var_vf, 0.0) * max(var_vg, 0.0)))

    numeric_valid = bool(
        var_u_a > 0.0
        and var_u_b > 0.0
        and var_vf >= -1e-10
        and var_vg >= -1e-10
        and np.isfinite(shared_a)
        and np.isfinite(shared_b)
        and 0.0 <= shared_a <= 1.0
        and 0.0 <= shared_b <= 1.0
    )

    return {
        "n_windows": int(len(idx)),
        "n_elements": int(total),
        "n_seeds": n_seeds,
        "var_eA": var_ea,
        "var_eB": var_eb,
        "varU_A": var_u_a,
        "varU_B": var_u_b,
        "cov_UAB": cov_u_ab,
        "var_Vf": var_vf,
        "var_Vg": var_vg,
        "cov_VfVg": cov_vf_vg,
        "cov_AB": cov_ab,
        "shared_frac_A": shared_a,
        "shared_frac_B": shared_b,
        "Vf_frac": _safe_ratio(var_vf, var_ea),
        "Vg_frac": _safe_ratio(var_vg, var_eb),
        "covU_frac": _safe_ratio(cov_u_ab, cov_ab),
        "rhoU": rho_u,
        "rhoV": rho_v,
        "valid": bool(var_vf >= -1e-10 and var_vg >= -1e-10),
        "numeric_valid": numeric_valid,
        "udominant": bool(
            np.isfinite(shared_a) and np.isfinite(shared_b)
            and shared_a >= 0.3 and shared_b >= 0.3
        ),
    }


def bootstrap_ci(st: dict, n_boot: int = 1000, seed: int = 12345,
                 keys: Optional[list] = None) -> dict:
    """Window block bootstrap confidence intervals for the components."""
    if n_boot <= 0:
        return {}
    if keys is None:
        keys = [
            "varU_A", "varU_B", "cov_UAB", "var_Vf", "var_Vg", "cov_VfVg",
            "shared_frac_A", "shared_frac_B", "covU_frac", "rhoU", "rhoV",
        ]
    rng = np.random.default_rng(seed)
    n_windows = len(st["n_el"])
    draws = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n_windows, n_windows)
        res = components(st, idx)
        for k in keys:
            draws[k].append(res[k])

    out = {}
    for k in keys:
        vals = np.asarray(draws[k], dtype=float)
        vals = vals[np.isfinite(vals)]
        out[k + "_ci95"] = (
            [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
            if vals.size else [None, None]
        )
    return out


def decompose(e_a: np.ndarray, e_b: np.ndarray, n_boot: int = 0,
              seed: int = 12345) -> dict:
    """Convenience wrapper: errors -> statistics -> components (+ CI)."""
    st = window_stats(e_a, e_b)
    point = components(st)
    point.update(bootstrap_ci(st, n_boot=n_boot, seed=seed, keys=None))
    return point


def make_pairings(n_seeds: int, mode: str = "same") -> list:
    """Return seed pairings for the pairing-robustness analysis.

    Parameters
    ----------
    n_seeds : int
        Number of seeds.
    mode : {"same", "other"}
        ``same`` keeps the matched seed pairing (identity).  ``other`` returns
        every non-identity permutation of the second branch, i.e. all
        ``n_seeds! - 1`` alternative pairings.

    Returns
    -------
    list of list of int
        Each element is a permutation ``p`` such that branch-B seed ``i`` is
        paired with branch-A seed ``p[i]``.
    """
    identity = tuple(range(n_seeds))
    if mode == "same":
        return [list(identity)]
    if mode == "other":
        return [list(p) for p in permutations(range(n_seeds)) if p != identity]
    raise ValueError("mode must be 'same' or 'other'")