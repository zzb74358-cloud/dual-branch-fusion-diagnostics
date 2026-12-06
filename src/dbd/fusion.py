"""Scalar fusion algebra: alpha-MSE law, alpha*, G/D/N, and gamma*.

Notation follows the paper.  For branch errors ``e_A`` and ``e_B`` define the
per-window moments

    a = E[e_A^2],  b = E[e_B^2],  c = E[e_A e_B].

With the affine readout ``out(alpha) = alpha * out_A + (1 - alpha) * out_B``
the fusion MSE obeys the exact quadratic law

    MSE(alpha) = alpha^2 a + (1 - alpha)^2 b + 2 alpha (1 - alpha) c.

This module also implements the gauge zero-crossing ``gamma*`` used in the
scale-sensitivity analysis.  All functions are NumPy/math only.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

__all__ = [
    "mse_curve",
    "alpha_star",
    "curvature",
    "gain",
    "dilution_average",
    "gdn",
    "gamma_metrics",
]


def mse_curve(alpha: float, a: float, b: float, c: float) -> float:
    """Exact fusion MSE at mixing weight ``alpha``."""
    return float(alpha * alpha * a
                 + (1.0 - alpha) * (1.0 - alpha) * b
                 + 2.0 * alpha * (1.0 - alpha) * c)


def curvature(a: float, b: float, c: float) -> float:
    """Second-order coefficient of the MSE parabola (``d = a + b - 2c``)."""
    return float(a + b - 2.0 * c)


def alpha_star(a: float, b: float, c: float) -> float:
    """Closed-form minimiser of :func:`mse_curve`, when the parabola is convex.

    Returns ``nan`` when the curvature ``a + b - 2c`` is non-positive or when
    the denominator is numerically zero.
    """
    den = curvature(a, b, c)
    if den <= 0.0 or not np.isfinite(den):
        return float("nan")
    return float((b - c) / den)


def gain(best_endpoint_mse: float, fusion_mse: float) -> float:
    """Within-model gain ``G = MSE(best endpoint) - MSE(fusion)``.

    Positive values mean fusion improves over the better of the two same-weight
    endpoint predictions.
    """
    return float(best_endpoint_mse - fusion_mse)


def dilution_average(endpoint_a0: float, endpoint_a1: float,
                     indep_a: float, indep_b: float) -> float:
    """Average dilution cost of joint training over the two branches.

    ``D = 0.5 * [(endpoint_A - indep_A) + (endpoint_B - indep_B)]``.
    Positive values mean the jointly trained endpoints are worse than the
    corresponding independently trained branches.
    """
    return float(0.5 * ((endpoint_a0 - indep_a) + (endpoint_a1 - indep_b)))


def gdn(best_endpoint_mse: float, fusion_mse: float,
        endpoint_a0: float, endpoint_a1: float,
        indep_a: float, indep_b: float) -> dict:
    """Return the ``G``, ``D``, ``N = G - D`` decomposition.

    ``N`` is the net advantage of fusion over the better independent branch;
    equivalently ``N ~= best_indep - fusion`` (positive = fusion is better).
    The exact equality of the two expressions follows from the definitions of
    ``G`` and ``D`` and is checked in the tests when both inputs are supplied.
    """
    g = gain(best_endpoint_mse, fusion_mse)
    d = dilution_average(endpoint_a0, endpoint_a1, indep_a, indep_b)
    best_indep = min(indep_a, indep_b)
    return {
        "G": g,
        "D": d,
        "N": g - d,
        "best_endpoint": float(best_endpoint_mse),
        "best_indep": float(best_indep),
        "fusion_vs_best_indep": float(fusion_mse - best_indep),
    }


def gamma_metrics(a: float, b: float, c: float,
                  mean_a: float = 0.0, mean_b: float = 0.0,
                  centered: bool = False) -> dict:
    """Gauge zero-crossing ``gamma*`` and the covariance-sign labels.

    ``r = -(e_A + e_B)/2`` and ``D = (e_A - e_B)/2``.  With raw moments,

        Var(r) = (a + b + 2c) / 4
        Var(D) = (a + b - 2c) / 4
        gamma* = sqrt(Var(r) / Var(D))

    ``centered=True`` subtracts the mean components
    ``((mean_a + mean_b)/2)^2`` and ``((mean_a - mean_b)/2)^2`` respectively.
    The fusion is labelled *shared* when ``Var(r) - gamma^2 Var(D) > 0``.
    """
    a = float(a)
    b = float(b)
    c = float(c)
    var_r = (a + b + 2.0 * c) / 4.0
    var_d = (a + b - 2.0 * c) / 4.0
    if centered:
        var_r -= ((mean_a + mean_b) / 2.0) ** 2
        var_d -= ((mean_a - mean_b) / 2.0) ** 2
    if var_d <= 0.0 or not np.isfinite(var_d):
        return {"gamma": float("nan"), "shared_at_g1": None,
                "shared_at_g05": None, "flip": None,
                "var_r": var_r, "var_d": var_d}
    gamma = math.sqrt(var_r / var_d)
    shared_g1 = bool(var_r - var_d > 0.0)
    shared_g05 = bool(var_r - 0.25 * var_d > 0.0)
    return {
        "gamma": float(gamma),
        "shared_at_g1": shared_g1,
        "shared_at_g05": shared_g05,
        "flip": bool(shared_g1 != shared_g05),
        "var_r": float(var_r),
        "var_d": float(var_d),
    }