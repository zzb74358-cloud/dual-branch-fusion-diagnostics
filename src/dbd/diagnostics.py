"""Reliability flags and the covariance-sign screen.

These helpers turn raw decomposition output into the categorical statements
used in the paper: shared vs. complementary error regimes, U-dominance, and
numerical validity.  They do not estimate anything; they only classify.
"""

from __future__ import annotations

__all__ = [
    "covariance_sign",
    "is_udominant",
    "is_numeric_valid",
    "reliability_flags",
]


def covariance_sign(cov: float, tol: float = 0.0) -> str:
    """Classify a cross-branch covariance.

    Returns ``"shared"`` for positive covariance, ``"complementary"`` for
    negative covariance, and ``"zero"`` when ``|cov| <= tol``.
    """
    if cov is None:
        return "unknown"
    if abs(cov) <= tol:
        return "zero"
    return "shared" if cov > 0.0 else "complementary"


def is_udominant(shared_frac_a: float, shared_frac_b: float,
                 threshold: float = 0.3) -> bool:
    """True when both branches have at least ``threshold`` shared variance."""
    return bool(shared_frac_a >= threshold and shared_frac_b >= threshold)


def is_numeric_valid(var_u_a: float, var_u_b: float,
                     var_vf: float, var_vg: float,
                     shared_a: float, shared_b: float,
                     tol: float = 1e-10) -> bool:
    """Numerical validity of a decomposition (same rule as the paper)."""
    return bool(
        var_u_a > 0.0
        and var_u_b > 0.0
        and var_vf >= -tol
        and var_vg >= -tol
        and 0.0 <= shared_a <= 1.0
        and 0.0 <= shared_b <= 1.0
    )


def reliability_flags(rec: dict, udom_threshold: float = 0.3,
                      sign_tol: float = 0.0) -> dict:
    """Derive all diagnostic flags from a decomposition record.

    Parameters
    ----------
    rec : dict
        A record from :func:`dbd.decomposition.components` or the equivalent
        JSON produced by ``planb_elementwise.py``.
    """
    cov_u = rec.get("cov_UAB")
    cov_v = rec.get("cov_VfVg")
    return {
        "u_dominant": is_udominant(rec.get("shared_frac_A", float("nan")),
                                   rec.get("shared_frac_B", float("nan")),
                                   threshold=udom_threshold),
        "numeric_valid": is_numeric_valid(
            rec.get("varU_A", float("nan")),
            rec.get("varU_B", float("nan")),
            rec.get("var_Vf", float("nan")),
            rec.get("var_Vg", float("nan")),
            rec.get("shared_frac_A", float("nan")),
            rec.get("shared_frac_B", float("nan")),
        ),
        "u_sign": covariance_sign(cov_u, tol=sign_tol) if cov_u is not None else "unknown",
        "v_sign": covariance_sign(cov_v, tol=sign_tol) if cov_v is not None else "unknown",
    }