"""NumPy-only diagnostics for two-branch time-series forecasters."""

from .decomposition import (
    bootstrap_ci,
    components,
    decompose,
    make_pairings,
    window_stats,
)
from .diagnostics import (
    covariance_sign,
    is_numeric_valid,
    is_udominant,
    reliability_flags,
)
from .fusion import (
    alpha_star,
    curvature,
    dilution_average,
    gamma_metrics,
    gdn,
    gain,
    mse_curve,
)
from .io import load_csv, load_json, load_json_dir, write_csv

__all__ = [
    "window_stats",
    "components",
    "bootstrap_ci",
    "decompose",
    "make_pairings",
    "mse_curve",
    "alpha_star",
    "curvature",
    "gain",
    "dilution_average",
    "gdn",
    "gamma_metrics",
    "covariance_sign",
    "is_udominant",
    "is_numeric_valid",
    "reliability_flags",
    "load_json",
    "load_json_dir",
    "load_csv",
    "write_csv",
]

__version__ = "0.1.0"