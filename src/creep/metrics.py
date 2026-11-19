"""Metrics on log10 rupture life (game plan, section 6)."""

import numpy as np
import pandas as pd

FACTOR_2 = np.log10(2.0)  # ≈ 0.301 in log10 hours


def score(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = pred - y
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "within_x2": float(np.mean(np.abs(err) <= FACTOR_2)),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1.0 - np.sum(err**2) / np.sum((y - y.mean()) ** 2)),
    }


def per_repeat(y: np.ndarray, oof: np.ndarray) -> pd.DataFrame:
    """One row of metrics per CV repeat."""
    return pd.DataFrame([score(y, p) for p in oof])


def summarize(y: np.ndarray, oof: np.ndarray) -> pd.DataFrame:
    """Mean and standard deviation of each metric across repeats."""
    return per_repeat(y, oof).agg(["mean", "std"]).T
