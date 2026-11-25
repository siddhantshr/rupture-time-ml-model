"""Bootstrap over alloys and collinearity diagnostics (game plan, sections 6 and 7)."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone

from . import SEED


def _rows_by_alloy(groups: np.ndarray) -> list[np.ndarray]:
    return [np.flatnonzero(groups == a) for a in np.unique(groups)]


def _resample(rows_by_alloy: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Draw alloys with replacement; return all their test rows."""
    picks = rng.integers(0, len(rows_by_alloy), len(rows_by_alloy))
    return np.concatenate([rows_by_alloy[i] for i in picks])


def bootstrap_contrast(
    y: np.ndarray,
    oof_new: np.ndarray,
    oof_base: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 2000,
    seed: int = SEED,
) -> dict:
    """RMSE(new) - RMSE(base) on out-of-fold predictions, with a 95% interval over alloys.

    oof_* have shape (n_repeats, n_tests) and must come from the same CV splits.
    The difference is computed per repeat and averaged over repeats. Negative = new is better.
    """
    if oof_new.shape != oof_base.shape:
        raise ValueError("out-of-fold arrays must have the same shape")

    def diff(rows: np.ndarray) -> float:
        rmse_new = np.sqrt(np.mean((oof_new[:, rows] - y[rows]) ** 2, axis=1))
        rmse_base = np.sqrt(np.mean((oof_base[:, rows] - y[rows]) ** 2, axis=1))
        return float(np.mean(rmse_new - rmse_base))

    by_alloy = _rows_by_alloy(groups)
    rng = np.random.default_rng(seed)
    draws = np.array([diff(_resample(by_alloy, rng)) for _ in range(n_boot)])
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "rmse_diff": diff(np.arange(len(y))),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "new_better": bool(high < 0),
        "new_worse": bool(low > 0),
        "n_boot": n_boot,
    }


def bootstrap_fits(
    model,
    df: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    extract: Callable[[object], dict],
    n_boot: int = 2000,
    seed: int = SEED,
) -> pd.DataFrame:
    """Refit `model` on alloy-bootstrap samples; one row of extract(fitted) per draw."""
    by_alloy = _rows_by_alloy(groups)
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_boot):
        idx = _resample(by_alloy, rng)
        rows.append(extract(clone(model).fit(df.iloc[idx], y[idx])))
    return pd.DataFrame(rows)


def intervals(draws: pd.DataFrame) -> pd.DataFrame:
    """2.5% and 97.5% percentiles of each column of bootstrap draws."""
    return draws.quantile([0.025, 0.975]).T.set_axis(["ci95_low", "ci95_high"], axis=1)


def vif(X: np.ndarray, names: list[str]) -> pd.Series:
    """Variance inflation factor of each column: 1 / (1 - R^2 of it on the others)."""
    out = {}
    for j, name in enumerate(names):
        others = np.column_stack([np.ones(len(X)), np.delete(X, j, axis=1)])
        resid = X[:, j] - others @ np.linalg.lstsq(others, X[:, j], rcond=None)[0]
        r2 = 1.0 - resid.var() / X[:, j].var()
        out[name] = np.inf if r2 >= 1.0 else 1.0 / (1.0 - r2)
    return pd.Series(out, name="VIF")
