"""Sanity checks (game plan, section 8). Model-agnostic, so they apply to M0-M5 alike."""

import numpy as np
import pandas as pd

from .features import S_COL, T_COL

MIN_LIFE_H = 0.05  # 3 minutes
MAX_LIFE_H = 1e6  # ~114 years


def _rising_rows(model, df: pd.DataFrame, col: str, grid: np.ndarray, tol: float) -> np.ndarray:
    """For each test, sweep `col` over `grid` with everything else fixed.

    Returns a boolean per test: True if predicted life rises anywhere along the sweep.
    """
    base = df.reset_index(drop=True)
    swept = base.loc[base.index.repeat(len(grid))].copy()
    swept[col] = np.tile(grid, len(base))
    pred = np.asarray(model.predict(swept)).reshape(len(base), len(grid))
    return (np.diff(pred, axis=1) > tol).any(axis=1)


def monotonicity(model, df: pd.DataFrame, n_grid: int = 25, tol: float = 1e-9) -> dict[str, int]:
    """Count tests where predicted life does not fall as T or stress rises across the data range.

    M0 and M1 are not monotone by construction: the quadratic in log stress can
    turn over inside the data range, so they are checked like every other model.
    """
    t_grid = np.linspace(df[T_COL].min(), df[T_COL].max(), n_grid)
    s_grid = np.geomspace(df[S_COL].min(), df[S_COL].max(), n_grid)
    return {
        "n_tests": len(df),
        "life_rises_with_T": int(_rising_rows(model, df, T_COL, t_grid, tol).sum()),
        "life_rises_with_stress": int(_rising_rows(model, df, S_COL, s_grid, tol).sum()),
    }


def plausibility(pred_log10_h: np.ndarray) -> dict[str, int]:
    """Count predictions below minutes or above a century."""
    life = 10.0 ** np.asarray(pred_log10_h)
    return {
        "below_3_min": int((life < MIN_LIFE_H).sum()),
        "above_1e6_h": int((life > MAX_LIFE_H).sum()),
    }
