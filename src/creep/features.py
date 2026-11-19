"""Physics-informed features (game plan, section 4)."""

import numpy as np
import pandas as pd

GROUP_COL = "alloy"
T_COL = "temp_C"
S_COL = "stress_MPa"
LIFE_COL = "life_h"
REQUIRED = [GROUP_COL, T_COL, S_COL, LIFE_COL]


def kelvin(df: pd.DataFrame) -> np.ndarray:
    return df[T_COL].to_numpy(float) + 273.15


def log_stress(df: pd.DataFrame) -> np.ndarray:
    return np.log10(df[S_COL].to_numpy(float))


def target(df: pd.DataFrame) -> np.ndarray:
    """log10 rupture life in hours."""
    return np.log10(df[LIFE_COL].to_numpy(float))


def physics_features(df: pd.DataFrame) -> np.ndarray:
    """Feature set P: 1/T, s/T, s^2/T with s = log10(stress in MPa), T in kelvin.

    From T (C + log10 t) = a0 + a1 s + a2 s^2, which rearranges to
    log10 t = a0/T + a1 s/T + a2 s^2/T - C.
    """
    T = kelvin(df)
    s = log_stress(df)
    return np.column_stack([1.0 / T, s / T, s**2 / T])


def validate(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if df[REQUIRED].isna().any().any():
        raise ValueError("NaNs in required columns")
    for c in (S_COL, LIFE_COL):
        if (df[c] <= 0).any():
            raise ValueError(f"{c} must be positive")
    if (kelvin(df) <= 0).any():
        raise ValueError("temperature below absolute zero; is temp_C really in °C?")
