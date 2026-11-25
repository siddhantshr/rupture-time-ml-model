"""Physics-informed features (game plan, section 4)."""

import numpy as np
import pandas as pd

GROUP_COL = "alloy"
T_COL = "temp_C"
S_COL = "stress_MPa"
LIFE_COL = "life_h"
REQUIRED = [GROUP_COL, T_COL, S_COL, LIFE_COL]

# Alloying elements in data/clean.csv (wt%; Ni is the balance and is left out).
ELEMENTS = ["Re", "Co", "Al", "Ti", "W", "Mo", "Cr", "Ta", "C", "B", "Y", "Nb", "Hf"]

# Grouped feature set for the robustness check (game plan, section 4).
GROUPED = {
    "Al+Ti+Ta": ["Al", "Ti", "Ta"],  # gamma-prime formers
    "Re+W+Mo": ["Re", "W", "Mo"],  # refractory elements
    "Re": ["Re"],
    "Cr": ["Cr"],
    "Co": ["Co"],
}


def single_elements(df: pd.DataFrame) -> dict[str, list[str]]:
    """One composition feature per element present in df."""
    return {e: [e] for e in ELEMENTS if e in df.columns}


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


def composition_features(df: pd.DataFrame, composition: dict[str, list[str]]) -> np.ndarray:
    """Composition/T features: for each named group, (sum of its elements' wt%) / T.

    From T (C + log10 t) = a0 + a1 s + a2 s^2 + sum_i beta_i c_i: dividing by T gives
    features c_i / T, and beta_i is the master-curve (LMP) shift per wt% of group i.
    """
    T = kelvin(df)
    cols = [df[elems].to_numpy(float).sum(axis=1) for elems in composition.values()]
    return np.column_stack(cols) / T[:, None]


def plain_features(df: pd.DataFrame, elements: list[str]) -> np.ndarray:
    """Plain feature set (game plan, section 4): element wt%, then 1/T, log10 stress.

    Used by M2, M3, M4 and M5's correction. No Larson-Miller structure.
    """
    return np.column_stack([df[elements].to_numpy(float), 1.0 / kelvin(df), log_stress(df)])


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
