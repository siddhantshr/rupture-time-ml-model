"""Loading the development set (locked holdout removed) and describing it."""

from pathlib import Path

import pandas as pd

from .features import GROUP_COL, LIFE_COL, S_COL, T_COL, validate


def load_development(data: Path, holdout: Path) -> pd.DataFrame:
    df = pd.read_csv(data)
    validate(df)
    if holdout.exists():
        locked = {line.strip() for line in holdout.read_text().splitlines() if line.strip()}
        unknown = locked - set(df[GROUP_COL])
        if unknown:
            raise ValueError(f"holdout alloys not in data: {sorted(unknown)}")
        df = df[~df[GROUP_COL].isin(locked)]
        print(f"Locked holdout: {len(locked)} alloys excluded")
    return df.reset_index(drop=True)


def describe(df: pd.DataFrame) -> dict:
    per_alloy = df.groupby(GROUP_COL).size()
    return {
        "n_tests": len(df),
        "n_alloys": int(per_alloy.size),
        "tests_per_alloy_min_median_max": [int(per_alloy.min()), float(per_alloy.median()), int(per_alloy.max())],
        "temp_C_range": [float(df[T_COL].min()), float(df[T_COL].max())],
        "stress_MPa_range": [float(df[S_COL].min()), float(df[S_COL].max())],
        "life_h_range": [float(df[LIFE_COL].min()), float(df[LIFE_COL].max())],
    }
