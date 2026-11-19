"""Run M0 (Larson-Miller, fitted C) through repeated grouped CV and the sanity checks.

Usage: uv run python scripts/run_m0.py --data data/clean.csv
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from creep import SEED
from creep.checks import monotonicity, plausibility
from creep.cv import repeated_grouped_oof
from creep.features import GROUP_COL, LIFE_COL, S_COL, T_COL, target, validate
from creep.metrics import per_repeat, summarize
from creep.models import M0LarsonMiller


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/clean.csv"))
    ap.add_argument("--holdout", type=Path, default=Path("data/holdout_alloys.txt"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = load_development(args.data, args.holdout)
    y = target(df)
    groups = df[GROUP_COL].to_numpy()
    summary = describe(df)
    print(json.dumps(summary, indent=2))

    # Grouped CV: scores on alloys the model never saw.
    oof = repeated_grouped_oof(M0LarsonMiller(), df, y, groups, args.folds, args.repeats, SEED)
    print("\nM0 grouped CV (mean ± sd across repeats):")
    print(summarize(y, oof).round(3).to_string())
    np.save(args.out / "m0_oof.npy", oof)
    per_repeat(y, oof).to_csv(args.out / "m0_cv_per_repeat.csv", index=False)

    # Full development fit: the fitted curve, and sanity checks on it.
    m0 = M0LarsonMiller().fit(df, y)
    turnover = m0.turnover_stress_MPa()
    fit = {
        "C": m0.C_,
        "a0_a1_a2": m0.a_.tolist(),
        "turnover_stress_MPa": turnover,
        "turnover_inside_data": bool(turnover is not None and df[S_COL].min() <= turnover <= df[S_COL].max()),
        "monotonicity": monotonicity(m0, df),
        "plausibility_on_data": plausibility(m0.predict(df)),
        "data": summary,
        "seed": SEED,
    }
    print("\nM0 full fit:")
    print(json.dumps(fit, indent=2))
    (args.out / "m0_fit.json").write_text(json.dumps(fit, indent=2))


if __name__ == "__main__":
    main()
