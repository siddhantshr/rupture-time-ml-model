"""Random vs grouped-by-alloy CV for the models run so far, plus a 'known alloy' reference.

Added 2026-11-29, after the M0, M1, M2 and M5 results (exploratory extension). The protocol
pre-declares this comparison for M4 only (section 8); here it is run for every model already
fitted, so the poster can show how much ordinary random splits overstate accuracy.

- Grouped: the same repeated grouped 5-fold CV by alloy used for every result (same seed).
- Random: ordinary 5-fold CV over tests, 10 repeats, so an alloy's other tests can sit in
  training. Inner tuning inside each model is unchanged.
- Known alloy: Larson-Miller curve plus one LMP offset per alloy, scored by exact
  leave-one-out on tests from alloys with >= 2 tests: predicting a new condition for an
  alloy already seen, the situation a random split mostly measures.

Development set only. Usage: uv run python scripts/run_split_compare.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

from creep import SEED
from creep.cv import repeated_grouped_oof
from creep.data import load_development
from creep.features import GROUP_COL, kelvin, log_stress, target
from creep.metrics import FACTOR_2, summarize
from creep.models import M0LarsonMiller, M1CompositionLMP, M2PlainRidge, M5ResidualBoost

FACTOR_3 = np.log10(3.0)


def repeated_random_oof(model, df: pd.DataFrame, y: np.ndarray, n_splits: int, n_repeats: int, seed: int) -> np.ndarray:
    """Ordinary (ungrouped) repeated K-fold over tests; shape (n_repeats, n_tests)."""
    rng = np.random.default_rng(seed)
    oof = np.full((n_repeats, len(df)), np.nan)
    for r in range(n_repeats):
        for test in np.array_split(rng.permutation(len(df)), n_splits):
            train = np.setdiff1d(np.arange(len(df)), test)
            oof[r, test] = clone(model).fit(df.iloc[train], y[train]).predict(df.iloc[test])
    assert not np.isnan(oof).any()
    return oof


def known_alloy_loo(df: pd.DataFrame, y: np.ndarray) -> dict:
    """log t = b0 + (a1 s + a2 s^2)/T + d_alloy/T; exact LOO on alloys with >= 2 tests."""
    groups = df[GROUP_COL].to_numpy()
    T, s = kelvin(df), log_stress(df)
    D = pd.get_dummies(groups).to_numpy(float)
    Z = np.column_stack([np.ones(len(df)), s / T, s**2 / T, D / T[:, None]])
    coef, *_ = np.linalg.lstsq(Z, y, rcond=None)
    resid = y - Z @ coef
    h = np.einsum("ij,ji->i", Z, np.linalg.pinv(Z))
    counts = pd.Series(groups).map(pd.Series(groups).value_counts()).to_numpy()
    multi = counts >= 2
    loo = resid[multi] / (1 - h[multi])
    return {
        "n_tests": int(multi.sum()),
        "n_alloys": int(len(np.unique(groups[multi]))),
        "rmse": float(np.sqrt(np.mean(loo**2))),
        "within_x2": float(np.mean(np.abs(loo) <= FACTOR_2)),
        "within_x3": float(np.mean(np.abs(loo) <= FACTOR_3)),
        "mae": float(np.mean(np.abs(loo))),
        "r2_vs_dev_sd": float(1 - np.mean(loo**2) / y.var()),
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
    print(f"Development set: {len(df)} tests, {len(np.unique(groups))} alloys; SD of log10 life {y.std():.3f}")

    models = {"M0": M0LarsonMiller(), "M1": M1CompositionLMP(), "M2": M2PlainRidge(), "M5": M5ResidualBoost()}
    rows = []
    for name, model in models.items():
        for split in ("grouped", "random"):
            if split == "grouped":
                oof = repeated_grouped_oof(model, df, y, groups, args.folds, args.repeats, SEED)
            else:
                oof = repeated_random_oof(model, df, y, args.folds, args.repeats, SEED)
            sm = summarize(y, oof)
            w3 = [np.mean(np.abs(o - y) <= FACTOR_3) for o in oof]
            rows.append({
                "model": name, "split": split,
                **{f"{k}_mean": float(sm.loc[k, "mean"]) for k in sm.index},
                **{f"{k}_sd": float(sm.loc[k, "std"]) for k in sm.index},
                "within_x3_mean": float(np.mean(w3)),
            })
            print(f"{name} {split:7s} RMSE {sm.loc['rmse', 'mean']:.3f} ± {sm.loc['rmse', 'std']:.3f}  "
                  f"within x2 {sm.loc['within_x2', 'mean']:.1%}  within x3 {np.mean(w3):.1%}  R2 {sm.loc['r2', 'mean']:.3f}")

    known = known_alloy_loo(df, y)
    print("\nKnown-alloy reference (exact LOO):", json.dumps({k: round(v, 3) for k, v in known.items()}))

    out = {"seed": SEED, "folds": args.folds, "repeats": args.repeats, "dev_sd_log10_life": float(y.std()),
           "cv": rows, "known_alloy_loo": known}
    (args.out / "split_compare.json").write_text(json.dumps(out, indent=2))
    print(f"\nWrote {args.out / 'split_compare.json'}")


if __name__ == "__main__":
    main()
