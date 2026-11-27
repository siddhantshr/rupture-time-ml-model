"""Run M5 (M1 + boosted residuals) and the second primary contrast, M5 vs M1.

Steps: grouped CV for M0, M1 and M5 on identical splits; bootstrap intervals for
M5 - M1 (primary) and M5 - M0; size of the booster's correction; full development fit
with the booster's feature importances; sanity checks.

Usage: uv run python scripts/run_m5.py
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from creep import SEED
from creep.checks import monotonicity, plausibility
from creep.cv import repeated_grouped_oof
from creep.data import describe, load_development
from creep.features import GROUP_COL, target
from creep.metrics import per_repeat, summarize
from creep.models import M0LarsonMiller, M1CompositionLMP, M5ResidualBoost
from creep.stats import bootstrap_contrast


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/clean.csv"))
    ap.add_argument("--holdout", type=Path, default=Path("data/holdout_alloys.txt"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = load_development(args.data, args.holdout)
    y = target(df)
    groups = df[GROUP_COL].to_numpy()
    summary = describe(df)
    print(json.dumps(summary, indent=2))

    # All three models on the same splits (same seed), so the contrasts are paired.
    cv_args = (df, y, groups, args.folds, args.repeats, SEED)
    oof_m0 = repeated_grouped_oof(M0LarsonMiller(), *cv_args)
    oof_m1 = repeated_grouped_oof(M1CompositionLMP(), *cv_args)
    tree_counts = Counter()
    oof_m5 = repeated_grouped_oof(M5ResidualBoost(), *cv_args, on_fit=lambda r, m: tree_counts.update([m.n_trees_]))
    np.save(args.out / "m5_oof.npy", oof_m5)
    per_repeat(y, oof_m5).to_csv(args.out / "m5_cv_per_repeat.csv", index=False)

    cv = {name: summarize(y, oof) for name, oof in [("M0", oof_m0), ("M1", oof_m1), ("M5", oof_m5)]}
    vs_m1 = bootstrap_contrast(y, oof_m5, oof_m1, groups, args.n_boot, SEED)
    vs_m0 = bootstrap_contrast(y, oof_m5, oof_m0, groups, args.n_boot, SEED)

    # M5's backbone in each fold is the same M1 fit as the standalone M1 (same data, same seed),
    # so the out-of-fold difference is exactly the booster's correction on unseen alloys.
    corr_oof = np.abs(oof_m5 - oof_m1)
    correction = {
        "oof_mean_abs": float(corr_oof.mean()),
        "oof_p95_abs": float(np.percentile(corr_oof, 95)),
        "oof_max_abs": float(corr_oof.max()),
    }

    print("\nGrouped CV RMSE (mean ± sd), same splits:")
    for name, s in cv.items():
        print(f"  {name}: {s.loc['rmse', 'mean']:.3f} ± {s.loc['rmse', 'std']:.3f}")
    print("\nM5 grouped CV:")
    print(cv["M5"].round(3).to_string())
    print(f"trees chosen in the {sum(tree_counts.values())} outer folds: {dict(sorted(tree_counts.items()))}")
    for label, c in [("M5 - M1 (primary)", vs_m1), ("M5 - M0", vs_m0)]:
        print(f"{label} RMSE: {c['rmse_diff']:+.3f}  95% CI [{c['ci95_low']:+.3f}, {c['ci95_high']:+.3f}]")
    print("Booster correction on unseen alloys (log10 h):", json.dumps({k: round(v, 3) for k, v in correction.items()}))

    full = M5ResidualBoost().fit(df, y)
    names = full.elements_ + ["1/T", "log10_stress"]
    importance = pd.Series(full.booster_.feature_importances_, index=names).sort_values(ascending=False)
    importance.to_csv(args.out / "m5_importance.csv", header=["importance"])
    corr_full = full.correction(df)
    print(f"\nFull fit: {full.n_trees_} trees, inner RMSE {full.inner_rmse_}, M1 alpha {full.m1_.alpha_}")
    print(f"Full-fit correction on development data: mean |c| = {np.abs(corr_full).mean():.3f}, max |c| = {np.abs(corr_full).max():.3f}")
    print("Booster feature importances (exploratory):")
    print(importance.round(3).to_string())

    checks = {"monotonicity": monotonicity(full, df), "plausibility_on_data": plausibility(full.predict(df))}
    print("\nSanity checks (M5 full fit):", json.dumps(checks))

    result = {
        "data": summary,
        "seed": SEED,
        "cv": {k: v.to_dict() for k, v in cv.items()},
        "trees_chosen_outer_folds": {str(k): v for k, v in sorted(tree_counts.items())},
        "contrast_M5_vs_M1_primary": vs_m1,
        "contrast_M5_vs_M0": vs_m0,
        "correction_oof": correction,
        "full_fit": {
            "n_trees": full.n_trees_,
            "inner_rmse": {str(k): v for k, v in full.inner_rmse_.items()},
            "m1_alpha": full.m1_.alpha_,
            "correction_mean_abs": float(np.abs(corr_full).mean()),
            "correction_max_abs": float(np.abs(corr_full).max()),
            "booster_importance": importance.to_dict(),
        },
        "sanity_checks": checks,
    }
    (args.out / "m5_results.json").write_text(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
