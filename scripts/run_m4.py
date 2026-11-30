"""Run M4 (gradient boosting, monotone in T and stress) and its pre-declared checks.

Steps: grouped CV for M0, M1 and M4 on identical splits; bootstrap intervals for M4 - M1 and
M4 - M0 (secondary contrasts); grouped-element robustness check (section 4); shuffled-target
control (section 8); M4 under random vs grouped splits (section 8); full development fit with
SHAP ranking and dependence data for T, stress and Re (section 7); sanity checks.

Usage: uv run python scripts/run_m4.py
"""

import argparse
import json
import os

# One thread: with ~160 rows per fit, OpenMP overhead makes 8 threads ~17x slower. Results unchanged.
os.environ.setdefault("OMP_NUM_THREADS", "1")
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import shap

from creep import SEED
from creep.checks import monotonicity, plausibility
from creep.cv import repeated_grouped_oof, repeated_random_oof
from creep.data import describe, load_development
from creep.features import GROUP_COL, GROUPED, S_COL, T_COL, target
from creep.metrics import per_repeat, summarize
from creep.models import M0LarsonMiller, M1CompositionLMP, M4MonotoneBoost
from creep.stats import bootstrap_contrast

RE_BINS = [-0.01, 0.01, 2.5, 3.5, 4.5, 10.0]  # 0, (0-2.5], ~3, ~4, >4.5 wt% Re


def fmt(c: dict) -> str:
    return f"{c['rmse_diff']:+.3f}  95% CI [{c['ci95_low']:+.3f}, {c['ci95_high']:+.3f}]"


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

    # Same splits (same seed) for every model, so contrasts are paired.
    cv_args = (df, y, groups, args.folds, args.repeats, SEED)
    oof_m0 = repeated_grouped_oof(M0LarsonMiller(), *cv_args)
    oof_m1 = repeated_grouped_oof(M1CompositionLMP(), *cv_args)
    chosen = Counter()
    oof_m4 = repeated_grouped_oof(M4MonotoneBoost(), *cv_args,
                                  on_fit=lambda r, m: chosen.update([f"depth {m.depth_}, {m.n_trees_} trees"]))
    np.save(args.out / "m4_oof.npy", oof_m4)
    per_repeat(y, oof_m4).to_csv(args.out / "m4_cv_per_repeat.csv", index=False)

    cv = {name: summarize(y, oof) for name, oof in [("M0", oof_m0), ("M1", oof_m1), ("M4", oof_m4)]}
    vs_m1 = bootstrap_contrast(y, oof_m4, oof_m1, groups, args.n_boot, SEED)
    vs_m0 = bootstrap_contrast(y, oof_m4, oof_m0, groups, args.n_boot, SEED)

    print("\nGrouped CV RMSE (mean ± sd), same splits:")
    for name, s in cv.items():
        print(f"  {name}: {s.loc['rmse', 'mean']:.3f} ± {s.loc['rmse', 'std']:.3f}")
    print("\nM4 grouped CV:")
    print(cv["M4"].round(3).to_string())
    print(f"chosen in the {sum(chosen.values())} outer folds: {dict(sorted(chosen.items()))}")
    print(f"M4 - M1 RMSE: {fmt(vs_m1)}")
    print(f"M4 - M0 RMSE: {fmt(vs_m0)}")

    # Grouped-element robustness check (section 4).
    oof_m4g = repeated_grouped_oof(M4MonotoneBoost(composition=GROUPED), *cv_args)
    cv_m4g = summarize(y, oof_m4g)
    m4g_vs_m0 = bootstrap_contrast(y, oof_m4g, oof_m0, groups, args.n_boot, SEED)
    m4g_vs_m1 = bootstrap_contrast(y, oof_m4g, oof_m1, groups, args.n_boot, SEED)
    print("\nM4 grouped-element check:")
    print(cv_m4g.round(3).to_string())
    print(f"M4 grouped - M0 RMSE: {fmt(m4g_vs_m0)}")
    print(f"M4 grouped - M1 RMSE: {fmt(m4g_vs_m1)}")

    # Shuffled-target control (section 8): lives permuted across all tests.
    y_shuf = np.random.default_rng(SEED).permutation(y)
    oof_shuf = repeated_grouped_oof(M4MonotoneBoost(), df, y_shuf, groups, args.folds, args.repeats, SEED)
    cv_shuf = summarize(y_shuf, oof_shuf)
    print("\nShuffled-target control (R² should be about 0 or below):")
    print(cv_shuf.round(3).to_string())

    # Random vs grouped splits (section 8, pre-declared for M4).
    oof_rand = repeated_random_oof(M4MonotoneBoost(), df, y, args.folds, args.repeats, SEED)
    cv_rand = summarize(y, oof_rand)
    print("\nM4 random 5-fold CV:")
    print(cv_rand.round(3).to_string())

    # Full development fit.
    full = M4MonotoneBoost().fit(df, y)
    names = full.feature_names_
    Z = full.features(df)
    explainer = shap.TreeExplainer(full.booster_)
    sv = explainer.shap_values(Z)
    max_add_err = float(np.abs(sv.sum(axis=1) + explainer.expected_value - full.predict(df)).max())
    ranking = pd.Series(np.abs(sv).mean(axis=0), index=names).sort_values(ascending=False)
    ranking.to_csv(args.out / "m4_shap_ranking.csv", header=["mean_abs_shap"])
    dep = pd.DataFrame({"alloy": groups, "temp_C": df[T_COL], "stress_MPa": df[S_COL], "Re": df["Re"],
                        "shap_inv_T": sv[:, names.index("1/T")],
                        "shap_log_stress": sv[:, names.index("log10 stress")],
                        "shap_Re": sv[:, names.index("Re")]})
    dep.to_csv(args.out / "m4_shap_dependence.csv", index=False)
    re_bins = dep.groupby(pd.cut(dep["Re"], RE_BINS), observed=True)["shap_Re"].agg(["count", "mean"])
    print(f"\nFull fit: depth {full.depth_}, {full.n_trees_} trees; inner RMSE "
          f"{ {f'{d},{t}': round(v, 3) for (d, t), v in full.inner_rmse_.items()} }")
    print(f"SHAP additivity check, max |sum - prediction|: {max_add_err:.2e}")
    print("SHAP global ranking (mean |SHAP|, log10 h):")
    print(ranking.round(3).to_string())
    print("Mean SHAP of Re by Re content (does the effect level off?):")
    print(re_bins.round(3).to_string())

    checks = {"monotonicity": monotonicity(full, df), "plausibility_on_data": plausibility(full.predict(df))}
    print("\nSanity checks (M4 full fit):", json.dumps(checks))

    result = {
        "data": summary,
        "seed": SEED,
        "cv": {k: v.to_dict() for k, v in cv.items()},
        "chosen_outer_folds": dict(sorted(chosen.items())),
        "contrast_M4_vs_M1": vs_m1,
        "contrast_M4_vs_M0": vs_m0,
        "grouped_element_check": {"cv": cv_m4g.to_dict(), "vs_M0": m4g_vs_m0, "vs_M1": m4g_vs_m1},
        "shuffled_target": cv_shuf.to_dict(),
        "random_split": cv_rand.to_dict(),
        "full_fit": {
            "depth": full.depth_, "n_trees": full.n_trees_,
            "inner_rmse": {f"{d},{t}": v for (d, t), v in full.inner_rmse_.items()},
            "shap_ranking": ranking.to_dict(),
            "shap_additivity_max_err": max_add_err,
            "shap_Re_by_Re_content": {str(k): v for k, v in re_bins["mean"].items()},
        },
        "sanity_checks": checks,
    }
    (args.out / "m4_results.json").write_text(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
