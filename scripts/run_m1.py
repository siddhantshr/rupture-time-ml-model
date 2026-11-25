"""Run M1 (composition-shifted Larson-Miller) and compare it with M0.

Steps: grouped CV for M0 and M1 on identical splits; bootstrap interval for the
M1 - M0 RMSE difference; full development fit with bootstrap intervals for each
beta_i; collinearity diagnostics; grouped-element robustness check; sanity checks.

Usage: uv run python scripts/run_m1.py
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
from creep.features import GROUP_COL, GROUPED, composition_features, physics_features, single_elements, target
from creep.metrics import per_repeat, summarize
from creep.models import M0LarsonMiller, M1CompositionLMP
from creep.stats import bootstrap_contrast, bootstrap_fits, intervals, vif

# Expected sign of beta, committed in docs/protocol.md section 7 (before any M1 result).
EXPECTED = {
    "Re": "+ (largest)", "W": "+", "Ta": "+", "Al": "+", "Mo": "+ (< W)",
    "Ti": "small", "Cr": "small or -", "Co": "small or -",
    "Al+Ti+Ta": "+", "Re+W+Mo": "+",
}
REF_T_K = 1000 + 273.15  # for reading beta as a life factor per wt%


def ci_sign(low: float, high: float) -> str:
    if low > 0:
        return "positive"
    if high < 0:
        return "negative"
    return "includes 0"


def run_variant(name, model, df, y, groups, args, oof_m0):
    """Grouped CV + contrast vs M0 + full fit + coefficient bootstrap for one M1 variant."""
    alpha_counts = Counter()
    oof = repeated_grouped_oof(model, df, y, groups, args.folds, args.repeats, SEED,
                               on_fit=lambda r, m: alpha_counts.update([m.alpha_]))
    np.save(args.out / f"{name}_oof.npy", oof)
    per_repeat(y, oof).to_csv(args.out / f"{name}_cv_per_repeat.csv", index=False)
    cv = summarize(y, oof)
    contrast = bootstrap_contrast(y, oof, oof_m0, groups, args.n_boot, SEED)

    full = model.fit(df, y)  # alpha chosen by grouped CV on all development alloys
    fixed = M1CompositionLMP(alphas=(full.alpha_,), composition=full.composition_)
    draws = bootstrap_fits(fixed, df, y, groups,
                           extract=lambda m: {**m.beta_, "LMP_C": m.C_}, n_boot=args.n_boot, seed=SEED)
    ci = intervals(draws)
    beta = pd.DataFrame({
        "beta_LMP_per_wt": pd.Series(full.beta_),
        "ci95_low": ci["ci95_low"],
        "ci95_high": ci["ci95_high"],
    }).loc[list(full.beta_)]
    beta["ci_sign"] = [ci_sign(lo, hi) for lo, hi in zip(beta.ci95_low, beta.ci95_high)]
    beta["expected"] = [EXPECTED.get(k, "not specified") for k in beta.index]
    beta["life_factor_per_wt_at_1000C"] = 10.0 ** (beta.beta_LMP_per_wt / REF_T_K)
    beta.to_csv(args.out / f"{name}_beta.csv")

    print(f"\n===== {name} =====")
    print("Grouped CV (mean ± sd across repeats):")
    print(cv.round(3).to_string())
    print(f"alpha chosen in the {sum(alpha_counts.values())} outer folds: {dict(sorted(alpha_counts.items()))}")
    print(f"{name} - M0 RMSE: {contrast['rmse_diff']:+.3f}  95% CI [{contrast['ci95_low']:+.3f}, {contrast['ci95_high']:+.3f}]")
    print(f"Full fit: alpha = {full.alpha_}, C = {full.C_:.2f} "
          f"(95% CI {ci.loc['LMP_C', 'ci95_low']:.2f} to {ci.loc['LMP_C', 'ci95_high']:.2f}), inner RMSE {full.inner_rmse_}")
    print(beta.round(3).to_string())

    return full, {
        "cv": cv.to_dict(),
        "alpha_counts_outer_folds": {str(k): v for k, v in sorted(alpha_counts.items())},
        "contrast_vs_M0": contrast,
        "full_fit": {
            "alpha": full.alpha_,
            "inner_rmse": {str(k): v for k, v in full.inner_rmse_.items()},
            "C": full.C_,
            "C_ci95": [float(ci.loc["LMP_C", "ci95_low"]), float(ci.loc["LMP_C", "ci95_high"])],
            "a0_a1_a2": full.a_.tolist(),
            "beta": beta.reset_index(names="feature").to_dict(orient="records"),
        },
    }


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

    # M0 on the same splits (same seed), so the contrast is paired.
    oof_m0 = repeated_grouped_oof(M0LarsonMiller(), df, y, groups, args.folds, args.repeats, SEED)
    print("\nM0 grouped CV RMSE (same splits):", round(float(summarize(y, oof_m0).loc["rmse", "mean"]), 3))

    m1, out_m1 = run_variant("m1", M1CompositionLMP(), df, y, groups, args, oof_m0)
    _, out_grouped = run_variant("m1_grouped", M1CompositionLMP(composition=GROUPED), df, y, groups, args, oof_m0)

    # Collinearity of the M1 design and the Re-W link across alloys.
    comp = single_elements(df)
    X = np.column_stack([physics_features(df), composition_features(df, comp)])
    vifs = vif(X, ["1/T", "s/T", "s^2/T"] + [f"{e}/T" for e in comp])
    per_alloy = df.groupby(GROUP_COL)[list(comp)].first()
    re_w = float(per_alloy["Re"].corr(per_alloy["W"]))
    print("\nVIF of M1 features:")
    print(vifs.round(1).to_string())
    print(f"Re-W correlation across alloys: {re_w:.2f}")

    checks = {"monotonicity": monotonicity(m1, df), "plausibility_on_data": plausibility(m1.predict(df))}
    print("\nSanity checks (M1 full fit):", json.dumps(checks))

    result = {
        "data": summary,
        "seed": SEED,
        "m0_cv_same_splits": summarize(y, oof_m0).to_dict(),
        "m1": out_m1,
        "m1_grouped": out_grouped,
        "vif_m1_features": vifs.to_dict(),
        "re_w_corr_across_alloys": re_w,
        "sanity_checks_m1": checks,
    }
    (args.out / "m1_results.json").write_text(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
