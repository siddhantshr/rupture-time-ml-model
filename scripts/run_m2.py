"""Run M2 (ridge on plain features) and compare it with M0 and M1.

Steps: grouped CV for M0, M1 and M2 on identical splits; bootstrap intervals for the
M2 - M1 and M2 - M0 RMSE differences (secondary contrasts); full development fit with
bootstrap intervals for every coefficient; sanity checks.

Usage: uv run python scripts/run_m2.py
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
from creep.expected import EXPECTED, ci_sign
from creep.features import GROUP_COL, target
from creep.metrics import per_repeat, summarize
from creep.models import M0LarsonMiller, M1CompositionLMP, M2PlainRidge
from creep.stats import bootstrap_contrast, bootstrap_fits, intervals

INV_T, LOG_S = "1/T", "log10_stress"


def coefs(m: M2PlainRidge) -> dict:
    return {**m.b_, INV_T: m.b_inv_T_, LOG_S: m.b_log_stress_}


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
    alpha_counts = Counter()
    oof_m2 = repeated_grouped_oof(M2PlainRidge(), *cv_args, on_fit=lambda r, m: alpha_counts.update([m.alpha_]))
    np.save(args.out / "m2_oof.npy", oof_m2)
    per_repeat(y, oof_m2).to_csv(args.out / "m2_cv_per_repeat.csv", index=False)

    cv = {name: summarize(y, oof) for name, oof in [("M0", oof_m0), ("M1", oof_m1), ("M2", oof_m2)]}
    vs_m1 = bootstrap_contrast(y, oof_m2, oof_m1, groups, args.n_boot, SEED)
    vs_m0 = bootstrap_contrast(y, oof_m2, oof_m0, groups, args.n_boot, SEED)

    print("\nGrouped CV RMSE (mean ± sd), same splits:")
    for name, s in cv.items():
        print(f"  {name}: {s.loc['rmse', 'mean']:.3f} ± {s.loc['rmse', 'std']:.3f}")
    print("\nM2 grouped CV:")
    print(cv["M2"].round(3).to_string())
    print(f"alpha chosen in the {sum(alpha_counts.values())} outer folds: {dict(sorted(alpha_counts.items()))}")
    for label, c in [("M2 - M1", vs_m1), ("M2 - M0", vs_m0)]:
        print(f"{label} RMSE: {c['rmse_diff']:+.3f}  95% CI [{c['ci95_low']:+.3f}, {c['ci95_high']:+.3f}]")

    # Full development fit, then coefficient intervals from alloy-bootstrap refits at that alpha.
    full = M2PlainRidge().fit(df, y)
    draws = bootstrap_fits(M2PlainRidge(alphas=(full.alpha_,)), df, y, groups,
                           extract=coefs, n_boot=args.n_boot, seed=SEED)
    ci = intervals(draws)
    table = pd.DataFrame({"coef": pd.Series(coefs(full)), "ci95_low": ci.ci95_low, "ci95_high": ci.ci95_high})
    table = table.loc[list(coefs(full))]
    table["ci_sign"] = [ci_sign(lo, hi) for lo, hi in zip(table.ci95_low, table.ci95_high)]
    table["expected"] = [EXPECTED.get(k, "life falls as T rises: +" if k == INV_T else
                                      "life falls as stress rises: -" if k == LOG_S else "not specified")
                         for k in table.index]
    table["life_factor_per_wt"] = [10.0 ** v if k in full.b_ else np.nan for k, v in table.coef.items()]
    table.to_csv(args.out / "m2_coef.csv")
    print(f"\nFull fit: alpha = {full.alpha_}, intercept = {full.intercept_:.3f}, inner RMSE {full.inner_rmse_}")
    print(table.round(4).to_string())

    physical = {
        "b_inv_T_positive": bool(full.b_inv_T_ > 0),
        "b_log_stress_negative": bool(full.b_log_stress_ < 0),
        "bootstrap_share_b_inv_T_positive": float((draws[INV_T] > 0).mean()),
        "bootstrap_share_b_log_stress_negative": float((draws[LOG_S] < 0).mean()),
    }
    checks = {"physical_signs": physical, "monotonicity": monotonicity(full, df),
              "plausibility_on_data": plausibility(full.predict(df))}
    print("\nSanity checks (M2 full fit):", json.dumps(checks))

    result = {
        "data": summary,
        "seed": SEED,
        "cv": {k: v.to_dict() for k, v in cv.items()},
        "alpha_counts_outer_folds": {str(k): v for k, v in sorted(alpha_counts.items())},
        "contrast_M2_vs_M1": vs_m1,
        "contrast_M2_vs_M0": vs_m0,
        "full_fit": {
            "alpha": full.alpha_,
            "inner_rmse": {str(k): v for k, v in full.inner_rmse_.items()},
            "intercept": full.intercept_,
            "coefficients": table.reset_index(names="feature").to_dict(orient="records"),
        },
        "sanity_checks": checks,
    }
    (args.out / "m2_results.json").write_text(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
