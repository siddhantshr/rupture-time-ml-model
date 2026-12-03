"""Run M6 (exploratory, after the holdout) on the development set: exploratory/m6_plan.md.

Grouped CV (same 10 x 5 splits, seed 20261121) for M1, M4, M6L, M6M and the M6 stack; paired alloy
bootstrap contrasts with M1 (M6 - M1 is the headline); breakdowns by Re generation, temperature third
and the four common conditions; hyperparameter choices and stack weights across folds; full development
fit with sanity checks. The locked holdout is never loaded.

Usage: uv run python exploratory/run_m6.py
"""

import argparse
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # as in run_m4.py: much faster on data this small
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from creep import SEED
from creep.checks import monotonicity, plausibility
from creep.cv import repeated_grouped_oof
from creep.data import describe, load_development
from creep.features import GROUP_COL, S_COL, T_COL, target
from creep.metrics import FACTOR_2, per_repeat, summarize
from creep.models import M1CompositionLMP, M4MonotoneBoost
from creep.stats import bootstrap_contrast
from m6 import M6LocalM1, M6MixedM1, M6Stack

COMMON = [(871.0, 552.0), (982.0, 276.0), (1040.0, 137.2), (1093.0, 138.0)]


def fmt(c: dict) -> str:
    return f"{c['rmse_diff']:+.3f}  95% CI [{c['ci95_low']:+.3f}, {c['ci95_high']:+.3f}]"


def subset_scores(y, oof, mask) -> dict:
    """RMSE and within x2 on a subset of tests, per repeat, averaged over repeats."""
    err = oof[:, mask] - y[mask]
    return {"n_tests": int(mask.sum()),
            "rmse": float(np.sqrt((err**2).mean(axis=1)).mean()),
            "within_x2": float((np.abs(err) <= FACTOR_2).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/clean.csv"))
    ap.add_argument("--holdout", type=Path, default=Path("data/holdout_alloys.txt"))
    ap.add_argument("--out", type=Path, default=Path("exploratory/results"))
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = load_development(args.data, args.holdout)
    y = target(df)
    groups = df[GROUP_COL].to_numpy()
    print(json.dumps(describe(df), indent=2))
    cv_args = (df, y, groups, args.folds, args.repeats, SEED)

    chosen = {k: Counter() for k in ("M6L", "M6M", "M6 weights", "M6 inner M6L", "M6 inner M6M")}
    weight_sums = Counter()

    def on_stack(r, m):
        chosen["M6 weights"].update([" ".join(f"{n}={w:.1f}" for n, w in m.weights_.items())])
        weight_sums.update(m.weights_)
        for n, est in m.fitted_:
            if n == "M6L":
                chosen["M6 inner M6L"].update([str(est.params_)])
            if n == "M6M":
                chosen["M6 inner M6M"].update([f"lam={est.lam_}, alpha={est.alpha_}"])

    models = {
        "M1": (M1CompositionLMP(), None),
        "M4": (M4MonotoneBoost(), None),
        "M6L": (M6LocalM1(), lambda r, m: chosen["M6L"].update([str(m.params_)])),
        "M6M": (M6MixedM1(), lambda r, m: chosen["M6M"].update([f"lam={m.lam_}, alpha={m.alpha_}"])),
        "M6": (M6Stack(), on_stack),
    }
    oof, seconds = {}, {}
    for name, (model, cb) in models.items():
        t0 = time.time()
        oof[name] = repeated_grouped_oof(model, *cv_args, on_fit=cb)
        seconds[name] = round(time.time() - t0, 1)
        np.save(args.out / f"{name.lower()}_oof.npy", oof[name])
        per_repeat(y, oof[name]).to_csv(args.out / f"{name.lower()}_cv_per_repeat.csv", index=False)
        print(f"{name}: grouped CV done in {seconds[name]} s")

    # The recomputed M1 and M4 must match the recorded runs (same code, data and splits).
    for name in ("M1", "M4"):
        saved = Path("results") / f"{name.lower()}_oof.npy"
        if saved.exists() and np.load(saved).shape == oof[name].shape:
            print(f"{name} matches results/{saved.name}: {np.allclose(np.load(saved), oof[name])}")

    cv = {n: summarize(y, o) for n, o in oof.items()}
    table = pd.DataFrame({n: s["mean"] for n, s in cv.items()}).T
    table["rmse_sd"] = [cv[n].loc["rmse", "std"] for n in cv]
    print("\nGrouped CV (mean over repeats), same splits:")
    print(table.round(3).to_string())

    contrasts = {f"{n} - M1": bootstrap_contrast(y, oof[n], oof["M1"], groups, args.n_boot, SEED)
                 for n in ("M6", "M6L", "M6M", "M4")}
    contrasts["M6 - M4"] = bootstrap_contrast(y, oof["M6"], oof["M4"], groups, args.n_boot, SEED)
    print("\nContrasts (RMSE difference, 95% alloy-bootstrap interval; M6 - M1 is the headline):")
    for k, c in contrasts.items():
        print(f"  {k}: {fmt(c)}")

    re = df["Re"].to_numpy()
    T = df[T_COL].to_numpy()
    masks = {
        "Re 0": re == 0, "Re > 0 and < 4": (re > 0) & (re < 4), "Re >= 4": re >= 4,
        "760-950 C": T <= 950, "951-1040 C": (T > 950) & (T <= 1040), "1041-1200 C": T > 1040,
        **{f"{t:.0f} C / {s:g} MPa": (T == t) & (df[S_COL].to_numpy() == s) for t, s in COMMON},
    }
    breakdown = {k: {n: subset_scores(y, o, m) for n, o in oof.items()} for k, m in masks.items()}
    print("\nRMSE by subset (within x2 in brackets):")
    rows = {k: {n: f"{v['rmse']:.3f} ({100 * v['within_x2']:.0f}%)" for n, v in d.items()} for k, d in breakdown.items()}
    print(pd.DataFrame(rows).T.assign(n=[breakdown[k]["M1"]["n_tests"] for k in rows]).to_string())

    print("\nChoices across the outer folds:")
    for k, c in chosen.items():
        print(f"  {k}: {dict(c.most_common())}")
    n_fits = args.repeats * args.folds
    mean_w = {n: round(v / n_fits, 3) for n, v in weight_sums.items()}
    print(f"  M6 mean weights: {mean_w}")

    # Full development fit and sanity checks (section 8 of the protocol).
    full = {"M6L": M6LocalM1().fit(df, y), "M6M": M6MixedM1().fit(df, y), "M6": M6Stack().fit(df, y)}
    checks = {n: {**monotonicity(m, df), **plausibility(m.predict(df))} for n, m in full.items()}
    full_info = {"M6L": {"params": list(full["M6L"].params_)},
                 "M6M": {"lam": full["M6M"].lam_, "alpha": full["M6M"].alpha_},
                 "M6": {"weights": full["M6"].weights_, "inner_rmse": full["M6"].inner_rmse_,
                        "inner_base_rmse": full["M6"].inner_base_rmse_}}
    print("\nFull development fit:", json.dumps(full_info, indent=1))
    print("Sanity checks:", json.dumps(checks, indent=1))

    results = {
        "date": time.strftime("%Y-%m-%d"), "seed": SEED, "seconds": seconds,
        "cv": {n: s.to_dict() for n, s in cv.items()},
        "contrasts": contrasts, "breakdown": breakdown,
        "choices": {k: dict(c) for k, c in chosen.items()}, "mean_stack_weights": mean_w,
        "full_fit": full_info, "sanity": checks,
    }
    (args.out / "m6_results.json").write_text(json.dumps(results, indent=1, default=float))
    print(f"\nWritten to {args.out}/")


if __name__ == "__main__":
    main()
