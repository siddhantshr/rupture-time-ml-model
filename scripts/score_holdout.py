"""Score the locked holdout, once (protocol section 6 and the clarification of 30 Nov).

Each model is refit on all development alloys (same inner tuning as in CV) and predicts the
21 holdout alloys. Holdout alloys are screened by composition only (Hf >= 0.75 or C >= 0.12 wt%)
and scores are given with and without flagged alloys. Refuses to run if results already exist.

Usage: uv run python scripts/score_holdout.py
"""

import argparse
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # see run_m4.py

from pathlib import Path

import numpy as np
import pandas as pd

from creep import SEED
from creep.checks import monotonicity, plausibility
from creep.data import load_development
from creep.features import GROUP_COL, target, validate
from creep.metrics import FACTOR_2, score
from creep.models import M0LarsonMiller, M1CompositionLMP, M2PlainRidge, M4MonotoneBoost, M5ResidualBoost
from creep.stats import bootstrap_contrast

HF_MAX, C_MAX = 0.75, 0.12  # single-crystal screen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/clean.csv"))
    ap.add_argument("--holdout", type=Path, default=Path("data/holdout_alloys.txt"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    out_file = args.out / "holdout_results.json"
    if out_file.exists():
        raise SystemExit(f"{out_file} exists: the holdout is scored once. Not running again.")
    args.out.mkdir(parents=True, exist_ok=True)

    dev = load_development(args.data, args.holdout)
    full = pd.read_csv(args.data)
    validate(full)
    locked = {l.strip() for l in args.holdout.read_text().splitlines() if l.strip()}
    hold = full[full[GROUP_COL].isin(locked)].reset_index(drop=True)
    y_dev, y_hold = target(dev), target(hold)
    g_hold = hold[GROUP_COL].to_numpy()

    alloys = hold.groupby(GROUP_COL).first()
    flagged = sorted(alloys.index[(alloys["Hf"] >= HF_MAX) | (alloys["C"] >= C_MAX)])
    print(f"Holdout: {len(hold)} tests, {hold[GROUP_COL].nunique()} alloys; flagged by screen: {flagged or 'none'}")

    models = {"M0": M0LarsonMiller(), "M1": M1CompositionLMP(), "M2": M2PlainRidge(),
              "M4": M4MonotoneBoost(), "M5": M5ResidualBoost()}
    preds, checks = {}, {}
    for name, m in models.items():
        fitted = m.fit(dev, y_dev)
        preds[name] = fitted.predict(hold)
        checks[name] = {"monotonicity": monotonicity(fitted, hold), "plausibility": plausibility(preds[name])}

    keep = ~np.isin(g_hold, flagged)
    subsets = {"all": np.ones(len(hold), bool)}
    if flagged:
        subsets["screened"] = keep
    scores = {s: {n: score(y_hold[m], p[m]) for n, p in preds.items()} for s, m in subsets.items()}
    for s, d in scores.items():
        w3 = {n: float(np.mean(np.abs(p[subsets[s]] - y_hold[subsets[s]]) <= np.log10(3))) for n, p in preds.items()}
        for n in d:
            d[n]["within_x3"] = w3[n]

    contrasts = {}
    for s, m in subsets.items():
        for new, base in [("M1", "M0"), ("M5", "M1"), ("M4", "M1")]:
            contrasts[f"{s}:{new}-{base}"] = bootstrap_contrast(
                y_hold[m], preds[new][m][None, :], preds[base][m][None, :], g_hold[m], args.n_boot, SEED)

    gen = pd.cut(hold["Re"], [-np.inf, 0.0, 3.999, np.inf], labels=["Re 0", "Re >0 & <4", "Re >=4"])
    by_gen = []
    for lab in gen.cat.categories:
        m = (gen == lab).to_numpy()
        for n, p in preds.items():
            by_gen.append({"group": lab, "model": n, "n_tests": int(m.sum()),
                           "n_alloys": int(len(np.unique(g_hold[m]))), **score(y_hold[m], p[m])})
    by_gen = pd.DataFrame(by_gen)

    pd.set_option("display.width", 200)
    for s, d in scores.items():
        print(f"\nHoldout scores ({s}):")
        print(pd.DataFrame(d).T.round(3).to_string())
    print("\nContrasts on holdout (RMSE difference, 95% CI over holdout alloys):")
    for k, c in contrasts.items():
        print(f"  {k}: {c['rmse_diff']:+.3f} [{c['ci95_low']:+.3f}, {c['ci95_high']:+.3f}]")
    print("\nBy generation:")
    print(by_gen.round(3).to_string(index=False))
    print("\nSanity checks:", json.dumps(checks))

    per_test = hold[[GROUP_COL, "temp_C", "stress_MPa", "life_h", "Re"]].assign(
        log10_life=y_hold, **{f"pred_{n}": p for n, p in preds.items()})
    per_test.to_csv(args.out / "holdout_predictions.csv", index=False)
    out_file.write_text(json.dumps({
        "seed": SEED, "n_tests": len(hold), "n_alloys": int(hold[GROUP_COL].nunique()),
        "flagged": flagged, "scores": scores, "contrasts": contrasts,
        "by_generation": by_gen.to_dict(orient="records"), "sanity_checks": checks,
    }, indent=2, default=float))


if __name__ == "__main__":
    main()
