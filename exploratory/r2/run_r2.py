"""Round 2 run (exploratory): nested grouped CV of the candidate library and ensemble selection
(Part A, new alloys), then calibration with known tests (Part B). See exploratory/r2/PLAN.md.

Development set only; the holdout is never loaded. Outer splits are the same 10 x 5 grouped splits as
M0-M6 (seed 20261121). Usage: uv run python exploratory/r2/run_r2.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ["PYTHONPATH"] = HERE + os.pathsep + os.environ.get("PYTHONPATH", "")  # for joblib workers

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from creep import SEED
from creep.checks import monotonicity, plausibility
from creep.cv import grouped_kfold
from creep.data import describe, load_development
from creep.features import GROUP_COL, T_COL, target
from creep.metrics import FACTOR_2, summarize
from creep.stats import bootstrap_contrast
from lib import FittedEnsemble, library, nested_fold, variance_components


def fmt(c: dict) -> str:
    return f"{c['rmse_diff']:+.3f} [{c['ci95_low']:+.3f}, {c['ci95_high']:+.3f}]"


def subset_rmse(y, oof, mask) -> str:
    err = oof[:, mask] - y[mask]
    return f"{np.sqrt((err**2).mean(axis=1)).mean():.3f} ({100 * (np.abs(err) <= FACTOR_2).mean():.0f}%)"


def calibration(y, oof, groups, k):
    """Part B: reveal k tests of an unseen alloy, shift its other predictions; score the others.

    Each target test's squared error is averaged over every choice of k revealed tests not including
    it, so each test counts once per repeat. Returns RMSE / within x2 for no shift, shrunk and full shift.
    """
    resid_mean = y - oof.mean(axis=0)
    sq = {m: [] for m in ("none", "shrunk", "full")}
    within = {m: [] for m in sq}
    shrink, n_alloys = [], 0
    for a in np.unique(groups):
        idx = np.flatnonzero(groups == a)
        if len(idx) < k + 1:
            continue
        n_alloys += 1
        out = groups != a  # variance components estimated without this alloy
        tau2, s2 = variance_components(resid_mean[out], groups[out])
        s = tau2 / (tau2 + s2 / k)
        shrink.append(s)
        for r in range(oof.shape[0]):
            per_target = {t: {m: [] for m in sq} for t in idx}
            for rev in itertools.combinations(idx, k):
                off = float(np.mean(y[list(rev)] - oof[r, list(rev)]))
                for t in idx:
                    if t in rev:
                        continue
                    e = oof[r, t] - y[t]
                    for m, shift in (("none", 0.0), ("shrunk", s * off), ("full", off)):
                        per_target[t][m].append(e + shift)
            for t in idx:
                for m in sq:
                    errs = np.array(per_target[t][m])
                    sq[m].append(np.mean(errs**2))
                    within[m].append(np.mean(np.abs(errs) <= FACTOR_2))
    return {"k": k, "n_alloys": n_alloys, "n_target_tests": len(sq["none"]) // oof.shape[0],
            "median_shrinkage": float(np.median(shrink)),
            **{m: {"rmse": float(np.sqrt(np.mean(sq[m]))), "within_x2": float(np.mean(within[m]))} for m in sq}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/clean.csv"))
    ap.add_argument("--holdout", type=Path, default=Path("data/holdout_alloys.txt"))
    ap.add_argument("--out", type=Path, default=Path("exploratory/r2/results"))
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--inner", type=int, default=5)
    ap.add_argument("--n-iter", type=int, default=30)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    df = load_development(args.data, args.holdout)
    y = target(df)
    groups = df[GROUP_COL].to_numpy()
    print(json.dumps(describe(df)))
    names = [n for n, _ in library()]
    M = len(names)

    # Same split sequence as creep.cv.repeated_grouped_oof (one rng, one permutation per repeat).
    rng = np.random.default_rng(SEED)
    splits = [(r, tr, te) for r in range(args.repeats) for tr, te in grouped_kfold(groups, args.folds, rng)]
    folds = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(nested_fold)(df, y, tr, te, args.inner, args.n_iter, SEED) for _, tr, te in splits)

    members = np.full((args.repeats, len(y), M), np.nan)
    ens = np.full((args.repeats, len(y)), np.nan)
    best = np.full((args.repeats, len(y)), np.nan)
    weights, inner_rmse, picks = [], [], []
    for (r, _, te), f in zip(splits, folds):
        members[r, te] = f["Q"]
        ens[r, te] = f["Q"] @ f["weights"]
        j = int(np.argmin(f["inner_rmse"]))
        best[r, te] = f["Q"][:, j]
        weights.append(f["weights"]); inner_rmse.append(f["inner_rmse"]); picks.append(names[j])
    assert not np.isnan(members).any() and not np.isnan(ens).any()
    np.save(args.out / "members_oof.npy", members)
    np.save(args.out / "ensemble_oof.npy", ens)
    np.save(args.out / "select_best_oof.npy", best)
    W = pd.DataFrame(weights, columns=names)
    W.to_csv(args.out / "ensemble_weights_per_fold.csv", index=False)

    for name, file in (("M1", "m1_oof.npy"), ("M4", "m4_oof.npy")):
        saved = Path("results") / file
        if saved.exists() and np.load(saved).shape == members[:, :, 0].shape:
            print(f"{name} member matches results/{file}: {np.allclose(np.load(saved), members[:, :, names.index(name)])}")

    oofs = {"Ensemble": ens, "Select best": best, **{n: members[:, :, j] for j, n in enumerate(names)}}
    cv = {n: summarize(y, o) for n, o in oofs.items()}
    table = pd.DataFrame({n: s["mean"] for n, s in cv.items()}).T
    table.insert(1, "rmse_sd", [cv[n].loc["rmse", "std"] for n in cv])
    m1 = oofs["M1"]
    contrasts = {n: bootstrap_contrast(y, o, m1, groups, args.n_boot, SEED) for n, o in oofs.items() if n != "M1"}
    table["vs M1 [95% CI]"] = ["" if n == "M1" else fmt(contrasts[n]) for n in table.index]
    print("\nPart A, grouped CV (mean over 10 repeats). Honest: Ensemble, Select best. Members: 14 looks.")
    print(table.round(3).to_string())

    print("\nMean ensemble weight per member (over 50 outer folds), and how often each was the inner best:")
    print(pd.DataFrame({"mean_weight": W.mean(), "share_of_folds_used": (W > 0).mean(),
                        "select_best_picks": pd.Series(picks).value_counts()}).fillna(0).round(3)
          .sort_values("mean_weight", ascending=False).to_string())

    re, T = df["Re"].to_numpy(), df[T_COL].to_numpy()
    masks = {"Re 0": re == 0, "Re > 0 and < 4": (re > 0) & (re < 4), "Re >= 4": re >= 4,
             "760-950 C": T <= 950, "951-1040 C": (T > 950) & (T <= 1040), "1041-1200 C": T > 1040,
             "all but G017, G035": ~np.isin(groups, ["G017", "G035"])}
    top = table.drop(index=["Ensemble", "Select best"]).sort_values("rmse").index[:3].tolist()
    show = list(dict.fromkeys(["M1", "M4", "Ensemble", "Select best", *top]))
    print("\nRMSE by subset (within x2):")
    print(pd.DataFrame({k: {n: subset_rmse(y, oofs[n], m) for n in show} for k, m in masks.items()}).T
          .assign(tests=[int(m.sum()) for m in masks.values()]).to_string())

    final = FittedEnsemble(df, y, args.inner, args.n_iter, SEED)
    checks = {**monotonicity(final, df), **plausibility(final.predict(df))}
    print("\nEnsemble fitted on all development data, weights:",
          {n: w for n, w in final.weights.items() if w > 0})
    print("Sanity checks:", checks)

    part_b = {base: [calibration(y, oofs[base], groups, k) for k in (1, 2)] for base in ("M1", "Ensemble")}
    print("\nPart B, calibration with k known tests of the alloy (RMSE, within x2; same target tests per row):")
    for base, rows in part_b.items():
        for c in rows:
            print(f"  {base}, k={c['k']}: {c['n_alloys']} alloys, {c['n_target_tests']} target tests, "
                  f"shrinkage {c['median_shrinkage']:.2f} | none {c['none']['rmse']:.3f} ({100 * c['none']['within_x2']:.0f}%)"
                  f" | shrunk {c['shrunk']['rmse']:.3f} ({100 * c['shrunk']['within_x2']:.0f}%)"
                  f" | full {c['full']['rmse']:.3f} ({100 * c['full']['within_x2']:.0f}%)")

    results = {"date": time.strftime("%Y-%m-%d"), "seed": SEED, "seconds": round(time.time() - t0),
               "cv": {n: s.to_dict() for n, s in cv.items()}, "contrasts_vs_M1": contrasts,
               "mean_weights": W.mean().to_dict(), "select_best_picks": pd.Series(picks).value_counts().to_dict(),
               "final_weights": final.weights, "sanity": checks, "part_b": part_b}
    (args.out / "r2_results.json").write_text(json.dumps(results, indent=1, default=float))
    print(f"\nDone in {time.time() - t0:.0f} s; written to {args.out}/")


if __name__ == "__main__":
    sys.exit(main())
