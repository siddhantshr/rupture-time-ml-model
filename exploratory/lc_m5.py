"""M5 learning curve (exploratory; written and committed before running).

The secondary learning curve (scripts/run_secondary.py) covered M0, M1 and M4; M5 was left out for
time. This adds M5 with exactly the same procedure and draws: it calls the same learning_curve()
function (seed 20261121, n = 5, 10, ..., 75 training alloys, 20 draws each, test on all other
development alloys). The draws depend only on the seed, not on the models, so M5 sees the same
alloy subsets as M0, M1 and M4 did. M1 is rerun only to confirm that: its curve must match
results/secondary_learning_curve.csv exactly.

Comparison with M1 (added before running): because M1 and M5 are scored on the same draws, the
per-draw difference M5 - M1 is paired. Reported per n: mean and sd of the difference, and the share
of draws in which M5 has the lower RMSE.

Fix after a failed first run (it crashed before producing any result): M5 cannot be fitted on very
few alloys (its inner 3-fold tuning leaves too few alloys for its 5-fold residual step; at n = 5 it
raises "3 alloys is fewer than 5 folds"). Such draws are recorded as M5 not fittable (NaN); M5 means
and the paired comparison use the draws where M5 could be fitted, and the count is reported.

Development set only; the holdout is never loaded. Exploratory because it runs after the holdout
was scored (protocol section 2). Usage: uv run python exploratory/lc_m5.py
"""

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

from pathlib import Path

import numpy as np
import pandas as pd

from creep.data import load_development
from creep.features import target
from creep.models import M1CompositionLMP, M5ResidualBoost
from sklearn.base import clone

from creep import SEED
from creep.features import GROUP_COL
from run_secondary import LC_DRAWS, LC_SIZES, learning_curve

OUT = Path("exploratory/results")


def paired_m5_m1(df: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    """Per-draw M5 - M1 RMSE on the same draws as learning_curve() (same rng calls, same order)."""
    alloys = np.unique(df[GROUP_COL])
    rng = np.random.default_rng(SEED)
    rows = []
    for n in LC_SIZES:
        for d in range(LC_DRAWS):
            tr = df[GROUP_COL].isin(rng.choice(alloys, n, replace=False)).to_numpy()
            r = {}
            for name, model in (("M1", M1CompositionLMP()), ("M5", M5ResidualBoost())):
                try:
                    pred = clone(model).fit(df[tr].reset_index(drop=True), y[tr]).predict(df[~tr])
                    r[name] = float(np.sqrt(np.mean((pred - y[~tr]) ** 2)))
                except ValueError:  # too few alloys for M5's inner splits
                    r[name] = np.nan
            rows.append({"n_train_alloys": n, "draw": d, "M1": r["M1"], "M5": r["M5"], "diff": r["M5"] - r["M1"]})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_development(Path("data/clean.csv"), Path("data/holdout_alloys.txt"))
    y = target(df)
    per_draw = paired_m5_m1(df, y)
    per_draw.to_csv(OUT / "lc_m5_per_draw.csv", index=False)
    lc = learning_curve(df, y, {"M1": M1CompositionLMP()})
    assert np.allclose(lc["mean"], per_draw.groupby("n_train_alloys")["M1"].mean())  # same draws

    saved = pd.read_csv("results/secondary_learning_curve.csv")
    m1_new = lc[lc.model == "M1"].set_index("n_train_alloys")["mean"]
    m1_old = saved[saved.model == "M1"].set_index("n_train_alloys")["mean"]
    print("Same draws as the recorded curve (M1 matches):", bool(np.allclose(m1_new, m1_old)))

    m5 = (per_draw.groupby("n_train_alloys")["M5"].agg(["mean", "std", "count"]).reset_index()
          .rename(columns={"count": "draws_fitted"}).assign(model="M5"))
    m5.to_csv(OUT / "lc_m5.csv", index=False)
    table = pd.concat([saved, m5]).pivot(index="n_train_alloys", columns="model", values="mean")
    table["M5 - M1"] = table["M5"] - table["M1"]
    print("\nLearning curve, RMSE on unseen alloys (mean over 20 draws); M0, M1, M4 from the recorded run:")
    print(table.round(3).to_string())
    g = per_draw.groupby("n_train_alloys")
    paired = pd.DataFrame({"M1": g["M1"].mean(), "M5": g["M5"].mean(), "M5 sd": g["M5"].std(),
                           "draws fitted": g["M5"].count(), "M5 - M1": g["diff"].mean(), "diff sd": g["diff"].std(),
                           "M5 wins (share of draws)": g["diff"].apply(lambda d: (d < 0).mean())})
    paired.to_csv(OUT / "lc_m5_vs_m1.csv")
    print("\nM5 vs M1, paired over the same 20 draws:")
    print(paired.round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
