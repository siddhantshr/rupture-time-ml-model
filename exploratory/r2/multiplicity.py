"""Multiplicity check for round 2 (exploratory, added after the run).

The 13 member-vs-M1 contrasts are 13 looks at the same data, so the best member's 95% interval is
optimistic. This recomputes every contrast with a Bonferroni-adjusted interval (two-sided
alpha = 0.05 / 13) from 20,000 alloy-bootstrap draws, using the saved out-of-fold predictions.
Usage: uv run python exploratory/r2/multiplicity.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pathlib import Path

import numpy as np
import pandas as pd

from creep import SEED
from creep.data import load_development
from creep.features import GROUP_COL, target
from lib import library

R = Path("exploratory/r2/results")
df = load_development(Path("data/clean.csv"), Path("data/holdout_alloys.txt"))
y, groups = target(df), df[GROUP_COL].to_numpy()
names = [n for n, _ in library()]
members = np.load(R / "members_oof.npy")
oofs = {n: members[:, :, j] for j, n in enumerate(names)}
oofs["Ensemble"] = np.load(R / "ensemble_oof.npy")
base = oofs["M1"]

by_alloy = [np.flatnonzero(groups == a) for a in np.unique(groups)]
rng = np.random.default_rng(SEED)
draws = [np.concatenate([by_alloy[i] for i in rng.integers(0, len(by_alloy), len(by_alloy))])
         for _ in range(20000)]


def diff(o, rows):
    rm = lambda p: np.sqrt(np.mean((p[:, rows] - y[rows]) ** 2, axis=1))
    return float(np.mean(rm(o) - rm(base)))


n_looks = len(names) - 1  # members other than M1
q = 100 * 0.05 / n_looks / 2
rows = []
for n, o in oofs.items():
    if n == "M1":
        continue
    d = np.array([diff(o, r) for r in draws])
    lo95, hi95 = np.percentile(d, [2.5, 97.5])
    lob, hib = np.percentile(d, [q, 100 - q])
    rows.append({"model": n, "rmse_diff": diff(o, np.arange(len(y))), "ci95": f"[{lo95:+.3f}, {hi95:+.3f}]",
                 f"bonferroni_ci (x{n_looks})": f"[{lob:+.3f}, {hib:+.3f}]", "better_after_correction": bool(hib < 0)})
out = pd.DataFrame(rows).sort_values("rmse_diff")
print(out.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
out.to_csv(R / "multiplicity.csv", index=False)
