"""M1 Huber fitted on all development data (exploratory, added after the run): sanity checks, which
tests the robust loss down-weights, and its element effects next to M1's.
Usage: uv run python exploratory/r2/inspect_huber.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pathlib import Path

import numpy as np
import pandas as pd

from creep.checks import monotonicity, plausibility
from creep.data import load_development
from creep.features import GROUP_COL, target
from lib import LinearLMP

df = load_development(Path("data/clean.csv"), Path("data/holdout_alloys.txt"))
y = target(df)
m1 = LinearLMP().fit(df, y)
hub = LinearLMP(fit_method="huber").fit(df, y)
print(f"alpha: M1 {m1.alpha_}, Huber {hub.alpha_}")
print("Sanity, M1 Huber:", {**monotonicity(hub, df), **plausibility(hub.predict(df))})

# Recover the final IRLS weights of the Huber fit.
P, C = hub._design(df)
r = y - hub.predict(df)
scale = 1.4826 * np.median(np.abs(r - np.median(r)))
w = np.minimum(1.0, hub.huber_k * scale / np.maximum(np.abs(r), 1e-12))
a = pd.DataFrame({"alloy": df[GROUP_COL], "w": w, "res": r}).groupby("alloy").agg(
    tests=("w", "size"), mean_weight=("w", "mean"), mean_residual=("res", "mean"))
print(f"\nHuber scale {scale:.3f} log10 h; tests with weight < 1: {(w < 1).sum()} of {len(w)}")
print("Most down-weighted alloys:")
print(a.sort_values("mean_weight").head(8).round(3).to_string())


def beta(m):
    """LMP shift per wt% (raw scale), as M1 reports it."""
    mean, sd, coef = m.fit_
    raw = coef[1:] / sd
    return pd.Series(raw[m.degree + 1:], index=list(m.composition_))


b = pd.DataFrame({"M1": beta(m1), "M1 Huber": beta(hub)})
print("\nElement effects (LMP shift per wt%):")
print(b.round(1).to_string())
