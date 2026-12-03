"""M5 learning curve (exploratory; written and committed before running).

The secondary learning curve (scripts/run_secondary.py) covered M0, M1 and M4; M5 was left out for
time. This adds M5 with exactly the same procedure and draws: it calls the same learning_curve()
function (seed 20261121, n = 5, 10, ..., 75 training alloys, 20 draws each, test on all other
development alloys). The draws depend only on the seed, not on the models, so M5 sees the same
alloy subsets as M0, M1 and M4 did. M1 is rerun only to confirm that: its curve must match
results/secondary_learning_curve.csv exactly.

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
from run_secondary import learning_curve

OUT = Path("exploratory/results")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_development(Path("data/clean.csv"), Path("data/holdout_alloys.txt"))
    y = target(df)
    lc = learning_curve(df, y, {"M1": M1CompositionLMP(), "M5": M5ResidualBoost()})

    saved = pd.read_csv("results/secondary_learning_curve.csv")
    m1_new = lc[lc.model == "M1"].set_index("n_train_alloys")["mean"]
    m1_old = saved[saved.model == "M1"].set_index("n_train_alloys")["mean"]
    print("Same draws as the recorded curve (M1 matches):", bool(np.allclose(m1_new, m1_old)))

    m5 = lc[lc.model == "M5"].reset_index(drop=True)
    m5.to_csv(OUT / "lc_m5.csv", index=False)
    table = pd.concat([saved, m5]).pivot(index="n_train_alloys", columns="model", values="mean")
    table["M5 - M1"] = table["M5"] - table["M1"]
    print("\nLearning curve, RMSE on unseen alloys (mean over 20 draws); M0, M1, M4 from the recorded run:")
    print(table.round(3).to_string())
    print("\nM5 spread over draws (sd):")
    print(m5.set_index("n_train_alloys")["std"].round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
