"""Secondary analyses (protocol section 8), pre-declared; written and committed before running.

1. Error by temperature: development tests split into temperature thirds (tertiles of temp_C);
   RMSE and within x2 per third, per model, from the usual grouped CV (mean ± sd over repeats).
2. Error by alloy generation: Re 0 / > 0 and < 4 / >= 4 wt% (the generation bins used to
   stratify the holdout); same metrics per model.
3. Learning curve: train on n = 5, 10, ..., 75 randomly drawn development alloys, test on all
   the other development alloys; 20 draws per n; RMSE on the test tests, mean ± sd over draws.
   Models M0, M1 and M4 (M5 left out for time).

Models in 1-2: M0, M1, M2, M4, M5, all on the same grouped splits (seed 20261121).
Development set only. Usage: uv run python scripts/run_secondary.py
"""

import argparse
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # see run_m4.py

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

from creep import SEED
from creep.cv import repeated_grouped_oof
from creep.data import load_development
from creep.features import GROUP_COL, T_COL, target
from creep.metrics import FACTOR_2
from creep.models import M0LarsonMiller, M1CompositionLMP, M2PlainRidge, M4MonotoneBoost, M5ResidualBoost

LC_SIZES = list(range(5, 80, 5))
LC_DRAWS = 20


def by_subgroup(y: np.ndarray, oofs: dict, labels: pd.Series) -> pd.DataFrame:
    rows = []
    for name, oof in oofs.items():
        for lab in labels.cat.categories:
            m = (labels == lab).to_numpy()
            err = oof[:, m] - y[m]
            rmse = np.sqrt(np.mean(err**2, axis=1))
            w2 = np.mean(np.abs(err) <= FACTOR_2, axis=1)
            rows.append({"model": name, "group": str(lab), "n_tests": int(m.sum()),
                         "rmse_mean": rmse.mean(), "rmse_sd": rmse.std(ddof=1),
                         "within_x2_mean": w2.mean()})
    return pd.DataFrame(rows)


def learning_curve(df: pd.DataFrame, y: np.ndarray, models: dict) -> pd.DataFrame:
    alloys = np.unique(df[GROUP_COL])
    rng = np.random.default_rng(SEED)
    rows = []
    for n in LC_SIZES:
        for d in range(LC_DRAWS):
            train_alloys = rng.choice(alloys, n, replace=False)
            tr = df[GROUP_COL].isin(train_alloys).to_numpy()
            for name, model in models.items():
                pred = clone(model).fit(df[tr].reset_index(drop=True), y[tr]).predict(df[~tr])
                rows.append({"n_train_alloys": n, "draw": d, "model": name,
                             "rmse": float(np.sqrt(np.mean((pred - y[~tr]) ** 2)))})
    out = pd.DataFrame(rows)
    return out.groupby(["model", "n_train_alloys"])["rmse"].agg(["mean", "std"]).reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/clean.csv"))
    ap.add_argument("--holdout", type=Path, default=Path("data/holdout_alloys.txt"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = load_development(args.data, args.holdout)
    y = target(df)
    groups = df[GROUP_COL].to_numpy()
    cv_args = (df, y, groups, args.folds, args.repeats, SEED)
    models = {"M0": M0LarsonMiller(), "M1": M1CompositionLMP(), "M2": M2PlainRidge(),
              "M4": M4MonotoneBoost(), "M5": M5ResidualBoost()}
    oofs = {name: repeated_grouped_oof(m, *cv_args) for name, m in models.items()}

    thirds = pd.qcut(df[T_COL], 3)
    gen = pd.cut(df["Re"], [-np.inf, 0.0, 3.999, np.inf], labels=["Re 0", "Re >0 & <4", "Re >=4"])
    by_T = by_subgroup(y, oofs, thirds)
    by_gen = by_subgroup(y, oofs, gen)
    by_T.to_csv(args.out / "secondary_by_temperature.csv", index=False)
    by_gen.to_csv(args.out / "secondary_by_generation.csv", index=False)
    pd.set_option("display.width", 200)
    print("Temperature thirds (°C):", [str(c) for c in thirds.cat.categories])
    print(by_T.round(3).to_string(index=False))
    print("\nAlloy generation:")
    print(by_gen.round(3).to_string(index=False))

    lc = learning_curve(df, y, {k: models[k] for k in ("M0", "M1", "M4")})
    lc.to_csv(args.out / "secondary_learning_curve.csv", index=False)
    print("\nLearning curve (RMSE on unseen alloys, mean ± sd over draws):")
    print(lc.pivot(index="n_train_alloys", columns="model", values="mean").round(3).to_string())

    (args.out / "secondary_results.json").write_text(json.dumps({
        "seed": SEED,
        "temperature_thirds": [str(c) for c in thirds.cat.categories],
        "by_temperature": by_T.to_dict(orient="records"),
        "by_generation": by_gen.to_dict(orient="records"),
        "learning_curve": lc.to_dict(orient="records"),
    }, indent=2, default=float))


if __name__ == "__main__":
    main()
