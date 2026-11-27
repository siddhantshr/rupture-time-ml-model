"""Checks of M5 (M1 + boosted residuals) on synthetic data with a known answer."""

import numpy as np
import pandas as pd

from creep.cv import repeated_grouped_oof
from creep.features import target
from creep.metrics import score
from creep.models import M1CompositionLMP, M5ResidualBoost, oof_residuals

TRUE_C = 20.0
TRUE_A = (35000.0, -1500.0, -600.0)
TRUE_BETA = {"Re": 300.0, "W": 100.0, "Cr": 0.0}
FAST = dict(residual_splits=3)  # keeps the tests quick


def synthetic(nonlinear=0.0, n_alloys=40, tests_per_alloy=5, noise=0.05, seed=0) -> pd.DataFrame:
    """Larson-Miller truth with composition shift, plus an optional threshold interaction
    (+nonlinear log10 h when Re > 3 wt% and T > 950 C) that a linear model cannot capture."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_alloys):
        comp = {"Re": rng.uniform(0, 6), "W": rng.uniform(0, 9), "Cr": rng.uniform(3, 10)}
        shift = sum(TRUE_BETA[e] * comp[e] for e in comp)
        for _ in range(tests_per_alloy):
            T_C = rng.uniform(750, 1100)
            sigma = 10 ** rng.uniform(np.log10(100), np.log10(800))
            s, T = np.log10(sigma), T_C + 273.15
            log_t = (TRUE_A[0] + TRUE_A[1] * s + TRUE_A[2] * s**2 + shift) / T - TRUE_C
            log_t += nonlinear * (comp["Re"] > 3 and T_C > 950) + rng.normal(0, noise)
            rows.append({"alloy": f"A{k:02d}", "temp_C": T_C, "stress_MPa": sigma,
                         "life_h": 10**log_t, **comp})
    df = pd.DataFrame(rows)
    return df[(df.life_h > 0.1) & (df.life_h < 1e6)].reset_index(drop=True)


def cv_rmse(model, df):
    y, g = target(df), df.alloy.to_numpy()
    return score(y, repeated_grouped_oof(model, df, y, g, n_repeats=1)[0])["rmse"]


def test_m5_learns_what_m1_misses():
    df = synthetic(nonlinear=0.4)
    assert cv_rmse(M5ResidualBoost(**FAST), df) < cv_rmse(M1CompositionLMP(), df) - 0.03


def test_m5_does_little_harm_when_physics_is_right():
    df = synthetic(nonlinear=0.0)
    assert cv_rmse(M5ResidualBoost(**FAST), df) < cv_rmse(M1CompositionLMP(), df) + 0.02


def test_residuals_are_out_of_fold():
    """Raising one alloy's lives by 1 must raise its residuals by exactly 1: its prediction
    comes from a model that never saw it. In-sample residuals would rise by less."""
    df = synthetic()
    y = target(df)
    r = oof_residuals(M1CompositionLMP(), df, y, 5, seed=3)
    y2 = y.copy()
    a = (df.alloy == "A07").to_numpy()
    y2[a] += 1.0
    r2 = oof_residuals(M1CompositionLMP(), df, y2, 5, seed=3)
    np.testing.assert_allclose(r2[a] - r[a], 1.0, atol=1e-9)


def test_tuning_uses_only_training_alloys_and_grid():
    df = synthetic(nonlinear=0.4)
    y = target(df)
    train = df.alloy < "A28"
    a = M5ResidualBoost(**FAST).fit(df[train], y[train])
    df2 = df.copy()
    df2.loc[~train, "life_h"] = 1.0
    b = M5ResidualBoost(**FAST).fit(df2[train], target(df2)[train])
    assert a.n_trees_ in (100, 300) and a.n_trees_ == b.n_trees_
    np.testing.assert_array_equal(a.predict(df), b.predict(df))


def test_same_seed_same_result():
    df = synthetic(nonlinear=0.4)
    y = target(df)
    a = M5ResidualBoost(**FAST).fit(df, y).predict(df)
    b = M5ResidualBoost(**FAST).fit(df, y).predict(df)
    np.testing.assert_array_equal(a, b)


def test_backbone_is_m1():
    """M5's prediction = its M1 backbone + the booster's correction; the backbone equals a standalone M1."""
    df = synthetic()
    y = target(df)
    m5 = M5ResidualBoost(n_trees=(100,), **FAST).fit(df, y)
    np.testing.assert_allclose(m5.predict(df), m5.m1_.predict(df) + m5.correction(df))
    np.testing.assert_array_equal(m5.m1_.predict(df), M1CompositionLMP().fit(df, y).predict(df))
