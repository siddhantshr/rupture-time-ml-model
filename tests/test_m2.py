"""Checks of M2 (ridge on plain features) on synthetic data with a known answer."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from creep.checks import monotonicity, plausibility
from creep.cv import repeated_grouped_oof
from creep.features import plain_features, target
from creep.models import ALPHAS, M2PlainRidge, select_alpha

# True plain model: log10 t = B0 + B_T / T + B_S log10(stress) + sum b_i c_i
B0, B_T, B_S = -12.0, 22000.0, -4.0
TRUE_B = {"Re": 0.12, "W": 0.05, "Cr": 0.0}


def synthetic(n_alloys=60, tests_per_alloy=5, noise=0.05, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_alloys):
        comp = {"Re": rng.uniform(0, 6), "W": rng.uniform(0, 9), "Cr": rng.uniform(3, 10)}
        for _ in range(tests_per_alloy):
            T_C = rng.uniform(750, 1100)
            sigma = 10 ** rng.uniform(np.log10(100), np.log10(800))
            log_t = (B0 + B_T / (T_C + 273.15) + B_S * np.log10(sigma)
                     + sum(TRUE_B[e] * comp[e] for e in comp) + rng.normal(0, noise))
            rows.append({"alloy": f"A{k:02d}", "temp_C": T_C, "stress_MPa": sigma,
                         "life_h": 10**log_t, **comp})
    df = pd.DataFrame(rows)
    return df[(df.life_h > 0.1) & (df.life_h < 1e6)].reset_index(drop=True)


def test_recovers_plain_model():
    df = synthetic()
    m = M2PlainRidge().fit(df, target(df))
    assert m.b_["Re"] == pytest.approx(0.12, abs=0.02)
    assert m.b_["W"] == pytest.approx(0.05, abs=0.015)
    assert abs(m.b_["Cr"]) < 0.02
    assert m.b_inv_T_ == pytest.approx(B_T, rel=0.05)
    assert m.b_log_stress_ == pytest.approx(B_S, abs=0.2)
    assert m.alpha_ in ALPHAS


def test_alpha_zero_is_ols():
    df = synthetic()
    y = target(df)
    m = M2PlainRidge(alphas=(0.0,)).fit(df, y)
    X = plain_features(df, m.elements_)
    np.testing.assert_allclose(m.predict(df), LinearRegression().fit(X, y).predict(X), atol=1e-8)


def test_huge_alpha_predicts_the_mean():
    """Every feature is penalised, so infinite shrinkage leaves only the intercept."""
    df = synthetic()
    y = target(df)
    m = M2PlainRidge(alphas=(1e12,)).fit(df, y)
    np.testing.assert_allclose(m.predict(df), y.mean(), atol=1e-6)


def test_inner_tuning_uses_only_training_alloys():
    df = synthetic()
    y = target(df)
    train = df.alloy < "A40"
    a = M2PlainRidge().fit(df[train], y[train])
    df2 = df.copy()
    df2.loc[~train, "life_h"] = 1.0
    b = M2PlainRidge().fit(df2[train], target(df2)[train])
    assert a.alpha_ == b.alpha_
    np.testing.assert_array_equal(a.coef_, b.coef_)


def test_same_seed_same_result():
    df = synthetic()
    y, g = target(df), df.alloy.to_numpy()
    a = repeated_grouped_oof(M2PlainRidge(), df, y, g, n_repeats=2, seed=5)
    b = repeated_grouped_oof(M2PlainRidge(), df, y, g, n_repeats=2, seed=5)
    np.testing.assert_array_equal(a, b)


def test_select_alpha_single_value_skips_tuning():
    Z = np.random.default_rng(0).normal(size=(20, 3))
    alpha, rmse = select_alpha(Z, Z[:, 0], np.repeat(np.arange(5), 4), np.ones(3, bool), (2.0,), 3, 0)
    assert alpha == 2.0 and rmse == {}


def test_sanity_checks_pass():
    df = synthetic()
    m = M2PlainRidge().fit(df, target(df))
    assert m.b_inv_T_ > 0 and m.b_log_stress_ < 0
    mono = monotonicity(m, df)
    assert mono["life_rises_with_T"] == 0 and mono["life_rises_with_stress"] == 0
    assert plausibility(m.predict(df)) == {"below_3_min": 0, "above_1e6_h": 0}
