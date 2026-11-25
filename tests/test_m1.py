"""Checks of M1, the bootstrap helpers and VIF on synthetic data with a known answer."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from creep.checks import monotonicity, plausibility
from creep.cv import repeated_grouped_oof
from creep.features import composition_features, physics_features, target
from creep.metrics import score
from creep.models import M0LarsonMiller, M1CompositionLMP
from creep.stats import bootstrap_contrast, bootstrap_fits, intervals, vif

TRUE_C = 20.0
TRUE_A = (35000.0, -1500.0, -600.0)
TRUE_BETA = {"Re": 300.0, "W": 100.0, "Cr": 0.0}  # LMP shift per wt%


def synthetic(n_alloys=60, tests_per_alloy=5, noise=0.05, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_alloys):
        comp = {"Re": rng.uniform(0, 6), "W": rng.uniform(0, 9), "Cr": rng.uniform(3, 10)}
        shift = sum(TRUE_BETA[e] * comp[e] for e in comp)
        for _ in range(tests_per_alloy):
            T_C = rng.uniform(750, 1100)
            sigma = 10 ** rng.uniform(np.log10(100), np.log10(800))
            s, T = np.log10(sigma), T_C + 273.15
            lmp = TRUE_A[0] + TRUE_A[1] * s + TRUE_A[2] * s**2 + shift
            log_t = lmp / T - TRUE_C + rng.normal(0, noise)
            rows.append({"alloy": f"A{k:02d}", "temp_C": T_C, "stress_MPa": sigma,
                         "life_h": 10**log_t, **comp})
    df = pd.DataFrame(rows)
    return df[(df.life_h > 0.1) & (df.life_h < 1e6)].reset_index(drop=True)


def test_recovers_composition_effects():
    df = synthetic()
    m = M1CompositionLMP().fit(df, target(df))
    assert m.beta_["Re"] == pytest.approx(300, abs=40)
    assert m.beta_["W"] == pytest.approx(100, abs=30)
    assert abs(m.beta_["Cr"]) < 30
    assert m.alpha_ in (0.01, 0.1, 1.0, 10.0, 100.0)


def test_alpha_zero_is_ols():
    df = synthetic()
    y = target(df)
    m = M1CompositionLMP(alphas=(0.0,)).fit(df, y)
    X = np.column_stack([physics_features(df), composition_features(df, m.composition_)])
    ols = LinearRegression().fit(X, y)
    np.testing.assert_allclose(m.predict(df), ols.predict(X), atol=1e-8)


def test_huge_alpha_gives_back_m0():
    df = synthetic()
    y = target(df)
    m1 = M1CompositionLMP(alphas=(1e12,)).fit(df, y)
    m0 = M0LarsonMiller().fit(df, y)
    assert max(abs(b) for b in m1.beta_.values()) < 1e-3
    np.testing.assert_allclose(m1.predict(df), m0.predict(df), atol=1e-6)


def test_m1_beats_m0_when_composition_matters():
    df = synthetic()
    y, g = target(df), df.alloy.to_numpy()
    oof0 = repeated_grouped_oof(M0LarsonMiller(), df, y, g, n_repeats=2)
    oof1 = repeated_grouped_oof(M1CompositionLMP(), df, y, g, n_repeats=2)
    c = bootstrap_contrast(y, oof1, oof0, g, n_boot=200)
    assert c["new_better"] and c["rmse_diff"] < 0
    assert score(y, oof1[0])["rmse"] < 0.1


def test_inner_tuning_uses_only_training_alloys():
    """The fitted model must be identical whatever the lives of alloys it was not given."""
    df = synthetic()
    y = target(df)
    train = df.alloy < "A40"
    a = M1CompositionLMP().fit(df[train], y[train])
    df2 = df.copy()
    df2.loc[~train, "life_h"] = 1.0  # change only the excluded alloys
    b = M1CompositionLMP().fit(df2[train], target(df2)[train])
    assert a.alpha_ == b.alpha_
    np.testing.assert_array_equal(a.coef_, b.coef_)


def test_same_seed_same_result():
    df = synthetic()
    y, g = target(df), df.alloy.to_numpy()
    a = repeated_grouped_oof(M1CompositionLMP(), df, y, g, n_repeats=2, seed=5)
    b = repeated_grouped_oof(M1CompositionLMP(), df, y, g, n_repeats=2, seed=5)
    np.testing.assert_array_equal(a, b)


def test_contrast_is_zero_for_identical_predictions():
    rng = np.random.default_rng(0)
    y = rng.normal(size=50)
    g = np.repeat(np.arange(10), 5)
    oof = y + rng.normal(0, 0.3, size=(3, 50))
    c = bootstrap_contrast(y, oof, oof, g, n_boot=100)
    assert c["rmse_diff"] == 0 and c["ci95_low"] == 0 and c["ci95_high"] == 0
    assert not c["new_better"] and not c["new_worse"]


def test_grouped_composition_features():
    df = synthetic()
    comp = {"Re+W": ["Re", "W"], "Cr": ["Cr"]}
    m = M1CompositionLMP(composition=comp).fit(df, target(df))
    assert list(m.beta_) == ["Re+W", "Cr"]
    X = composition_features(df, comp)
    np.testing.assert_allclose(X[:, 0], (df.Re + df.W) / (df.temp_C + 273.15))


def test_coefficient_bootstrap_covers_truth():
    df = synthetic()
    y, g = target(df), df.alloy.to_numpy()
    draws = bootstrap_fits(M1CompositionLMP(alphas=(0.01,)), df, y, g,
                           extract=lambda m: m.beta_, n_boot=200)
    ci = intervals(draws)
    assert ci.loc["Re", "ci95_low"] > 0
    assert ci.loc["Cr", "ci95_low"] < 0 < ci.loc["Cr", "ci95_high"]


def test_vif():
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=500)
    X = np.column_stack([x1, x1 + rng.normal(0, 0.1, 500), rng.normal(size=500)])
    v = vif(X, ["a", "b", "c"])
    assert v["a"] > 50 and v["b"] > 50 and v["c"] < 1.1


def test_sanity_checks_pass():
    df = synthetic()
    m = M1CompositionLMP().fit(df, target(df))
    mono = monotonicity(m, df)
    assert mono["life_rises_with_T"] == 0 and mono["life_rises_with_stress"] == 0
    assert plausibility(m.predict(df)) == {"below_3_min": 0, "above_1e6_h": 0}
