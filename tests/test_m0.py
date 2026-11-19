"""Checks of M0 and the CV harness on synthetic data with a known answer."""

import numpy as np
import pandas as pd
import pytest

from creep.checks import monotonicity, plausibility
from creep.cv import grouped_kfold, repeated_grouped_oof
from creep.features import target
from creep.metrics import FACTOR_2, score
from creep.models import M0LarsonMiller

TRUE_C = 20.0
TRUE_A = (35000.0, -1500.0, -600.0)  # LMP falls with stress over 100-800 MPa


def synthetic(n_alloys=30, tests_per_alloy=12, noise=0.1, alloy_sd=0.0, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_alloys):
        offset = rng.normal(0, alloy_sd)
        for _ in range(tests_per_alloy):
            T_C = rng.uniform(750, 1100)
            sigma = 10 ** rng.uniform(np.log10(100), np.log10(800))
            s, T = np.log10(sigma), T_C + 273.15
            lmp = TRUE_A[0] + TRUE_A[1] * s + TRUE_A[2] * s**2
            log_t = lmp / T - TRUE_C + offset + rng.normal(0, noise)
            rows.append({"alloy": f"A{k:02d}", "temp_C": T_C, "stress_MPa": sigma, "life_h": 10**log_t})
    df = pd.DataFrame(rows)
    return df[(df.life_h > 0.1) & (df.life_h < 1e5)].reset_index(drop=True)


def test_recovers_fitted_C():
    df = synthetic(noise=0.05)
    m = M0LarsonMiller().fit(df, target(df))
    assert m.C_ == pytest.approx(TRUE_C, abs=1.5)
    assert score(target(df), m.predict(df))["rmse"] < 0.08


def test_folds_never_share_alloys():
    df = synthetic()
    groups = df.alloy.to_numpy()
    seen = []
    for train, test in grouped_kfold(groups, 5, np.random.default_rng(1)):
        assert not set(groups[train]) & set(groups[test])
        seen.extend(test)
    assert sorted(seen) == list(range(len(df)))  # every test predicted exactly once


def test_oof_shape_and_accuracy():
    df = synthetic(alloy_sd=0.1)
    y = target(df)
    oof = repeated_grouped_oof(M0LarsonMiller(), df, y, df.alloy.to_numpy(), n_repeats=3)
    assert oof.shape == (3, len(df))
    # Noise sd 0.1 + alloy sd 0.1 => irreducible RMSE ≈ 0.14; M0 cannot see alloys.
    assert all(score(y, p)["rmse"] < FACTOR_2 for p in oof)


def test_same_seed_same_result():
    df = synthetic()
    y, g = target(df), df.alloy.to_numpy()
    a = repeated_grouped_oof(M0LarsonMiller(), df, y, g, n_repeats=2, seed=7)
    b = repeated_grouped_oof(M0LarsonMiller(), df, y, g, n_repeats=2, seed=7)
    np.testing.assert_array_equal(a, b)


def test_shuffled_target_scores_badly():
    df = synthetic()
    y = np.random.default_rng(3).permutation(target(df))
    oof = repeated_grouped_oof(M0LarsonMiller(), df, y, df.alloy.to_numpy(), n_repeats=2)
    assert all(score(y, p)["r2"] < 0.05 for p in oof)


def test_sanity_checks_pass_on_physical_curve():
    df = synthetic()
    m = M0LarsonMiller().fit(df, target(df))
    mono = monotonicity(m, df)
    assert mono["life_rises_with_T"] == 0 and mono["life_rises_with_stress"] == 0
    assert plausibility(m.predict(df)) == {"below_3_min": 0, "above_1e6_h": 0}


def test_too_few_alloys_raises():
    df = synthetic(n_alloys=3)
    with pytest.raises(ValueError):
        list(grouped_kfold(df.alloy.to_numpy(), 5, np.random.default_rng(0)))
