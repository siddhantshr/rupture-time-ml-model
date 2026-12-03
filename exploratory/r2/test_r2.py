"""Synthetic-data checks of the round-2 library. Run: uv run pytest exploratory/r2/"""

import numpy as np
import pandas as pd
import pytest

from creep.cv import repeated_grouped_oof
from creep.features import ELEMENTS, GROUP_COL, target
from creep.metrics import score
from creep.models import ALPHAS, M1CompositionLMP
from lib import (LinearLMP, M4Desc, ResidualCorrector, ensemble_selection, gls_whiten, library,
                 nested_fold, variance_components)


def synthetic(n_alloys=40, tests=4, noise=0.05, alloy_sd=0.0, smooth_offset=False, seed=0) -> pd.DataFrame:
    """Larson-Miller data with composition shifts; optional random or composition-smooth alloy offsets."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_alloys):
        comp = {e: 0.0 for e in ELEMENTS}
        comp.update(Re=rng.uniform(0, 6), W=rng.uniform(0, 9), Ta=rng.uniform(2, 9), Cr=rng.uniform(3, 10),
                    Mo=rng.uniform(0, 3), Al=rng.uniform(5, 6.5), Ti=rng.uniform(0, 2), Co=rng.uniform(3, 12))
        offset = rng.normal(0, alloy_sd)
        if smooth_offset:  # non-linear in composition, so a linear model cannot absorb it
            offset += 0.4 * np.sin(comp["Co"] / 2.0) * np.cos(comp["Cr"] / 2.0)
        for _ in range(tests):
            T_C = rng.uniform(760, 1150)
            sigma = 10 ** (3.6 - 0.0011 * T_C + rng.normal(0, 0.05))
            s, T = np.log10(sigma), T_C + 273.15
            lmp = 35000 - 1500 * s - 600 * s**2 + 300 * comp["Re"] + 100 * comp["W"]
            log_t = lmp / T - 20 + offset + rng.normal(0, noise)
            rows.append({"alloy": f"A{k:02d}", "temp_C": T_C, "stress_MPa": sigma, "life_h": 10**log_t, **comp})
    return pd.DataFrame(rows)


def test_default_linear_is_m1():
    df = synthetic(alloy_sd=0.1)
    y = target(df)
    a = LinearLMP().fit(df, y)
    b = M1CompositionLMP().fit(df, y)
    assert a.alpha_ == b.alpha_
    assert np.allclose(a.predict(df), b.predict(df), atol=1e-8)


def test_gls_lambda_zero_is_ols_and_whitening_is_inverse_sqrt():
    df = synthetic(alloy_sd=0.2)
    y = target(df)
    ols = LinearLMP(alphas=(0.1,)).fit(df, y)
    gls0 = LinearLMP(alphas=(0.1,), fit_method="gls", lams=(0.0,)).fit(df, y)
    assert np.allclose(ols.predict(df), gls0.predict(df), atol=1e-10)
    groups = np.array(["a", "a", "b"])
    W = gls_whiten(np.eye(3), groups, 2.0)
    omega = np.eye(3) + 2.0 * (groups[:, None] == groups[None, :])
    assert np.allclose(W.T @ W, np.linalg.inv(omega))


def test_sign_constraint_holds():
    df = synthetic()
    df["Ta"] = df["Ta"] * 1.0
    y = target(df) - 0.02 * df["Ta"].to_numpy()  # true Ta effect negative
    m = LinearLMP(nonneg=("Re", "W", "Ta"), alphas=(0.01,)).fit(df, y)
    coef = m.fit_[2][1 + 3:]  # composition coefficients (standardised scale)
    names = list(m.composition_)
    assert coef[names.index("Ta")] >= -1e-12
    assert coef[names.index("Re")] > 0


def test_huber_resists_one_extreme_alloy():
    df = synthetic(n_alloys=30, noise=0.03, seed=3)
    y = target(df)
    y_bad = y.copy()
    y_bad[(df.alloy == "A00").to_numpy()] -= 1.5  # one alloy far off, as G017 is
    probe = synthetic(n_alloys=8, noise=0.0, seed=7)
    err = {}
    for method in ("ols", "huber"):
        m = LinearLMP(fit_method=method, alphas=(0.01,)).fit(df, y_bad)
        err[method] = score(target(probe), m.predict(probe))["rmse"]
    assert err["huber"] < 0.6 * err["ols"]


def test_sqrt_transform_and_cubic_run():
    df = synthetic()
    y = target(df)
    for m in (LinearLMP(transform="sqrt"), LinearLMP(degree=3), LinearLMP(degree=3, transform="sqrt", fit_method="gls")):
        assert score(y, m.fit(df, y).predict(df))["rmse"] < 0.2


def test_gp_correction_learns_smooth_alloy_offsets():
    df = synthetic(n_alloys=60, tests=3, smooth_offset=True, seed=4)
    y, g = target(df), df[GROUP_COL].to_numpy()
    rmse = {}
    for name, m in (("M1", LinearLMP()), ("GP", ResidualCorrector("gp_comp"))):
        rmse[name] = score(y, repeated_grouped_oof(m, df, y, g, 5, 1)[0])["rmse"]
    assert rmse["GP"] < 0.85 * rmse["M1"]


def test_m4_desc_fits():
    df = synthetic()
    y = target(df)
    m = M4Desc(depths=(2,), n_trees=(50,)).fit(df, y)
    assert m.features(df).shape[1] == len(m.composition_) + 3 + 2


def test_ensemble_selection():
    rng = np.random.default_rng(0)
    y = rng.normal(size=200)
    good, bad = y + rng.normal(0, 0.1, 200), rng.normal(size=200)
    w = ensemble_selection(np.column_stack([bad, good]), y)
    assert w.sum() == pytest.approx(1.0) and w[1] == 1.0
    # two equally good, independent members: the average beats either, so both get weight
    a, b = y + rng.normal(0, 0.3, 200), y + rng.normal(0, 0.3, 200)
    w = ensemble_selection(np.column_stack([a, b]), y)
    assert 0.3 < w[0] < 0.7


def test_variance_components():
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(400), 4)
    resid = np.repeat(rng.normal(0, 0.3, 400), 4) + rng.normal(0, 0.1, 1600)
    tau2, sigma2 = variance_components(resid, groups)
    assert tau2 == pytest.approx(0.09, rel=0.2) and sigma2 == pytest.approx(0.01, rel=0.1)


def test_library_and_nested_fold_shapes():
    assert len(library()) == 14
    df = synthetic(n_alloys=20, tests=2, seed=5)
    y = target(df)
    test = np.flatnonzero(df.alloy.isin(["A00", "A01", "A02"]).to_numpy())
    train = np.setdiff1d(np.arange(len(df)), test)
    out = nested_fold(df, y, train, test, inner_splits=3, n_iter=5)
    assert out["Q"].shape == (len(test), 14) and out["weights"].sum() == pytest.approx(1.0)
