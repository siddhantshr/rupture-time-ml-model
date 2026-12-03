"""Synthetic-data checks of M6 (exploratory). Run: uv run pytest exploratory/"""

import numpy as np
import pandas as pd
import pytest

from creep.features import target
from creep.metrics import score
from creep.models import M1CompositionLMP
from m6 import INF, M6LocalM1, M6MixedM1, M6Stack, gls_whiten, simplex_grid

ELEMS = ["Re", "W", "Ta", "Mo", "Al", "Ti", "Cr", "Co", "C", "B", "Y", "Nb", "Hf"]


def synthetic(n_alloys=40, tests=5, noise=0.05, re_effect_varies=False, seed=0) -> pd.DataFrame:
    """Larson-Miller data with a composition shift; optionally Re matters only above 1000 C."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_alloys):
        comp = {e: 0.0 for e in ELEMS}
        comp.update(Re=rng.uniform(0, 6), W=rng.uniform(0, 9), Ta=rng.uniform(2, 9), Cr=rng.uniform(3, 10),
                    Mo=rng.uniform(0, 3), Al=rng.uniform(5, 6.5), Ti=rng.uniform(0, 2), Co=rng.uniform(3, 12))
        for _ in range(tests):
            T_C = rng.uniform(760, 1150)
            sigma = 10 ** (3.6 - 0.0011 * T_C + rng.normal(0, 0.05))  # hot tests at low stress
            s, T = np.log10(sigma), T_C + 273.15
            re = 300.0 * comp["Re"] * ((T_C > 1000) if re_effect_varies else 1.0)
            lmp = 35000 - 1500 * s - 600 * s**2 + re + 100 * comp["W"]
            log_t = lmp / T - 20 + rng.normal(0, noise)
            rows.append({"alloy": f"A{k:02d}", "temp_C": T_C, "stress_MPa": sigma, "life_h": 10**log_t, **comp})
    return pd.DataFrame(rows)


def heldout_rmse(model, df, n_test_alloys=10):
    alloys = sorted(df.alloy.unique())
    test = df.alloy.isin(alloys[-n_test_alloys:])
    m = model.fit(df[~test].reset_index(drop=True), target(df[~test]))
    return score(target(df[test]), m.predict(df[test]))["rmse"]


def test_local_with_infinite_bandwidth_matches_m1():
    df = synthetic()
    y = target(df)
    m1 = M1CompositionLMP().fit(df, y)
    m6l = M6LocalM1(h_cond=(INF,), h_comp=(INF,), alphas_local=(100.0,)).fit(df, y)
    assert np.abs(m6l.predict(df) - m1.predict(df)).max() < 0.01


def test_local_beats_m1_when_composition_effect_depends_on_condition():
    df = synthetic(n_alloys=50, re_effect_varies=True, seed=1)
    rmse_m1 = heldout_rmse(M1CompositionLMP(), df)
    rmse_local = heldout_rmse(M6LocalM1(), df)
    assert rmse_local < 0.8 * rmse_m1


def test_local_corrections_shrink_without_neighbours():
    """A test far from every training condition gets (almost) the global M1 prediction."""
    df = synthetic()
    y = target(df)
    m1 = M1CompositionLMP().fit(df, y)
    m6l = M6LocalM1(h_cond=(0.3,), h_comp=(INF,), alphas_local=(10.0,)).fit(df, y)
    far = df.iloc[:1].copy()
    far["temp_C"], far["stress_MPa"] = 600.0, 50.0  # far outside the (T, stress) band of the data
    assert m6l.predict(far)[0] == pytest.approx(m1.predict(far)[0], abs=1e-3)


def test_mixed_with_lambda_zero_equals_m1():
    df = synthetic()
    y = target(df)
    for a in (0.01, 10.0):
        m1 = M1CompositionLMP(alphas=(a,)).fit(df, y)
        mm = M6MixedM1(lams=(0.0,), alphas=(a,)).fit(df, y)
        assert np.allclose(mm.predict(df), m1.predict(df), atol=1e-8)


def test_gls_whiten_is_identity_for_lambda_zero_and_inverse_sqrt_of_omega():
    groups = np.array(["a", "a", "a", "b"])
    A = np.arange(8, dtype=float).reshape(4, 2)
    assert np.allclose(gls_whiten(A, groups, 0.0), A)
    lam = 2.0
    omega = np.eye(4)
    omega[:3, :3] += lam  # alloy "a": 3 tests share one alloy effect
    omega[3, 3] += lam  # alloy "b": 1 test, still carries the alloy-effect variance
    W = gls_whiten(np.eye(4), groups, lam)  # rows of W applied to the identity = the transform matrix
    assert np.allclose(W.T @ W, np.linalg.inv(omega))


def test_mixed_model_down_weights_a_duplicated_alloy():
    """Copying one alloy's tests 5x moves the GLS fit less than the ordinary fit."""
    df = synthetic(n_alloys=30, noise=0.15, seed=2)
    one = df[df.alloy == "A00"]
    shifted = one.assign(life_h=one.life_h * 3.0)  # that alloy is unusually strong
    dup = pd.concat([df] + [shifted] * 5, ignore_index=True)
    probe = synthetic(n_alloys=5, seed=9)
    move = {}
    for lam in (0.0, 3.0):
        m = lambda d: M6MixedM1(lams=(lam,), alphas=(0.01,)).fit(d, target(d)).predict(probe)
        move[lam] = np.abs(m(dup) - m(df)).mean()
    assert move[3.0] < 0.7 * move[0.0]


def test_simplex_grid():
    W = simplex_grid(4, 0.1)
    assert len(W) == 286
    assert np.allclose(W.sum(axis=1), 1) and (W >= 0).all()


class Constant:
    def fit(self, X, y):
        self.c_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.c_)

    def get_params(self, deep=True):
        return {}

    def set_params(self, **p):
        return self


def test_stack_puts_weight_on_the_good_model():
    df = synthetic()
    st = M6Stack(bases=[("M1", M1CompositionLMP()), ("const", Constant())]).fit(df, target(df))
    assert sum(st.weights_.values()) == pytest.approx(1.0)
    assert st.weights_["M1"] >= 0.9
