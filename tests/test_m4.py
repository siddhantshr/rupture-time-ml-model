"""Checks of M4 (monotone gradient boosting) on synthetic data with a known answer."""

import numpy as np

from creep.checks import monotonicity
from creep.cv import repeated_grouped_oof, repeated_random_oof
from creep.features import GROUPED, target
from creep.metrics import score
from creep.models import M0LarsonMiller, M4MonotoneBoost

from test_m5 import synthetic

FAST = dict(depths=(2,), n_trees=(50, 100))  # keeps the tests quick


def cv_rmse(model, df):
    y, g = target(df), df.alloy.to_numpy()
    return score(y, repeated_grouped_oof(model, df, y, g, n_repeats=1)[0])["rmse"]


def test_m4_is_monotone_in_T_and_stress():
    df = synthetic(noise=0.3)  # heavy noise invites wiggles that the constraint must stop
    m = M4MonotoneBoost(**FAST).fit(df, target(df))
    assert monotonicity(m, df) == {"n_tests": len(df), "life_rises_with_T": 0, "life_rises_with_stress": 0}


def test_m4_learns_composition_effect():
    """With a strong Re effect, M4 (protocol tree counts) must beat M0, which ignores composition.
    The synthetic lives span ~7 decades, so 100 trees at learning rate 0.05 underfit here."""
    df = synthetic()
    m4 = M4MonotoneBoost(depths=(2,), n_trees=(200, 500))
    assert cv_rmse(m4, df) < cv_rmse(M0LarsonMiller(), df) - 0.05


def test_m4_captures_threshold_interaction():
    """M4 should pick up the Re x T step a linear model cannot (it is in its feature space)."""
    base, step = synthetic(nonlinear=0.0, seed=1), synthetic(nonlinear=0.6, seed=1)
    gain = cv_rmse(M4MonotoneBoost(**FAST), step) - cv_rmse(M4MonotoneBoost(**FAST), base)
    assert gain < 0.6 * 0.5  # absorbs most of a 0.6 step (a model ignoring it would pay ~0.3 RMSE)


def test_tuning_picks_from_grid_and_records_inner_rmse():
    df = synthetic(n_alloys=20)
    m = M4MonotoneBoost(depths=(2, 3), n_trees=(20, 40)).fit(df, target(df))
    assert (m.depth_, m.n_trees_) in m.inner_rmse_ and len(m.inner_rmse_) == 4


def test_grouped_composition_features():
    df = synthetic(n_alloys=20).assign(Al=1.0, Ti=0.5, Ta=2.0, Mo=0.0, Co=5.0)
    m = M4MonotoneBoost(depths=(2,), n_trees=(20,), composition=GROUPED).fit(df, target(df))
    assert m.feature_names_ == [*GROUPED, "1/T", "log10 stress"]
    assert m.features(df).shape == (len(df), len(GROUPED) + 2)


def test_shuffled_target_scores_about_zero():
    df = synthetic()
    y = np.random.default_rng(0).permutation(target(df))
    oof = repeated_grouped_oof(M4MonotoneBoost(**FAST), df, y, df.alloy.to_numpy(), n_repeats=1)[0]
    assert score(y, oof)["r2"] < 0.1


def test_random_split_is_easier_than_grouped():
    """Alloy offsets that composition cannot explain are learnable only when the alloy is seen."""
    df = synthetic(n_alloys=30)
    offsets = np.random.default_rng(5).normal(0, 0.4, df.alloy.nunique())
    df = df.assign(life_h=df.life_h * 10 ** offsets[df.alloy.str[1:].astype(int)])
    y, g = target(df), df.alloy.to_numpy()
    m = M4MonotoneBoost(**FAST)
    rnd = score(y, repeated_random_oof(m, df, y, n_repeats=1)[0])["rmse"]
    grp = score(y, repeated_grouped_oof(m, df, y, g, n_repeats=1)[0])["rmse"]
    assert rnd < grp
