"""Repeated grouped K-fold CV by alloy (game plan, section 6, outer loop)."""

from collections.abc import Callable, Iterator

import numpy as np
import pandas as pd
from sklearn.base import clone

from . import SEED


def grouped_kfold(
    groups: np.ndarray, n_splits: int, rng: np.random.Generator
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """One random assignment of alloys to n_splits folds; yields (train, test) row indices."""
    alloys = np.unique(groups)
    if len(alloys) < n_splits:
        raise ValueError(f"{len(alloys)} alloys is fewer than {n_splits} folds")
    for test_alloys in np.array_split(rng.permutation(alloys), n_splits):
        is_test = np.isin(groups, test_alloys)
        train, test = np.flatnonzero(~is_test), np.flatnonzero(is_test)
        # Sanity check (section 8): no alloy on both sides of a split.
        assert not set(groups[train]) & set(groups[test]), "alloy leaked across split"
        yield train, test


def repeated_grouped_oof(
    model,
    df: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    n_repeats: int = 10,
    seed: int = SEED,
    on_fit: Callable | None = None,
) -> np.ndarray:
    """Out-of-fold predictions, shape (n_repeats, n_tests).

    Each repeat gives every test exactly one prediction from a model that never
    saw its alloy. A fresh clone is fitted per fold, so any scaling or tuning
    inside the model stays inside the fold. `on_fit(repeat, fitted_model)` is called after
    each fold's fit, e.g. to record which hyperparameter the inner CV chose.
    """
    rng = np.random.default_rng(seed)
    oof = np.full((n_repeats, len(df)), np.nan)
    for r in range(n_repeats):
        for train, test in grouped_kfold(groups, n_splits, rng):
            fitted = clone(model).fit(df.iloc[train], y[train])
            oof[r, test] = fitted.predict(df.iloc[test])
            if on_fit is not None:
                on_fit(r, fitted)
    assert not np.isnan(oof).any(), "some tests got no out-of-fold prediction"
    return oof


def repeated_random_oof(
    model, df: pd.DataFrame, y: np.ndarray, n_splits: int = 5, n_repeats: int = 10, seed: int = SEED
) -> np.ndarray:
    """Ordinary (ungrouped) repeated K-fold over tests; shape (n_repeats, n_tests).

    Only for the random-vs-grouped comparison (section 8): an alloy's other tests can be in
    training, so scores measure known alloys at new conditions, not new alloys.
    """
    rng = np.random.default_rng(seed)
    oof = np.full((n_repeats, len(df)), np.nan)
    for r in range(n_repeats):
        for test in np.array_split(rng.permutation(len(df)), n_splits):
            train = np.setdiff1d(np.arange(len(df)), test)
            oof[r, test] = clone(model).fit(df.iloc[train], y[train]).predict(df.iloc[test])
    assert not np.isnan(oof).any(), "some tests got no out-of-fold prediction"
    return oof
