"""Model ladder (game plan, section 5). Every model takes the raw test DataFrame
and builds its own features, so CV and checks treat all models the same way."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from . import SEED
from .cv import grouped_kfold
from .features import (
    ELEMENTS,
    GROUP_COL,
    composition_features,
    kelvin,
    log_stress,
    physics_features,
    plain_features,
    single_elements,
)

N_PHYSICS = 3  # 1/T, s/T, s^2/T
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)  # ridge grid from the game plan, section 5


class M0LarsonMiller(RegressorMixin, BaseEstimator):
    """M0: Larson-Miller master curve with C fitted, not fixed at 20.

        T (C + log10 t_r) = a0 + a1 s + a2 s^2,   s = log10(stress / MPa), T in K
    =>  log10 t_r = a0 (1/T) + a1 (s/T) + a2 (s^2/T) - C

    Ordinary least squares on feature set P; the intercept is -C. No tuning.
    """

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self.ols_ = LinearRegression().fit(physics_features(X), y)
        self.a_ = self.ols_.coef_.copy()  # a0, a1, a2
        self.C_ = float(-self.ols_.intercept_)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.ols_.predict(physics_features(X))

    def lmp(self, stress_MPa: np.ndarray) -> np.ndarray:
        """Master curve: LMP = T (C + log10 t_r) as a function of stress."""
        s = np.log10(np.asarray(stress_MPa, float))
        a0, a1, a2 = self.a_
        return a0 + a1 * s + a2 * s**2

    def turnover_stress_MPa(self) -> float | None:
        """Stress where the quadratic master curve peaks (dLMP/ds = 0), or None if a2 = 0.

        Inside the data range this means life would rise with stress on one side,
        which the monotonicity check will flag.
        """
        _, a1, a2 = self.a_
        return None if a2 == 0 else float(10.0 ** (-a1 / (2.0 * a2)))


def fit_partial_ridge(
    Z: np.ndarray, y: np.ndarray, penalized: np.ndarray, alpha: float
) -> tuple[np.ndarray, float]:
    """Ridge that shrinks only the `penalized` columns; returns (coef, intercept) in raw units.

    Columns are standardised on the rows given (so on the training fold only). Solves
        min ||y - b0 - Z_std w||^2 + alpha * sum_{j penalized} w_j^2
    as an augmented least-squares problem, which stays stable when columns are
    strongly collinear. alpha = 0 is ordinary least squares.
    """
    mean = Z.mean(axis=0)
    scale = Z.std(axis=0)
    scale[scale == 0] = 1.0  # a column constant in this fold (e.g. element absent) gets coef 0
    Zs = (Z - mean) / scale
    yc = y - y.mean()
    pen_rows = np.sqrt(alpha) * np.diag(penalized.astype(float))[penalized]
    A = np.vstack([Zs, pen_rows])
    b = np.concatenate([yc, np.zeros(len(pen_rows))])
    w = np.linalg.lstsq(A, b, rcond=None)[0]
    coef = w / scale
    intercept = float(y.mean() - coef @ mean)
    return coef, intercept


def select_alpha(
    Z: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    penalized: np.ndarray,
    alphas: tuple,
    inner_splits: int,
    seed: int,
) -> tuple[float, dict]:
    """Pick alpha by grouped K-fold CV over the alloys in (Z, y); returns (alpha, inner RMSE per alpha).

    Called inside fit(), so it only ever sees the training alloys of the outer fold.
    A single alpha skips tuning and returns an empty RMSE dict.
    """
    alphas = tuple(alphas)
    if len(alphas) == 1:
        return float(alphas[0]), {}
    sse = dict.fromkeys(alphas, 0.0)
    rng = np.random.default_rng(seed)
    for tr, te in grouped_kfold(groups, inner_splits, rng):
        for a in alphas:
            coef, b0 = fit_partial_ridge(Z[tr], y[tr], penalized, a)
            sse[a] += float(np.sum((Z[te] @ coef + b0 - y[te]) ** 2))
    rmse = {a: float(np.sqrt(v / len(y))) for a, v in sse.items()}
    return float(min(alphas, key=lambda a: rmse[a])), rmse


class M1CompositionLMP(RegressorMixin, BaseEstimator):
    """M1: Larson-Miller master curve shifted by composition.

        T (C + log10 t_r) = a0 + a1 s + a2 s^2 + sum_i beta_i c_i
    =>  log10 t_r = (a0 + a1 s + a2 s^2) / T + sum_i beta_i c_i / T - C

    Ridge on the composition terms only; the three physics terms are unpenalised,
    so a very large alpha gives back M0. alpha is chosen from `alphas` by grouped
    K-fold CV over the alloys in the training data passed to fit(), so tuning never
    sees the outer test alloys. Pass a single alpha to skip tuning.

    composition: {feature name: [elements summed]}; None = one feature per element.
    """

    def __init__(self, alphas=ALPHAS, composition=None, inner_splits=3, seed=SEED):
        self.alphas = alphas
        self.composition = composition
        self.inner_splits = inner_splits
        self.seed = seed

    def _design(self, X: pd.DataFrame) -> np.ndarray:
        return np.column_stack([physics_features(X), composition_features(X, self.composition_)])

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self.composition_ = self.composition or single_elements(X)
        Z = self._design(X)
        penalized = np.r_[np.zeros(N_PHYSICS, bool), np.ones(len(self.composition_), bool)]
        alphas = tuple(self.alphas)

        self.alpha_, self.inner_rmse_ = select_alpha(
            Z, y, X[GROUP_COL].to_numpy(), penalized, alphas, self.inner_splits, self.seed
        )
        self.coef_, self.intercept_ = fit_partial_ridge(Z, y, penalized, self.alpha_)
        self.a_ = self.coef_[:N_PHYSICS].copy()
        self.C_ = -self.intercept_
        self.beta_ = dict(zip(self.composition_, self.coef_[N_PHYSICS:].tolist()))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._design(X) @ self.coef_ + self.intercept_


class M2PlainRidge(RegressorMixin, BaseEstimator):
    """M2: generic ridge on the plain feature set (no Larson-Miller structure).

        log10 t_r = b0 + sum_i b_i c_i + b_T (1/T) + b_s log10(stress)

    Standard ridge: every feature is penalised. alpha is chosen from `alphas` by
    grouped K-fold CV over the training alloys passed to fit(), as for M1.
    b_i is the change in log10 life per wt% of element i, the same at every temperature.
    """

    def __init__(self, alphas=ALPHAS, inner_splits=3, seed=SEED):
        self.alphas = alphas
        self.inner_splits = inner_splits
        self.seed = seed

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self.elements_ = [e for e in ELEMENTS if e in X.columns]
        Z = plain_features(X, self.elements_)
        penalized = np.ones(Z.shape[1], bool)
        self.alpha_, self.inner_rmse_ = select_alpha(
            Z, y, X[GROUP_COL].to_numpy(), penalized, self.alphas, self.inner_splits, self.seed
        )
        self.coef_, self.intercept_ = fit_partial_ridge(Z, y, penalized, self.alpha_)
        n = len(self.elements_)
        self.b_ = dict(zip(self.elements_, self.coef_[:n].tolist()))
        self.b_inv_T_ = float(self.coef_[n])
        self.b_log_stress_ = float(self.coef_[n + 1])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return plain_features(X, self.elements_) @ self.coef_ + self.intercept_


def oof_residuals(
    model, X: pd.DataFrame, y: np.ndarray, n_splits: int, seed: int
) -> np.ndarray:
    """y minus out-of-fold predictions of `model`, from grouped K-fold over the alloys in X.

    Every residual comes from a model that never saw that test's alloy, so residuals are
    not shrunk by in-sample fitting.
    """
    groups = X[GROUP_COL].to_numpy()
    pred = np.full(len(y), np.nan)
    rng = np.random.default_rng(seed)
    for tr, te in grouped_kfold(groups, n_splits, rng):
        pred[te] = clone(model).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    assert not np.isnan(pred).any()
    return y - pred


class M5ResidualBoost(RegressorMixin, BaseEstimator):
    """M5: M1 plus shallow gradient boosting on M1's out-of-fold residuals.

        prediction = M1(X) + booster(plain features of X)

    The booster (depth 2, learning rate 0.05, row subsampling 0.8) learns what M1 gets
    wrong. Its targets are M1's out-of-fold residuals within the training data
    (grouped `residual_splits`-fold), so they are honest errors. The number of trees is
    chosen from `n_trees` by grouped `inner_splits`-fold CV over the training alloys,
    using staged predictions of one fit with the largest count.
    """

    def __init__(self, n_trees=(100, 300), max_depth=2, learning_rate=0.05, subsample=0.8,
                 residual_splits=5, inner_splits=3, alphas=ALPHAS, seed=SEED):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.residual_splits = residual_splits
        self.inner_splits = inner_splits
        self.alphas = alphas
        self.seed = seed

    def _fit_parts(self, X: pd.DataFrame, y: np.ndarray, n: int):
        base = M1CompositionLMP(alphas=self.alphas, seed=self.seed)
        resid = oof_residuals(base, X, y, self.residual_splits, self.seed)
        m1 = clone(base).fit(X, y)
        elements = [e for e in ELEMENTS if e in X.columns]
        booster = GradientBoostingRegressor(
            n_estimators=n, max_depth=self.max_depth, learning_rate=self.learning_rate,
            subsample=self.subsample, random_state=self.seed,
        ).fit(plain_features(X, elements), resid)
        return m1, booster, elements, resid

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        trees = tuple(sorted(self.n_trees))
        self.inner_rmse_ = {}
        if len(trees) == 1:
            self.n_trees_ = trees[0]
        else:
            groups = X[GROUP_COL].to_numpy()
            sse = dict.fromkeys(trees, 0.0)
            rng = np.random.default_rng(self.seed)
            for tr, te in grouped_kfold(groups, self.inner_splits, rng):
                m1, booster, elements, _ = self._fit_parts(X.iloc[tr], y[tr], trees[-1])
                base = m1.predict(X.iloc[te])
                for k, corr in enumerate(booster.staged_predict(plain_features(X.iloc[te], elements)), start=1):
                    if k in sse:
                        sse[k] += float(np.sum((base + corr - y[te]) ** 2))
            self.inner_rmse_ = {k: float(np.sqrt(v / len(y))) for k, v in sse.items()}
            self.n_trees_ = min(trees, key=lambda k: self.inner_rmse_[k])
        self.m1_, self.booster_, self.elements_, self.residuals_ = self._fit_parts(X, y, self.n_trees_)
        return self

    def correction(self, X: pd.DataFrame) -> np.ndarray:
        """The booster's change to M1's prediction (log10 h)."""
        return self.booster_.predict(plain_features(X, self.elements_))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.m1_.predict(X) + self.correction(X)


class M4MonotoneBoost(RegressorMixin, BaseEstimator):
    """M4: gradient boosting on the plain features, monotone in temperature and stress.

    Features: composition (one column per element, or the grouped sums for the
    robustness check), then 1/T and log10 stress. Predicted log10 life is constrained to
    rise with 1/T (fall with T) and fall with log10 stress; composition is unconstrained.

    scikit-learn HistGradientBoostingRegressor (learning rate 0.05, leaf size 1, no early
    stopping, fixed seed). Depth and tree count are chosen from `depths` x `n_trees` by
    grouped `inner_splits`-fold CV over the training alloys; one fit per depth with the
    largest tree count is scored at every count via staged predictions.
    """

    def __init__(self, depths=(2, 3), n_trees=(200, 500), learning_rate=0.05,
                 composition=None, inner_splits=3, seed=SEED):
        self.depths = depths
        self.n_trees = n_trees
        self.learning_rate = learning_rate
        self.composition = composition
        self.inner_splits = inner_splits
        self.seed = seed

    def features(self, X: pd.DataFrame) -> np.ndarray:
        comp = np.column_stack([X[elems].to_numpy(float).sum(axis=1)
                                for elems in self.composition_.values()])
        return np.column_stack([comp, 1.0 / kelvin(X), log_stress(X)])

    @property
    def feature_names_(self) -> list[str]:
        return [*self.composition_, "1/T", "log10 stress"]

    def _booster(self, depth: int, trees: int) -> HistGradientBoostingRegressor:
        cst = [0] * len(self.composition_) + [1, -1]
        return HistGradientBoostingRegressor(
            max_depth=depth, max_iter=trees, learning_rate=self.learning_rate,
            max_leaf_nodes=None, min_samples_leaf=1, l2_regularization=0.0,
            monotonic_cst=cst, early_stopping=False, random_state=self.seed,
        )

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self.composition_ = self.composition or single_elements(X)
        Z = self.features(X)
        grid = [(d, t) for d in self.depths for t in sorted(self.n_trees)]
        self.inner_rmse_ = {}
        if len(grid) == 1:
            self.depth_, self.n_trees_ = grid[0]
        else:
            groups = X[GROUP_COL].to_numpy()
            sse = dict.fromkeys(grid, 0.0)
            rng = np.random.default_rng(self.seed)
            top = max(self.n_trees)
            for tr, te in grouped_kfold(groups, self.inner_splits, rng):
                for d in self.depths:
                    b = self._booster(d, top).fit(Z[tr], y[tr])
                    for k, pred in enumerate(b.staged_predict(Z[te]), start=1):
                        if (d, k) in sse:
                            sse[(d, k)] += float(np.sum((pred - y[te]) ** 2))
            self.inner_rmse_ = {g: float(np.sqrt(v / len(y))) for g, v in sse.items()}
            self.depth_, self.n_trees_ = min(grid, key=lambda g: self.inner_rmse_[g])
        self.booster_ = self._booster(self.depth_, self.n_trees_).fit(Z, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster_.predict(self.features(X))
