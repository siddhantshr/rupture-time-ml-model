"""Model ladder (game plan, section 5). Every model takes the raw test DataFrame
and builds its own features, so CV and checks treat all models the same way."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression

from . import SEED
from .cv import grouped_kfold
from .features import GROUP_COL, composition_features, physics_features, single_elements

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

        self.inner_rmse_ = {}
        if len(alphas) == 1:
            self.alpha_ = float(alphas[0])
        else:
            groups = X[GROUP_COL].to_numpy()
            sse = dict.fromkeys(alphas, 0.0)
            rng = np.random.default_rng(self.seed)
            for tr, te in grouped_kfold(groups, self.inner_splits, rng):
                for a in alphas:
                    coef, b0 = fit_partial_ridge(Z[tr], y[tr], penalized, a)
                    sse[a] += float(np.sum((Z[te] @ coef + b0 - y[te]) ** 2))
            self.inner_rmse_ = {a: float(np.sqrt(v / len(y))) for a, v in sse.items()}
            self.alpha_ = float(min(alphas, key=lambda a: self.inner_rmse_[a]))

        self.coef_, self.intercept_ = fit_partial_ridge(Z, y, penalized, self.alpha_)
        self.a_ = self.coef_[:N_PHYSICS].copy()
        self.C_ = -self.intercept_
        self.beta_ = dict(zip(self.composition_, self.coef_[N_PHYSICS:].tolist()))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._design(X) @ self.coef_ + self.intercept_
