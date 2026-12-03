"""M6 (exploratory, after the holdout): see exploratory/m6_plan.md.

  M6LocalM1  - global M1 plus a local, ridge-shrunk correction fitted from training tests that are
               close in test condition (1/T, log10 stress) and in major-element composition.
  M6MixedM1  - M1 fitted as a mixed model (random alloy intercept, by GLS).
  M6Stack    - convex combination of M1, M6L, M6M and M4, weights from inner out-of-fold predictions.

Not part of the protocol's model ladder; M1 and M4 are imported unchanged from `creep`.
"""

import itertools

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone

from creep import SEED
from creep.cv import grouped_kfold
from creep.features import GROUP_COL, kelvin, log_stress
from creep.models import ALPHAS, N_PHYSICS, M1CompositionLMP, M4MonotoneBoost

MAJORS = ["Re", "W", "Ta", "Mo", "Al", "Ti", "Cr", "Co"]
INF = float("inf")


def _standardiser(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean, sd = A.mean(axis=0), A.std(axis=0)
    sd[sd == 0] = 1.0
    return mean, sd


def condition_coords(X: pd.DataFrame) -> np.ndarray:
    return np.column_stack([1.0 / kelvin(X), log_stress(X)])


def composition_coords(X: pd.DataFrame) -> np.ndarray:
    return X[MAJORS].to_numpy(float)


def kernel(d2: np.ndarray, h: float) -> np.ndarray:
    """Gaussian weight from a squared distance; h = inf gives weight 1."""
    return np.ones_like(d2) if np.isinf(h) else np.exp(-0.5 * d2 / h**2)


def local_correction(Zs: np.ndarray, r: np.ndarray, w: np.ndarray, alpha: float) -> tuple[float, np.ndarray]:
    """Weighted ridge of residuals r on standardised columns Zs; intercept c and slopes d both shrunk to 0.

        min_c,d  sum_i w_i (r_i - c - Zs_i d)^2 + alpha (c^2 + ||d||^2)

    Weights are not renormalised, so with no close neighbours (all w tiny) the correction vanishes
    and the prediction is the global M1's.
    """
    p = Zs.shape[1]
    sq = np.sqrt(w)
    A = np.vstack([sq[:, None] * np.column_stack([np.ones(len(Zs)), Zs]), np.sqrt(alpha) * np.eye(p + 1)])
    b = np.concatenate([sq * r, np.zeros(p + 1)])
    coef = np.linalg.lstsq(A, b, rcond=None)[0]
    return float(coef[0]), coef[1:]


class _LocalState:
    """Everything M6L needs from one training set: the global M1 and the standardised coordinates."""

    def __init__(self, X: pd.DataFrame, y: np.ndarray, alphas, inner_splits: int, seed: int):
        self.m1 = M1CompositionLMP(alphas=alphas, inner_splits=inner_splits, seed=seed).fit(X, y)
        Z = self.m1._design(X)
        self.z_mean, self.z_sd = _standardiser(Z)
        self.Zs = (Z - self.z_mean) / self.z_sd
        self.resid = y - self.m1.predict(X)
        U, V = condition_coords(X), composition_coords(X)
        self.u_mean, self.u_sd = _standardiser(U)
        self.v_mean, self.v_sd = _standardiser(V)
        self.U = (U - self.u_mean) / self.u_sd
        self.V = (V - self.v_mean) / self.v_sd

    def predict_grid(self, X: pd.DataFrame, combos: list[tuple[float, float, float]]) -> np.ndarray:
        """Predictions for every (h_cond, h_comp, alpha_local) combination; shape (n, len(combos))."""
        base = self.m1.predict(X)
        zs = (self.m1._design(X) - self.z_mean) / self.z_sd
        u = (condition_coords(X) - self.u_mean) / self.u_sd
        v = (composition_coords(X) - self.v_mean) / self.v_sd
        # Rows with identical condition and composition share one local fit.
        keys, first, inverse = np.unique(np.column_stack([u, v]), axis=0, return_index=True, return_inverse=True)
        inverse = inverse.ravel()
        out = np.empty((len(keys), len(combos)))
        for k, i in enumerate(first):
            dc2 = ((self.U - u[i]) ** 2).sum(axis=1)
            dx2 = ((self.V - v[i]) ** 2).sum(axis=1)
            for j, (hc, hx, a) in enumerate(combos):
                c, d = local_correction(self.Zs, self.resid, kernel(dc2, hc) * kernel(dx2, hx), a)
                out[k, j] = c + zs[i] @ d
        return base[:, None] + out[inverse]


class M6LocalM1(RegressorMixin, BaseEstimator):
    """M6L: global M1 plus a local correction (see local_correction and exploratory/m6_plan.md).

    (h_cond, h_comp, alpha_local) is chosen jointly by grouped `inner_splits`-fold CV over the
    training alloys; the global M1 inside tunes its own alpha as usual.
    """

    def __init__(self, h_cond=(0.3, 1.0, INF), h_comp=(1.5, 3.0, INF), alphas_local=(1.0, 10.0, 100.0),
                 alphas=ALPHAS, inner_splits=3, seed=SEED):
        self.h_cond = h_cond
        self.h_comp = h_comp
        self.alphas_local = alphas_local
        self.alphas = alphas
        self.inner_splits = inner_splits
        self.seed = seed

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        combos = list(itertools.product(self.h_cond, self.h_comp, self.alphas_local))
        self.inner_rmse_ = {}
        if len(combos) == 1:
            self.params_ = combos[0]
        else:
            sse = np.zeros(len(combos))
            rng = np.random.default_rng(self.seed)
            for tr, te in grouped_kfold(X[GROUP_COL].to_numpy(), self.inner_splits, rng):
                state = _LocalState(X.iloc[tr], y[tr], self.alphas, self.inner_splits, self.seed)
                sse += ((state.predict_grid(X.iloc[te], combos) - y[te, None]) ** 2).sum(axis=0)
            rmse = np.sqrt(sse / len(y))
            self.inner_rmse_ = dict(zip(combos, rmse.tolist()))
            self.params_ = combos[int(np.argmin(rmse))]
        self.state_ = _LocalState(X, y, self.alphas, self.inner_splits, self.seed)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.state_.predict_grid(X, [self.params_])[:, 0]


def gls_whiten(A: np.ndarray, groups: np.ndarray, lam: float) -> np.ndarray:
    """Apply Omega^(-1/2) for a random alloy intercept, Omega = I + lam * J within each alloy.

    For an alloy with n tests: x -> x - (1 - 1/sqrt(1 + n lam)) * mean_alloy(x). lam = 0 is the identity.
    """
    if lam == 0:
        return A.copy()
    out = A.astype(float).copy()
    for g in np.unique(groups):
        rows = groups == g
        n = rows.sum()
        out[rows] -= (1.0 - 1.0 / np.sqrt(1.0 + n * lam)) * A[rows].mean(axis=0)
    return out


class M6MixedM1(RegressorMixin, BaseEstimator):
    """M6M: M1's features and partial ridge, fitted by GLS with a random alloy intercept.

    lam = var(alloy effect) / var(test scatter). lam = 0 is exactly M1. For a new alloy the random
    effect is 0, so prediction is the fixed part only. (lam, alpha) chosen jointly by grouped
    `inner_splits`-fold CV over the training alloys.
    """

    def __init__(self, lams=(0.0, 1.0, 3.0), alphas=ALPHAS, inner_splits=3, seed=SEED):
        self.lams = lams
        self.alphas = alphas
        self.inner_splits = inner_splits
        self.seed = seed

    def _design(self, X: pd.DataFrame) -> np.ndarray:
        return self.m1_shape_._design(X)

    def _fit_one(self, Z, y, groups, lam, alpha):
        mean, sd = _standardiser(Z)
        A = np.column_stack([np.ones(len(Z)), (Z - mean) / sd])
        Aw, yw = gls_whiten(A, groups, lam), gls_whiten(y[:, None], groups, lam)[:, 0]
        p = Z.shape[1]
        pen = np.zeros((p - N_PHYSICS, p + 1))
        pen[:, 1 + N_PHYSICS:] = np.sqrt(alpha) * np.eye(p - N_PHYSICS)  # composition columns only
        coef = np.linalg.lstsq(np.vstack([Aw, pen]), np.r_[yw, np.zeros(len(pen))], rcond=None)[0]
        return mean, sd, coef

    @staticmethod
    def _predict_one(Z, fit):
        mean, sd, coef = fit
        return np.column_stack([np.ones(len(Z)), (Z - mean) / sd]) @ coef

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        # An unfitted M1 only to reuse its feature construction (composition = one per element).
        self.m1_shape_ = M1CompositionLMP(alphas=(1.0,)).fit(X, y)
        Z, groups = self._design(X), X[GROUP_COL].to_numpy()
        grid = [(lam, a) for lam in self.lams for a in self.alphas]
        self.inner_rmse_ = {}
        if len(grid) == 1:
            self.lam_, self.alpha_ = grid[0]
        else:
            sse = dict.fromkeys(grid, 0.0)
            rng = np.random.default_rng(self.seed)
            for tr, te in grouped_kfold(groups, self.inner_splits, rng):
                for g in grid:
                    pred = self._predict_one(Z[te], self._fit_one(Z[tr], y[tr], groups[tr], *g))
                    sse[g] += float(np.sum((pred - y[te]) ** 2))
            self.inner_rmse_ = {g: float(np.sqrt(v / len(y))) for g, v in sse.items()}
            self.lam_, self.alpha_ = min(grid, key=lambda g: self.inner_rmse_[g])
        self.fit_ = self._fit_one(Z, y, groups, self.lam_, self.alpha_)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._predict_one(self._design(X), self.fit_)


def simplex_grid(k: int, step: float) -> np.ndarray:
    """All weight vectors of length k with entries in multiples of `step`, summing to 1."""
    n = round(1 / step)
    rows = [c for c in itertools.product(range(n + 1), repeat=k) if sum(c) == n]
    return np.array(rows, float) / n


def default_bases():
    return [("M1", M1CompositionLMP()), ("M6L", M6LocalM1()), ("M6M", M6MixedM1()), ("M4", M4MonotoneBoost())]


class M6Stack(RegressorMixin, BaseEstimator):
    """M6: convex stack. Each base model is fitted (with its own inner tuning) on each inner training
    set to give out-of-fold predictions for the training alloys; the weights on a `step` grid over the
    simplex that minimise their RMSE are kept; then every base is refitted on all training data.
    """

    def __init__(self, bases=None, step=0.1, inner_splits=3, seed=SEED):
        self.bases = bases
        self.step = step
        self.inner_splits = inner_splits
        self.seed = seed

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        bases = self.bases if self.bases is not None else default_bases()
        self.names_ = [n for n, _ in bases]
        P = np.full((len(y), len(bases)), np.nan)
        rng = np.random.default_rng(self.seed)
        for tr, te in grouped_kfold(X[GROUP_COL].to_numpy(), self.inner_splits, rng):
            for j, (_, est) in enumerate(bases):
                P[te, j] = clone(est).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        assert not np.isnan(P).any()
        W = simplex_grid(len(bases), self.step)
        rmse = np.sqrt((((P @ W.T) - y[:, None]) ** 2).mean(axis=0))
        self.weights_ = dict(zip(self.names_, W[int(np.argmin(rmse))].tolist()))
        self.inner_rmse_ = float(rmse.min())
        self.inner_base_rmse_ = dict(zip(self.names_, np.sqrt(((P - y[:, None]) ** 2).mean(axis=0)).tolist()))
        self.fitted_ = [(n, clone(est).fit(X, y)) for n, est in bases if self.weights_[n] > 0]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return sum(self.weights_[n] * m.predict(X) for n, m in self.fitted_)
