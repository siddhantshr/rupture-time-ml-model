"""Round 2 (exploratory): candidate library, greedy ensemble selection, nested grouped CV.

See exploratory/r2/PLAN.md. Imports the package `creep` unchanged; nothing here is used by the
protocol's model ladder.
"""

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from creep import SEED
from creep.cv import grouped_kfold
from creep.features import ELEMENTS, GROUP_COL, GROUPED, kelvin, log_stress
from creep.models import ALPHAS, M0LarsonMiller, M4MonotoneBoost

MAJORS = ["Re", "W", "Ta", "Mo", "Al", "Ti", "Cr", "Co"]
EXPECTED_POSITIVE = ("Re", "W", "Ta", "Mo", "Al")  # protocol section 7, high and medium confidence


def standardiser(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean, sd = A.mean(axis=0), A.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    return mean, sd


def gls_whiten(A: np.ndarray, groups: np.ndarray, lam: float) -> np.ndarray:
    """Omega^(-1/2) for a random alloy intercept (Omega = I + lam J per alloy); lam = 0 is the identity."""
    if lam == 0:
        return np.array(A, float, copy=True)
    out = np.array(A, float, copy=True)
    for g in np.unique(groups):
        rows = groups == g
        out[rows] -= (1.0 - 1.0 / np.sqrt(1.0 + rows.sum() * lam)) * A[rows].mean(axis=0)
    return out


# ---------------------------------------------------------------- linear Larson-Miller family

class LinearLMP(RegressorMixin, BaseEstimator):
    """Larson-Miller backbone plus composition/T, with options. The defaults reproduce M1 exactly.

        log10 t = sum_k a_k s^k / T  +  sum_i beta_i f(c_i) / T  - C        (k = 0..degree)

    degree: 2 (M1) or 3.  transform: "lin" (f(c) = c) or "sqrt" (f(c) = sqrt(c)).
    composition: None (one feature per element) or a {name: [elements]} grouping.
    fit_method: "ols" (ridge), "gls" (random alloy intercept, lam tuned) or "huber" (IRLS).
    nonneg: elements whose beta is constrained to be >= 0.
    Physics terms are unpenalised; composition terms get a ridge penalty alpha on the standardised
    scale. alpha (and lam) are chosen by grouped `inner_splits`-fold CV over the training alloys.
    """

    def __init__(self, degree=2, transform="lin", composition=None, fit_method="ols", lams=(1.0, 3.0, 10.0),
                 huber_k=1.345, nonneg=(), alphas=ALPHAS, inner_splits=3, seed=SEED):
        self.degree = degree
        self.transform = transform
        self.composition = composition
        self.fit_method = fit_method
        self.lams = lams
        self.huber_k = huber_k
        self.nonneg = nonneg
        self.alphas = alphas
        self.inner_splits = inner_splits
        self.seed = seed

    def _design(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        T, s = kelvin(X), log_stress(X)
        P = np.column_stack([s**k / T for k in range(self.degree + 1)])
        C = np.column_stack([X[e].to_numpy(float).sum(axis=1) for e in self.composition_.values()])
        if self.transform == "sqrt":
            C = np.sqrt(np.clip(C, 0, None))
        return P, C / T[:, None]

    def _solve(self, P, C, y, groups, alpha, lam, row_w=None):
        A = np.column_stack([P, C])
        mean, sd = standardiser(A)
        D = np.column_stack([np.ones(len(y)), (A - mean) / sd])
        yy = np.asarray(y, float)
        if lam > 0:
            D, yy = gls_whiten(D, groups, lam), gls_whiten(yy[:, None], groups, lam)[:, 0]
        if row_w is not None:
            D, yy = D * np.sqrt(row_w)[:, None], yy * np.sqrt(row_w)
        n_unpen, q = 1 + P.shape[1], C.shape[1]
        pen = np.zeros((q, D.shape[1]))
        pen[:, n_unpen:] = np.sqrt(alpha) * np.eye(q)
        M, b = np.vstack([D, pen]), np.concatenate([yy, np.zeros(q)])
        if self.nonneg_mask_.any():
            lb = np.full(D.shape[1], -np.inf)
            lb[n_unpen:][self.nonneg_mask_] = 0.0
            coef = lsq_linear(M, b, bounds=(lb, np.inf), method="bvls").x
        else:
            coef = np.linalg.lstsq(M, b, rcond=None)[0]
        return mean, sd, coef

    @staticmethod
    def _predict_raw(P, C, fit):
        mean, sd, coef = fit
        return np.column_stack([np.ones(len(P)), (np.column_stack([P, C]) - mean) / sd]) @ coef

    def _fit_one(self, P, C, y, groups, alpha, lam):
        if self.fit_method != "huber":
            return self._solve(P, C, y, groups, alpha, lam)
        w = np.ones(len(y))
        for _ in range(50):  # IRLS for the Huber loss
            fit = self._solve(P, C, y, groups, alpha, 0.0, w)
            r = y - self._predict_raw(P, C, fit)
            scale = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
            u = np.abs(r) / (self.huber_k * scale)
            w_new = np.where(u <= 1, 1.0, 1.0 / np.maximum(u, 1e-12))
            if np.max(np.abs(w_new - w)) < 1e-6:
                break
            w = w_new
        return fit

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self.composition_ = self.composition or {e: [e] for e in ELEMENTS if e in X.columns}
        self.nonneg_mask_ = np.array([name in self.nonneg for name in self.composition_])
        P, C = self._design(X)
        groups = X[GROUP_COL].to_numpy()
        lams = tuple(self.lams) if self.fit_method == "gls" else (0.0,)
        grid = [(a, lam) for lam in lams for a in self.alphas]
        if len(grid) == 1:
            self.alpha_, self.lam_ = grid[0]
            self.inner_rmse_ = {}
        else:
            sse = dict.fromkeys(grid, 0.0)
            rng = np.random.default_rng(self.seed)
            for tr, te in grouped_kfold(groups, self.inner_splits, rng):
                for g in grid:
                    fit = self._fit_one(P[tr], C[tr], y[tr], groups[tr], *g)
                    sse[g] += float(np.sum((self._predict_raw(P[te], C[te], fit) - y[te]) ** 2))
            self.inner_rmse_ = {g: float(np.sqrt(v / len(y))) for g, v in sse.items()}
            self.alpha_, self.lam_ = min(grid, key=lambda g: self.inner_rmse_[g])
        self.fit_ = self._fit_one(P, C, y, groups, self.alpha_, self.lam_)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._predict_raw(*self._design(X), self.fit_)


# ---------------------------------------------------------------- trees with descriptors

def descriptors(X: pd.DataFrame) -> np.ndarray:
    """Refractory sum, gamma-prime-former sum (wt%), Re-free flag."""
    c = lambda *els: X[list(els)].to_numpy(float).sum(axis=1)
    return np.column_stack([c("Re", "W", "Mo", "Ta"), c("Al", "Ti", "Ta", "Nb"), (X["Re"].to_numpy(float) == 0)])


class M4Desc(M4MonotoneBoost):
    """M4 with three descriptor columns added after the elements; monotone in T and stress as M4."""

    def features(self, X: pd.DataFrame) -> np.ndarray:
        comp = np.column_stack([X[e].to_numpy(float).sum(axis=1) for e in self.composition_.values()])
        return np.column_stack([comp, descriptors(X), 1.0 / kelvin(X), log_stress(X)])

    def _booster(self, depth: int, trees: int) -> HistGradientBoostingRegressor:
        cst = [0] * (len(self.composition_) + 3) + [1, -1]
        return HistGradientBoostingRegressor(
            max_depth=depth, max_iter=trees, learning_rate=self.learning_rate, max_leaf_nodes=None,
            min_samples_leaf=1, l2_regularization=0.0, monotonic_cst=cst, early_stopping=False,
            random_state=self.seed)


# ---------------------------------------------------------------- M1 + residual corrections

class ResidualCorrector(RegressorMixin, BaseEstimator):
    """M1 plus a correction learned from M1's out-of-fold residuals within the training data.

    kind: "gp_comp" (GP on the 8 major elements), "gp_cond" (GP on majors + 1/T + log stress), or
    "rf_comp" (random forest on the majors, leaf >= 8). The GP has a zero prior mean, so far from the
    training alloys the correction shrinks to 0; hyperparameters by marginal likelihood.
    Composition-only corrections are constant across T and stress, so they keep M1's monotonicity.
    """

    def __init__(self, kind="gp_comp", resid_splits=5, seed=SEED):
        self.kind = kind
        self.resid_splits = resid_splits
        self.seed = seed

    def _inputs(self, X: pd.DataFrame) -> np.ndarray:
        Z = X[MAJORS].to_numpy(float)
        if self.kind == "gp_cond":
            Z = np.column_stack([Z, 1.0 / kelvin(X), log_stress(X)])
        return Z

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        groups = X[GROUP_COL].to_numpy()
        pred = np.full(len(y), np.nan)
        rng = np.random.default_rng(self.seed)
        for tr, te in grouped_kfold(groups, self.resid_splits, rng):
            pred[te] = LinearLMP(seed=self.seed).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        resid = y - pred
        self.base_ = LinearLMP(seed=self.seed).fit(X, y)
        Z = self._inputs(X)
        self.z_mean_, self.z_sd_ = standardiser(Z)
        Zs = (Z - self.z_mean_) / self.z_sd_
        if self.kind.startswith("gp"):
            d = Zs.shape[1]
            kernel = (ConstantKernel(0.05, (1e-4, 10.0)) * RBF(np.full(d, 2.0), (0.05, 100.0))
                      + WhiteKernel(0.05, (1e-4, 1.0)))
            self.model_ = GaussianProcessRegressor(kernel, normalize_y=False, n_restarts_optimizer=2,
                                                   random_state=self.seed)
        else:
            self.model_ = RandomForestRegressor(n_estimators=300, min_samples_leaf=8, max_features=0.5,
                                                random_state=self.seed, n_jobs=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.model_.fit(Zs, resid)
        return self

    def correction(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict((self._inputs(X) - self.z_mean_) / self.z_sd_)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.base_.predict(X) + self.correction(X)


# ---------------------------------------------------------------- library and ensemble selection

def library() -> list[tuple[str, object]]:
    """The candidate library, fixed in PLAN.md section 2."""
    return [
        ("M0", M0LarsonMiller()),
        ("M1", LinearLMP()),
        ("M1 cubic", LinearLMP(degree=3)),
        ("M1 sqrt", LinearLMP(transform="sqrt")),
        ("M1 GLS", LinearLMP(fit_method="gls")),
        ("M1 Huber", LinearLMP(fit_method="huber")),
        ("M1 sign", LinearLMP(nonneg=EXPECTED_POSITIVE)),
        ("M1 grouped", LinearLMP(composition=GROUPED)),
        ("M1 sqrt cubic GLS", LinearLMP(degree=3, transform="sqrt", fit_method="gls")),
        ("M4", M4MonotoneBoost()),
        ("M4 desc", M4Desc()),
        ("M1 + GP comp", ResidualCorrector("gp_comp")),
        ("M1 + GP comp+cond", ResidualCorrector("gp_cond")),
        ("M1 + RF comp", ResidualCorrector("rf_comp")),
    ]


def ensemble_selection(P: np.ndarray, y: np.ndarray, n_iter: int = 30) -> np.ndarray:
    """Greedy forward selection with replacement (Caruana et al. 2004); returns weights summing to 1.

    P: (n, m) out-of-fold predictions of the m members. Ties go to the lower index.
    """
    counts = np.zeros(P.shape[1])
    current = np.zeros(len(y))
    for k in range(n_iter):
        candidate = (current[:, None] * k + P) / (k + 1)
        rmse = np.sqrt(((candidate - y[:, None]) ** 2).mean(axis=0))
        j = int(np.argmin(rmse))
        counts[j] += 1
        current = candidate[:, j]
    return counts / n_iter


def inner_oof(lib, X: pd.DataFrame, y: np.ndarray, n_splits: int, seed: int) -> np.ndarray:
    """Out-of-fold predictions of every member by grouped K-fold over the alloys in X."""
    P = np.full((len(y), len(lib)), np.nan)
    rng = np.random.default_rng(seed)
    for tr, te in grouped_kfold(X[GROUP_COL].to_numpy(), n_splits, rng):
        for j, (_, est) in enumerate(lib):
            P[te, j] = clone(est).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    assert not np.isnan(P).any()
    return P


def nested_fold(X: pd.DataFrame, y: np.ndarray, train: np.ndarray, test: np.ndarray,
                inner_splits: int = 5, n_iter: int = 30, seed: int = SEED) -> dict:
    """One outer fold: inner OOF -> ensemble weights; every member refitted on the outer training set."""
    lib = library()
    Xtr, ytr = X.iloc[train], y[train]
    P = inner_oof(lib, Xtr, ytr, inner_splits, seed)
    Q = np.column_stack([clone(est).fit(Xtr, ytr).predict(X.iloc[test]) for _, est in lib])
    return {"test": test, "Q": Q, "weights": ensemble_selection(P, ytr, n_iter),
            "inner_rmse": np.sqrt(((P - ytr[:, None]) ** 2).mean(axis=0))}


class FittedEnsemble:
    """The ensemble fitted on a whole data set (for the sanity checks and any later use)."""

    def __init__(self, X: pd.DataFrame, y: np.ndarray, inner_splits: int = 5, n_iter: int = 30, seed: int = SEED):
        lib = library()
        P = inner_oof(lib, X, y, inner_splits, seed)
        self.weights = dict(zip([n for n, _ in lib], ensemble_selection(P, y, n_iter).tolist()))
        self.members = [(n, clone(est).fit(X, y)) for n, est in lib if self.weights[n] > 0]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return sum(self.weights[n] * m.predict(X) for n, m in self.members)


# ---------------------------------------------------------------- Part B: calibration with known tests

def variance_components(resid: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    """(tau2, sigma2): between-alloy and within-alloy variance of residuals (one-way ANOVA moments)."""
    alloys = np.unique(groups)
    means = np.array([resid[groups == a].mean() for a in alloys])
    n = np.array([(groups == a).sum() for a in alloys])
    within = sum(((resid[groups == a] - m) ** 2).sum() for a, m in zip(alloys, means))
    sigma2 = within / max(int((n - 1).sum()), 1)
    tau2 = max(0.0, float(np.mean(means**2) - sigma2 * np.mean(1.0 / n)))
    return tau2, float(sigma2)
