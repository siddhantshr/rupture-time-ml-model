"""Model ladder (game plan, section 5). Every model takes the raw test DataFrame
and builds its own features, so CV and checks treat all models the same way."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression

from .features import physics_features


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
