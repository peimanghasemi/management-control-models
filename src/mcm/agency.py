"""Optimal linear incentive contracts in the LEN model.

The LEN setting (Linear contract, Exponential utility, Normal noise) is the
standard workhorse for analytical research on performance measurement and
incentive design in management accounting.

Setting
-------
* The agent chooses effort ``e >= 0`` at private cost ``c e^2 / 2``.
* The principal's gross payoff is ``x = b e + noise``.
* ``k`` contractible performance measures ``y = m e + eps`` with
  ``eps ~ N(0, Sigma)`` are available.
* The agent is paid ``w = alpha + v' y`` and has CARA utility with
  absolute risk aversion ``r``.

Given ``v`` the agent chooses ``e*(v) = m'v / c``. The principal maximises the
certainty equivalent of total surplus

    S(v) = b e*(v) - c e*(v)^2 / 2 - (r / 2) v' Sigma v,

which gives the closed form ``(m m' / c + r Sigma) v* = (b / c) m``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class LENModel:
    b: float                 # marginal value of effort to the principal
    c: float                 # effort cost parameter
    r: float                 # agent's absolute risk aversion
    m: np.ndarray            # sensitivities of the measures to effort, shape (k,)
    sigma: np.ndarray        # covariance matrix of measurement noise, shape (k, k)

    def __post_init__(self):
        m = np.atleast_1d(np.asarray(self.m, dtype=float))
        s = np.atleast_2d(np.asarray(self.sigma, dtype=float))
        if s.shape != (m.size, m.size):
            raise ValueError("sigma must be a k x k matrix matching m")
        if not np.allclose(s, s.T):
            raise ValueError("sigma must be symmetric")
        if np.any(np.linalg.eigvalsh(s) < -1e-12):
            raise ValueError("sigma must be positive semi-definite")
        if self.c <= 0 or self.r < 0:
            raise ValueError("c must be positive and r non-negative")
        object.__setattr__(self, "m", m)
        object.__setattr__(self, "sigma", s)

    # agent ----------------------------------------------------------------
    def effort(self, v: np.ndarray) -> float:
        return max(float(self.m @ np.asarray(v, dtype=float)) / self.c, 0.0)

    def risk_premium(self, v: np.ndarray) -> float:
        v = np.asarray(v, dtype=float)
        return 0.5 * self.r * float(v @ self.sigma @ v)

    # principal --------------------------------------------------------------
    def surplus(self, v: np.ndarray) -> float:
        e = self.effort(v)
        return self.b * e - 0.5 * self.c * e**2 - self.risk_premium(v)

    def optimal_weights(self) -> np.ndarray:
        """Closed-form optimal incentive weights v*."""
        a = np.outer(self.m, self.m) / self.c + self.r * self.sigma
        return np.linalg.solve(a, self.b * self.m / self.c)

    def optimal_weights_numeric(self) -> np.ndarray:
        """Numerical optimum, used to verify the closed form."""
        res = minimize(lambda v: -self.surplus(v), x0=np.zeros_like(self.m), method="BFGS")
        return res.x

    def first_best_surplus(self) -> float:
        """Surplus when effort is contractible (no risk premium): b^2 / (2c)."""
        return self.b**2 / (2 * self.c)

    def agency_cost(self) -> float:
        return self.first_best_surplus() - self.surplus(self.optimal_weights())


def single_measure_weight(b: float, c: float, r: float, m: float, s2: float) -> float:
    """Textbook formula for one measure: v* = b m / (m^2 + r c s2)."""
    return b * m / (m**2 + r * c * s2)


def value_of_additional_measure(model: LENModel, idx_base: list[int]) -> float:
    """Increase in surplus from adding all other measures to the measures in ``idx_base``.

    The informativeness principle says this is strictly positive unless the
    extra measures carry no additional information about effort.
    """
    base = LENModel(model.b, model.c, model.r, model.m[idx_base],
                    model.sigma[np.ix_(idx_base, idx_base)])
    return model.surplus(model.optimal_weights()) - base.surplus(base.optimal_weights())
