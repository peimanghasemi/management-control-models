"""Transfer pricing between two divisions of a decentralised firm.

An upstream division U produces an intermediate good with convex cost
``C_U(q) = f_U + c_U q^2 / 2``. A downstream division D turns it one-to-one
into a final product with unit processing cost ``c_D`` and sells it at the
inverse demand ``P(q) = a - b q``.

Headquarters sets a transfer price rule, divisions then optimise their own
profit. This is a leader-follower (bilevel) problem. The module compares
common rules with the first-best quantity that maximises firm profit:

* marginal cost pricing   t = C_U'(q)        -> first best
* full cost plus markup   t = (1 + mu) AC_U  -> distorted quantity (over- or
                                                under-production, depending on
                                                fixed cost and markup)
* market-based pricing    t = p_m            -> first best if an external
                                                market for the good exists
* optimal fixed price     t chosen by HQ, solved numerically as a bilevel problem
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

from scipy.optimize import brentq, minimize_scalar


@dataclass(frozen=True)
class Firm:
    a: float = 100.0   # demand intercept
    b: float = 1.0     # demand slope
    c_d: float = 10.0  # downstream unit processing cost
    c_u: float = 1.0   # upstream cost curvature
    f_u: float = 0.0   # upstream fixed cost

    def __post_init__(self):
        if self.a <= self.c_d:
            raise ValueError("demand intercept must exceed downstream unit cost")
        if min(self.b, self.c_u) <= 0:
            raise ValueError("b and c_u must be positive")

    # profits ------------------------------------------------------------------
    def upstream_cost(self, q: float) -> float:
        return self.f_u + 0.5 * self.c_u * q**2

    def firm_profit(self, q: float) -> float:
        return (self.a - self.b * q - self.c_d) * q - self.upstream_cost(q)

    def division_profits(self, q: float, t: float) -> tuple[float, float]:
        up = t * q - self.upstream_cost(q)
        down = (self.a - self.b * q - self.c_d - t) * q
        return up, down

    # first best -----------------------------------------------------------------
    def first_best_quantity(self) -> float:
        return (self.a - self.c_d) / (2 * self.b + self.c_u)

    # downstream best response to a unit transfer price --------------------------
    def downstream_quantity(self, t: float) -> float:
        return max((self.a - self.c_d - t) / (2 * self.b), 0.0)

    # pricing rules ----------------------------------------------------------------
    def marginal_cost_pricing(self) -> dict:
        """Transfer price equal to upstream marginal cost at the traded quantity.

        The quantity is the fixed point q = q_D(c_U q).
        """
        q = brentq(lambda q: q - self.downstream_quantity(self.c_u * q), 0.0, self.a / self.b)
        return self._summary("marginal cost", q, self.c_u * q)

    def full_cost_pricing(self, markup: float = 0.0) -> dict:
        """Transfer price equal to (1 + markup) times upstream average cost.

        With convex cost, average variable cost is c_U q / 2. Fixed costs are
        spread over the quantity. Fixed point q = q_D(t(q)).
        """
        def t_of(q):
            return (1 + markup) * (self.upstream_cost(q) / q) if q > 0 else 0.0
        hi = self.a / self.b
        g = lambda q: q - self.downstream_quantity(t_of(q))  # noqa: E731
        # with fixed costs there can be two fixed points; the larger one is the
        # stable outcome, so scan from the top for the last sign change
        grid = [hi * k / 2000 for k in range(1, 2001)]
        roots = [(x0, x1) for x0, x1 in itertools.pairwise(grid) if g(x0) <= 0 < g(x1)]
        if not roots:
            return self._summary(f"full cost (+{markup:.0%})", 0.0, float("nan"))
        q = brentq(g, *roots[-1])
        return self._summary(f"full cost (+{markup:.0%})", q, t_of(q))

    def market_based_pricing(self, p_m: float) -> dict:
        """External market for the intermediate good at price p_m.

        U produces where marginal cost equals p_m, D buys where its marginal
        revenue equals p_m, the difference is traded on the external market.
        Firm profit then includes external trade at p_m.
        """
        q_u = p_m / self.c_u
        q_d = self.downstream_quantity(p_m)
        profit = (self.a - self.b * q_d - self.c_d) * q_d - self.upstream_cost(q_u) + p_m * (q_u - q_d)
        return {"rule": f"market price ({p_m:g})", "q_upstream": q_u, "q_downstream": q_d,
                "transfer_price": p_m, "firm_profit": profit}

    def optimal_fixed_price(self) -> dict:
        """HQ chooses one unit price t, D picks q_D(t), U must deliver (bilevel)."""
        res = minimize_scalar(lambda t: -self.firm_profit(self.downstream_quantity(t)),
                              bounds=(0.0, self.a - self.c_d), method="bounded",
                              options={"xatol": 1e-10})
        t = res.x
        return self._summary("optimal fixed price (bilevel)", self.downstream_quantity(t), t)

    def _summary(self, rule: str, q: float, t: float) -> dict:
        up, down = self.division_profits(q, t) if q > 0 else (-self.f_u, 0.0)
        return {"rule": rule, "quantity": q, "transfer_price": t,
                "upstream_profit": up, "downstream_profit": down,
                "firm_profit": self.firm_profit(q) if q > 0 else -self.f_u,
                "efficiency": (self.firm_profit(q) if q > 0 else -self.f_u)
                / self.firm_profit(self.first_best_quantity())}


def compare_rules(firm: Firm, markups=(0.0, 0.1, 0.25)) -> list[dict]:
    rows = [firm.marginal_cost_pricing(), firm.optimal_fixed_price()]
    rows += [firm.full_cost_pricing(mu) for mu in markups]
    return rows
