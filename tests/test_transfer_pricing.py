import pytest

from mcm import Firm, compare_rules


@pytest.fixture
def firm():
    return Firm(a=100, b=1, c_d=10, c_u=1, f_u=200)


def test_marginal_cost_pricing_reaches_first_best(firm):
    res = firm.marginal_cost_pricing()
    assert res["quantity"] == pytest.approx(firm.first_best_quantity())
    assert res["efficiency"] == pytest.approx(1.0)


def test_bilevel_optimum_equals_marginal_cost_price(firm):
    opt = firm.optimal_fixed_price()
    mc = firm.marginal_cost_pricing()
    assert opt["transfer_price"] == pytest.approx(mc["transfer_price"], rel=1e-5)
    assert opt["efficiency"] == pytest.approx(1.0, abs=1e-9)


def test_full_cost_pricing_is_inefficient(firm):
    for mu in (0.0, 0.25, 0.5):
        assert firm.full_cost_pricing(mu)["efficiency"] < 1.0


def test_higher_markup_reduces_traded_quantity(firm):
    q = [firm.full_cost_pricing(mu)["quantity"] for mu in (0.0, 0.25, 0.5)]
    assert q[0] > q[1] > q[2]


def test_full_cost_without_fixed_cost_overproduces():
    f = Firm(a=100, b=1, c_d=10, c_u=1, f_u=0)
    assert f.full_cost_pricing(0.0)["quantity"] > f.first_best_quantity()


def test_market_price_rule_is_efficient_with_external_market(firm):
    p_m = 25.0
    res = firm.market_based_pricing(p_m)
    # integrated benchmark with external market: same decisions are optimal
    assert res["q_upstream"] == pytest.approx(p_m / firm.c_u)
    assert res["q_downstream"] == pytest.approx((firm.a - firm.c_d - p_m) / (2 * firm.b))


def test_division_profits_add_up(firm):
    for row in compare_rules(firm):
        assert row["upstream_profit"] + row["downstream_profit"] == pytest.approx(row["firm_profit"])


def test_invalid_firm():
    with pytest.raises(ValueError):
        Firm(a=5, c_d=10)
