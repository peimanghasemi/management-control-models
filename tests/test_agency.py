import numpy as np
import pytest

from mcm import LENModel, single_measure_weight, value_of_additional_measure


def test_single_measure_matches_textbook_formula():
    m = LENModel(b=10, c=2, r=0.5, m=[1.0], sigma=[[4.0]])
    assert m.optimal_weights()[0] == pytest.approx(single_measure_weight(10, 2, 0.5, 1.0, 4.0))


def test_closed_form_matches_numerical_optimum():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(3, 3))
    model = LENModel(b=5, c=1.5, r=0.8, m=[1.0, 0.6, 0.3], sigma=a @ a.T + np.eye(3))
    assert np.allclose(model.optimal_weights(), model.optimal_weights_numeric(), atol=1e-5)


def test_risk_neutral_agent_gets_first_best():
    model = LENModel(b=4, c=1, r=0.0, m=[1.0], sigma=[[9.0]])
    assert model.optimal_weights()[0] == pytest.approx(4.0)
    assert model.agency_cost() == pytest.approx(0.0, abs=1e-12)


def test_more_noise_means_weaker_incentives():
    w = [LENModel(b=10, c=1, r=1, m=[1.0], sigma=[[s]]).optimal_weights()[0] for s in (0.5, 2, 8)]
    assert w[0] > w[1] > w[2] > 0


def test_informativeness_principle():
    # second measure is informative about effort -> strictly positive value
    model = LENModel(b=10, c=1, r=1, m=[1.0, 0.5], sigma=[[4.0, 0.0], [0.0, 4.0]])
    assert value_of_additional_measure(model, [0]) > 0


def test_pure_noise_measure_is_used_for_insurance_only_if_correlated():
    # uninformative, uncorrelated measure adds nothing
    model = LENModel(b=10, c=1, r=1, m=[1.0, 0.0], sigma=[[4.0, 0.0], [0.0, 1.0]])
    assert value_of_additional_measure(model, [0]) == pytest.approx(0.0, abs=1e-9)
    # uninformative but correlated measure filters noise -> positive value (relative performance evaluation)
    model = LENModel(b=10, c=1, r=1, m=[1.0, 0.0], sigma=[[4.0, 1.5], [1.5, 1.0]])
    assert value_of_additional_measure(model, [0]) > 0
    assert model.optimal_weights()[1] < 0


def test_input_validation():
    with pytest.raises(ValueError):
        LENModel(b=1, c=1, r=1, m=[1.0, 1.0], sigma=[[1.0]])
    with pytest.raises(ValueError):
        LENModel(b=1, c=1, r=1, m=[1.0, 1.0], sigma=[[1.0, 0.5], [0.4, 1.0]])
    with pytest.raises(ValueError):
        LENModel(b=1, c=0, r=1, m=[1.0], sigma=[[1.0]])
