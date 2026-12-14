"""Check the KDE implementation used by candidate scoring."""

import numpy as np
import pytest
from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution
from optuna.trial import create_trial

from lighthouse.evaluators import kde


def test_good_bad_uses_only_training_values_and_respects_minimization():
    values = np.array([5.0, 2, 4, 3, 1, -100, 100])
    train = np.arange(5)
    good, bad = kde.split_good_bad(values, train, maximize=False)
    assert good.tolist() == [4]
    assert set(bad) == {0, 1, 2, 3}
    values[5:] *= -100
    np.testing.assert_array_equal(good, kde.split_good_bad(values, train, False)[0])
    assert kde.split_good_bad(values, train, True)[0].tolist() == [0]


def test_encoding_respects_logs_steps_and_unordered_categories():
    space = {
        "x": FloatDistribution(1, 100, log=True),
        "n": IntDistribution(10, 30, step=10),
        "c": CategoricalDistribution(["a", "b"]),
    }
    trials = [create_trial(params={"x": 10, "n": 20, "c": "b"}, distributions=space, value=1)]
    x, var_type, _ = kde.kde_encoding(trials, space)
    assert var_type == "cou"
    np.testing.assert_allclose(x, [[0.5, 1, 1]])


def test_log_kde_matches_statsmodels_pdf_and_survives_pdf_underflow():
    rng = np.random.default_rng(42)
    data = np.column_stack([rng.normal(size=80), rng.integers(0, 4, 80), rng.integers(0, 3, 80)])
    space = {
        "x": FloatDistribution(-5, 5),
        "n": IntDistribution(0, 3),
        "c": CategoricalDistribution(["a", "b", "c"]),
    }
    model, _ = kde.fit_kde(data, "cou", space, "normal_reference")
    queries = np.array([[0.1, 2, 1], [-0.5, 0, 2]])
    np.testing.assert_allclose(
        kde.kde_logpdf(model, queries), np.log(model.pdf(queries)), atol=1e-12
    )
    far = np.array([[1000.0, 1, 1]])
    assert model.pdf(far) == 0
    assert np.isfinite(kde.kde_logpdf(model, far)).all()


def test_missing_category_is_an_explicit_blocker():
    data = np.array([[0.1, 0], [0.2, 0], [0.3, 0], [0.4, 0]])
    with pytest.raises(ValueError, match="lacks declared categories"):
        kde.fit_kde(
            data, "cu", {"x": FloatDistribution(0, 1), "c": CategoricalDistribution(["a", "b"])}
        )


def test_optimizer_timeout_is_explicit_and_never_falls_back(monkeypatch):
    from contextlib import contextmanager

    @contextmanager
    def immediate_timeout(seconds):
        raise TimeoutError("test CV time limit")
        yield

    monkeypatch.setattr(kde, "time_limit", immediate_timeout)
    model, info = kde.fit_kde(
        np.arange(20.0).reshape(-1, 1), "c", {"x": FloatDistribution(0, 20)}
    )
    assert info["used"] == "bounded_ml"
    assert info["fallback"] is None
    assert not info["success"] and not info["optimization_verified"]
    assert info["message"] == "test CV time limit"
    assert np.isfinite(model.bw).all()


def test_vectorized_loo_matches_statsmodels_and_analytic_gradient():
    from scipy.optimize import check_grad
    from statsmodels.nonparametric.kernel_density import KDEMultivariate

    rng = np.random.default_rng(42)
    data = np.column_stack([rng.normal(size=30), rng.integers(0, 4, 30), np.tile([0, 1, 2], 10)])
    theta = np.array([np.log(0.4), 0.6, 0.3])
    objective = kde.loo_objective(data, "cou")
    loss, gradient = objective(theta)
    model = KDEMultivariate(data, "cou", bw=[0.4, 0.6, 0.3])
    expected = model.loo_likelihood(model.bw, np.log) / len(data) + np.log(len(data) - 1)
    assert np.isclose(loss, expected, atol=1e-12)
    assert check_grad(lambda x: objective(x)[0], lambda x: objective(x)[1], theta) < 1e-5
    assert np.isfinite(gradient).all()


def test_optimizer_improves_valid_loo_without_post_fit_clipping():
    rng = np.random.default_rng(8)
    space = {"x": FloatDistribution(0.1, 1, log=True), "n": IntDistribution(1, 4)}
    x = np.column_stack([rng.uniform(size=150), rng.integers(0, 4, size=150)])
    var_type = "co"
    model, info = kde.fit_kde(x, var_type, space)
    assert info["success"] and info["optimization_verified"]
    assert info["mean_loo_loglikelihood_gain"] > 1e-6
    assert info["bandwidth_changed"] and not info["post_fit_clipping"]
    assert info["evaluations"] > 1
    ordinal = var_type.index("o")
    assert info["initial_bandwidth"][ordinal] == 0.5
    assert 0 < model.bw[ordinal] < 1
    assert np.all(np.array(info["initial_bandwidth"]) >= info["lower_bounds"])
    assert np.all(np.array(info["initial_bandwidth"]) <= info["upper_bounds"])


@pytest.mark.parametrize("initial", [0.1, 0.3, 0.5, 0.7, 0.9])
def test_custom_start_changes_only_discrete_initialization(initial):
    rng = np.random.default_rng(12)
    data = np.column_stack([rng.uniform(size=60), np.tile([0, 1, 2], 20), np.tile([0, 1], 30)])
    space = {
        "x": FloatDistribution(0, 1),
        "n": IntDistribution(0, 2),
        "category": CategoricalDistribution(["a", "b"]),
    }
    _, info = kde.fit_kde(data, "cou", space, discrete_initial=initial)
    np.testing.assert_allclose(info["initial_bandwidth"][1:], initial)
    assert info["initial_bandwidth"][0] == info["raw_normal_reference_bandwidth"][0]
    assert info["success"]
    assert np.isfinite(info["final_mean_loo_loglikelihood"])
