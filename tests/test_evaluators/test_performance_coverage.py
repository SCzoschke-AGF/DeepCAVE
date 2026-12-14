"""Exact pairs, nearest-neighbor isolation, empirical bins and threshold reuse."""

from types import SimpleNamespace

import numpy as np
import pytest
from ConfigSpace import (
    CategoricalHyperparameter,
    ConfigurationSpace,
    EqualsCondition,
    UniformFloatHyperparameter,
)
from scipy.spatial.distance import pdist

from lighthouse.evaluators import performance_coverage as coverage
from lighthouse.evaluators.rashomon import (
    cached_pairwise_configuration_distances,
    pairwise_configuration_distances,
)
from lighthouse.runs.status import Status


def make_run(configs=None, costs=None):
    configs = configs or [{"x": 0.0}, {"x": 0.0}, {"x": 0.4}, {"x": 1.0}]
    costs = costs or [[0.0, 4.0], [0.02, 3.0], [0.1, 2.0], [0.5, 1.0]]
    objectives = [SimpleNamespace(name="AP"), SimpleNamespace(name="Loss")]
    return SimpleNamespace(
        id="performance-study",
        name="Performance study",
        latest_change=1,
        configspace=ConfigurationSpace(space={"x": (0.0, 1.0)}),
        history=[
            SimpleNamespace(
                config_id=i,
                costs=value,
                status=Status.SUCCESS,
                additional={"optuna_trial_number": i},
            )
            for i, value in enumerate(costs)
        ],
        get_config=lambda index: configs[index],
        get_objective=lambda index: objectives[index],
        get_objective_ids=lambda: [0, 1],
        get_highest_budget=lambda: 1,
    )


def test_missing_nonfinite_failed_and_incompatible_trials_are_excluded():
    run = make_run(
        configs=[
            {"x": 0.0},
            {"x": 0.2},
            {"x": 0.4},
            {"x": 0.6},
            {"x": 0.8},
            {"x": 2.0},
            {"x": 1.0},
        ],
        costs=[[0.0], [None], [np.nan], [np.inf], [0.8], [0.7], [1.0]],
    )
    run.history[4].status = Status.FAILED
    prepared = coverage.prepare_performance_trials(run, 0)
    assert prepared["trial_ids"] == [0, 6]
    assert prepared["excluded"] == 5


def test_existing_log_categorical_and_conditional_normalization_is_preserved():
    run = make_run(
        configs=[{"model": "a", "rate": 1e-4}, {"model": "a", "rate": 1e-2}, {"model": "b"}],
        costs=[[0], [1], [2]],
    )
    space = ConfigurationSpace()
    model = CategoricalHyperparameter("model", ["a", "b"])
    rate = UniformFloatHyperparameter("rate", 1e-4, 1.0, log=True)
    space.add([model, rate, EqualsCondition(rate, model, "a")])
    run.configspace = space
    prepared = coverage.prepare_performance_trials(run, 0)
    distances = pairwise_configuration_distances(
        prepared["matrix"], space, weights={"model": 1, "rate": 3}
    )
    assert distances == pytest.approx([np.sqrt(3 * 0.5**2 / 4), 1.0, 1.0])


def test_blocked_rashomon_distances_match_compiled_reference():
    space = ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0)})
    matrix = np.random.default_rng(5).uniform(size=(2051, 2))
    actual = pairwise_configuration_distances(matrix, space, weights={"x": 1, "y": 3})
    expected = pdist(matrix * np.sqrt([1, 3])) / 2
    np.testing.assert_allclose(actual, expected, rtol=1e-6)


def test_shared_distance_cache_checks_actual_inputs_in_addition_to_caller_key():
    space = ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0)})
    matrix = np.asarray([[0, 0], [1, 0]], dtype=float)
    first = cached_pairwise_configuration_distances(
        ("same-caller-key",), matrix, space, weights={"x": 1, "y": 0}
    )
    changed = cached_pairwise_configuration_distances(
        ("same-caller-key",), matrix, space, weights={"x": 0, "y": 1}
    )
    assert first.tolist() == [1.0] and changed.tolist() == [0.0]


def test_source_key_changes_with_objective_eligibility_and_configuration():
    run = make_run()
    original = coverage.performance_source_key(run, 0)
    assert coverage.performance_source_key(run, 1) != original
    run.history[0].costs[0] = 0.3
    assert coverage.performance_source_key(run, 0) != original
    run.history[0].costs[0] = 0.0
    run.history[0].status = Status.FAILED
    assert coverage.performance_source_key(run, 0) != original
    run.history[0].status = Status.SUCCESS
    run.get_config = lambda _: {"x": 0.2}
    assert coverage.performance_source_key(run, 0) != original
