"""Sampling-space statistics and reproducible coverage simulations."""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from ConfigSpace import (
    BetaFloatHyperparameter,
    CategoricalHyperparameter,
    Configuration,
    ConfigurationSpace,
    EqualsCondition,
    ForbiddenAndConjunction,
    ForbiddenEqualsClause,
    ForbiddenLessThanRelation,
    GreaterThanCondition,
    NormalFloatHyperparameter,
    OrdinalHyperparameter,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)
from scipy.integrate import trapezoid
from scipy.stats import beta, qmc, truncnorm

from deepcave.evaluators import coverage
from deepcave.evaluators.pairwise_geometry import (
    _discrete_reference,
    _mixed_reference,
    _pair_support,
    pair_geometry,
)
from deepcave.runs.status import Status


def make_run(space, configurations, statuses=None):
    statuses = statuses or [Status.SUCCESS] * len(configurations)
    return SimpleNamespace(
        id="coverage-test",
        name="Coverage test",
        configspace=space,
        latest_change=1,
        history=[
            SimpleNamespace(config_id=i, budget=1, seed=0, status=status)
            for i, status in enumerate(statuses)
        ],
        get_config=lambda index: configurations[index],
    )


def test_log_sampling_space_and_trial_statuses():
    space = ConfigurationSpace()
    space.add(UniformFloatHyperparameter("lr", 0.005, 0.08, log=True))
    run = make_run(
        space,
        [{"lr": 0.005}, {"lr": 0.02}, {"lr": 0.08}],
        [Status.SUCCESS, Status.CRASHED, Status.PRUNED],
    )
    data = coverage.prepare_coverage(run)
    np.testing.assert_allclose(data.points[:, 0], [0])
    assert data.overview["trials"] == 1
    assert data.overview["total_trials"] == 3
    assert data.overview["complete"] == 1
    assert data.overview["failed"] == 1
    assert data.overview["statuses"]["PRUNED"] == 1
    (row,) = coverage.compute_univariate_coverage(data, bins=2)
    assert row["range_fraction"] == 0
    assert row["max_gap"] == 1
    assert row["raw_max_gap"] is None
    assert row["coverage"] == 0.5
    assert row["expected"] == [0.5, 0.5]
    assert row["distribution"] == "LogUniformFloat"


def test_nonuniform_continuous_distributions_use_actual_sampling_cdf():
    space = ConfigurationSpace()
    space.add(
        [
            BetaFloatHyperparameter("beta", alpha=2, beta=3, lower=0, upper=1),
            NormalFloatHyperparameter("normal", mu=0, sigma=1, lower=-3, upper=3),
        ]
    )
    data = coverage.normalize_configurations(space, [{"beta": 0.25, "normal": 1}])
    assert data.points[0, 0] == pytest.approx(beta.cdf(0.25, 2, 3))
    assert data.points[0, 1] == pytest.approx(truncnorm.cdf(1, -3, 3))


@pytest.mark.parametrize(
    "values, bounds, observed",
    [
        ([0.1, 0.2, 0.8, 0.9], [0.2, 0.8], [True, True]),
        ([0.7, 0.8], [0, 0.7], [False, True]),
        ([0.2, 0.3], [0.3, 1], [True, False]),
        ([0.4, 0.4], [0.4, 1], [True, False]),
        ([0.5], [0, 0.5], [False, True]),
    ],
)
def test_continuous_gap_retains_edges_and_exact_observed_boundaries(values, bounds, observed):
    space = ConfigurationSpace(space={"x": (0.0, 1.0)})
    (row,) = coverage.compute_univariate_coverage(
        coverage.normalize_configurations(space, [{"x": x} for x in values])
    )
    gap = row["largest_gap"]
    assert [gap["lower"], gap["upper"]] == pytest.approx(bounds)
    assert [gap["lower_value"], gap["upper_value"]] == pytest.approx(bounds)
    assert [gap["lower_observed"], gap["upper_observed"]] == observed
    assert gap["width"] == row["max_gap"] == pytest.approx(bounds[1] - bounds[0])
    assert row["trial_coordinates"] == sorted(values)
    assert not any(gap["lower"] < x < gap["upper"] for x in row["trial_coordinates"])


def test_gap_is_selected_in_log_sampling_space_not_original_units():
    space = ConfigurationSpace()
    space.add(UniformFloatHyperparameter("lr", 0.001, 1, log=True))
    (row,) = coverage.compute_univariate_coverage(
        coverage.normalize_configurations(space, [{"lr": x} for x in [0.001, 0.1, 1]])
    )
    gap = row["largest_gap"]
    assert [gap["lower"], gap["upper"]] == pytest.approx([0, 2 / 3])
    assert [gap["lower_value"], gap["upper_value"]] == pytest.approx([0.001, 0.1])
    assert row["raw_max_gap"] == pytest.approx(0.9)


def test_trial_rug_and_gap_boundaries_are_not_subsampled_with_ecdf():
    space = ConfigurationSpace(space={"x": (0.0, 1.0)})
    values = np.r_[np.linspace(0, 0.4, 1500), np.linspace(0.6, 1, 1500)]
    (row,) = coverage.compute_univariate_coverage(
        coverage.normalize_configurations(space, [{"x": x} for x in values])
    )
    assert len(row["ecdf_x"]) == 1000
    assert len(row["trial_coordinates"]) == 3000
    assert [row["largest_gap"]["lower"], row["largest_gap"]["upper"]] == pytest.approx([0.4, 0.6])


def test_weighted_categories_and_inactive_parameters():
    space = ConfigurationSpace()
    category = CategoricalHyperparameter("kind", ["a", "b", "c"], weights=[1, 2, 1])
    child = UniformFloatHyperparameter("child", 0, 1)
    space.add([category, child, EqualsCondition(child, category, "a")])
    data = coverage.normalize_configurations(
        space,
        [
            {"kind": "a", "child": 0.2},
            {"kind": "a", "child": 0.8},
            {"kind": "b"},
            {"kind": "c"},
        ],
    )
    rows = {row["name"]: row for row in coverage.compute_univariate_coverage(data)}
    assert rows["kind"]["expected"] == [1, 2, 1]
    assert rows["kind"]["relative_deviation"] == [1, -0.5, 0]
    assert rows["child"]["conditional"] is True
    assert rows["child"]["active_trials"] == 2
    assert rows["child"]["inactive_trials"] == 2
    assert np.isnan(data.points[2:, 1]).all()
    (pair,) = coverage.compute_pairwise_coverage(data)["pairs"]
    assert pair["active_trials"] == 2
    assert pair["mmd"] >= 0
    assert 0 <= pair["max_radius"] <= 1
    assert pair["reference_samples"] > 0


def test_integer_steps_and_missing_edge_runs():
    space = ConfigurationSpace()
    space.add(UniformIntegerHyperparameter("depth", 1, 9, meta={"step": 2}))
    data = coverage.normalize_configurations(space, [{"depth": 1}, {"depth": 5}])
    (row,) = coverage.compute_univariate_coverage(data)
    assert row["labels"] == ["1", "3", "5", "7", "9"]
    assert row["frequencies"] == [1, 0, 1, 0, 0]
    assert row["expected"] == pytest.approx([0.4] * 5)
    assert row["coverage"] == pytest.approx(0.4)
    assert row["largest_missing_run"] == 2
    assert row["unseen"] == ["3", "7", "9"]


def test_log_integer_mass_matches_native_sampling():
    space = ConfigurationSpace()
    hp = UniformIntegerHyperparameter("depth", 1, 10, log=True)
    space.add(hp)
    axis = coverage.CoverageAxis(hp)
    left, right = axis.mass_edges(np.arange(10))
    assert sum(right - left) == pytest.approx(1)
    # Native ConfigSpace quantization boundaries in value space are 1 + k*9/10.
    expected = np.diff(np.log10(1 + np.arange(11) * 0.9))
    np.testing.assert_allclose(right - left, expected)


def test_integer_ecdf_uses_support_and_cumulative_empirical_frequencies():
    space = ConfigurationSpace()
    space.add(UniformIntegerHyperparameter("max_depth", 13, 17))
    (row,) = coverage.compute_univariate_coverage(
        coverage.normalize_configurations(
            space, [{"max_depth": value} for value in [13, 13, 15, 17]]
        )
    )
    assert row["ecdf_x"] == row["expected_cdf_x"] == [13, 14, 15, 16, 17]
    assert row["ecdf_y"] == pytest.approx([0.5, 0.5, 0.75, 0.75, 1])
    assert row["expected_cdf_y"] == pytest.approx([0.2, 0.4, 0.6, 0.8, 1])
    assert row["ks"] == pytest.approx(0.3)
    assert "pvalue" not in row


@pytest.mark.parametrize("upper", [2000, 2001])
def test_integer_ecdf_uses_only_valid_stepped_support(upper):
    space = ConfigurationSpace()
    space.add(UniformIntegerHyperparameter("n_estimators", 300, upper, meta={"step": 50}))
    (row,) = coverage.compute_univariate_coverage(
        coverage.normalize_configurations(
            space, [{"n_estimators": value} for value in [300, 350, 2000]]
        )
    )
    support = list(range(300, 2001, 50))
    assert row["ecdf_x"] == row["expected_cdf_x"] == support
    np.testing.assert_allclose(row["expected_cdf_y"], np.arange(1, 36) / 35)
    np.testing.assert_allclose(row["ecdf_y"], [1 / 3] + [2 / 3] * 33 + [1])
    assert row["ks"] == pytest.approx(2 / 3 - 2 / 35)


def test_integer_ecdf_uses_explicit_support_probabilities():
    space = ConfigurationSpace()
    space.add(
        UniformIntegerHyperparameter(
            "depth", 1, 9, meta={"step": 2, "probabilities": [0.1, 0.2, 0, 0.3, 0.4]}
        )
    )
    (row,) = coverage.compute_univariate_coverage(
        coverage.normalize_configurations(space, [{"depth": 3}, {"depth": 9}])
    )
    assert row["ecdf_x"] == [1, 3, 5, 7, 9]
    assert row["ecdf_y"] == pytest.approx([0, 0.5, 0.5, 0.5, 1])
    assert row["expected_cdf_y"] == pytest.approx([0.1, 0.3, 0.3, 0.6, 1])
    assert row["expected"] == pytest.approx([0.2, 0.4, 0, 0.6, 0.8])
    assert row["ks"] == pytest.approx(0.2)


@pytest.mark.parametrize("probabilities", [[0.5, 0.5], [1, -1, 1], [0, 0, 0], [1, np.nan, 1]])
def test_integer_probabilities_must_match_the_valid_support(probabilities):
    hp = UniformIntegerHyperparameter("depth", 1, 3, meta={"probabilities": probabilities})
    with pytest.raises(ValueError, match="per valid support value"):
        coverage.CoverageAxis(hp).mass_edges(np.arange(3))


def test_log_integer_ecdf_uses_configured_nonuniform_masses():
    space = ConfigurationSpace()
    space.add(UniformIntegerHyperparameter("depth", 1, 10, log=True))
    (row,) = coverage.compute_univariate_coverage(
        coverage.normalize_configurations(space, [{"depth": 1}, {"depth": 10}])
    )
    np.testing.assert_allclose(row["expected_cdf_y"], np.log10(1 + np.arange(1, 11) * 0.9))
    assert row["ecdf_x"] == list(range(1, 11))
    assert row["ks"] == pytest.approx(max(abs(np.asarray(row["ecdf_y"]) - row["expected_cdf_y"])))


def test_unobserved_integer_has_expected_cdf_but_no_empirical_cdf_or_distance():
    space = ConfigurationSpace()
    space.add(UniformIntegerHyperparameter("depth", 13, 17))
    (row,) = coverage.compute_univariate_coverage(coverage.normalize_configurations(space, []))
    assert row["ecdf_x"] == row["ecdf_y"] == []
    assert row["expected_cdf_x"] == [13, 14, 15, 16, 17]
    assert row["expected_cdf_y"] == pytest.approx([0.2, 0.4, 0.6, 0.8, 1])
    assert row["ks"] is None


def test_huge_integer_ranges_do_not_materialize_the_lattice():
    space = ConfigurationSpace()
    space.add(UniformIntegerHyperparameter("integer", 1, 1_000_000_000))
    (row,) = coverage.compute_univariate_coverage(
        coverage.normalize_configurations(space, [{"integer": 1}, {"integer": 100}])
    )
    assert len(row["labels"]) == 2
    assert row["frequency_table_complete"] is False
    assert row["unseen_count"] == 999_999_998
    assert row["largest_missing_run"] == 999_999_900
    assert row["ks"] == pytest.approx(1 - 100 / 1_000_000_000)
    assert row["ecdf_complete"] is False
    assert len(row["ecdf_x"]) <= 3000
    assert row["expected_cdf_y"][-1] == 1


def test_large_integer_distance_includes_unvisited_support_before_observation():
    space = ConfigurationSpace()
    space.add(UniformIntegerHyperparameter("integer", 1, 1_000_000_000))
    (row,) = coverage.compute_univariate_coverage(
        coverage.normalize_configurations(space, [{"integer": 1_000_000_000}])
    )
    assert row["ks"] == pytest.approx(999_999_999 / 1_000_000_000)


def test_discrepancy_matches_scipy_and_labels_the_projection():
    space = ConfigurationSpace()
    space.add(
        [
            UniformFloatHyperparameter("x", 0, 1),
            UniformIntegerHyperparameter("z", 1, 3, default_value=1),
        ]
    )
    data = coverage.normalize_configurations(space, [{"x": 0.25, "z": 1}, {"x": 0.75, "z": 3}])
    result = coverage.compute_global_discrepancy(data)
    assert result["parameters"] == ["x"]
    assert result["centered"] == pytest.approx(qmc.discrepancy([[0.25], [0.75]]))
    assert result["l2_star"] == pytest.approx(qmc.discrepancy([[0.25], [0.75]], method="L2-star"))
    space.add(ForbiddenEqualsClause(space["z"], 2))
    constrained = coverage.normalize_configurations(space, data.values)
    assert coverage.compute_global_discrepancy(constrained)["centered"] is None
    assert "forbidden" in coverage.compute_global_discrepancy(constrained)["reason"]


def test_full_space_comparison_detects_joint_structure_in_discrete_parameters():
    space = ConfigurationSpace(space={"category": ["a", "b"], "integer": (0, 1)})
    configurations = [
        {"category": category, "integer": integer} for category in ("a", "b") for integer in (0, 1)
    ]
    reference = coverage.normalize_configurations(space, configurations * 4)
    matching = coverage.compute_sampling_uniformity(reference, reference)
    dependent = coverage.normalize_configurations(space, [configurations[0], configurations[3]] * 8)
    changed = coverage.compute_sampling_uniformity(dependent, reference)
    assert matching["mixed_mmd"] == pytest.approx(0, abs=1e-8)
    assert changed["mixed_mmd"] > 0.1
    assert changed["mixed_parameters"] == ["category", "integer"]
    assert changed["centered"] is None
    assert changed["mixed_reason"] is None


def test_full_space_comparison_is_independent_of_category_order():
    values = [{"choice": "a"}] * 6 + [{"choice": "b"}] * 2
    references = [{"choice": "a"}, {"choice": "b"}] * 8
    results = []
    for order in (["a", "b"], ["b", "a"]):
        space = ConfigurationSpace(space={"choice": order})
        results.append(
            coverage.compute_sampling_uniformity(
                coverage.normalize_configurations(space, values),
                coverage.normalize_configurations(space, references),
            )["mixed_mmd"]
        )
    assert results[0] == pytest.approx(results[1])
    assert results[0] > 0


def test_full_space_comparison_handles_conditions_and_forbidden_combinations():
    space = ConfigurationSpace(space={"kind": ["a", "b"], "depth": (1, 3), "x": (0.0, 1.0)})
    space.add(EqualsCondition(space["depth"], space["kind"], "b"))
    space.add(
        ForbiddenAndConjunction(
            ForbiddenEqualsClause(space["kind"], "b"),
            ForbiddenEqualsClause(space["depth"], 3),
        )
    )
    references = coverage.sample_reference_design(space, 64, 3)
    matching = coverage.compute_sampling_uniformity(references, references)
    inactive = coverage.normalize_configurations(space, [{"kind": "a", "x": 0.5}] * 64)
    shifted = coverage.compute_sampling_uniformity(inactive, references)
    assert matching["mixed_mmd"] == pytest.approx(0, abs=1e-8)
    assert shifted["mixed_mmd"] > matching["mixed_mmd"]
    assert shifted["mixed_conditional_parameters"] == ["depth"]
    assert shifted["mixed_reason"] is None
    assert shifted["centered"] is None  # The classic projection remains unavailable.
    points, axes = coverage._mixed_coordinates(references)
    assert np.linalg.eigvalsh(coverage._mixed_kernel(points, points, axes)).min() >= -1e-10
    json.dumps(shifted, allow_nan=False)


def test_full_space_comparison_has_bounded_reproducible_work(monkeypatch):
    monkeypatch.setattr(coverage, "MIXED_MMD_MAX_TRIALS", 8)
    monkeypatch.setattr(coverage, "MIXED_MMD_REFERENCES", 6)
    space = ConfigurationSpace(space={"x": (0.0, 1.0)})
    observed = coverage.sample_reference_design(space, 20, 7)
    references = coverage.sample_reference_design(space, 32, 9)
    result = coverage.compute_sampling_uniformity(observed, references)
    assert result == coverage.compute_sampling_uniformity(observed, references)
    assert result["mixed_trials"] == 8
    assert result["mixed_reference_samples"] == 6
    assert all(row["mixed_trials"] <= 8 for row in result["checkpoints"])
    left = observed.points[np.random.default_rng(0).choice(20, 8, replace=False), 0]
    right = references.points[np.random.default_rng(1).choice(32, 6, replace=False), 0]

    def mean_kernel(a, b):
        return np.exp(-0.5 * ((a[:, None] - b[None, :]) / 0.2) ** 2).mean()

    expected = np.sqrt(
        max(0, mean_kernel(left, left) + mean_kernel(right, right) - 2 * mean_kernel(left, right))
    )
    assert result["mixed_mmd"] == pytest.approx(expected)


def test_full_space_comparison_reports_no_varying_parameters():
    space = ConfigurationSpace(space={"fixed": 42})
    data = coverage.normalize_configurations(space, [{"fixed": 42}])
    result = coverage.compute_sampling_uniformity(data, data)
    assert result["mixed_mmd"] is None
    assert result["mixed_reason"] == "No varying parameters."


def test_pairwise_grid_occupancy_and_ranking():
    space = ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0), "z": (0.0, 1.0)})
    data = coverage.normalize_configurations(
        space,
        [
            {"x": 0, "y": 0, "z": 0},
            {"x": 0, "y": 1, "z": 0},
            {"x": 1, "y": 0, "z": 1},
            {"x": 1, "y": 1, "z": 1},
        ],
    )
    results = coverage.compute_pairwise_coverage(data, bins=2)["pairs"]
    assert results[0]["x"] == "x" and results[0]["y"] == "z"
    assert results[0]["occupancy"] == 0.5
    active = np.ones(data.count, dtype=bool)
    geometry = pair_geometry(data, [0, 2], active)
    assert results[0]["coverage_at_reference_radius"] == geometry["reference"]["coverage"]
    assert results[0]["max_radius"] > 0
    assert results[-1]["occupancy"] == 1
    assert all(row["mmd"] >= 0 and row["max_radius"] >= 0 for row in results)


@pytest.mark.parametrize(
    "first, second",
    [
        ("float", "float"),
        ("integer", "integer"),
        ("float", "integer"),
        ("category", "category"),
        ("float", "category"),
        ("integer", "category"),
        ("ordinal", "float"),
        ("ordinal", "integer"),
        ("ordinal", "ordinal"),
        ("ordinal", "category"),
        ("step", "integer"),
    ],
)
def test_pairwise_distances_work_for_all_parameter_types(first, second):
    def parameter(name, kind):
        if kind == "float":
            return UniformFloatHyperparameter(name, 0, 1), [0.25, 0.75]
        if kind == "integer":
            return UniformIntegerHyperparameter(name, 13, 17), [13, 17]
        if kind == "step":
            return UniformIntegerHyperparameter(name, 300, 2001, meta={"step": 50}), [300, 2000]
        if kind == "ordinal":
            return OrdinalHyperparameter(name, ["low", "high"]), ["low", "high"]
        return CategoricalHyperparameter(name, ["a", "b"]), ["a", "b"]

    x, xs = parameter("x", first)
    y, ys = parameter("y", second)
    space = ConfigurationSpace()
    space.add([x, y])
    reference = coverage.normalize_configurations(space, [{"x": a, "y": b} for a in xs for b in ys])
    (matching,) = coverage.compute_pairwise_coverage(reference, references=reference)["pairs"]
    assert matching["mmd"] == pytest.approx(0, abs=1e-7)
    axis_gaps = {"float": 0.25, "integer": 0.5, "step": 0.5, "category": 0, "ordinal": 0}
    assert matching["max_radius"] == pytest.approx(
        np.hypot(axis_gaps[first], axis_gaps[second]) / np.sqrt(2)
    )
    concentrated = coverage.normalize_configurations(space, [reference.values[0]] * 4)
    (uneven,) = coverage.compute_pairwise_coverage(concentrated, references=reference)["pairs"]
    assert uneven["mmd"] > matching["mmd"]
    assert uneven["max_radius"] > matching["max_radius"]

    geometry = pair_geometry(reference, [0, 1], np.ones(reference.count, dtype=bool))
    radii, benchmark = geometry["radii"], geometry["reference"]
    index = np.searchsorted(radii, benchmark["radius"])
    assert radii[index] == benchmark["radius"]
    assert benchmark["covered"][index] == 1
    assert benchmark["coverage"] == geometry["covered"][index]
    if benchmark["step_curve"]:
        assert benchmark["mean"] == pytest.approx(np.diff(radii) @ (1 - benchmark["covered"][:-1]))
    else:
        assert benchmark["mean"] == pytest.approx(
            trapezoid(1 - benchmark["covered"], radii), abs=3e-4
        )


def test_mixed_pairwise_mmd_detects_dependence_and_is_independent_of_bins():
    space = ConfigurationSpace()
    space.add(
        [
            UniformIntegerHyperparameter("depth", 13, 14),
            CategoricalHyperparameter("kind", ["a", "b"]),
        ]
    )
    reference = coverage.normalize_configurations(
        space, [{"depth": depth, "kind": kind} for depth in (13, 14) for kind in ("a", "b")]
    )
    data = coverage.normalize_configurations(
        space, [{"depth": 13, "kind": "a"}, {"depth": 14, "kind": "b"}]
    )
    (row,) = coverage.compute_pairwise_coverage(data, bins=2, references=reference)["pairs"]
    expected = np.sqrt(0.25 * (1 - np.exp(-0.5 / coverage.PAIR_KERNEL_SCALE**2)))
    assert row["mmd"] == pytest.approx(expected)
    assert row["max_radius"] == pytest.approx(np.sqrt(0.5))
    (other,) = coverage.compute_pairwise_coverage(data, bins=20, references=reference)["pairs"]
    assert row["mmd"] == other["mmd"] and row["max_radius"] == other["max_radius"]


def test_pairwise_category_distance_does_not_depend_on_category_order():
    results = []
    for choices in (["a", "b", "c"], ["c", "a", "b"]):
        space = ConfigurationSpace()
        space.add(
            [
                CategoricalHyperparameter("kind", choices),
                UniformIntegerHyperparameter("depth", 1, 2),
            ]
        )
        data = coverage.normalize_configurations(
            space, [{"kind": "a", "depth": 1}, {"kind": "b", "depth": 2}]
        )
        reference = coverage.normalize_configurations(
            space, [{"kind": kind, "depth": depth} for kind in ["a", "b", "c"] for depth in [1, 2]]
        )
        results.append(coverage.compute_pairwise_coverage(data, references=reference)["pairs"][0])
    assert results[0]["mmd"] == pytest.approx(results[1]["mmd"])
    assert results[0]["max_radius"] == results[1]["max_radius"]


def test_pairwise_distances_use_legal_reference_support_with_forbidden_values():
    space = ConfigurationSpace()
    space.add(
        [
            UniformIntegerHyperparameter("depth", 13, 15, default_value=13),
            UniformFloatHyperparameter("rate", 0, 1),
        ]
    )
    space.add(ForbiddenEqualsClause(space["depth"], 14))
    data = coverage.sample_reference_design(space, 32, 3)
    assert data.constrained
    result = coverage.compute_pairwise_coverage(data)
    assert result == coverage.compute_pairwise_coverage(data)
    (row,) = result["pairs"]
    assert row["mmd"] >= 0 and 0 <= row["max_radius"] <= 1
    assert row["reference_samples"] == coverage.PAIR_REFERENCES


def test_pairwise_references_respect_explicit_integer_probabilities():
    space = ConfigurationSpace()
    space.add(
        [
            UniformIntegerHyperparameter(
                "depth", 1, 5, meta={"step": 2, "probabilities": [0, 0, 1]}
            ),
            CategoricalHyperparameter("kind", ["a", "b"], weights=[0, 1]),
        ]
    )
    refs = coverage.sample_reference_design(space, 32, 7)
    assert all(config == {"depth": 5, "kind": "b"} for config in refs.values)
    (row,) = coverage.compute_pairwise_coverage(refs)["pairs"]
    assert row["mmd"] == 0 and row["max_radius"] == 1


def test_pairwise_no_joint_observations_has_an_explicit_reason():
    space = ConfigurationSpace()
    parent = CategoricalHyperparameter("kind", ["off", "on"])
    child = UniformIntegerHyperparameter("depth", 1, 3)
    space.add([parent, child, EqualsCondition(child, parent, "on")])
    data = coverage.normalize_configurations(space, [{"kind": "off"}])
    (row,) = coverage.compute_pairwise_coverage(data)["pairs"]
    assert row["mmd"] is None and row["max_radius"] is None
    assert row["distance_reason"] == "No joint observations."


def test_pairwise_mmd_has_a_reproducible_work_limit_for_large_histories():
    space = ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0)})
    count = coverage.PAIR_MMD_MAX_TRIALS + 17
    data = coverage.normalize_configurations(space, [{"x": 0.5, "y": 0.5}] * count)
    reference = coverage.normalize_configurations(space, [{"x": 0.5, "y": 0.5}])
    (row,) = coverage.compute_pairwise_coverage(data, references=reference)["pairs"]
    assert row["active_trials"] == count
    assert row["mmd_trials"] == coverage.PAIR_MMD_MAX_TRIALS
    assert row["mmd"] == 0 and row["max_radius"] == 0.5


def test_pairwise_mmd_bounds_reference_work_independently_of_geometric_radius():
    space = ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0)})
    data = coverage.normalize_configurations(space, [{"x": 0.5, "y": 0.5}])
    refs = coverage.normalize_configurations(space, data.values * (coverage.PAIR_REFERENCES + 17))
    (row,) = coverage.compute_pairwise_coverage(data, references=refs)["pairs"]
    assert row["reference_samples"] == refs.count
    assert row["mmd_reference_samples"] == coverage.PAIR_REFERENCES
    assert row["mmd"] == 0 and row["max_radius"] == 0.5


def test_pairwise_radius_reaches_the_farthest_corner_independently_of_mmd_references():
    space = ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0)})
    data = coverage.normalize_configurations(space, [{"x": 0, "y": 0}])
    refs = coverage.normalize_configurations(space, data.values * 100)
    (row,) = coverage.compute_pairwise_coverage(data, references=refs)["pairs"]
    assert row["max_radius"] == 1
    assert "p95_radius" not in row


def test_pairwise_circle_union_and_mean_use_the_same_geometry():
    space = ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0)})
    data = coverage.normalize_configurations(space, [{"x": 0.5, "y": 0.5}])
    result = pair_geometry(data, [0, 1], np.ones(1, dtype=bool))
    assert result["max_radius"] == 0.5
    assert result["mean"] == pytest.approx((np.sqrt(2) + np.arcsinh(1)) / (6 * np.sqrt(2)))
    assert result["covered"][result["radii"] == 0.25] == pytest.approx(np.pi / 8)
    assert result["covered"][-1] == 1
    assert np.all(np.diff(result["covered"]) >= 0)
    assert np.all(result["covered"][:-1] < 1)
    assert trapezoid(1 - result["covered"], result["radii"]) == pytest.approx(
        result["mean"], abs=2e-6
    )
    assert result["reference"]["radius"] == 0.5
    assert result["reference"]["coverage"] == 1

    sites = [{"x": 0.375, "y": 0.5}, {"x": 0.625, "y": 0.5}]
    data = coverage.normalize_configurations(space, sites)
    result = pair_geometry(data, [0, 1], np.ones(2, dtype=bool))
    index = np.argmin(abs(result["radii"] - 0.175))
    radius = result["radii"][index] * np.sqrt(2)
    half_separation = 0.125
    overlap = 2 * (
        radius**2 * np.arccos(half_separation / radius)
        - half_separation * np.sqrt(radius**2 - half_separation**2)
    )
    assert result["covered"][index] == pytest.approx(2 * np.pi * radius**2 - overlap)
    assert result["max_radius"] == pytest.approx(np.hypot(0.375, 0.5) / np.sqrt(2))
    repeated = coverage.normalize_configurations(space, sites + sites)
    duplicate_result = pair_geometry(repeated, [0, 1], np.ones(4, dtype=bool))
    assert duplicate_result["max_radius"] == result["max_radius"]
    assert duplicate_result["mean"] == result["mean"]
    assert duplicate_result["covered"][duplicate_result["radii"] == result["radii"][index]] == (
        pytest.approx(result["covered"][index])
    )
    corners = coverage.normalize_configurations(
        space, [{"x": x, "y": y} for x in (0, 1) for y in (0, 1)]
    )
    assert pair_geometry(corners, [0, 1], np.ones(4, dtype=bool))["max_radius"] == 0.5


def test_pairwise_continuous_geometry_clips_to_the_conditional_bounds():
    space = ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0)})
    space.add(GreaterThanCondition(space["y"], space["x"], 0.5))
    data = coverage.normalize_configurations(
        space, [{"x": 0.75, "y": 0.5}, {"x": 0.1, "y": 0.5}, {"x": 0.1}]
    )
    result = pair_geometry(data, [0, 1], np.isfinite(data.points).all(axis=1))
    clean = coverage.normalize_configurations(space, [data.values[0]])
    expected = pair_geometry(clean, [0, 1], np.ones(1, dtype=bool))
    assert result["reference"]["radius"] == pytest.approx(np.hypot(0.25, 0.5) / np.sqrt(2))
    assert result["reference"]["coverage"] == 1
    assert result["max_radius"] == pytest.approx(np.hypot(0.25, 0.5) / np.sqrt(2))
    np.testing.assert_array_equal(result["covered"], expected["covered"])


def test_pairwise_mixed_line_coverage_excludes_forbidden_categories():
    space = ConfigurationSpace(space={"x": (0.0, 1.0), "y": ["a", "b", "c"]})
    space.add(ForbiddenEqualsClause(space["y"], "c"))
    data = coverage.normalize_configurations(space, [{"x": 0.5, "y": "a"}])
    result = pair_geometry(data, [0, 1], np.ones(1, dtype=bool))
    assert result["max_radius"] == pytest.approx(np.hypot(0.5, 1) / np.sqrt(2))
    radii, covered = result["radii"], result["covered"]
    assert covered[(radii >= 0.5 / np.sqrt(2)) & (radii < 1 / np.sqrt(2))] == pytest.approx(0.5)
    expected = (0.25 + 0.5 * np.hypot(0.5, 1) + np.arcsinh(0.5)) / (2 * np.sqrt(2))
    assert result["mean"] == pytest.approx(expected)


def test_pairwise_discrete_curve_counts_only_legal_combinations():
    space = ConfigurationSpace(space={"x": (1, 2), "y": ["a", "b"]})
    space.add(
        ForbiddenAndConjunction(
            ForbiddenEqualsClause(space["x"], 2), ForbiddenEqualsClause(space["y"], "b")
        )
    )
    data = coverage.normalize_configurations(space, [{"x": 1, "y": "a"}])
    result = pair_geometry(data, [0, 1], np.ones(1, dtype=bool))
    assert result["step_curve"]
    np.testing.assert_allclose(result["radii"], [0, 1 / np.sqrt(2)])
    np.testing.assert_allclose(result["covered"], [1 / 3, 1])
    assert result["mean"] == pytest.approx(np.diff(result["radii"]) @ (1 - result["covered"][:-1]))


def test_pairwise_discrete_relation_is_enumerated_exactly():
    space = ConfigurationSpace(space={"x": (0, 1), "y": (0, 1)})
    space.add(ForbiddenLessThanRelation(space["x"], space["y"]))
    data = coverage.normalize_configurations(space, [{"x": 1, "y": 0}])
    result = pair_geometry(data, [0, 1], np.ones(1, dtype=bool))
    assert result["max_radius"] == pytest.approx(1 / np.sqrt(2))
    np.testing.assert_allclose(result["radii"], [0, 1 / np.sqrt(2), 1])
    np.testing.assert_allclose(result["covered"], [1 / 3, 1, 1])
    np.testing.assert_allclose(result["reference"]["covered"], [1 / 3, 2 / 3, 1])


@pytest.mark.parametrize("categorical_axes", [0, 1, 2])
@pytest.mark.parametrize("count", [2, 5, 7])
def test_pairwise_discrete_reference_uses_legal_sites_and_saturates(categorical_axes, count):
    x = ["a", "b", "c"] if categorical_axes == 2 else (0, 2)
    y = ["a", "b"] if categorical_axes else (0, 1)
    space = ConfigurationSpace(space={"x": x, "y": y})
    space.add(
        ForbiddenAndConjunction(
            ForbiddenEqualsClause(space["x"], x[-1]), ForbiddenEqualsClause(space["y"], y[-1])
        )
    )
    trial = {"x": x[0], "y": y[0]}
    data = coverage.normalize_configurations(space, [trial] * count)
    support = np.array([(a[1], b[1]) for a, b in _pair_support(data, data.axes)])
    sites = _discrete_reference(count, data.axes, support)
    np.testing.assert_array_equal(sites, _discrete_reference(count, data.axes, support))
    assert len(set(map(tuple, sites))) == min(count, 5)
    assert set(map(tuple, sites)) <= set(map(tuple, support))

    result = pair_geometry(data, [0, 1], np.ones(count, dtype=bool))
    reference = result["reference"]
    assert reference["covered"][0] == min(count, 5) / 5
    assert reference["step_curve"]
    if count >= 5:
        assert reference["radius"] == reference["mean"] == 0
        assert reference["coverage"] == 1 / 5


def test_pairwise_mixed_reference_spreads_selected_levels_and_uses_legal_interiors():
    space = ConfigurationSpace()
    space.add(
        [
            UniformFloatHyperparameter("x", 0, 1, default_value=0.25),
            UniformIntegerHyperparameter("y", 0, 4),
        ]
    )
    space.add(ForbiddenEqualsClause(space["x"], 0.5))
    data = coverage.normalize_configurations(space, [{"x": 0.75, "y": 0}] * 2)
    support = list(_pair_support(data, data.axes))
    sites = _mixed_reference(2, support, 0, categorical=False)
    np.testing.assert_array_equal(sites, _mixed_reference(2, support, 0, categorical=False))
    np.testing.assert_array_equal(sites[:, 1], [0.25, 0.75])
    assert np.all(np.isin(sites[:, 0], [0.25, 0.75]))
    sites = _mixed_reference(10, support, 0, categorical=False)
    np.testing.assert_array_equal(sites[:, 0], [0.25, 0.75] * 5)

    space.add(ForbiddenEqualsClause(space["y"], 3))
    support = list(_pair_support(data, data.axes))
    sites = _mixed_reference(2, support, 0, categorical=False)
    np.testing.assert_array_equal(sites[:, 1], [0, 1])


@pytest.mark.parametrize("mixed_conjunction", [False, True])
def test_pairwise_continuous_relations_are_unsupported(mixed_conjunction):
    if mixed_conjunction:
        space = ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0, 1), "z": ["a", "b"]})
        space.add(
            ForbiddenAndConjunction(
                ForbiddenEqualsClause(space["z"], "b"),
                ForbiddenLessThanRelation(space["x"], space["y"]),
            )
        )
        config = {"x": 1.0, "y": 0, "z": "b"}
    else:
        space = ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0)})
        space.add(ForbiddenLessThanRelation(space["x"], space["y"]))
        config = {"x": 1.0, "y": 0.0}
    data = coverage.normalize_configurations(space, [config])
    result = pair_geometry(data, [0, 1], np.ones(1, dtype=bool))
    assert result["unsupported"] is True
    assert "continuous parameters" in result["detail"] and "x < y" in result["detail"]
    assert result["max_radius"] is None
    assert {"mean", "radii", "covered"}.isdisjoint(result)

    # Checking every pair covers the projection onto y and z with x hidden.
    rows = coverage.compute_pairwise_coverage(data, bins=2, references=data)["pairs"]
    for row in rows:
        assert row["radius_unsupported"] is True and row["max_radius"] is None
        assert row["radius_detail"] == result["detail"]
        assert row["occupancy"] == 0.25 and row["mmd"] == 0.0


def test_pairwise_large_discrete_grid_is_enumerated_across_distance_batches():
    space = ConfigurationSpace(space={"x": (0, 300), "y": (0, 31)})
    data = coverage.normalize_configurations(space, [{"x": 0, "y": 0}])
    result = pair_geometry(data, [0, 1], np.ones(1, dtype=bool))
    distances = np.hypot(np.arange(301)[:, None] / 300, np.arange(32) / 31).ravel() / np.sqrt(2)
    radii, counts = np.unique(distances, return_counts=True)
    assert result["max_radius"] == 1
    assert result["mean"] == pytest.approx(distances.mean())
    # Check the step heights independently of ulp-level differences in computing radii.
    probes = np.linspace(0, 1, 101) + 1e-10
    np.testing.assert_allclose(
        result["covered"][np.searchsorted(result["radii"], probes, side="right") - 1],
        counts.cumsum()[np.searchsorted(radii, probes, side="right") - 1] / len(distances),
    )


def test_pairwise_large_mixed_grid_integrates_all_discrete_levels():
    space = ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0, 300)})
    data = coverage.normalize_configurations(space, [{"x": 0.5, "y": 0}])
    result = pair_geometry(data, [0, 1], np.ones(1, dtype=bool))
    offsets = np.arange(1, 301) / 300
    integrals = 0.5 * np.hypot(0.5, offsets) + offsets**2 * np.arcsinh(0.5 / offsets)
    assert result["max_radius"] == pytest.approx(np.hypot(0.5, 1) / np.sqrt(2))
    assert result["mean"] == pytest.approx((0.25 + integrals.sum()) / (301 * np.sqrt(2)))


def test_radius_quantiles_and_decoded_regions():
    space = ConfigurationSpace(space={"x": (0.0, 1.0)})
    data = coverage.normalize_configurations(space, [{"x": 0}, {"x": 1}])
    references = coverage.normalize_configurations(
        space, [{"x": x} for x in [0, 0.25, 0.5, 0.75, 1]]
    )
    result = coverage.compute_coverage_radius(data, references)
    assert result["median"] == 0.25
    assert result["p95"] == pytest.approx(0.45)
    assert result["max"] == 0.5
    assert result["regions"][0] == {"x": 0.5, "distance": 0.5}
    assert sum(result["histogram_y"]) == 5
    assert coverage.compute_coverage_radius(data, references, holes=0)["regions"] == []


def test_mixed_radius_uses_hamming_and_activation_distance():
    space = ConfigurationSpace()
    category = CategoricalHyperparameter("kind", ["a", "b"])
    child = UniformFloatHyperparameter("x", 0, 1)
    space.add([category, child, EqualsCondition(child, category, "a")])
    data = coverage.normalize_configurations(space, [{"kind": "a", "x": 0.2}])
    refs = coverage.normalize_configurations(space, [{"kind": "a", "x": 0.7}, {"kind": "b"}])
    np.testing.assert_allclose(coverage._nearest_distances(data, refs), [0.5 / np.sqrt(2), 1])
    repeated = coverage.normalize_configurations(space, [{"kind": "b"}] * 4)
    result = coverage.compute_coverage_radius(data, repeated)
    assert len(result["regions"]) == 1


def test_random_sampling_respects_steps_conditions_forbiddens_and_rng():
    space = ConfigurationSpace(seed=19)
    category = CategoricalHyperparameter("kind", ["a", "b"], weights=[3, 1])
    child = UniformFloatHyperparameter("x", 0, 1, default_value=0.25, meta={"step": 0.25})
    integer = UniformIntegerHyperparameter("i", 1, 9, meta={"step": 2})
    space.add([category, child, integer, EqualsCondition(child, category, "a")])
    space.add(
        ForbiddenAndConjunction(
            ForbiddenEqualsClause(category, "a"), ForbiddenEqualsClause(child, 0.5)
        )
    )
    original = deepcopy(space)
    data = coverage.sample_reference_design(space, 100, 8)
    again = coverage.sample_reference_design(space, 100, 8)
    assert data.values == again.values
    assert dict(space.sample_configuration()) == dict(original.sample_configuration())
    for values in data.values:
        Configuration(space, values=values).check_valid_configuration()
        assert values["i"] in (1, 3, 5, 7, 9)
        assert ("x" in values) == (values["kind"] == "a")
        if "x" in values:
            assert values["x"] in (0, 0.25, 0.75, 1)


def test_custom_step_sampling_handles_nested_inactive_parents():
    space = ConfigurationSpace()
    root = CategoricalHyperparameter("root", ["a", "b"])
    parent = UniformIntegerHyperparameter("parent", 1, 5, meta={"step": 2})
    child = UniformFloatHyperparameter("child", 0, 1)
    space.add(
        [root, parent, child, EqualsCondition(parent, root, "a"), EqualsCondition(child, parent, 3)]
    )
    design = coverage.sample_reference_design(space, 64, 3)
    assert any(values["root"] == "b" for values in design.values)
    for values in design.values:
        assert ("parent" in values) == (values["root"] == "a")
        assert ("child" in values) == (values.get("parent") == 3)
        Configuration(space, values=values).check_valid_configuration()


def test_growth_uses_nested_prefixes_and_fixed_references():
    space = ConfigurationSpace(space={"x": (0.0, 1.0)})
    data = coverage.normalize_configurations(space, [{"x": 0}, {"x": 1}, {"x": 0.5}, {"x": 0.25}])
    refs = coverage.sample_reference_design(space, 64, 11)
    result = coverage.compute_coverage_growth(data, refs, [1, 2, 3, 4])
    radii = [row["p95_radius"] for row in result["checkpoints"]]
    assert all(a >= b for a, b in zip(radii, radii[1:]))
    final = result["checkpoints"][-1]
    assert final["p95_radius"] == coverage.compute_coverage_radius(data, refs)["p95"]
    assert final["centered_discrepancy"] == coverage.compute_global_discrepancy(data)["centered"]
    assert final["max_radius"] == coverage.compute_coverage_radius(data, refs)["max"]
    assert final["marginal_max_gap"] == coverage.compute_univariate_coverage(data)[0]["max_gap"]
    checkpoints = coverage.growth_checkpoints(2000)
    assert checkpoints[0] == 1 and checkpoints[-1] == 2000
    assert len(checkpoints) <= 20 and checkpoints == sorted(set(checkpoints))


def test_random_baselines_are_reproducible_and_report_percentiles():
    space = ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0)})
    data = coverage.normalize_configurations(space, [{"x": 0, "y": 0}, {"x": 1, "y": 1}])
    result = coverage.compute_random_baseline(data, space, designs=3, reference_samples=32, seed=13)
    assert result == coverage.compute_random_baseline(
        data, space, designs=3, reference_samples=32, seed=13
    )
    for row in result["metrics"].values():
        assert 0 <= row["percentile"] <= 100
        assert row["lower"] <= row["upper"]
    growth = coverage.compute_growth_baseline(data, space, designs=3, reference_samples=32, seed=13)
    assert (
        growth["bands"][-1]["p95_radius"]["observed"] == result["metrics"]["p95_radius"]["observed"]
    )
    assert growth["bands"][-1]["p95_radius"]["mean"] == result["metrics"]["p95_radius"]["mean"]
    for metric in ("max_radius", "pairwise_occupancy", "marginal_max_gap"):
        assert growth["bands"][-1][metric]["observed"] == result["metrics"][metric]["observed"]
        assert growth["bands"][-1][metric]["mean"] == result["metrics"][metric]["mean"]
    json.dumps([result, growth], allow_nan=False)


def test_ties_and_zero_baseline_variance():
    row = coverage.summarize_baseline(0.5, [0.5, 0.5])
    assert row["percentile"] == 50
    assert row["standardized_deviation"] is None
    assert coverage.summarize_baseline(None, [0.5])["percentile"] is None


def test_global_discrepancy_references_match_each_definition_and_trial_prefix():
    space = ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0)})
    data = coverage.normalize_configurations(
        space, [{"x": 0.1, "y": 0.2}, {"x": 0.9, "y": 0.8}, {"x": 0.1, "y": 0.2}]
    )
    observed = coverage.run_coverage_analysis(
        "discrepancy", data, space, {"reference_samples": 32, "seed": 7}
    )
    baseline = coverage.compute_random_baseline(
        data, space, designs=3, reference_samples=32, seed=7
    )
    random_designs = [
        coverage.sample_reference_design(space, data.count, seed) for seed in (8, 9, 10)
    ]
    assert [row["trials"] for row in observed["checkpoints"]] == [1, 2, 3]
    assert baseline["discrepancy_checkpoints"] == observed["checkpoints"]
    for key, method in (("centered", "CD"), ("l2_star", "L2-star"), ("wrap_around", "WD")):
        final = baseline["metrics"]["centered_discrepancy" if key == "centered" else key]
        assert final["observed"] == observed[key]
        for row, band in zip(observed["checkpoints"], baseline["discrepancy_bands"]):
            count = row["trials"]
            samples = [
                qmc.discrepancy(random.points[:count], method=method) for random in random_designs
            ]
            assert row[key] == qmc.discrepancy(data.points[:count], method=method)
            assert band[key]["median"] == np.median(samples)
            assert band[key]["lower"] == np.quantile(samples, 0.05)
            assert band[key]["upper"] == np.quantile(samples, 0.95)
            assert (
                band[key]["percentile"]
                == coverage.summarize_baseline(row[key], samples)["percentile"]
            )
        assert final["median"] == baseline["discrepancy_bands"][-1][key]["median"]


def test_global_discrepancy_reference_handles_discrete_only_search_spaces():
    space = ConfigurationSpace(space={"choice": ["a", "b"]})
    data = coverage.normalize_configurations(space, [{"choice": "a"}])
    baseline = coverage.compute_random_baseline(data, space, designs=2, reference_samples=32)
    assert baseline["metrics"]["l2_star"]["percentile"] is None
    assert baseline["metrics"]["wrap_around"]["median"] is None
    assert baseline["discrepancy_bands"][0]["centered"]["median"] is None
    json.dumps(baseline, allow_nan=False)
    assert baseline["metrics"]["mixed_mmd"]["percentile"] is not None


def test_full_space_random_baseline_uses_identical_reference_and_nested_prefixes():
    space = ConfigurationSpace(space={"choice": ["a", "b"], "integer": (0, 1)})
    data = coverage.normalize_configurations(space, [{"choice": "a", "integer": 0}] * 8)
    references = coverage.sample_reference_design(space, 32, 7)
    baseline = coverage.compute_random_baseline(
        data, space, designs=3, reference_samples=32, seed=7
    )
    observed = coverage.compute_sampling_uniformity(data, references)
    random = [
        coverage.compute_sampling_uniformity(
            coverage.sample_reference_design(space, data.count, seed), references
        )
        for seed in (8, 9, 10)
    ]
    assert baseline["discrepancy_checkpoints"] == observed["checkpoints"]
    for index, band in enumerate(baseline["discrepancy_bands"]):
        values = [result["checkpoints"][index]["mixed_mmd"] for result in random]
        assert band["mixed_mmd"]["observed"] == observed["checkpoints"][index]["mixed_mmd"]
        assert band["mixed_mmd"]["median"] == np.median(values)
        assert (
            band["mixed_mmd"]["percentile"]
            == coverage.summarize_baseline(observed["checkpoints"][index]["mixed_mmd"], values)[
                "percentile"
            ]
        )
    assert baseline["metrics"]["mixed_mmd"] == baseline["discrepancy_bands"][-1]["mixed_mmd"]


def test_fingerprints_capture_trial_and_definition_changes():
    space = ConfigurationSpace(space={"x": (0.0, 1.0)})
    values = [{"x": 0.5}]
    run = make_run(space, values)
    initial = coverage.prepare_coverage(run).fingerprint
    values[0]["x"] = 0.6
    assert coverage.prepare_coverage(run).fingerprint != initial
    values[0]["x"] = 0.5
    run.history[0].status = Status.FAILED
    assert coverage.prepare_coverage(run).fingerprint != initial
    run.history[0].status = Status.SUCCESS
    space["x"].meta = {"step": 0.1}
    assert coverage.prepare_coverage(run).fingerprint != initial


def test_empty_history_has_explicit_unavailable_metrics():
    space = ConfigurationSpace(space={"x": (0.0, 1.0)})
    data = coverage.prepare_coverage(make_run(space, []))
    (row,) = coverage.compute_univariate_coverage(data)
    assert row["active_trials"] == 0 and row["coverage"] == 0
    assert row["ks"] is None
    assert row["largest_gap"] is None and row["trial_coordinates"] == []
    assert row["max_gap"] == 1
    assert coverage.compute_global_discrepancy(data)["centered"] is None
    with pytest.raises(ValueError, match="sampled trials"):
        coverage.compute_coverage_radius(data, coverage.sample_reference_design(space, 32, 0))
    json.dumps(row, allow_nan=False)
