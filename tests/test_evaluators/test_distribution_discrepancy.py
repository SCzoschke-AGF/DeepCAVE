"""Independent enumeration and legal-support checks for pairwise DD."""

from itertools import combinations, product

import numpy as np
import pytest
from ConfigSpace import (
    CategoricalHyperparameter,
    ConfigurationSpace,
    EqualsCondition,
    ForbiddenAndConjunction,
    ForbiddenEqualsClause,
    GreaterThanCondition,
    LessThanCondition,
    OrConjunction,
    OrdinalHyperparameter,
    UniformFloatHyperparameter,
)

from lighthouse.evaluators.coverage import (
    CoverageAxis,
    compute_pairwise_coverage,
    compute_univariate_coverage,
    normalize_configurations,
)
from lighthouse.evaluators.distribution_discrepancy import PairDiscrepancy


def empirical_subset(values, value, inclusive):
    return values <= value if inclusive else values < value


def piece_fraction(interval, value, inclusive):
    lo, hi = interval
    if lo == hi:
        return float(empirical_subset(lo, value, inclusive))
    return np.clip((value - lo) / (hi - lo), 0, 1)


def axis_support(size):
    if size is None:
        return [(0, 1)]
    return [(v, v) for v in np.arange(size) / max(1, size - 1)]


def thresholds(points, intervals):
    values = sorted({0, 1, *points, *(edge for interval in intervals for edge in interval)})
    return product(values, (False, True))


def enumerate_rectangles(points, bounds):
    masses = np.prod(
        np.where(bounds[:, :, 1] > bounds[:, :, 0], np.diff(bounds).squeeze(-1), 1), axis=1
    )
    candidate_axes = [thresholds(points[:, i], bounds[:, i]) for i in range(2)]
    maximum = 0.0
    for (x, x_right), (y, y_right) in product(*candidate_axes):
        empirical = empirical_subset(points[:, 0], x, x_right) & empirical_subset(
            points[:, 1], y, y_right
        )
        fractions = [
            piece_fraction(a, x, x_right) * piece_fraction(b, y, y_right) for a, b in bounds
        ]
        target = np.dot(masses, fractions) / masses.sum()
        maximum = max(maximum, abs(empirical.mean() - target))
    return maximum


def enumerate_subsets(points, groups):
    total_mass = sum(hi - lo or 1 for intervals in groups.values() for lo, hi in intervals)
    deviations = []
    for t, right in thresholds(
        points[:, 1], [s for intervals in groups.values() for s in intervals]
    ):
        for size in range(len(groups) + 1):
            for subset in combinations(groups, size):
                empirical = np.isin(points[:, 0], subset) & empirical_subset(points[:, 1], t, right)
                mass = sum(
                    piece_fraction((lo, hi), t, right) * (hi - lo or 1)
                    for category in subset
                    for lo, hi in groups[category]
                )
                deviations.append(abs(empirical.mean() - mass / total_mass))
    return max(deviations)


@pytest.mark.parametrize("sizes", [(None, None), (None, 5), (4, 6), (1, 4)])
def test_star_matches_full_enumeration_with_unvisited_ranks_and_ties(sizes):
    axes = [
        CoverageAxis(
            (
                UniformFloatHyperparameter(name, 0, 1)
                if size is None
                else OrdinalHyperparameter(name, list(range(size)))
            ),
            False,
        )
        for name, size in zip(("x", "y"), sizes)
    ]
    bounds = np.array(list(product(*(axis_support(size) for size in sizes))))
    rng = np.random.default_rng(42)
    for _ in range(4):
        samples = [
            (
                rng.choice([0, 0.125, 0.75, 1], 6)
                if size is None
                else rng.choice([0, (size > 1) * 1.0], 6)
            )
            for size in sizes
        ]
        points = np.column_stack(samples)
        expected = enumerate_rectangles(points, bounds)
        result = PairDiscrepancy(axes).evaluate(points)
        assert 0 <= result <= 1
        assert result == pytest.approx(expected)
        assert PairDiscrepancy(axes).evaluate(points[::-1]) == result
        assert PairDiscrepancy(axes[::-1]).evaluate(points[:, ::-1]) == pytest.approx(result)


@pytest.mark.parametrize(
    "points,expected",
    [
        ([(x, y) for x in (0.25, 0.75) for y in (0.25, 0.75)], 7 / 16),
        ([(0.25, 0.25), (0.75, 0.75)], 7 / 16),
        ([(0, 0)] * 4, 1),
        ([(1, 1)] * 4, 1),
        ([(0.5, 0.5)] * 4, 0.75),
    ],
)
def test_star_known_values(points, expected):
    axes = [CoverageAxis(UniformFloatHyperparameter(name, 0, 1), False) for name in ("x", "y")]
    assert PairDiscrepancy(axes).evaluate(np.asarray(points)) == pytest.approx(expected)


def test_constrained_star_matches_rectangles_for_intervals_and_atoms():
    float_axis = CoverageAxis(UniformFloatHyperparameter("x", 0, 1), False)
    ordinal = CoverageAxis(OrdinalHyperparameter("y", ["low", "middle", "high"]), False)
    points = np.array([[0, 0], [0.6, 0.5], [0.6, 0.5], [1, 1]])
    intervals = np.array([[[0, 1], [0, 0]], [[0.5, 0.7], [0.5, 0.5]], [[0.2, 1], [1, 1]]])
    discrete_points = np.array([[0, 0], [0.5, 0], [0.5, 0.5], [0.5, 0.5]])
    cells = np.array([[[0, 0], [0, 0]], [[0.5, 0.5], [0, 0]], [[0.5, 0.5], [0.5, 0.5]]])
    for axes, sample, support in (
        ([float_axis, ordinal], points, intervals),
        ([ordinal, ordinal], discrete_points, cells),
    ):
        expected = enumerate_rectangles(sample, support)
        assert PairDiscrepancy(axes, support).evaluate(sample) == pytest.approx(expected)
        assert PairDiscrepancy(axes[::-1], support[:, ::-1]).evaluate(
            sample[:, ::-1]
        ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "points",
    [
        [(c, t) for c in range(3) for t in (0.25, 0.75)],
        [(0, 0.25), (0, 0.75)] * 3 + [(1, 0.25), (1, 0.75), (2, 0.5)],
        [(c, 0.9) for c in range(3)],
        [(0, 0.15), (0, 0.15), (2, 1.0)],
    ],
)
def test_mixed_matches_all_category_subsets(points):
    space = ConfigurationSpace(space={"cat": ["a", "b", "c"], "ordered": (0.0, 1.0)})
    axes = [CoverageAxis(space[name], False) for name in ("cat", "ordered")]
    points = np.asarray(points, dtype=float)
    expected = enumerate_subsets(points, {c: [(0, 1)] for c in range(3)})
    assert PairDiscrepancy(axes).evaluate(points) == pytest.approx(expected)
    assert PairDiscrepancy(axes[::-1]).evaluate(points[:, ::-1]) == pytest.approx(expected)
    points[:, 0] = np.array([2, 0, 1])[points[:, 0].astype(int)]
    assert PairDiscrepancy(axes).evaluate(points[::-1]) == pytest.approx(expected)


def test_constrained_mixed_mass_matches_subsets_for_lines_and_atoms():
    space = ConfigurationSpace(space={"cat": ["a", "b", "c"], "float": (0.0, 1.0), "int": (0, 4)})
    for name, groups, points in (
        (
            "float",
            {0: [(0, 1)], 1: [(0.5, 1)], 2: [(0, 0.25), (0.75, 1)]},
            [[0, 0], [1, 1], [0, 0.5]],
        ),
        (
            "int",
            {0: [(0, 0), (1, 1)], 1: [(0.5, 0.5)], 2: [(0, 0), (0.75, 0.75)]},
            [[0, 0], [1, 0.5], [0, 1]],
        ),
    ):
        support = np.array(
            [[(c, c), interval] for c, intervals in groups.items() for interval in intervals]
        )
        axes = [CoverageAxis(space[key], False) for key in ("cat", name)]
        observed = np.asarray(points)
        expected = enumerate_subsets(observed, groups)
        assert PairDiscrepancy(axes, support).evaluate(observed) == pytest.approx(expected)
        assert PairDiscrepancy(axes[::-1], support[:, ::-1]).evaluate(
            observed[:, ::-1]
        ) == pytest.approx(expected)


@pytest.mark.parametrize("distinct,expected", [(1, 0.99), (10, 0.9), (100, 0)])
def test_tvd_counts_unseen_legal_cells(distinct, expected):
    space = ConfigurationSpace(space={"x": list(range(10)), "y": list(range(10))})
    points = np.array(list(product(range(10), repeat=2))[:distinct])
    axes = [CoverageAxis(hp, False) for hp in space.values()]
    target = PairDiscrepancy(axes)
    assert target.evaluate(points) == pytest.approx(expected)
    recoded = np.column_stack((9 - points[:, 0], (3 + points[:, 1]) % 10))
    assert target.evaluate(recoded[::-1, ::-1]) == pytest.approx(expected)


def test_tvd_forbidden_cell_and_reference_multiplicities():
    space = ConfigurationSpace(space={"x": ["a", "b"], "y": ["a", "b"]})
    space.add(
        ForbiddenAndConjunction(
            ForbiddenEqualsClause(space["x"], "b"), ForbiddenEqualsClause(space["y"], "b")
        )
    )
    legal = [{"x": x, "y": y} for x, y in (("a", "a"), ("a", "b"), ("b", "a"))]
    for configs, observed, reference in (
        (legal * 2, 0, 0),
        (legal + legal[:1], 1 / 6, 1 / 6),
        (legal[:1] * 4, 2 / 3, 1 / 6),
    ):
        data = normalize_configurations(space, configs + [{"x": "b", "y": "b"}])
        (row,) = compute_pairwise_coverage(data)["pairs"]
        assert row["observed_dd"] == pytest.approx(observed)
        assert row["reference_dd"] == pytest.approx(reference)
        assert row["dd_trials"] == row["dd_reference_trials"] == len(configs)


def test_conditional_continuous_union_has_exact_observed_dd_without_benchmark():
    space = ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0)})
    x, y = space["x"], space["y"]
    space.add(OrConjunction(LessThanCondition(y, x, 0.25), GreaterThanCondition(y, x, 0.75)))
    points = np.array([[0.1, 0], [0.1, 0], [0.8, 0.6], [1, 1]])
    data = normalize_configurations(
        space, [dict(x=a, y=b) for a, b in points] + [dict(x=0.5, y=0.5)]
    )
    (row,) = compute_pairwise_coverage(data)["pairs"]
    bounds = np.array([[[0, 0.25], [0, 1]], [[0.75, 1], [0, 1]]])
    assert row["observed_dd"] == pytest.approx(enumerate_rectangles(points, bounds))
    assert row["dd_trials"] == len(points)
    assert row["reference_dd"] is None and not row["dd_unsupported"]
    assert "no systematic reference" in row["dd_detail"]


def test_conditional_categorical_strata_have_proportional_legal_lengths():
    space = ConfigurationSpace(
        space={"stratum": ["a", "b"], "switch": ["left", "right"], "x": (0.0, 1.0)}
    )
    cat, switch, x = (space[name] for name in ("stratum", "switch", "x"))
    space.add(
        OrConjunction(EqualsCondition(cat, switch, "left"), GreaterThanCondition(cat, x, 0.5))
    )
    space.add(
        ForbiddenAndConjunction(
            ForbiddenEqualsClause(cat, "b"), ForbiddenEqualsClause(switch, "left")
        )
    )
    data = normalize_configurations(
        space, [dict(stratum="a", switch="left", x=0.3), dict(stratum="b", switch="right", x=0.75)]
    )
    row = next(
        row
        for row in compute_pairwise_coverage(data)["pairs"]
        if {row["x"], row["y"]} == {"x", "stratum"}
    )
    legal = {0: [(0, 1)], 1: [(0.5, 1)]}
    assert row["observed_dd"] == pytest.approx(
        enumerate_subsets(np.array([[0, 0.3], [1, 0.75]]), legal)
    )
    # The reference apportions one point to each stratum. Its existing interval
    # rounding assigns the extra point for stratum a to the upper interval.
    assert row["reference_dd"] == pytest.approx(
        enumerate_subsets(np.array([[0, 0.75], [1, 0.75]]), legal)
    )


def test_one_level_special_cases_match_ks_and_tvd_on_the_same_reference():
    space = ConfigurationSpace()
    space.add(
        [
            CategoricalHyperparameter("cat", ["a", "b", "c"]),
            CategoricalHyperparameter("single", ["only"]),
            UniformFloatHyperparameter("x", 0.01, 100, log=True),
        ]
    )
    data = normalize_configurations(
        space, [dict(cat=cat, single="only", x=x) for cat, x in [("a", 0.1), ("a", 0.1), ("c", 10)]]
    )
    univariate = {row["name"]: row for row in compute_univariate_coverage(data)}
    paired = {
        frozenset((row["x"], row["y"])): row for row in compute_pairwise_coverage(data)["pairs"]
    }
    assert paired[frozenset(("single", "x"))]["observed_dd"] == pytest.approx(univariate["x"]["ks"])
    frequencies = np.asarray(univariate["cat"]["frequencies"])
    expected = np.asarray(univariate["cat"]["expected"])
    assert paired[frozenset(("cat", "single"))]["observed_dd"] == pytest.approx(
        np.abs(frequencies - expected).sum() / (2 * data.count)
    )
