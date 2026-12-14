"""Exact distribution discrepancy on Lighthouse's legal pair projections."""

from typing import Iterator, Optional, Sequence, Union

import numpy as np

from lighthouse.evaluators.coverage import CoverageAxis


def discrepancy_method(axes: Sequence[CoverageAxis]) -> str:
    """Return the discrepancy method for the pair's measurement scales."""
    categorical = sum(axis.kind == "categorical" for axis in axes)
    return ("Star Discrepancy", "Mixed Discrepancy", "Total Variation Distance")[categorical]


def _thresholds(
    points: np.ndarray, edges: Union[Sequence[float], np.ndarray] = (0, 1)
) -> np.ndarray:
    # Each coordinate occurs twice, first excluding and then including its atoms.
    return np.repeat(np.unique(np.r_[points, edges]), 2)


def _uniform_cdf(thresholds: np.ndarray, size: Optional[int]) -> np.ndarray:
    if size is None:
        return thresholds
    if size == 1:
        return ((thresholds > 0) | (np.arange(len(thresholds)) % 2 == 1)).astype(float)
    ranks = np.rint(thresholds * (size - 1))
    return (ranks + np.tile([0, 1], len(ranks) // 2)) / size


def _empirical_sweep(
    points: np.ndarray, thresholds: np.ndarray, bins: np.ndarray, size: int
) -> Iterator[tuple[np.ndarray, int]]:
    order = np.argsort(points)
    ordered = points[order]
    stops = np.empty(len(thresholds), dtype=int)
    stops[::2] = np.searchsorted(ordered, thresholds[::2], side="left")
    stops[1::2] = np.searchsorted(ordered, thresholds[1::2], side="right")
    counts = np.zeros(size, dtype=int)
    start = 0
    for stop in stops:
        if stop > start:
            np.add.at(counts, bins[order[start:stop]], 1)
            start = stop
        yield counts, stop


def _piece_mass(lower: np.ndarray, upper: np.ndarray, value: float, right: bool) -> np.ndarray:
    """Unnormalized cumulative length or counting measure for each piece."""
    return np.where(
        lower < upper,
        np.clip(value - lower, 0, upper - lower),
        (lower < value) | ((lower == value) & right),
    )


class PairDiscrepancy:
    """Score pair samples against one uniform legal target.

    Points use the pair coverage coordinates (continuous coordinates, scaled
    ordered ranks, and categorical identities). A missing support describes
    the full product. Explicit support contains disjoint pieces with shape
    ``(pieces, axes, 2)`` and uses area, length or counting measure as appropriate.
    Samples must be nonempty and contain only legal points.
    """

    def __init__(self, axes: Sequence[CoverageAxis], support: Optional[np.ndarray] = None):
        self.axes = axes
        self.method = discrepancy_method(axes)
        self.categorical = [i for i, axis in enumerate(axes) if axis.kind == "categorical"]
        self.support = support
        self.mass = 1.0
        if support is not None:
            if all(axis.size is not None for axis in axes):
                self.mass = float(len(support))
            else:
                lengths = support[:, :, 1] - support[:, :, 0]
                dimensions = (lengths > 0).sum(axis=1)
                keep = dimensions == dimensions.max()
                if not keep.all():
                    self.support = support[keep]
                self.mass = float(np.prod(np.where(lengths > 0, lengths, 1), axis=1)[keep].sum())

    def evaluate(self, points: np.ndarray) -> float:
        """Evaluate every trial in the arrangement, including repetitions."""
        if len(self.categorical) == 2:
            value = self._total_variation(points)
        elif self.categorical:
            value = self._mixed(points, self.categorical[0])
        else:
            value = self._star(points)
        return float(np.clip(value, 0, 1))

    def _total_variation(self, points: np.ndarray) -> float:
        if self.support is None:
            x, y = (axis.size for axis in self.axes)
            assert x is not None and y is not None
            cardinality = x * y
        else:
            cardinality = len(self.support)
        _, counts = np.unique(points, axis=0, return_counts=True)
        expected = 1 / cardinality
        unseen = (cardinality - len(counts)) * expected
        return (np.abs(counts / len(points) - expected).sum() + unseen) / 2

    def _mixed(self, points: np.ndarray, column: int) -> float:
        categories, ordered = points[:, column], points[:, 1 - column]
        if self.support is None:
            size = self.axes[column].size
            assert size is not None
            visited, bins = np.unique(categories, return_inverse=True)
            thresholds = _thresholds(ordered)
            uniform = _uniform_cdf(thresholds, self.axes[1 - column].size)
            counts = _empirical_sweep(ordered, thresholds, bins, len(visited))
            # Unvisited categories contribute only negative deltas. The sum
            # of all deltas is the difference of the two marginal CDFs.
            return max(
                np.maximum(count / len(points) - ref / size, 0).sum()
                + max(0, ref - total / len(points))
                for (count, total), ref in zip(counts, uniform)
            )

        levels = self.support[:, column, 0]
        lower, upper = self.support[:, 1 - column, :].T
        unique = np.unique(np.r_[categories, levels])
        bins = np.searchsorted(unique, categories)
        support_bins = np.searchsorted(unique, levels)
        thresholds = _thresholds(ordered, np.r_[0, 1, lower, upper])
        counts = _empirical_sweep(ordered, thresholds, bins, len(unique))
        maximum = 0.0
        for i, ((count, total), value) in enumerate(zip(counts, thresholds)):
            mass = _piece_mass(lower, upper, value, bool(i % 2))
            ref = np.bincount(support_bins, weights=mass, minlength=len(unique)) / self.mass
            positive = np.maximum(count / len(points) - ref, 0).sum()
            maximum = max(maximum, positive + max(0, ref.sum() - total / len(points)))
        return maximum

    def _star(self, points: np.ndarray) -> float:
        if self.support is None:
            x, y = (_thresholds(points[:, i]) for i in range(2))
            cdf_x, cdf_y = (_uniform_cdf(t, axis.size) for t, axis in zip((x, y), self.axes))
            rows = (value * cdf_y for value in cdf_x)
        else:
            x, y = (
                _thresholds(points[:, i], np.r_[0, 1, self.support[:, i, :].ravel()])
                for i in range(2)
            )
            rows = self._reference_rows(x, y)
        bins = np.searchsorted(y, points[:, 1], side="right") - 1
        counts = _empirical_sweep(points[:, 0], x, bins, len(y))
        return max(
            np.max(np.abs(np.cumsum(count) / len(points) - row))
            for (count, _), row in zip(counts, rows)
        )

    def _reference_rows(self, x: np.ndarray, y: np.ndarray) -> Iterator[np.ndarray]:
        """Integrate the legal pieces one CDF row at a time."""
        assert self.support is not None
        x_lower, x_upper = self.support[:, 0, :].T
        y_lower, y_upper = self.support[:, 1, :].T
        segments = y_lower < y_upper
        start = np.searchsorted(y, y_lower[segments], side="left")
        end = np.searchsorted(y, y_upper[segments], side="left")
        atoms = np.searchsorted(y, y_lower[~segments], side="right") - 1
        gaps = np.diff(y)
        for i, value in enumerate(x):
            mass = _piece_mass(x_lower, x_upper, value, bool(i % 2))
            weights = mass[segments]
            slope = np.bincount(start, weights=weights, minlength=len(y)) - np.bincount(
                end, weights=weights, minlength=len(y)
            )
            increments = np.bincount(atoms, weights=mass[~segments], minlength=len(y)).astype(
                float, copy=False
            )
            increments[1:] += np.cumsum(slope[:-1]) * gaps
            yield np.cumsum(increments) / self.mass
