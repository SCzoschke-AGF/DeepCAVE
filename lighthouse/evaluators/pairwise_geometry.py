"""Coverage of the legal pair projection by neighborhoods of observed trials."""

from typing import Dict, Iterable, List, Optional, Tuple

from collections import defaultdict
from itertools import islice, product

import numpy as np
from ConfigSpace.forbidden import ForbiddenRelation
from ConfigSpace.types import NotSet
from scipy.spatial import Delaunay, QhullError, cKDTree

from lighthouse.evaluators.coverage import (
    CoverageAxis,
    CoverageData,
    _nearest_distances,
    _pair_projection,
)
from lighthouse.evaluators.distribution_discrepancy import PairDiscrepancy, discrepancy_method

# A representative native value, its geometric bounds, and its support mass.
Piece = Tuple[object, float, float, float]
DISTANCE_BATCH_SIZE = 8192
_SQUARE = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
_RMS = np.sqrt(2)


def _axis_pieces(
    axis: CoverageAxis, thresholds: list, projected: bool, relation: bool
) -> List[Piece]:
    size = axis.size
    if size is None:
        cuts = np.unique(np.r_[0, axis.encode(thresholds) if thresholds else [], 1])
        rv = getattr(axis.hp._vector_dist, "rv", None)

        def native(coordinates: np.ndarray) -> np.ndarray:
            return axis.hp.to_value(rv.ppf(coordinates) if rv is not None else coordinates)

        midpoints = (cuts[:-1] + cuts[1:]) / 2
        # Use the original threshold values for equality predicates. Inverting
        # the sampling CDF can move a threshold by a floating-point ulp.
        points = []
        if thresholds:
            endpoints = dict(zip(axis.encode(thresholds), thresholds))
            points = [(endpoints.get(x, value), x, x, 1.0) for value, x in zip(native(cuts), cuts)]
        return points + [
            (value, left, right, 1.0)
            for value, left, right in zip(native(midpoints), cuts[:-1], cuts[1:])
        ]

    specified = axis.ranks(thresholds) if thresholds else np.array([], dtype=int)
    if projected or relation or axis.kind in ("categorical", "ordinal", "constant"):
        cuts = np.arange(size + 1)
    else:
        # A hidden axis used only in unary predicates needs one witness per
        # interval of equivalent values. Projected axes include every value.
        cuts = np.unique(np.clip(np.r_[0, specified, specified + 1, size], 0, size))
    ranks = (cuts[:-1] + cuts[1:] - 1) // 2
    positions = ranks if axis.kind == "categorical" else ranks / max(1, size - 1)
    return [
        (value, position, position, float(count))
        for value, position, count in zip(axis.values_at(ranks), positions, np.diff(cuts))
    ]


def _pair_support(data: CoverageData, axes: List[CoverageAxis]) -> Iterable[Tuple[Piece, Piece]]:
    """Partition unary constraints and enumerate discrete relations exactly."""
    space = data.configspace
    names = [axis.name for axis in axes]
    forbiddens = space.forbidden_clauses if space is not None else []
    thresholds: Dict[str, list] = defaultdict(list)
    relations = set()
    required = set(names)
    for forbidden in forbiddens:
        for clause in getattr(forbidden, "dlcs", (forbidden,)):
            if isinstance(clause, ForbiddenRelation):
                relations.update((clause.left.name, clause.right.name))
                required.update((clause.left.name, clause.right.name))
            else:
                name = clause.hyperparameter.name
                required.add(name)
                thresholds[name].extend(
                    clause.values if hasattr(clause, "values") else [clause.value]
                )

    conditions = {}
    if space is not None:
        for name in reversed(list(space)):
            if name in required:
                conditions[name] = space.parent_conditions_of[name]
                for condition in conditions[name]:
                    for clause in getattr(condition, "dlcs", (condition,)):
                        parent = clause.parent.name
                        required.add(parent)
                        thresholds[parent].extend(
                            clause.values if hasattr(clause, "values") else [clause.value]
                        )

    pieces = {
        axis.name: _axis_pieces(
            axis, thresholds[axis.name], axis.name in names, axis.name in relations
        )
        for axis in data.axes
        if axis.name in required
    }
    combinations = product(*(pieces[name] for name in names))
    if not forbiddens and not any(conditions.values()):
        return combinations

    # A pair is legal if some assignment of the other participating parameters
    # activates both axes and satisfies the forbiddens. Traverse in ConfigSpace's
    # parent-before-child order, checking each forbidden as soon as it is bound.
    ordered = list(pieces)
    checks = defaultdict(list)
    for forbidden in forbiddens:
        participants = set()
        for clause in getattr(forbidden, "dlcs", (forbidden,)):
            if isinstance(clause, ForbiddenRelation):
                participants.update((clause.left.name, clause.right.name))
            else:
                participants.add(clause.hyperparameter.name)
        checks[max(participants, key=ordered.index)].append(forbidden)

    def can_complete(fixed: dict, values: dict, index: int = 0) -> bool:
        if index == len(ordered):
            return True
        name = ordered[index]
        active = all(condition.satisfied_by_value(values) for condition in conditions[name])
        if not active and name in fixed:
            return False
        candidates = (
            [NotSet] if not active else [fixed[name]] if name in fixed else native_values[name]
        )
        for value in candidates:
            values[name] = value
            if not any(
                forbidden.is_forbidden_value({k: v for k, v in values.items() if v is not NotSet})
                for forbidden in checks[name]
            ) and can_complete(fixed, values, index + 1):
                return True
        values.pop(name)
        return False

    native_values = {name: [piece[0] for piece in states] for name, states in pieces.items()}
    return (
        (first, second)
        for first, second in combinations
        if can_complete(dict(zip(names, (first[0], second[0]))), {})
    )


def _clip(polygon: np.ndarray, normal: np.ndarray, bound: float) -> np.ndarray:
    """Clip a convex polygon to polygon @ normal <= bound."""
    signed = polygon @ normal - bound
    inside = signed <= 0
    if inside.all():
        return polygon
    clipped = []
    for index in range(len(polygon)):
        previous = index - 1
        if inside[index] != inside[previous]:
            t = signed[previous] / (signed[previous] - signed[index])
            clipped.append(polygon[previous] + t * (polygon[index] - polygon[previous]))
        if inside[index]:
            clipped.append(polygon[index])
    return np.asarray(clipped).reshape(-1, 2)


def _voronoi_cells(sites: np.ndarray) -> list:
    """Return bounded Voronoi cells, with an explicit collinear fallback."""
    neighbors = [set() for _ in sites]
    if len(sites) > 1:
        try:
            triangulation = Delaunay(sites)
            if len(np.unique(triangulation.simplices)) != len(sites):
                raise QhullError("Triangulation omitted a site.")
            for triangle in triangulation.simplices:
                for site in triangle:
                    neighbors[site].update(triangle)
                    neighbors[site].discard(site)
        except QhullError:
            # Collinear sites have just two relevant bisectors. For other
            # degeneracies, intersect all half-planes instead.
            direction = sites[-1] - sites[0]
            if np.all(_cross(sites - sites[0], direction) == 0):
                order = np.argsort(sites @ direction)
                for left, right in zip(order[:-1], order[1:]):
                    neighbors[left].add(right)
                    neighbors[right].add(left)
            else:
                neighbors = [set(range(len(sites))) - {i} for i in range(len(sites))]
    cells = []
    for i, site in enumerate(sites):
        polygon = _SQUARE
        for neighbor in sorted(neighbors[i]):
            other = sites[neighbor]
            normal = other - site
            polygon = _clip(polygon, normal, float((other + site) @ normal / 2))
        cells.append(polygon)
    return cells


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _disk_areas(radii: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Sum signed triangle and circular-sector areas along centered polygon edges."""
    delta = b - a
    length_squared = np.einsum("ij,ij->i", delta, delta)
    keep = length_squared > 0
    a, b, delta, length_squared = a[keep], b[keep], delta[keep], length_squared[keep]
    cross = _cross(a, b)
    center = -np.einsum("ij,ij->i", a, delta) / length_squared
    perpendicular_squared = cross**2 / length_squared
    result = []
    for radius in radii:
        half = np.sqrt(np.maximum(0, radius**2 - perpendicular_squared) / length_squared)
        left, right = np.clip(center - half, 0, 1), np.clip(center + half, 0, 1)
        start, end = a + left[:, None] * delta, a + right[:, None] * delta
        angles = np.arctan2(left * cross, np.einsum("ij,ij->i", a, start)) + np.arctan2(
            (1 - right) * cross, np.einsum("ij,ij->i", end, b)
        )
        result.append(float(np.sum((right - left) * cross + radius**2 * angles) / 2))
    return np.asarray(result)


def _line_envelope(sites: np.ndarray, column: int, fixed: float, categorical: bool) -> np.ndarray:
    """Partition a line into intervals with one nearest site and a fixed squared offset."""
    other = sites[:, 1 - column]
    offsets = (other != fixed).astype(float) if categorical else (other - fixed) ** 2
    order = np.argsort(sites[:, column])
    centers, indices = np.unique(sites[order, column], return_index=True)
    offsets = np.minimum.reduceat(offsets[order], indices)
    # Squared distance is x² plus an affine function with slope -2 * center.
    intercepts = centers**2 + offsets
    starts: List[float] = []
    winners: List[int] = []
    for i, center in enumerate(centers):
        start = -np.inf
        while winners:
            j = winners[-1]
            start = (intercepts[i] - intercepts[j]) / (2 * (center - centers[j]))
            if start > starts[-1]:
                break
            winners.pop()
            starts.pop()
            start = -np.inf
        starts.append(start)
        winners.append(i)
    return np.column_stack((starts, np.r_[starts[1:], np.inf], centers[winners], offsets[winners]))


def _distance_primitive(x: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Integral of sqrt(x² + offset) from zero to x."""
    scale = np.sqrt(np.where(offset > 0, offset, 1))
    return (x * np.sqrt(x**2 + offset) + offset * np.arcsinh(x / scale)) / 2


def _discrete_measure(
    sites: np.ndarray, axes: List[CoverageAxis], coordinates: Iterable, curve: bool
) -> tuple:
    """Enumerate legal combinations in blocks and query one nearest-trial tree."""
    if curve and isinstance(coordinates, np.ndarray) and np.array_equal(sites, coordinates):
        # Every legal cell has a site, so every nearest distance is exactly zero.
        return 0.0, 0.0, lambda radii: (radii >= 0).astype(float), np.array([0.0])
    tree = cKDTree(sites) if all(axis.kind != "categorical" for axis in axes) else None
    observed = CoverageData(axes, [{}] * len(sites), sites, "", {})
    coordinates = iter(coordinates)
    maximum = None
    distance_blocks = []
    while True:
        points = np.asarray(list(islice(coordinates, DISTANCE_BATCH_SIZE)))
        if not len(points):
            break
        if tree is None:
            references = CoverageData(axes, [{}] * len(points), points, "", {})
            distances = _nearest_distances(observed, references)
        else:
            distances = tree.query(points)[0] / _RMS
        maximum = max(maximum or 0.0, float(distances.max()))
        if curve:
            distance_blocks.append(distances)
    if not distance_blocks:
        return maximum, None, None, None

    distances = np.concatenate(distance_blocks)
    radii, counts = np.unique(distances, return_counts=True)
    cumulative = np.r_[0, np.cumsum(counts)] / len(distances)
    return (
        maximum,
        float(distances.mean()),
        lambda r: cumulative[np.searchsorted(radii, r, side="right")],
        radii,
    )


def _measure(sites: np.ndarray, axes: List[CoverageAxis], support: list, curve: bool) -> tuple:
    bounds = np.array([[part[1:3] for part in pair] for pair in support])
    weights = np.array([pair[0][3] * pair[1][3] for pair in support])
    lengths = bounds[:, :, 1] - bounds[:, :, 0]
    dimensions = np.count_nonzero(lengths, axis=1)
    # Use area, length, or counting measure as appropriate. Lower-dimensional
    # pieces still participate in the covering radius.
    dimension = max(dimensions[weights > 0], default=0)
    maximum = 0.0
    area_edges = []
    segments = []
    distances = np.array([])
    point_maximum = 0.0
    point_weights = weights[dimensions == 0]
    if len(point_weights):
        points = bounds[dimensions == 0, :, 0]
        distances = _nearest_distances(
            CoverageData(axes, [{}] * len(sites), sites, "", {}),
            CoverageData(axes, [{}] * len(points), points, "", {}),
        )
        point_maximum = float(max(distances))

    rectangles = bounds[dimensions == 2]
    if len(rectangles):
        for site, cell in zip(sites, _voronoi_cells(sites)):
            for rectangle in rectangles:
                lower, upper = rectangle.T
                if np.any(cell.max(axis=0) < lower) or np.any(cell.min(axis=0) > upper):
                    continue
                polygon = cell
                if len(rectangles) > 1 or not np.array_equal(rectangle, [[0, 1], [0, 1]]):
                    for axis, vector in enumerate(np.eye(2)):
                        polygon = _clip(polygon, vector, upper[axis])
                        polygon = _clip(polygon, -vector, -lower[axis])
                if len(polygon):
                    centered = polygon - site
                    maximum = max(maximum, float(np.linalg.norm(centered, axis=1).max()))
                    area_edges.append(centered)

    for column in range(2):
        lines = (dimensions == 1) & (lengths[:, column] > 0)
        groups = defaultdict(list)
        for bounds_pair, weight in zip(bounds[lines], weights[lines]):
            groups[bounds_pair[1 - column, 0]].append((*bounds_pair[column], weight))
        for fixed, intervals in groups.items():
            envelope = _line_envelope(sites, column, fixed, axes[1 - column].kind == "categorical")
            for lo, hi, weight in intervals:
                left, right, centers, offsets = envelope.T
                left, right = np.maximum(left, lo), np.minimum(right, hi)
                keep = right > left
                left, right = (left - centers)[keep], (right - centers)[keep]
                offsets = offsets[keep]
                maximum = max(
                    maximum, float(np.sqrt(np.max(np.maximum(left**2, right**2) + offsets)))
                )
                segments.append(np.column_stack((left, right, offsets, np.full(len(left), weight))))

    maximum = max(point_maximum, maximum / _RMS)
    if not curve:
        return maximum, None, None, None
    if dimension == 2:
        a = np.concatenate(area_edges)
        b = np.concatenate([np.roll(edge, -1, axis=0) for edge in area_edges])
        edge = b - a
        length = np.linalg.norm(edge, axis=1)
        keep = length > 0
        a, b, edge, length = a[keep], b[keep], edge[keep], length[keep]
        cross = _cross(a, b)
        mass = np.sum(cross) / 2
        along = np.einsum("ij,ij->i", a, edge) / length
        offset = (cross / length) ** 2
        # div(p * |p|) = 3 |p|, so integrate distance along each cell edge.
        integrals = _distance_primitive(along + length, offset) - _distance_primitive(along, offset)
        mean = float((cross / length) @ integrals / (3 * _RMS * mass))
        return maximum, mean, lambda r: _disk_areas(r * _RMS, a, b) / mass, None
    if dimension == 1:
        left, right, offset, weight = np.concatenate(segments).T
        mass = (right - left) @ weight
        mean = float(
            (_distance_primitive(right, offset) - _distance_primitive(left, offset)) @ weight
        )

        def covered(radii: np.ndarray) -> np.ndarray:
            half = np.sqrt(np.maximum(0, 2 * radii[:, None] ** 2 - offset))
            return np.maximum(0, np.minimum(right, half) - np.maximum(left, -half)) @ weight / mass

        return maximum, mean / (mass * _RMS), covered, None

    order = np.argsort(distances)
    distances, point_weights = distances[order], point_weights[order]
    cumulative = np.r_[0.0, np.cumsum(point_weights)] / point_weights.sum()
    return (
        maximum,
        float(distances @ point_weights / point_weights.sum()),
        lambda r: cumulative[np.searchsorted(distances, r, side="right")],
        np.unique(distances[point_weights > 0]),
    )


def _square_reference(count: int) -> np.ndarray:
    """Build a balanced arrangement of exactly count sites for the unit square."""
    rows = max(1, round(np.sqrt(count)))
    width, remainder = divmod(count, rows)
    return np.array(
        [
            ((column + 0.5) / columns, (row + 0.5) / rows)
            for row, columns in enumerate([width + 1] * remainder + [width] * (rows - remainder))
            for column in range(columns)
        ]
    )


def _rectangle_reference(count: int, support: list) -> Optional[np.ndarray]:
    bounds = np.array([[part[1:3] for part in pair] for pair in support])
    lower, upper = bounds.transpose(2, 0, 1)
    rectangles = np.flatnonzero(np.all(lower < upper, axis=1))
    if len(rectangles) == 1:
        (index,) = rectangles
        if np.all(lower >= lower[index]) and np.all(upper <= upper[index]):
            return lower[index] + _square_reference(count) * (upper[index] - lower[index])
    return None


def _even_indices(count: int, size: int) -> np.ndarray:
    return (2 * np.arange(count) + 1) * size // (2 * count)


def _mixed_reference(count: int, support: list, continuous: int, categorical: bool) -> np.ndarray:
    """Balance the point budget across levels, then across each level's legal intervals."""
    intervals = defaultdict(list)
    for pair in support:
        intervals[pair[1 - continuous][1]].append(pair[continuous][1:3])
    levels = np.array(sorted(intervals))
    quota, remainder = divmod(count, len(levels))
    quotas = np.full(len(levels), quota)
    if remainder:
        selected = _even_indices(remainder, len(levels))
        if not quota and not categorical:
            gaps = np.diff(levels)
            if not np.allclose(gaps, gaps[0]):
                selected = _farthest_indices(remainder, levels[:, None], [False])
        quotas[selected] += 1

    sites = np.empty((count, 2))
    start = 0
    for index in np.flatnonzero(quotas):
        level, quota = levels[index], quotas[index]
        lower, upper = np.asarray(intervals[level]).T
        lengths = upper - lower
        if lengths.any():
            cumulative = np.r_[0, lengths.cumsum()]
            counts = np.diff(np.rint(quota * cumulative / cumulative[-1]).astype(int))
            positions = np.concatenate(
                [
                    lower[i] + (np.arange(counts[i]) + 0.5) * lengths[i] / counts[i]
                    for i in np.flatnonzero(counts)
                ]
            )
        else:
            positions = lower[_even_indices(quota, len(lower))]
        sites[start : start + quota, continuous] = positions
        sites[start : start + quota, 1 - continuous] = level
        start += quota
    return sites


def _categorical_reference(count: int, candidates: np.ndarray) -> np.ndarray:
    """Spread selections across both axes before filling unused combinations."""
    levels = [np.unique(candidates[:, axis]) for axis in range(2)]
    if len(levels[0]) * len(levels[1]) == len(candidates):
        major, minor = sorted((0, 1), key=lambda axis: -len(levels[axis]))
        shifts, indices = np.divmod(np.arange(count), len(levels[major]))
        sites = np.empty((count, 2))
        sites[:, major] = levels[major][indices]
        sites[:, minor] = levels[minor][(indices + shifts) % len(levels[minor])]
        return sites

    used_rows, used_columns = set(), set()
    selected = np.zeros(len(candidates), dtype=bool)
    indices = []
    for require_both in (True, False):
        for index, (row, column) in enumerate(candidates):
            new_row, new_column = row not in used_rows, column not in used_columns
            if (new_row and new_column) or (not require_both and (new_row or new_column)):
                used_rows.add(row)
                used_columns.add(column)
                selected[index] = True
                indices.append(index)
                if len(indices) == count:
                    return candidates[indices]
    return candidates[np.r_[indices, np.flatnonzero(~selected)[: count - len(indices)]]]


def _discrete_reference(count: int, axes: List[CoverageAxis], candidates: np.ndarray) -> np.ndarray:
    """Select legal sites with at most one running distance per candidate."""
    if count >= len(candidates):
        return candidates
    categorical = [axis.kind == "categorical" for axis in axes]
    if all(categorical):
        return _categorical_reference(count, candidates)
    return candidates[_farthest_indices(count, candidates, categorical)]


def _farthest_indices(count: int, candidates: np.ndarray, categorical: List[bool]) -> np.ndarray:
    """Use candidate order for the initial site and ties."""
    indices = np.empty(count, dtype=int)
    nearest = np.full(len(candidates), np.inf)
    for i in range(count):
        index = int(np.argmax(nearest))
        indices[i] = index
        if i + 1 < count:
            # Squared distance has the same ordering as RMS distance.
            squared = np.zeros(len(candidates))
            for axis, is_category in enumerate(categorical):
                coordinates = candidates[:, axis]
                center = coordinates[index]
                squared += (coordinates != center) if is_category else (coordinates - center) ** 2
            np.minimum(nearest, squared, out=nearest)
            nearest[index] = -1
    return indices


def pair_geometry(
    data: CoverageData,
    columns: List[int],
    active: np.ndarray,
    curve: bool = True,
    include_discrepancy: bool = False,
) -> dict:
    """Measure nearest-trial coverage over the selected pair's legal support."""
    columns = sorted(columns)
    axes = [data.axes[column] for column in columns]
    result: dict = {"max_radius": None}
    dd = None
    if include_discrepancy and curve:
        dd = {
            "observed_dd": None,
            "reference_dd": None,
            "dd_method": discrepancy_method(axes),
            "dd_detail": None,
            "dd_unsupported": False,
            "dd_trials": 0,
            "dd_reference_trials": 0,
        }
        result["dd"] = dd
    space = data.configspace
    if space is not None and space.forbidden_clauses:
        continuous = {axis.name for axis in data.axes if axis.size is None}
        for forbidden in space.forbidden_clauses:
            for clause in getattr(forbidden, "dlcs", (forbidden,)):
                if isinstance(clause, ForbiddenRelation) and (
                    clause.left.name in continuous or clause.right.name in continuous
                ):
                    detail = "Exact projection is unavailable for forbidden relations "
                    detail += f"involving continuous parameters ({clause})."
                    result.update(unsupported=True, detail=detail)
                    if dd is not None:
                        dd.update(dd_unsupported=True, dd_detail=detail)
                    return result

    active = active.copy()
    for index in np.flatnonzero(active):
        config = data.values[index]
        condition_values = (
            dict.fromkeys(space, NotSet)
            if space is not None and any(axis.conditional for axis in axes)
            else {}
        )
        condition_values.update(config)
        for axis in axes:
            value = config[axis.name]
            if (
                not axis.hp.legal_value(value)
                or (
                    axis.step is not None
                    and not np.isclose(
                        (value - axis.hp.lower) / axis.step,
                        round((value - axis.hp.lower) / axis.step),
                        rtol=0,
                        atol=1e-8,
                    )
                )
                or (
                    axis.conditional
                    and space is not None
                    and not all(
                        c.satisfied_by_value(condition_values)
                        for c in space.parent_conditions_of[axis.name]
                    )
                )
            ):
                active[index] = False
                break
        if (
            data.constrained
            and space is not None
            and any(forbidden.is_forbidden_value(config) for forbidden in space.forbidden_clauses)
        ):
            active[index] = False
    if not active.any():
        result["detail"] = "No joint observations."
        if dd is not None:
            dd["dd_detail"] = result["detail"]
        return result

    count = int(active.sum())
    points = _pair_projection(data, columns, active).points
    sites = np.unique(points, axis=0)
    combinations = _pair_support(data, axes)
    continuous = [index for index, axis in enumerate(axes) if axis.size is None]
    restricted = space is not None and (
        bool(space.forbidden_clauses) or any(axis.conditional for axis in axes)
    )
    dd_support = None
    reference_sites = None
    reference_measure = None
    if not continuous:
        coordinates = ((first[1], second[1]) for first, second in combinations)
        if curve:
            candidates = np.fromiter(coordinates, dtype=np.dtype((float, 2)))
            maximum, mean, covered, breakpoints = _discrete_measure(sites, axes, candidates, curve)
            if len(candidates):
                reference_sites = _discrete_reference(count, axes, candidates)
                reference_measure = _discrete_measure(reference_sites, axes, candidates, curve)
                if dd is not None and restricted:
                    dd_support = np.broadcast_to(candidates[:, :, None], (len(candidates), 2, 2))
        else:
            maximum, mean, covered, breakpoints = _discrete_measure(sites, axes, coordinates, curve)
    else:
        support = list(combinations)
        maximum = None
        if support:
            maximum, mean, covered, breakpoints = _measure(sites, axes, support, curve)
            if curve:
                if dd is not None and restricted:
                    dd_support = np.array([[part[1:3] for part in pair] for pair in support])
                reference_sites = (
                    _mixed_reference(
                        count, support, continuous[0], axes[1 - continuous[0]].kind == "categorical"
                    )
                    if len(continuous) == 1
                    else _rectangle_reference(count, support)
                )
                if reference_sites is not None:
                    reference_measure = _measure(
                        np.unique(reference_sites, axis=0), axes, support, curve
                    )
    if maximum is None:
        result["detail"] = "No legal joint support."
        if dd is not None:
            dd["dd_detail"] = result["detail"]
        return result
    result.update(max_radius=maximum, detail="Geometric coverage of the legal pair projection.")
    if not curve:
        return result
    if dd is not None:
        target = PairDiscrepancy(axes, dd_support)
        dd.update(observed_dd=target.evaluate(points), dd_trials=count)
        if reference_sites is None:
            dd["dd_detail"] = "The coverage geometry has no systematic reference arrangement."
        else:
            if not continuous and count > len(reference_sites):
                repeats, remainder = divmod(count, len(candidates))
                reference_sites = np.tile(candidates, (repeats, 1))
                if remainder:
                    extra = _discrete_reference(remainder, axes, candidates)
                    reference_sites = np.concatenate((reference_sites, extra))
            dd.update(reference_dd=target.evaluate(reference_sites), dd_reference_trials=count)
    radii = np.linspace(0, maximum, 65) if breakpoints is None else breakpoints
    reference = None
    if reference_measure is not None:
        radius, reference_mean, reference_coverage, reference_breakpoints = reference_measure
        ref_radii = (
            np.linspace(0, radius, 33) if reference_breakpoints is None else reference_breakpoints
        )
        radii = np.r_[radii, ref_radii, radius]
        reference = {
            "radius": radius,
            "mean": reference_mean,
            "step_curve": reference_breakpoints is not None,
        }
    radii = np.unique(np.r_[0, radii, maximum])
    values = np.maximum.accumulate(np.clip(covered(radii), 0, 1))
    values[radii >= maximum] = 1
    if reference:
        ref_values = np.maximum.accumulate(np.clip(reference_coverage(radii), 0, 1))
        ref_values[radii >= reference["radius"]] = 1
        reference["covered"] = ref_values
        reference["coverage"] = float(values[np.searchsorted(radii, reference["radius"])])
    result.update(
        radii=radii,
        covered=values,
        mean=mean,
        step_curve=breakpoints is not None,
        reference=reference,
    )
    return result
