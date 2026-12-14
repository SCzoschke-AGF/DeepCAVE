"""First-order Sobol variance estimates from an objective or duration surrogate."""

from typing import Any, Dict, List, Optional, Sequence, Tuple

from threading import Lock

import numpy as np
from scipy.stats import qmc
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict

from lighthouse.evaluators.coverage import CoverageAxis
from lighthouse.runs import AbstractRun
from lighthouse.runs.group import Group
from lighthouse.runs.status import Status

BASE_POWER = 12
SUPPORT_COUNT = 30
CORRECTION_TOLERANCE = 0.02


def _bounds(axis: CoverageAxis, optuna: bool) -> Tuple[float, float]:
    """Recover the declared bounds of Optuna floats padded for ConfigSpace."""
    hp = axis.hp
    metadata = hp.meta or {}
    if "optuna_bounds" in metadata:
        low, high = metadata["optuna_bounds"]
        return low, high
    if optuna and axis.kind == "continuous" and "step" in metadata:
        # Older imported snapshots retain the step but only store the padded bounds.
        if hp.log:
            return hp.lower / (1 - 1e-9), hp.upper / (1 + 1e-9)
        pad = (hp.upper - hp.lower) * 1e-9 / (1 + 2e-9)
        return hp.lower + pad, hp.upper - pad
    return hp.lower, hp.upper


def _lattice_size(bounds: Tuple[float, float], step: float) -> int:
    return round((bounds[1] - bounds[0]) / step) + 1


def _support(axis: CoverageAxis, optuna: bool) -> List[Any]:
    choices = axis.choices
    if choices:
        return choices
    low, high = _bounds(axis, optuna)
    step = axis.step
    spacing = np.geomspace if axis.hp.log else np.linspace
    if step is None:
        return spacing(low, high, SUPPORT_COUNT).tolist()
    size = _lattice_size((low, high), step)
    ranks = (
        np.arange(size)
        if size <= SUPPORT_COUNT
        else np.unique(np.rint((spacing(low, high, SUPPORT_COUNT) - low) / step))
    )
    values = low + step * ranks
    return values.astype(int).tolist() if axis.kind == "integer" else values.tolist()


def _sample(axis: CoverageAxis, unit: np.ndarray, optuna: bool) -> Sequence[Any]:
    """Transform Sobol coordinates to the parameter's original marginal distribution."""
    choices = axis.choices
    if choices:
        if axis.kind == "categorical":
            edges = np.cumsum(axis.hp.probabilities)
            edges[-1] = 1.0
            ranks = np.searchsorted(edges, unit, side="right")
        else:
            ranks = (unit * len(choices)).astype(int)
        return [choices[i] for i in ranks]

    low, high = _bounds(axis, optuna)
    step = axis.step
    probabilities = axis.integer_probabilities
    if probabilities is not None:
        edges = np.cumsum(probabilities)
        edges[-1] = 1.0
        return axis.values_at(np.searchsorted(edges, unit, side="right"))
    if optuna and axis.kind == "integer" and axis.hp.log:
        # Optuna rounds a log-uniform draw from the half-step-extended bounds.
        log_lower, log_upper = np.log(low - 0.5), np.log(high + 0.5)
        return np.clip(np.rint(np.exp(log_lower + unit * (log_upper - log_lower))), low, high)

    rv = getattr(axis.hp._vector_dist, "rv", None)
    # CoverageAxis uses this same ConfigSpace sampling distribution for its CDF.
    quantiles = rv.ppf(unit) if rv is not None else unit
    if axis.hp.log:
        log_lower = np.log(low)
        values = np.exp(log_lower + quantiles * (np.log(high) - log_lower))
        if step is None:
            return values
        quantiles = (values - low) / (high - low)
    elif step is None:
        return low + quantiles * (high - low)
    size = _lattice_size((low, high), step)
    return low + step * np.minimum((quantiles * size).astype(int), size - 1)


def _encode(axis: CoverageAxis, values: Sequence[Any]) -> np.ndarray:
    """Keep numeric scales stable and encode unordered categories without a metric."""
    if axis.kind == "constant":
        return np.zeros((len(values), 1), dtype=np.float32)
    choices = axis.choices
    dtype = object if choices else float
    vectors = axis.hp.to_vector(np.fromiter(values, dtype=dtype, count=len(values)))[:, None]
    if axis.kind == "categorical":
        vectors = vectors == np.arange(len(choices))
    return vectors.astype(np.float32)


def _variance_components(
    model: RandomForestRegressor,
    a: np.ndarray,
    b: np.ndarray,
    columns: Sequence[slice],
) -> Tuple[Optional[float], Optional[List[float]], bool]:
    """Estimate first-order contributions with Saltelli's pick-and-freeze estimator."""
    fa, fb = np.split(model.predict(np.concatenate([a, b])), 2)
    # Subtract an anchor before centering to preserve exact zeros for constant predictions.
    anchor = fa[0]
    fa, fb = fa - anchor, fb - anchor
    predictions = np.concatenate([fa, fb])
    total = float(np.var(predictions))
    if not np.isfinite(total):
        return None, None, False
    if total == 0:
        return total, [0.0] * (len(columns) + 1), False
    if len(columns) == 1:
        return total, [total, 0.0], False

    centered_b = fb - predictions.mean()
    first_order = []
    hybrid = a.copy()
    for column in columns:
        if np.array_equal(a[:, column], b[:, column]):
            first_order.append(0.0)
            continue
        hybrid[:, column] = b[:, column]
        first_order.append(float(np.mean(centered_b * ((model.predict(hybrid) - anchor) - fa))))
        hybrid[:, column] = a[:, column]

    if not np.isfinite(first_order).all():
        return total, None, False
    positive = np.maximum(first_order, 0.0)
    negative = float(np.sum(positive - first_order))
    excess = max(0.0, float(positive.sum()) - total)
    if negative + excess > CORRECTION_TOLERANCE * total:
        return total, None, False
    if excess:
        positive *= total / positive.sum()
    residual = max(0.0, total - float(positive.sum()))
    return total, [*positive.tolist(), residual], bool(negative or excess)


class ConditionalVariance:
    """Fit a study's target once, then estimate and cache selected parameter slices."""

    def __init__(
        self,
        run: AbstractRun,
        objective_id: int,
        *,
        timed_trials: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> None:
        self.lock = Lock()
        self.results: Dict[str, Any] = {}
        self.error = None
        space = run.configspace
        sources = run.runs if isinstance(run, Group) else [run]
        self.optuna = all(source.prefix == "Optuna" for source in sources)
        self.axes = [CoverageAxis(hp) for hp in space.values()]
        if (
            space.conditions
            or space.forbidden_clauses
            or any(source.meta.get("optuna_space_error") for source in sources)
            or any(
                source.configspace != space
                or any(
                    CoverageAxis(source.configspace[axis.name]).step != axis.step
                    for axis in self.axes
                )
                for source in sources
            )
        ):
            self.error = "Sobol decomposition requires a common, independent search space."
            return

        if timed_trials is None:
            trials = [
                trial
                for trial in run.history
                if trial.status == Status.SUCCESS
                and trial.costs[objective_id] is not None
                and np.isfinite(trial.costs[objective_id])
            ]
            if not trials:
                self.error = "No successful trials with a finite objective are available."
                return
            configurations = [run.configs[trial.config_id] for trial in trials]
            y = np.array([trial.costs[objective_id] for trial in trials])
        else:
            if not timed_trials:
                self.error = "No valid completed trials with recorded durations are available."
                return
            configurations = [row["configuration"] for row in timed_trials]
            y = np.array([row["duration"] for row in timed_trials])
        columns = [
            _encode(axis, [configuration[axis.name] for configuration in configurations])
            for axis in self.axes
        ]
        edges = np.cumsum([0, *(column.shape[1] for column in columns)])
        self.columns = [slice(start, end) for start, end in zip(edges, edges[1:])]
        x = np.concatenate(columns, axis=1)
        model = RandomForestRegressor(n_estimators=32, random_state=0)
        unique, groups = np.unique(x, axis=0, return_inverse=True)
        self.r2 = None
        if len(unique) >= 2 and np.ptp(y) > 0:
            cv = GroupKFold(n_splits=min(5, len(unique)))
            predictions = cross_val_predict(model, x, y, groups=groups, cv=cv)
            self.r2 = float(r2_score(y, predictions))
        self.empirical_variance = float(np.var(y, ddof=1)) if len(y) > 1 else None
        self.model = model.fit(x, y)

    def evaluate(self, parameter: str) -> Dict[str, Any]:
        """Return JSON-compatible estimates for a given parameter."""
        if self.error is not None:
            return {"error": self.error}
        with self.lock:
            if parameter not in self.results:
                self.results[parameter] = self._evaluate(parameter)
            return self.results[parameter]

    def _evaluate(self, parameter: str) -> Dict[str, Any]:
        selected = next(i for i, axis in enumerate(self.axes) if axis.name == parameter)
        support = _support(self.axes[selected], self.optuna)
        others = [i for i in range(len(self.axes)) if i != selected]
        varying = [i for i in others if self.axes[i].size != 1]
        totals, contributions, adjusted = [], [], 0
        if not varying:
            totals = [0.0] * len(support)
            contributions = [[0.0] * (len(others) + 1) for _ in support]
        else:
            unit = qmc.Sobol(d=2 * len(varying), scramble=True, seed=0).random_base2(BASE_POWER)
            a = np.zeros((len(unit), self.columns[-1].stop), dtype=np.float32)
            for i in others:
                if self.axes[i].size == 1:
                    a[:, self.columns[i]] = _encode(
                        self.axes[i], _support(self.axes[i], self.optuna)
                    )
            b = a.copy()
            for j, i in enumerate(varying):
                axis, column = self.axes[i], self.columns[i]
                a[:, column] = _encode(axis, _sample(axis, unit[:, j], self.optuna))
                b[:, column] = _encode(axis, _sample(axis, unit[:, j + len(varying)], self.optuna))
            for encoded in _encode(self.axes[selected], support):
                a[:, self.columns[selected]] = b[:, self.columns[selected]] = encoded
                total, parts, corrected = _variance_components(
                    self.model, a, b, [self.columns[i] for i in varying]
                )
                if parts is not None:
                    by_index = dict(zip(varying, parts[:-1]))
                    parts = [*(by_index.get(i, 0.0) for i in others), parts[-1]]
                totals.append(total)
                contributions.append(parts)
                adjusted += corrected

        return {
            "support": support,
            "parameters": [self.axes[i].name for i in others],
            "total": totals,
            "contributions": contributions,
            "adjusted": adjusted,
            "r2": self.r2,
            "empirical_variance": self.empirical_variance,
        }
