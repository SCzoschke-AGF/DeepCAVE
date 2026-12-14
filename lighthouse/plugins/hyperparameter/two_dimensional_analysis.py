# Copyright 2026 Stefan Czoschke
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# noqa: D400
"""Two-dimensional empirical and fANOVA analyses for Optuna studies."""

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from copy import copy
from pathlib import Path

import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.graph_objs as go
from ConfigSpace import ConfigurationSpace, Constant
from ConfigSpace.hyperparameters import (
    FloatHyperparameter,
    Hyperparameter,
    IntegerHyperparameter,
)
from dash import Input, Output, State, dcc, html
from dash.development.base_component import Component
from dash.exceptions import PreventUpdate
from plotly.colors import sample_colorscale

from lighthouse import config, interactive
from lighthouse.evaluators.coverage import CoverageAxis, prepare_coverage
from lighthouse.evaluators.fanova import fANOVA
from lighthouse.plugins.dynamic import DynamicPlugin
from lighthouse.plugins.hyperparameter.analysis_utils import (
    _add_trial_statistics,
    _collect_trials,
    _get_objectives_without_time,
    _group_parameter_values,
    _is_optuna_run_or_group,
)
from lighthouse.runs import AbstractRun
from lighthouse.runs.objective import Objective
from lighthouse.runs.status import Status
from lighthouse.utils.global_objective import objective_display_name
from lighthouse.utils.analysis_layout import (
    analysis_graph,
    analysis_toolbar_item,
    bin_label,
    style_analysis_panel,
)
from lighthouse.utils.interaction_screening import get_cached_fanova, save_cached_fanova
from lighthouse.utils.layout import get_select_options
from lighthouse.utils.performance_cost import extract_trial_duration
from lighthouse.utils.styled_plotty import save_image

N_BINS = 4
MIN_BINS = 2
MAX_BINS = 20
# Retain the X input key so existing saved selections supply the shared count.
BIN_COUNT_INPUT = "n_bins_1"
ELITE_PROPORTION_DEFAULT = 0.10
COLOR_SCALE = "Viridis"
RIGHT_COLORBAR = {
    "orientation": "v",
    "thickness": 10,
    "tickfont": {"size": 10},
    "lenmode": "fraction",
    "len": 1,
    "x": 1,
    "xpad": 10,
    "ypad": 0,
}
TRIAL_COLOR_MODES = {"Cont.": "continuous", "Discr.": "discrete", "Rank": "rank"}
PAIR_VIEW_MODES = {"Best trial": "performance", "Elite": "elite", "Contour": "median"}
TRIAL_RANK_GROUPS = (
    ("Bottom 25%", 0.25),
    ("Middle 50%", 0.75),
    ("Next 15%", 0.90),
    ("Top 10%", 1),
)
PANEL_HEIGHT = 480
TRIALS_PANEL_HEIGHT = PANEL_HEIGHT
COVERAGE_PANEL_HEIGHT = PANEL_HEIGHT
PANEL_BOTTOM_MARGIN = 94
MAX_ANNOTATED_X_BINS = 15
MAX_ANNOTATED_Y_BINS = 6
CACHE_SCHEMA_VERSION = 2
TRIAL_COLOR_MODE_ID = "two_dimensional_analysis-trial_color_mode-input"
INTERACTION_GRAPH_ID = "two-dimensional-interaction-importance"
COVERAGE_PANEL_ID = "two-dimensional-pair-coverage"
INTERACTION_SELECTION_ID = "two-dimensional-interaction-selection"
PAIR_VIEW_ID = "two-dimensional-pair-view"
PAIR_VIEW_GRAPH_ID = "two-dimensional-pair-view-graph"
COST_PREFIX = "cost-"
COST_GRAPH_ID = f"{COST_PREFIX}trials-graph"
COST_VIEW_ID = f"{COST_PREFIX}{TRIAL_COLOR_MODE_ID}"
DURATION_LABEL = "Trial duration [s]"
BEST_TRIAL_TITLE = "Cell performance · Best trial"
BEST_TRIAL_DURATION_TITLE = "Cell duration · Best trial"
INTERACTION_SURFACE_TITLE = "fANOVA interaction surface"
INTERACTION_COLORS = [
    [0, "#edf0f3"],
    [0.1, "#edf0f3"],
    [0.45, "#b6d9c1"],
    [0.75, "#76c783"],
    [1, "#edda50"],
]


def _bin_axis_ticks(labels: List[str], coordinates: Sequence[Any]) -> Dict[str, Any]:
    """Keep bin labels sparse, horizontal and on two lines across the binned plots."""
    ticks = np.linspace(0, len(labels) - 1, min(len(labels), 5), dtype=int)
    return {
        "tickmode": "array",
        "tickvals": [coordinates[index] for index in ticks],
        "ticktext": [bin_label(labels[index]).replace(" – ", " –<br>") for index in ticks],
        "tickangle": 0,
        "tickfont_size": 10,
        "title_standoff": 10,
        "automargin": False,
    }


def _duration_objective_id(run: AbstractRun) -> Optional[int]:
    """Find Optuna's precise elapsed-time objective."""
    objectives = run.get_objectives()
    return len(objectives) - 1 if objectives and objectives[-1].name == "Time" else None


def _pair_coverage(
    run: AbstractRun,
    x: str,
    y: str,
    n_bins: int,
    objective_id: Any = None,
    *,
    duration: bool = False,
) -> Tuple[go.Figure, str]:
    """Build the full-space grid figure and its description for density or best performance."""
    data = prepare_coverage(run)
    columns = [list(run.configspace).index(name) for name in (x, y)]
    active = np.isfinite(data.points[:, columns]).all(axis=1)
    indices = np.flatnonzero(active)
    cells, labels = [], []
    for column in columns:
        axis = data.axes[column]
        count = min(n_bins, axis.size or n_bins)
        if axis.size is not None:
            ranks = axis.ranks([data.values[index][axis.name] for index in indices])
            cells.append(np.minimum(count - 1, ranks * count // axis.size))
            cuts = [(cell * axis.size + count - 1) // count for cell in range(count + 1)]
            bounds = [axis.values_at(np.array([a, b - 1])) for a, b in zip(cuts[:-1], cuts[1:])]
            labels.append([str(a) if a == b else f"{a} – {b}" for a, b in bounds])
        else:
            cells.append(np.minimum(count - 1, (data.points[active, column] * count).astype(int)))
            edges = np.linspace(0, 1, count + 1)
            distribution = getattr(axis.hp._vector_dist, "rv", None)
            vectors = distribution.ppf(edges) if distribution is not None else edges
            values = axis.hp.to_value(vectors)
            labels.append([f"{a:.4g} – {b:.4g}" for a, b in zip(values[:-1], values[1:])])

    grid = np.zeros(tuple(len(axis_labels) for axis_labels in labels), dtype=int)
    np.add.at(grid, tuple(cells), 1)
    empty = int(np.count_nonzero(grid == 0))
    figure = go.Figure(
        go.Heatmap(
            x=list(range(grid.shape[0])),
            y=list(range(grid.shape[1])),
            z=np.digitize(grid.T, [1, 2, 4]),
            zmin=0,
            zmax=3,
            colorscale=[
                [0, "#e7d3b2"],
                [0.25, "#e7d3b2"],
                [0.25, "#bdd8cf"],
                [0.5, "#bdd8cf"],
                [0.5, "#7cae9f"],
                [0.75, "#7cae9f"],
                [0.75, "#47857a"],
                [1, "#47857a"],
            ],
            customdata=[
                [[labels[0][i], labels[1][j], int(grid[i, j])] for i in range(grid.shape[0])]
                for j in range(grid.shape[1])
            ],
            hovertemplate=(
                f"{x}: %{{customdata[0]}}<br>{y}: %{{customdata[1]}}<br>"
                "Trials per cell: %{customdata[2]}<extra></extra>"
            ),
            colorbar={
                **RIGHT_COLORBAR,
                "title": {"text": "Trials per cell", "side": "right", "font": {"size": 11}},
                "tickvals": [0, 1, 2, 3],
                "ticktext": ["0 · Empty", "1", "2–3", "4+"],
            },
            xgap=2,
            ygap=2,
        )
    )
    description = f"Empty cells: {empty / grid.size:.1%} ({empty} / {grid.size})"
    if objective_id is not None:
        objective = run.get_objective(objective_id)
        if objective is None:
            raise PreventUpdate
        trials = [trial for trial in run.history if trial.status == Status.SUCCESS]
        performance = np.full(grid.shape, np.nan)
        durations = np.full(grid.shape, np.nan) if duration else None
        time_id = _duration_objective_id(run) if duration else None
        minimize = objective.optimize == "lower"
        for index, cell in zip(indices, zip(*cells)):
            trial = trials[index]
            value = trial.costs[int(objective_id)]
            if value is None or not np.isfinite(value):
                continue
            previous = performance[cell]
            if not np.isfinite(previous) or (value < previous if minimize else value > previous):
                performance[cell] = value
                if durations is not None:
                    elapsed = extract_trial_duration(trial, time_id)
                    durations[cell] = np.nan if elapsed is None else elapsed
        trace = figure.data[0]
        trace.z = (durations if durations is not None else performance).T
        trace.zmin = trace.zmax = None
        trace.colorscale = COLOR_SCALE
        trace.reversescale = duration or minimize
        label = DURATION_LABEL if duration else objective_display_name(objective.name)
        value_label = DURATION_LABEL if duration else f"Best {label}"
        trace.colorbar = {
            **RIGHT_COLORBAR,
            "title": {"text": f"{label} · Best trial", "side": "right", "font": {"size": 11}},
            "nticks": 6,
        }
        trace.hoverongaps = False
        trace.hovertemplate = (
            f"{x}: %{{customdata[0]}}<br>{y}: %{{customdata[1]}}<br>"
            f"{value_label}: %{{z:.4g}}<br>"
            "Trials per cell: %{customdata[2]}<extra></extra>"
        )
        figure.add_trace(
            go.Heatmap(
                x=trace.x,
                y=trace.y,
                z=np.zeros(grid.T.shape),
                colorscale=[[0, "#e7d3b2"], [1, "#e7d3b2"]],
                showscale=False,
                hoverinfo="skip",
                xgap=2,
                ygap=2,
            )
        )
        figure.data = (figure.data[1], figure.data[0])
        description = ""
    style_analysis_panel(
        figure, height=COVERAGE_PANEL_HEIGHT, bottom=64, top=16, left=100, right=100
    )
    for name, axis_labels, update_axis in (
        (x, labels[0], figure.update_xaxes),
        (y, labels[1], figure.update_yaxes),
    ):
        update_axis(
            title_text=name,
            **_bin_axis_ticks(axis_labels, list(range(len(axis_labels)))),
            range=[-0.5, len(axis_labels) - 0.5],
        )
    return figure, description


def _interaction_placeholder(message: str) -> go.Figure:
    """Show instructions or a calculation error inside the interaction panel."""
    figure = go.Figure()
    style_analysis_panel(figure, height=TRIALS_PANEL_HEIGHT, bottom=55, top=16)
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    figure.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
    return figure


def _get_interaction_model(run: AbstractRun, objective: Objective) -> Tuple[fANOVA, Path]:
    """Use the same fitted forest for the importance matrix and the interaction surface."""
    names = [name for name, hp in run.configspace.items() if not isinstance(hp, Constant)]
    if len(names) != len(run.configspace):
        # Match Importances' constant removal without changing the shared run.
        run = copy(run)
        space = ConfigurationSpace()
        space.add([run.configspace[name] for name in names])
        space.add(run.configspace.conditions)
        space.add(run.configspace.forbidden_clauses)
        run.configspace = space
        run.configs = {
            config_id: {name: values[name] for name in names}
            for config_id, values in run.configs.items()
        }
    return get_cached_fanova(
        run, objective, run.get_highest_budget(), 10, config.CACHE_DIR / "interaction_models"
    )


def _interaction_importance_figure(
    run: AbstractRun, objective_id: Any, *, duration: bool = False
) -> go.Figure:
    """Use the Importance plugin's cached forest and heuristic pair screening."""
    objective = run.get_objective(objective_id)
    if objective is None:
        raise PreventUpdate
    names = [name for name, hp in run.configspace.items() if not isinstance(hp, Constant)]
    if len(names) < 2:
        return _interaction_placeholder("At least two non-constant features are required.")

    if duration:
        run = copy(run)
        run.history = [
            trial
            for trial in run.history
            if extract_trial_duration(trial, objective_id) is not None
        ]
        if len(run.history) < 2:
            return _interaction_placeholder("At least two valid trial durations are required.")
        if len({trial.costs[objective_id] for trial in run.history}) < 2:
            return _interaction_placeholder("Trial duration has no variation.")

    evaluator, model_path = _get_interaction_model(run, objective)
    rows = evaluator.screen_interactions(names, top_k=5)
    save_cached_fanova(evaluator, model_path)
    scores = {}
    statuses = {}
    for row in rows:
        first, second = row["members"]
        scores[first, second] = scores[second, first] = float(row["score"])
        statuses[first, second] = statuses[second, first] = row["status"]
    figure = go.Figure(
        go.Heatmap(
            x=names,
            y=names,
            z=[
                [scores.get((x, y)) if column > row else None for column, x in enumerate(names)]
                for row, y in enumerate(names)
            ],
            customdata=[[statuses.get((x, y)) for x in names] for y in names],
            opacity=0,
            showscale=False,
            hoverongaps=False,
            hovertemplate=(
                "%{x} × %{y}<br>Approx. importance: %{z:.2%}"
                "<br>Screening: %{customdata}<extra></extra>"
            ),
        )
    )
    style_analysis_panel(
        figure,
        height=TRIALS_PANEL_HEIGHT,
        bottom=65,
        top=55,
        left=min(180, max(110, max(map(len, names)) * 7)),
        right=20,
    )
    pairs = []
    maximum = max(scores.values(), default=0) or 1
    for row, first in enumerate(names):
        for column in range(row + 1, len(names)):
            second = names[column]
            score = scores.get((first, second))
            if score is None:
                continue
            pairs.append([first, second])
            x0, x1, y0, y1 = column - 0.48, column + 0.48, row - 0.46, row + 0.46
            radius = 0.08
            figure.add_shape(
                type="path",
                layer="below",
                xref="x",
                yref="y",
                fillcolor=sample_colorscale(INTERACTION_COLORS, [score / maximum])[0],
                line={"width": 0, "color": "#364152"},
                path=(
                    f"M {x0 + radius},{y0} L {x1 - radius},{y0} "
                    f"Q {x1},{y0} {x1},{y0 + radius} L {x1},{y1 - radius} "
                    f"Q {x1},{y1} {x1 - radius},{y1} L {x0 + radius},{y1} "
                    f"Q {x0},{y1} {x0},{y1 - radius} L {x0},{y0 + radius} "
                    f"Q {x0},{y0} {x0 + radius},{y0} Z"
                ),
            )
            figure.add_annotation(
                x=second,
                y=first,
                text=f"{score:.2%}",
                showarrow=False,
                font={"size": 12, "color": "#334155"},
                captureevents=False,
            )
    figure.update_layout(
        meta={"interaction_pairs": pairs}, plot_bgcolor="#fcfcfc", paper_bgcolor="#fcfcfc"
    )
    figure.update_xaxes(
        type="category",
        range=[-0.5, len(names) - 0.5],
        side="top",
        tickmode="array",
        tickvals=names,
        ticktext=[name if len(name) <= 16 else name[:13] + "…" for name in names],
        tickangle=0,
        tickfont_size=10,
        showgrid=False,
        showline=False,
        zeroline=False,
        automargin=False,
        ticks="",
    )
    figure.update_yaxes(
        type="category",
        range=[len(names) - 0.5, -0.5],
        tickmode="array",
        tickvals=names,
        ticktext=names,
        tickfont_size=10,
        showgrid=False,
        showline=False,
        zeroline=False,
        automargin=False,
        ticks="",
    )
    for index, color in enumerate(["#edf0f3", "#b6d9c1", "#76c783", "#edda50"]):
        figure.add_shape(
            type="rect",
            xref="paper",
            yref="paper",
            x0=0.4 + index * 0.05,
            x1=0.448 + index * 0.05,
            y0=-0.12,
            y1=-0.095,
            fillcolor=color,
            line={"width": 0},
        )
    for text, x, anchor in [("Low interaction", 0, "left"), ("High interaction", 1, "right")]:
        figure.add_annotation(
            text=text,
            x=x,
            y=-0.11,
            xref="paper",
            yref="paper",
            xanchor=anchor,
            showarrow=False,
            font={"size": 11, "color": "#888888"},
        )
    return figure


def _highlight_interaction_pair(figure: go.Figure, first: str, second: str) -> None:
    """Outline the selected pair while retaining the fitted screening result."""
    for index, pair in enumerate((figure.layout.meta or {}).get("interaction_pairs", [])):
        figure.layout.shapes[index].line.width = 2 if set(pair) == {first, second} else 0


def _observed_categories(groups: pd.Series) -> List[Any]:
    """Trim unused edge groups while retaining gaps inside the observed range."""
    categories = list(groups.cat.categories)
    used_categories = set(groups.dropna())
    used_indices = [
        index for index, category in enumerate(categories) if category in used_categories
    ]
    if not used_indices:
        return []
    return categories[min(used_indices) : max(used_indices) + 1]


def _group_coordinate(group: Any, hyperparameter: Hyperparameter) -> Any:
    """Return an axis coordinate for an empirical group."""
    if isinstance(group, pd.Interval):
        if getattr(hyperparameter, "log", False):
            # ``pd.cut(..., include_lowest=True)`` moves the displayed left edge
            # slightly below the configured lower bound. For small positive log
            # ranges that edge can become negative. Zero is not a valid Plotly
            # coordinate on a logarithmic contour axis, so clip the display-only
            # interval back to the actual hyperparameter domain.
            lower = max(float(group.left), float(hyperparameter.lower))
            upper = min(float(group.right), float(hyperparameter.upper))
            return float(np.sqrt(lower * upper))
        return float(group.mid)
    if isinstance(hyperparameter, (FloatHyperparameter, IntegerHyperparameter)):
        return float(group)
    return str(group)


def _axis_descriptor(group: Any, hyperparameter: Hyperparameter) -> Dict[str, Any]:
    """Return serializable display geometry for one empirical axis group."""
    descriptor = {"label": str(group), "coordinate": _group_coordinate(group, hyperparameter)}
    if isinstance(group, pd.Interval):
        descriptor.update(
            kind="interval",
            lower=max(float(group.left), float(hyperparameter.lower)),
            upper=min(float(group.right), float(hyperparameter.upper)),
        )
    return descriptor


def _supports_contour(hyperparameter: Hyperparameter) -> bool:
    """Return whether an axis has meaningful numeric interpolation geometry."""
    return isinstance(hyperparameter, (FloatHyperparameter, IntegerHyperparameter))


def _contour_coordinates(
    axes: List[Dict[str, Any]],
    hyperparameter: Hyperparameter,
) -> List[float]:
    """Return valid numeric coordinates, including for caches created before the log fix."""
    coordinates = [float(axis["coordinate"]) for axis in axes]
    if getattr(hyperparameter, "log", False):
        lower = float(hyperparameter.lower)
        coordinates = [max(coordinate, lower) for coordinate in coordinates]
    return coordinates


def _pad_contour_axis(
    coordinates: List[float],
    axes: List[Dict[str, Any]],
    matrix: List[List[Any]],
    customdata: List[List[Any]],
    horizontal: bool,
) -> Tuple[List[float], List[List[Any]], List[List[Any]]]:
    """Extend interval-bin contour values from their centers to their outer edges."""
    if not axes or not all(axis.get("kind") == "interval" for axis in axes):
        return coordinates, matrix, customdata

    padded_coordinates = [float(axes[0]["lower"]), *coordinates, float(axes[-1]["upper"])]
    if horizontal:
        padded_matrix = [[row[0], *row, row[-1]] for row in matrix]
        padded_customdata = [[row[0], *row, row[-1]] for row in customdata]
    else:
        padded_matrix = [list(matrix[0]), *matrix, list(matrix[-1])]
        padded_customdata = [list(customdata[0]), *customdata, list(customdata[-1])]
    return padded_coordinates, padded_matrix, padded_customdata


def _summarize_pair(
    trials: pd.DataFrame,
    hyperparameter_1: Hyperparameter,
    hyperparameter_2: Hyperparameter,
    optimize: str,
    elite_proportion: float,
    n_bins: int = N_BINS,
) -> Tuple[pd.DataFrame, List[Any], List[Any], float, int, List[Dict[str, Any]]]:
    """Calculate direction-aware trial and joint-bin statistics."""
    trials, elite_threshold, elite_count = _add_trial_statistics(
        trials,
        optimize,
        elite_proportion,
    )
    groups_1 = _group_parameter_values(
        trials["hyperparameter_1"],
        hyperparameter_1,
        n_bins=n_bins,
        discrete_numeric=True,
    )
    groups_2 = _group_parameter_values(
        trials["hyperparameter_2"],
        hyperparameter_2,
        n_bins=n_bins,
        discrete_numeric=True,
    )
    categories_1 = _observed_categories(groups_1)
    categories_2 = _observed_categories(groups_2)
    grouped_trials = trials.assign(_group_1=groups_1, _group_2=groups_2)

    rows = []
    grouped = grouped_trials.groupby(
        ["_group_1", "_group_2"],
        observed=True,
        sort=True,
    )
    for (group_1, group_2), cell_trials in grouped:
        cell_elite_count = int(cell_trials["is_elite"].sum())
        elite_ranks = cell_trials["elite_rank"].dropna()
        rows.append(
            {
                "group_1": str(group_1),
                "group_2": str(group_2),
                "n": int(len(cell_trials)),
                "elite": cell_elite_count,
                "elite_rate_pct": float(100 * cell_elite_count / len(cell_trials)),
                "elite_enrichment": float(cell_elite_count / len(cell_trials) / elite_proportion),
                "elite_median_rank": (
                    float(elite_ranks.median()) if not elite_ranks.empty else None
                ),
                "objective_median": float(cell_trials["objective"].median()),
            }
        )

    return trials, categories_1, categories_2, elite_threshold, elite_count, rows


def _cell_matrix(
    cells: pd.DataFrame,
    x_labels: List[str],
    y_labels: List[str],
    value: str,
) -> List[List[Any]]:
    """Build a rectangular matrix without filling unobserved joint bins."""
    lookup = {(row["group_1"], row["group_2"]): row[value] for _, row in cells.iterrows()}
    return [[lookup.get((x_label, y_label)) for x_label in x_labels] for y_label in y_labels]


def _style_two_dimensional_panel(figure: go.Figure) -> None:
    """Apply the same compact in-card figure styling to every 2-D panel."""
    style_analysis_panel(
        figure,
        height=PANEL_HEIGHT,
        bottom=PANEL_BOTTOM_MARGIN,
        show_legend=False,
        top=16,
    )


def _interaction_axis(
    hp: Hyperparameter, n_bins: int
) -> Tuple[List[Any], np.ndarray, Dict[str, Any]]:
    """Sample active values in ConfigSpace's native model encoding."""
    axis = CoverageAxis(hp)
    if axis.choices:
        labels = [str(value) for value in axis.choices]
        return labels, np.arange(len(labels), dtype=float), {"type": "category"}

    size = axis.size
    if size is None:
        encoded = np.linspace(hp.lower_vectorized, hp.upper_vectorized, n_bins)
        values = hp.to_value(encoded).tolist()
    else:
        ranks = np.linspace(0, size - 1, min(n_bins, size), dtype=int)
        values = axis.values_at(ranks)
        encoded = hp.to_vector(np.asarray(values))

    log_axis = getattr(hp, "log", False)
    layout: Dict[str, Any] = {"type": "log" if log_axis else "linear"}
    if size is None:
        bounds = [values[0], values[-1]]
        layout["range"] = np.log10(bounds).tolist() if log_axis else bounds
    return values, encoded, layout


def _interaction_surface_figure(
    run: AbstractRun, objective: Objective, x: str, y: str, n_bins: int
) -> go.Figure:
    """Plot the signed deviation from an additive response in objective units."""
    if any(isinstance(run.configspace[name], Constant) for name in (x, y)):
        return _interaction_placeholder("Select two non-constant features.")
    assert objective.upper is not None and objective.lower is not None
    span = objective.upper - objective.lower
    if not np.isfinite(span) or span <= 0:
        return _interaction_placeholder("The objective has no finite range.")

    evaluator, path = _get_interaction_model(run, objective)
    x_values, x_encoded, x_layout = _interaction_axis(run.configspace[x], n_bins)
    y_values, y_encoded, y_layout = _interaction_axis(run.configspace[y], n_bins)
    residuals = evaluator.get_pair_interaction_surface(x, y, x_encoded, y_encoded)
    if not path.is_file():
        save_cached_fanova(evaluator, path)
    if not np.isfinite(residuals).any():
        return _interaction_placeholder("No finite interaction predictions for this pair.")
    residuals[np.abs(residuals) < 1e-12] = 0
    # fANOVA fits normalized cost, so a lower residual is better in either objective direction.
    improvement = -span * residuals
    maximum = float(np.nanmax(np.abs(improvement)))
    limit = maximum or 1
    label = objective_display_name(objective.name)
    figure = go.Figure(
        go.Heatmap(
            x=x_values,
            y=y_values,
            z=improvement.tolist(),
            zmin=-limit,
            zmax=limit,
            colorscale=[[0, "#b32c37"], [0.5, "#f3f4f6"], [1, "#237a49"]],
            hoverongaps=False,
            hovertemplate=(
                f"{x}: %{{x}}<br>{y}: %{{y}}<br>"
                f"Improvement over additive prediction ({label}): %{{z:+.4g}}<extra></extra>"
            ),
            colorbar={
                **RIGHT_COLORBAR,
                "title": {"text": f"Δ {label}", "side": "right", "font": {"size": 11}},
                "tickvals": [-limit, 0, limit] if maximum else [0],
                "tickformat": ".3g",
            },
        )
    )
    _style_two_dimensional_panel(figure)
    figure.update_xaxes(title_text=x, **x_layout)
    figure.update_yaxes(title_text=y, **y_layout)
    figure.add_annotation(
        text="Worse (red) · Additive (0) · Better (green)",
        x=0.5,
        y=-0.21,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"size": 11, "color": "#64748b"},
    )
    return figure


def _observed_trials_figure(
    trials: pd.DataFrame,
    hyperparameter_1: Hyperparameter,
    hyperparameter_2: Hyperparameter,
    hyperparameter_name_1: str,
    hyperparameter_name_2: str,
    objective_name: str,
    optimize: str,
    color_mode: str = "continuous",
) -> go.Figure:
    """Build the unbinned trial scatter in the selected color mode."""
    discrete = color_mode == "discrete"
    color_by_rank = color_mode == "rank"
    colorbar = RIGHT_COLORBAR.copy()
    marker = {"size": 6, "opacity": 1, "showscale": True, "colorbar": colorbar}
    if discrete:
        labels, upper_bounds = zip(*TRIAL_RANK_GROUPS)
        colors = sample_colorscale(COLOR_SCALE, [0.0, 0.35, 0.66, 1.0])
        group_count = len(labels)
        colorbar.update(tickmode="array", tickvals=list(range(group_count)), ticktext=labels)
        marker.update(
            color=np.searchsorted(upper_bounds, trials["rank_quantile"], side="left"),
            cmin=-0.5,
            cmax=group_count - 0.5,
            colorscale=[
                (boundary / group_count, color)
                for index, color in enumerate(colors)
                for boundary in (index, index + 1)
            ],
        )
    else:
        colorbar_title = "Trial rank" if color_by_rank else objective_name
        colorbar.update(
            title={"text": colorbar_title, "side": "right", "font": {"size": 11}},
            nticks=6,
        )
        marker.update(
            color=trials["objective_rank"] if color_by_rank else trials["objective"],
            colorscale=COLOR_SCALE,
            reversescale=color_by_rank or optimize == "lower",
        )

    figure = go.Figure(
        go.Scattergl(
            x=trials["hyperparameter_1"],
            y=trials["hyperparameter_2"],
            mode="markers",
            marker=marker,
            customdata=trials[["objective", "trial_number", "objective_rank", "rank_quantile"]],
            hovertemplate=(
                f"{hyperparameter_name_1}: %{{x}}<br>"
                f"{hyperparameter_name_2}: %{{y}}<br>"
                f"{objective_name}: %{{customdata[0]}}<br>"
                "Trial: %{customdata[1]}<br>Global rank: %{customdata[2]:.0f}<br>"
                "Rank quantile: %{customdata[3]:.3f}<extra></extra>"
            ),
            showlegend=False,
        )
    )
    _style_two_dimensional_panel(figure)
    figure.update_layout(height=TRIALS_PANEL_HEIGHT, margin={"b": 48, "r": 100})
    figure.update_xaxes(
        title_text=hyperparameter_name_1,
        type="log" if getattr(hyperparameter_1, "log", False) else None,
        showgrid=False,
    )
    figure.update_yaxes(
        title_text=hyperparameter_name_2,
        type="log" if getattr(hyperparameter_2, "log", False) else None,
        showgrid=False,
    )
    return figure


def _format_enrichment(value: float) -> str:
    """Format an enrichment value compactly while making a true zero unambiguous."""
    if np.isclose(value, 0.0):
        return "0×"
    return f"{value:.2f}×"


def _elite_enrichment_figure(
    cells: pd.DataFrame,
    x_labels: List[str],
    y_labels: List[str],
    hyperparameter_name_1: str,
    hyperparameter_name_2: str,
    elite_threshold: float,
    elite_proportion: float,
    threshold_unit: str = "",
) -> go.Figure:
    """Build the joint-bin elite-enrichment heatmap using the existing bins."""
    colorbar = {
        **RIGHT_COLORBAR,
        "title": {"text": "Elite enrichment", "side": "right", "font": {"size": 11}},
        "nticks": 6,
        "ticksuffix": "×",
    }
    show_cell_text = len(x_labels) <= MAX_ANNOTATED_X_BINS and len(y_labels) <= MAX_ANNOTATED_Y_BINS
    observed_enrichments = [
        float(cell["elite_rate_pct"]) / 100 / elite_proportion
        for _, cell in cells.iterrows()
        if int(cell["n"]) > 0
    ]
    max_enrichment = max(observed_enrichments, default=1.0)
    color_upper_bound = max(1.0, max_enrichment)
    enrichments: List[List[Any]] = []
    elite_customdata: List[List[List[Any]]] = []
    annotations: List[Dict[str, Any]] = []
    cell_lookup = {(row["group_1"], row["group_2"]): row for _, row in cells.iterrows()}
    for y_index, y_label in enumerate(y_labels):
        enrichment_row: List[Any] = []
        customdata_row: List[List[Any]] = []
        for x_index, x_label in enumerate(x_labels):
            cell = cell_lookup.get((x_label, y_label))
            if cell is None or int(cell["n"]) == 0:
                enrichment_row.append(None)
                customdata_row.append(
                    [x_label, y_label, None, None, 0, elite_proportion * 100, "n/a"]
                )
                if show_cell_text:
                    annotations.extend(
                        [
                            {
                                "x": x_index,
                                "y": y_index,
                                "text": "No data",
                                "showarrow": False,
                                "yshift": 6,
                                "font": {"size": 11, "color": "#64748b", "weight": 600},
                            },
                            {
                                "x": x_index,
                                "y": y_index,
                                "text": "n = 0",
                                "showarrow": False,
                                "yshift": -8,
                                "font": {"size": 9, "color": "#64748b"},
                            },
                        ]
                    )
                continue

            elite_rate_pct = float(cell["elite_rate_pct"])
            enrichment = elite_rate_pct / 100 / elite_proportion
            text_color = "#f8fafc" if enrichment / color_upper_bound < 0.62 else "#172033"
            enrichment_row.append(enrichment)
            customdata_row.append(
                [
                    x_label,
                    y_label,
                    elite_rate_pct,
                    int(cell["elite"]),
                    int(cell["n"]),
                    elite_proportion * 100,
                    (
                        f"{cell['elite_median_rank']:.2f}"
                        if pd.notna(cell["elite_median_rank"])
                        else "n/a"
                    ),
                ]
            )
            if show_cell_text:
                annotations.extend(
                    [
                        {
                            "x": x_index,
                            "y": y_index,
                            "text": _format_enrichment(enrichment),
                            "showarrow": False,
                            "yshift": 6,
                            "font": {"size": 13, "color": text_color, "weight": 600},
                        },
                        {
                            "x": x_index,
                            "y": y_index,
                            "text": f"n = {int(cell['n'])}",
                            "showarrow": False,
                            "yshift": -8,
                            "font": {"size": 9, "color": text_color},
                        },
                    ]
                )
        enrichments.append(enrichment_row)
        elite_customdata.append(customdata_row)

    figure = go.Figure(
        go.Heatmap(
            x=x_labels,
            y=y_labels,
            z=enrichments,
            colorscale=COLOR_SCALE,
            zmin=0,
            zmax=color_upper_bound,
            customdata=elite_customdata,
            hoverongaps=False,
            hovertemplate=(
                f"{hyperparameter_name_1}: %{{customdata[0]}}<br>"
                f"{hyperparameter_name_2}: %{{customdata[1]}}<br>"
                "Elite enrichment: %{z:.2f}×<br>"
                "Elite rate: %{customdata[2]:.1f}%<br>"
                "Elite trials: %{customdata[3]}<br>"
                "Trials in bin: %{customdata[4]}<br>"
                "Expected elite rate: %{customdata[5]:.1f}%<br>"
                "Median elite rank: %{customdata[6]}<br>"
                f"Elite threshold: {elite_threshold:.6g}{threshold_unit}<extra></extra>"
            ),
            showscale=True,
            colorbar=colorbar,
            xgap=2,
            ygap=2,
        )
    )
    style_analysis_panel(
        figure,
        height=PANEL_HEIGHT,
        bottom=PANEL_BOTTOM_MARGIN,
        show_legend=False,
        top=16,
        left=100,
        right=20,
    )
    figure.update_layout(annotations=annotations, plot_bgcolor="#eef1f5")
    figure.update_xaxes(
        title_text=hyperparameter_name_1,
        type="category",
        **_bin_axis_ticks(x_labels, x_labels),
        categoryorder="array",
        categoryarray=x_labels,
        domain=[0, 1],
    )
    figure.update_yaxes(
        title_text=hyperparameter_name_2,
        type="category",
        **_bin_axis_ticks(y_labels, y_labels),
        categoryorder="array",
        categoryarray=y_labels,
    )
    return figure


def _objective_median_figure(
    cells: pd.DataFrame,
    axes_1: List[Dict[str, Any]],
    axes_2: List[Dict[str, Any]],
    hyperparameter_1: Hyperparameter,
    hyperparameter_2: Hyperparameter,
    hyperparameter_name_1: str,
    hyperparameter_name_2: str,
    objective_name: str,
    optimize: str,
) -> go.Figure:
    """Build the empirical median contour, retaining the categorical heatmap fallback."""
    x_labels = [axis["label"] for axis in axes_1]
    y_labels = [axis["label"] for axis in axes_2]
    objective_medians = _cell_matrix(cells, x_labels, y_labels, "objective_median")
    objective_counts = _cell_matrix(cells, x_labels, y_labels, "n")
    objective_customdata = [
        [
            [x_label, y_label, objective_counts[y_index][x_index]]
            for x_index, x_label in enumerate(x_labels)
        ]
        for y_index, y_label in enumerate(y_labels)
    ]
    trace_arguments = {
        "z": objective_medians,
        "colorscale": COLOR_SCALE,
        "reversescale": optimize == "lower",
        "colorbar": {
            **RIGHT_COLORBAR,
            "title": {"text": objective_name, "side": "right", "font": {"size": 11}},
            "nticks": 6,
        },
        "customdata": objective_customdata,
        "hovertemplate": (
            f"{hyperparameter_name_1} bin: %{{customdata[0]}}<br>"
            f"{hyperparameter_name_2} bin: %{{customdata[1]}}<br>"
            f"Median {objective_name}: %{{z}}<br>"
            "Trials: %{customdata[2]}<extra></extra>"
        ),
    }
    use_contour = (
        _supports_contour(hyperparameter_1)
        and _supports_contour(hyperparameter_2)
        and len(x_labels) > 1
        and len(y_labels) > 1
    )
    figure = go.Figure()
    if use_contour:
        x_coordinates = _contour_coordinates(axes_1, hyperparameter_1)
        y_coordinates = _contour_coordinates(axes_2, hyperparameter_2)
        x_tick_coordinates = list(x_coordinates)
        y_tick_coordinates = list(y_coordinates)
        x_coordinates, contour_medians, contour_customdata = _pad_contour_axis(
            x_coordinates,
            axes_1,
            objective_medians,
            objective_customdata,
            horizontal=True,
        )
        y_coordinates, contour_medians, contour_customdata = _pad_contour_axis(
            y_coordinates,
            axes_2,
            contour_medians,
            contour_customdata,
            horizontal=False,
        )
        figure.add_trace(
            go.Contour(
                x=x_coordinates,
                y=y_coordinates,
                connectgaps=False,
                z=contour_medians,
                customdata=contour_customdata,
                **{
                    key: value
                    for key, value in trace_arguments.items()
                    if key not in ("z", "customdata")
                },
            )
        )
        figure.update_xaxes(
            type="log" if getattr(hyperparameter_1, "log", False) else "linear",
        )
        figure.update_yaxes(
            type="log" if getattr(hyperparameter_2, "log", False) else "linear",
        )
    else:
        figure.add_trace(
            go.Heatmap(
                x=x_labels,
                y=y_labels,
                hoverongaps=False,
                **trace_arguments,
            )
        )
        figure.update_xaxes(
            type="category",
            categoryorder="array",
            categoryarray=x_labels,
        )
        figure.update_yaxes(
            type="category",
            categoryorder="array",
            categoryarray=y_labels,
        )

    style_analysis_panel(
        figure, height=PANEL_HEIGHT, bottom=PANEL_BOTTOM_MARGIN, top=16, left=100, right=20
    )
    figure.update_xaxes(
        title_text=hyperparameter_name_1,
        **_bin_axis_ticks(x_labels, x_tick_coordinates if use_contour else x_labels),
    )
    figure.update_yaxes(
        title_text=hyperparameter_name_2,
        **_bin_axis_ticks(y_labels, y_tick_coordinates if use_contour else y_labels),
    )
    return figure


class TwoDimensionalAnalysis(DynamicPlugin):
    """Visualize empirical two-hyperparameter behavior for an Optuna study."""

    id = "two_dimensional_analysis"
    name = "2-D Analyses"
    icon = "fas fa-th"
    activate_run_selection = True
    main_objective_input = "objective_id"
    output_view_inputs = (("trial_color_mode", TRIAL_COLOR_MODE_ID, "value"),)
    input_update_inputs = (
        ("interaction_cell", INTERACTION_GRAPH_ID, "clickData"),
        ("cost_interaction_cell", f"{COST_PREFIX}{INTERACTION_GRAPH_ID}", "clickData"),
    )

    def _dict_as_key(self, data: Dict[str, Any], remove_filters: bool = False) -> str:
        """Version cached outputs for interval-aware contour geometry."""
        key = super()._dict_as_key(data, remove_filters=remove_filters)
        return f"{key}-v{CACHE_SCHEMA_VERSION}"

    @staticmethod
    def check_run_compatibility(run: AbstractRun) -> bool:
        """Accept suitable Optuna studies and Optuna-only groups."""
        return _is_optuna_run_or_group(run) and not run.empty() and len(run.configspace) >= 2

    @staticmethod
    def get_input_layout(register: Callable) -> List[Component]:
        """Show both features, their shared bin count, and the elite fraction."""
        axis_controls = []
        for index, axis in enumerate(("X", "Y"), start=1):
            feature_id = register(f"hyperparameter_name_{index}", ["value", "options"])
            axis_controls.append(
                analysis_toolbar_item(
                    html.Label(f"Hyperparameter {axis}", htmlFor=feature_id),
                    dbc.Select(id=feature_id, placeholder="Select hyperparameter ..."),
                    width="14rem",
                )
            )
        bin_id = register(BIN_COUNT_INPUT, "value", type=int)
        elite_id = register("elite_proportion", "value", type=float)
        return [
            html.Div(
                [
                    *axis_controls,
                    dbc.InputGroup(
                        [
                            dbc.InputGroupText(html.Label("Bins", htmlFor=bin_id)),
                            html.Button(
                                "−",
                                id=f"{bin_id}-decrement",
                                type="button",
                                className="btn btn-outline-secondary",
                                **{"aria-label": "Decrease bins for both axes"},
                            ),
                            dbc.Input(
                                id=bin_id,
                                type="number",
                                debounce=True,
                                min=MIN_BINS,
                                max=MAX_BINS,
                                step=1,
                                value=N_BINS,
                                className="two-dimensional-bin-input text-center px-1",
                            ),
                            html.Button(
                                "+",
                                id=f"{bin_id}-increment",
                                type="button",
                                className="btn btn-outline-secondary",
                                **{"aria-label": "Increase bins for both axes"},
                            ),
                        ],
                        size="sm",
                        className="flex-nowrap",
                        style={"width": "9rem"},
                    ),
                    analysis_toolbar_item(
                        html.Label("Elite", htmlFor=elite_id),
                        dbc.Input(
                            id=elite_id,
                            type="number",
                            min=0.01,
                            max=0.99,
                            step=0.01,
                        ),
                        width="9rem",
                        help_text=(
                            "Fraction of the best trials considered elite. For example, "
                            "0.10 selects the best 10%."
                        ),
                    ),
                ],
                className="analysis-toolbar d-flex flex-wrap align-items-center gap-2",
            )
        ]

    @staticmethod
    def get_filter_layout(register: Callable) -> List[Any]:
        """Return no additional display filters."""
        return []

    @interactive
    def register_callbacks(self) -> None:
        """Register callbacks for coverage, interaction screening, and binning."""
        super().register_callbacks()
        from lighthouse import app, run_handler

        bin_id = self.get_internal_input_id(BIN_COUNT_INPUT)
        objective_input = Input(self.get_internal_input_id("objective_id"), "value")
        pair_inputs = [
            Input("global-run-selector", "value"),
            Input(self.get_internal_input_id("hyperparameter_name_1"), "value"),
            Input(self.get_internal_input_id("hyperparameter_name_2"), "value"),
        ]
        bin_input = Input(bin_id, "value")

        @app.callback(  # type: ignore
            [
                Output(COVERAGE_PANEL_ID, "children"),
                Output(f"{COVERAGE_PANEL_ID}-summary", "children"),
            ],
            [*pair_inputs, bin_input],
        )
        def render_pair_coverage(run_id: str, x: str, y: str, n_bins: Any) -> Any:
            if not run_id or not x or not y or x == y or n_bins is None:
                return [], ""
            if not MIN_BINS <= n_bins <= MAX_BINS:
                return [], ""
            run = run_handler.get_run(run_id)
            if x not in run.configspace or y not in run.configspace:
                return [], ""
            graph = analysis_graph(
                f"{COVERAGE_PANEL_ID}-graph", COVERAGE_PANEL_HEIGHT, config.FIGURE_DOWNLOAD_SCALE
            )
            graph.figure, description = _pair_coverage(run, x, y, int(n_bins))
            return graph, f" · {description}"

        @app.callback(  # type: ignore
            [Output(PAIR_VIEW_GRAPH_ID, "figure"), Output(f"{PAIR_VIEW_ID}-title", "children")],
            [
                *pair_inputs,
                bin_input,
                objective_input,
                Input(self.get_internal_input_id("elite_proportion"), "value"),
                Input(PAIR_VIEW_ID, "value"),
            ],
        )
        def render_pair_view(
            run_id: str, x: str, y: str, n_bins: Any, objective_id: Any, elite: Any, view: str
        ) -> Tuple[Any, str]:
            title = {
                "elite": "Elite enrichment (1x = Baseline)",
                "median": "Empirical objective median contour",
                "interaction": INTERACTION_SURFACE_TITLE,
            }.get(view, BEST_TRIAL_TITLE)
            if not run_id or not x or not y or x == y or objective_id is None:
                return {}, title
            if n_bins is None or not MIN_BINS <= n_bins <= MAX_BINS:
                return {}, title
            run = run_handler.get_run(run_id)
            if x not in run.configspace or y not in run.configspace:
                return {}, title
            if view == "interaction":
                objective = run.get_objective(objective_id)
                if objective is None:
                    return {}, title
                try:
                    return _interaction_surface_figure(run, objective, x, y, int(n_bins)), title
                except (RuntimeError, ValueError) as error:
                    figure = _interaction_placeholder(
                        f"Interaction surface unavailable:<br>{error}"
                    )
                    return figure, title
            if view not in ("elite", "median"):
                figure, _ = _pair_coverage(run, x, y, int(n_bins), objective_id)
                return figure, title
            if not 0.01 <= (elite or 0) <= 0.99:
                return {}, title
            objective = run.get_objective(objective_id)
            if objective is None:
                return {}, title
            inputs = {
                "objective_id": objective_id,
                "hyperparameter_name_1": x,
                "hyperparameter_name_2": y,
                "elite_proportion": elite,
                BIN_COUNT_INPUT: n_bins,
            }
            outputs = self._pair_analysis_data(run, inputs, objective_id, objective.optimize)
            if not outputs:
                return {}, title
            figure = self._pair_analysis_figure(
                run,
                inputs,
                outputs,
                objective_display_name(objective.name),
                objective.optimize,
                view,
            )
            return figure, title

        @app.callback(  # type: ignore
            [
                Output(COST_GRAPH_ID, "figure"),
                Output(f"{COST_GRAPH_ID}-title", "children"),
            ],
            [
                *pair_inputs,
                bin_input,
                objective_input,
                Input(self.get_internal_input_id("elite_proportion"), "value"),
                Input(COST_VIEW_ID, "value"),
            ],
        )
        def render_duration_view(
            run_id: str, x: str, y: str, n_bins: Any, objective_id: Any, elite: Any, view: str
        ) -> Tuple[Any, str]:
            title = {
                "performance": BEST_TRIAL_DURATION_TITLE,
                "elite": "Elite enrichment (1x = Baseline)",
                "median": "Empirical duration median contour",
            }.get(view, "Observed trials")
            if not run_id or not x or not y or x == y or not MIN_BINS <= (n_bins or 0) <= MAX_BINS:
                return {}, title
            if view == "performance" and objective_id is None:
                return {}, title
            if view != "performance" and not 0.01 <= (elite or 0) <= 0.99:
                return {}, title
            run = run_handler.get_run(run_id)
            if x not in run.configspace or y not in run.configspace:
                return {}, title
            time_id = _duration_objective_id(run)
            no_durations = "No valid trial durations for this pair."
            if time_id is None:
                return _interaction_placeholder(no_durations), title
            if view == "performance":
                figure, _ = _pair_coverage(run, x, y, int(n_bins), objective_id, duration=True)
                if np.isfinite(figure.data[1].z).any():
                    return figure, title
                return _interaction_placeholder(no_durations), title

            inputs = {
                "objective_id": time_id,
                "hyperparameter_name_1": x,
                "hyperparameter_name_2": y,
                BIN_COUNT_INPUT: n_bins,
                "elite_proportion": elite,
                "trial_color_mode": view if view in TRIAL_COLOR_MODES.values() else "continuous",
            }
            outputs = self._pair_analysis_data(run, inputs, time_id, "lower")
            if not outputs:
                return _interaction_placeholder(no_durations), title
            panel = view if view in ("elite", "median") else "trials"
            figure = self._pair_analysis_figure(
                run, inputs, outputs, DURATION_LABEL, "lower", panel
            )
            return figure, title

        # Give the empirical views time to respond before starting CPU-heavy fANOVA screening.
        app.clientside_callback(  # type: ignore
            """function(_trials, _cells, _coverage, _cost, runId, x, y, objectiveId, previous) {
                if (runId == null || x == null || y == null || x === y || objectiveId == null) {
                    return window.dash_clientside.no_update;
                }
                const selection = [runId, x, y, objectiveId];
                return JSON.stringify(selection) === JSON.stringify(previous)
                    ? window.dash_clientside.no_update
                    : selection;
            }""",
            Output(INTERACTION_SELECTION_ID, "data"),
            [
                Input(self.get_internal_output_id("trials_graph"), "figure"),
                Input(PAIR_VIEW_GRAPH_ID, "figure"),
                Input(COVERAGE_PANEL_ID, "children"),
                Input(COST_GRAPH_ID, "figure"),
            ],
            [
                *(State(item.component_id, item.component_property) for item in pair_inputs),
                State(objective_input.component_id, objective_input.component_property),
                State(INTERACTION_SELECTION_ID, "data"),
            ],
        )

        @app.callback(  # type: ignore
            Output(INTERACTION_GRAPH_ID, "figure"),
            Input(INTERACTION_SELECTION_ID, "data"),
            State(INTERACTION_GRAPH_ID, "figure"),
        )
        def calculate_interactions(
            selection: Optional[List[Any]],
            current_figure: Any,
        ) -> Any:
            if selection is None:
                raise PreventUpdate
            run_id, first, second, objective_id = selection
            return render_interactions(run_id, objective_id, first, second, current_figure)

        cost_graph_id = f"{COST_PREFIX}{INTERACTION_GRAPH_ID}"

        @app.callback(  # type: ignore
            Output(cost_graph_id, "figure"),
            Input(INTERACTION_SELECTION_ID, "data"),
            State(cost_graph_id, "figure"),
        )
        def calculate_cost_interactions(selection: Optional[List[Any]], current_figure: Any) -> Any:
            if selection is None:
                raise PreventUpdate
            run_id, first, second, _ = selection
            return render_interactions(run_id, None, first, second, current_figure, duration=True)

        def render_interactions(
            run_id: str,
            objective_id: Any,
            first: str,
            second: str,
            current_figure: Any,
            *,
            duration: bool = False,
        ) -> Any:
            if not run_id or (objective_id is None and not duration):
                return _interaction_placeholder("Select a study to screen feature pairs.")
            context = [run_id, objective_id]
            metadata = (current_figure or {}).get("layout", {}).get("meta") or {}
            if metadata.get("interaction_context") == context:
                figure = go.Figure(current_figure)
            else:
                try:
                    run = run_handler.get_run(run_id)
                    if duration:
                        time_id = _duration_objective_id(run)
                        if time_id is None:
                            return _interaction_placeholder("No valid trial durations are available.")
                        figure = _interaction_importance_figure(run, time_id, duration=True)
                    else:
                        figure = _interaction_importance_figure(run, objective_id)
                except (RuntimeError, ValueError) as error:
                    figure = _interaction_placeholder(f"Interaction screening unavailable:<br>{error}")
                figure.update_layout(
                    meta={
                        **(figure.layout.meta or {}),
                        "interaction_context": context,
                    }
                )
            _highlight_interaction_pair(figure, first, second)
            return figure

        app.clientside_callback(  # type: ignore
            """function(decrease, increase, value, minimum, maximum) {
                const id = dash_clientside.callback_context.triggered_id;
                if (!id) return dash_clientside.no_update;
                const step = id.endsWith("-increment") ? 1 : -1;
                const current = Number.isFinite(value) ? value : minimum;
                return Math.max(minimum, Math.min(maximum, current + step));
            }""",
            Output(bin_id, "value"),
            [
                Input(f"{bin_id}-decrement", "n_clicks"),
                Input(f"{bin_id}-increment", "n_clicks"),
            ],
            [State(bin_id, "value"), State(bin_id, "min"), State(bin_id, "max")],
            prevent_initial_call=True,
        )

    def _register_output_callbacks(self) -> None:
        """Render the observed trials through the shared processing cache."""

        def render_trials(
            inputs: Dict[str, Any],
            raw_outputs: Dict[str, Any],
            runs: List[AbstractRun],
            view_inputs: Dict[str, Any],
        ) -> go.Figure:
            run = runs[0]
            cleaned = {**self._clean_inputs(inputs), **view_inputs}
            outputs = raw_outputs[run.id]
            if config.SAVE_IMAGES:
                return self.load_outputs(run, cleaned, outputs)[0]
            objective = run.get_objective(cleaned["objective_id"])
            if objective is None:
                raise PreventUpdate
            return self._pair_analysis_figure(
                run,
                cleaned,
                outputs,
                objective_display_name(objective.name),
                objective.optimize,
                "trials",
            )

        self._register_cached_output_callback(("trials_graph",), render=render_trials)

    def load_input_updates(self, events: Dict[str, Any]) -> Dict[str, Any]:
        """Apply heatmap pair selection."""
        click = events.get("interaction_cell") or events.get("cost_interaction_cell") or {}
        points = click.get("points") or []
        if not points:
            return {}
        first, second = points[0].get("x"), points[0].get("y")
        if not isinstance(first, str) or not isinstance(second, str) or first == second:
            return {}
        return {
            "hyperparameter_name_1": {"value": first},
            "hyperparameter_name_2": {"value": second},
        }

    def load_inputs(self) -> Dict[str, Dict[str, Any]]:
        """Return defaults before an Optuna study is selected."""
        return {
            "objective_id": {"options": [], "value": None},
            "hyperparameter_name_1": {"options": [], "value": None},
            "hyperparameter_name_2": {"options": [], "value": None},
            "elite_proportion": {"value": ELITE_PROPORTION_DEFAULT},
            BIN_COUNT_INPUT: {"value": N_BINS},
        }

    def load_dependency_inputs(
        self,
        run: AbstractRun,
        previous_inputs: Dict[str, Any],
        inputs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Populate study-dependent choices and enforce distinct parameters."""
        objectives = _get_objectives_without_time(run)
        objective_ids = [run.get_objective_id(objective) for objective in objectives]
        objective_value = inputs["objective_id"]["value"]
        if objective_value not in objective_ids:
            objective_value = objective_ids[0]

        hyperparameter_names = list(run.configspace.keys())
        hyperparameter_1 = inputs["hyperparameter_name_1"]["value"]
        if hyperparameter_1 not in hyperparameter_names:
            hyperparameter_1 = hyperparameter_names[0]

        hyperparameter_2_names = [name for name in hyperparameter_names if name != hyperparameter_1]
        hyperparameter_2 = inputs["hyperparameter_name_2"]["value"]
        if hyperparameter_2 not in hyperparameter_2_names:
            hyperparameter_2 = hyperparameter_2_names[0]

        return {
            "objective_id": {
                "options": get_select_options(
                    [objective_display_name(objective.name) for objective in objectives],
                    objective_ids,
                ),
                "value": objective_value,
            },
            "hyperparameter_name_1": {
                "options": get_select_options(hyperparameter_names),
                "value": hyperparameter_1,
            },
            "hyperparameter_name_2": {
                "options": get_select_options(hyperparameter_2_names),
                "value": hyperparameter_2,
            },
            "elite_proportion": {"value": inputs["elite_proportion"]["value"]},
            BIN_COUNT_INPUT: {
                "value": inputs.get(BIN_COUNT_INPUT, {}).get("value") or N_BINS,
            },
        }

    @staticmethod
    def process(run: AbstractRun, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Collect trials and calculate empirical joint-bin summaries."""
        objective = run.get_objective(inputs["objective_id"])
        if objective is None:
            raise PreventUpdate

        outputs = TwoDimensionalAnalysis._pair_analysis_data(
            run, inputs, inputs["objective_id"], objective.optimize
        )
        if not outputs:
            raise ValueError("No successful trials are available for this analysis.")
        return outputs

    @staticmethod
    def _pair_analysis_data(
        run: AbstractRun, inputs: Dict[str, Any], objective_id: int, optimize: str
    ) -> Dict[str, Any]:
        """Summarize trials for the selected pair and target."""
        hyperparameter_name_1 = inputs["hyperparameter_name_1"]
        hyperparameter_name_2 = inputs["hyperparameter_name_2"]
        if hyperparameter_name_1 == hyperparameter_name_2:
            raise ValueError("Select two different hyperparameters.")

        elite_proportion = float(inputs["elite_proportion"])
        if not 0.01 <= elite_proportion <= 0.99:
            raise ValueError("Elite trial proportion must be between 0.01 and 0.99.")

        n_bins = int(inputs.get(BIN_COUNT_INPUT, N_BINS))
        if not MIN_BINS <= n_bins <= MAX_BINS:
            raise ValueError(f"Bin count must be between {MIN_BINS} and {MAX_BINS}.")

        trials = _collect_trials(
            run,
            objective_id,
            [hyperparameter_name_1, hyperparameter_name_2],
        )
        if trials.empty:
            return {}
        trials = trials.rename(
            columns={
                hyperparameter_name_1: "hyperparameter_1",
                hyperparameter_name_2: "hyperparameter_2",
            }
        ).sort_values("trial_number")

        (
            trials,
            categories_1,
            categories_2,
            elite_threshold,
            elite_count,
            cells,
        ) = _summarize_pair(
            trials,
            run.configspace[hyperparameter_name_1],
            run.configspace[hyperparameter_name_2],
            optimize,
            elite_proportion,
            n_bins,
        )
        trial_columns = [
            "trial_number",
            "hyperparameter_1",
            "hyperparameter_2",
            "objective",
            "objective_rank",
            "rank_quantile",
        ]

        return {
            "trials": trials[trial_columns].to_dict(orient="records"),
            "cells": cells,
            "axis_1": [
                _axis_descriptor(group, run.configspace[hyperparameter_name_1])
                for group in categories_1
            ],
            "axis_2": [
                _axis_descriptor(group, run.configspace[hyperparameter_name_2])
                for group in categories_2
            ],
            "elite_threshold": elite_threshold,
            "elite_count": elite_count,
        }

    @staticmethod
    def get_output_layout(register: Callable) -> List[Any]:
        """Show the objective views, coverage, and the duration views below."""
        trials_graph = analysis_graph(
            register("trials_graph", "figure"),
            TRIALS_PANEL_HEIGHT,
            config.FIGURE_DOWNLOAD_SCALE,
        )

        def view_buttons(control_id: str, modes: Dict[str, str], default: str, **kwargs) -> Component:
            return dbc.RadioItems(
                id=control_id,
                options=[{"label": label, "value": mode} for label, mode in modes.items()],
                value=default,
                inputClassName="btn-check",
                labelClassName="btn",
                className="two-dimensional-color-control",
                **kwargs,
            )

        def card(
            title: str,
            graph: Component,
            *,
            trials: bool = False,
            interactions: bool = False,
        ) -> Component:
            header = [
                html.Div(
                    [
                        html.H2(title, className="two-dimensional-card-title"),
                    ],
                    className="two-dimensional-card-heading",
                )
            ]
            if trials:
                header.append(
                    html.Div(
                        [
                            view_buttons(
                                TRIAL_COLOR_MODE_ID,
                                TRIAL_COLOR_MODES,
                                "continuous",
                                persistence=True,
                                persistence_type="local",
                            ),
                        ],
                        className="d-flex flex-wrap align-items-center gap-2",
                    )
                )
            if interactions:
                header[0].children.append(
                    html.P(
                        "Pairwise interaction importance · Click a cell to select X and Y.",
                        className="two-dimensional-card-description",
                    )
                )
            return html.Div(
                [
                    html.Div(header, className="two-dimensional-card-header"),
                    graph,
                ],
                className="analysis-card" + (" two-dimensional-trials-card" if trials else ""),
            )

        def interaction_card(prefix: str = "") -> Component:
            graph = analysis_graph(
                f"{prefix}{INTERACTION_GRAPH_ID}", TRIALS_PANEL_HEIGHT, config.FIGURE_DOWNLOAD_SCALE
            )
            graph.config["displayModeBar"] = False
            graph.figure = _interaction_placeholder("Select a study to screen feature pairs.")
            return card("fANOVA · Feature interactions", graph, interactions=True)

        def pair_card() -> Component:
            return html.Div(
                [
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.H2(
                                        BEST_TRIAL_TITLE,
                                        id=f"{PAIR_VIEW_ID}-title",
                                        className="two-dimensional-card-title",
                                    ),
                                ],
                                className="two-dimensional-card-heading",
                            ),
                            html.Div(
                                [
                                    view_buttons(
                                        PAIR_VIEW_ID,
                                        {**PAIR_VIEW_MODES, "Interaction": "interaction"},
                                        "performance",
                                    ),
                                ],
                                className="d-flex flex-wrap align-items-center gap-2",
                            ),
                        ],
                        className="two-dimensional-card-header",
                    ),
                    analysis_graph(
                        PAIR_VIEW_GRAPH_ID, PANEL_HEIGHT, config.FIGURE_DOWNLOAD_SCALE
                    ),
                ],
                className="analysis-card two-dimensional-pair-view",
            )

        def cost_card() -> Component:
            return html.Div(
                [
                    html.Div(
                        [
                            html.H2(
                                "Observed trials",
                                id=f"{COST_GRAPH_ID}-title",
                                className="two-dimensional-card-title",
                            ),
                            html.Div(
                                [
                                    html.Span("Scatter", className="two-dimensional-scatter-label"),
                                    html.Span("Bin", className="two-dimensional-bin-label"),
                                    view_buttons(
                                        COST_VIEW_ID,
                                        {**TRIAL_COLOR_MODES, **PAIR_VIEW_MODES},
                                        "continuous",
                                        persistence=True,
                                        persistence_type="local",
                                    ),
                                ],
                                className="two-dimensional-cost-controls",
                            ),
                        ],
                        className="two-dimensional-card-header",
                    ),
                    analysis_graph(COST_GRAPH_ID, PANEL_HEIGHT, config.FIGURE_DOWNLOAD_SCALE),
                ],
                className="analysis-card two-dimensional-trials-card",
            )

        return [
            html.Div(
                [
                    interaction_card(),
                    card("Observed trials", trials_graph, trials=True),
                    pair_card(),
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.H2(
                                        [
                                            "Search space coverage",
                                            html.Span(id=f"{COVERAGE_PANEL_ID}-summary"),
                                        ],
                                        className="two-dimensional-card-title",
                                    ),
                                ],
                                className="two-dimensional-card-header",
                            ),
                            dcc.Loading(html.Div(id=COVERAGE_PANEL_ID)),
                        ],
                        className="analysis-card two-dimensional-coverage-card",
                    ),
                ],
                className="analysis-grid analysis-grid--two-dimensional",
            ),
            html.Section(
                [
                    html.H2("Cost Analyses", className="h5 mb-2"),
                    html.Div(
                        [
                            interaction_card(COST_PREFIX),
                            cost_card(),
                        ],
                        className="analysis-grid analysis-grid--two-dimensional "
                        "analysis-grid--two-dimensional-cost",
                    ),
                ],
                className="mt-3",
            ),
            dcc.Store(id=INTERACTION_SELECTION_ID),
        ]

    @staticmethod
    def load_outputs(
        run: AbstractRun,
        inputs: Dict[str, Any],
        outputs: Dict[str, Any],
    ) -> List[go.Figure]:
        """Build separate empirical scatter, elite-enrichment, and objective figures."""
        objective = run.get_objective(inputs["objective_id"])
        if objective is None:
            raise PreventUpdate

        label = objective_display_name(objective.name)
        figures = [
            TwoDimensionalAnalysis._pair_analysis_figure(
                run, inputs, outputs, label, objective.optimize, panel
            )
            for panel in ("trials", "elite", "median")
        ]
        for figure, name in zip(figures, ("trials", "elite_enrichment", "objective")):
            save_image(figure, f"two_dimensional_{name}.pdf")
        return figures

    @staticmethod
    def _pair_analysis_figure(
        run: AbstractRun,
        inputs: Dict[str, Any],
        outputs: Dict[str, Any],
        label: str,
        optimize: str,
        panel: str,
    ) -> go.Figure:
        """Render the selected empirical view for either analysis target."""
        hyperparameter_name_1 = inputs["hyperparameter_name_1"]
        hyperparameter_name_2 = inputs["hyperparameter_name_2"]
        hyperparameter_1 = run.configspace[hyperparameter_name_1]
        hyperparameter_2 = run.configspace[hyperparameter_name_2]
        if panel == "trials":
            color_mode = inputs.get("trial_color_mode", "continuous")
            figure = _observed_trials_figure(
                pd.DataFrame(outputs["trials"]).sort_values("rank_quantile"),
                hyperparameter_1,
                hyperparameter_2,
                hyperparameter_name_1,
                hyperparameter_name_2,
                label,
                optimize,
                color_mode,
            )
            figure.update_layout(legend_uirevision=color_mode)
            revision_panel = "trials"
        elif panel == "elite":
            figure = _elite_enrichment_figure(
                pd.DataFrame(outputs["cells"]),
                [axis["label"] for axis in outputs["axis_1"]],
                [axis["label"] for axis in outputs["axis_2"]],
                hyperparameter_name_1,
                hyperparameter_name_2,
                outputs["elite_threshold"],
                float(inputs["elite_proportion"]),
                " s" if label == DURATION_LABEL else "",
            )
            revision_panel = "enrichment"
        else:
            figure = _objective_median_figure(
                pd.DataFrame(outputs["cells"]),
                outputs["axis_1"],
                outputs["axis_2"],
                hyperparameter_1,
                hyperparameter_2,
                hyperparameter_name_1,
                hyperparameter_name_2,
                label,
                optimize,
            )
            revision_panel = "objective"
        analysis_revision = (
            f"{getattr(run, 'id', '')}:{inputs['objective_id']}:"
            f"{hyperparameter_name_1}:{hyperparameter_name_2}:{revision_panel}"
        )
        figure.update_layout(uirevision=analysis_revision)
        return figure
