# Copyright 2021-2024 The DeepCAVE Authors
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
"""One-dimensional trial and elite-distribution analysis for Optuna studies."""

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, cast

from collections import OrderedDict
from html import escape
from operator import ge, le
from threading import RLock

import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.graph_objs as go
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    Hyperparameter,
    NumericalHyperparameter,
)
from dash import Input, Output, State, ctx, dcc, html
from dash.development.base_component import Component
from dash.exceptions import PreventUpdate

from deepcave import config
from deepcave.evaluators.conditional_variance import ConditionalVariance
from deepcave.evaluators.coverage import CoverageAxis
from deepcave.plugins.cost_efficiency import (
    elite_trial_marker,
    importance_bar_figure,
    parameter_figure,
)
from deepcave.plugins.dynamic import DynamicPlugin
from deepcave.plugins.hyperparameter.analysis_utils import (
    _collect_trials,
    _get_objectives_without_time,
    _get_trial_table,
    _group_parameter_values,
    _is_optuna_run_or_group,
)
from deepcave.plugins.hyperparameter.coverage_views import _metric, univariate_preview_figure
from deepcave.plugins.hyperparameter.search_space_coverage import _prepared as _prepared_coverage
from deepcave.runs import AbstractRun
from deepcave.runs.group import Group
from deepcave.utils.analysis_layout import (
    analysis_toolbar_item,
    style_analysis,
)
from deepcave.utils.cost_efficiency import calculate_importances
from deepcave.utils.global_objective import objective_display_name
from deepcave.utils.layout import get_select_options
from deepcave.utils.performance_cost import extract_trial_data
from deepcave.utils.styled_plotty import get_color, save_image

ELITE_PROPORTION_DEFAULT = 0.10
TAIL_COLOR = "#F58518"
MEDIAN_COLOR = "#54A24B"
BEST_COLOR = "#B279A2"
PERFORMANCE_SERIES = (
    ("tail", "objective_tail", "q90", TAIL_COLOR),
    ("median", "objective_median", "Median", MEDIAN_COLOR),
    ("best", "objective_max", "Best", BEST_COLOR),
)
ELITE_RANGE_COLOR = "#440154"
TRIAL_PLOT_BOTTOM_MARGIN = 96
TRIAL_FIGURE_CACHE_SIZE = 8
VARIANCE_VIEW_BUTTON_ID = "one_dimensional_analysis-variance-view-button"
IMPORTANCE_SELECTION_ID = "one_dimensional_analysis-importance-selection"

_TRIAL_FIGURE_CACHE: "OrderedDict[Tuple[Any, ...], Dict[str, Any]]" = OrderedDict()
_TRIAL_FIGURE_CACHE_LOCK = RLock()
_TIMED_TRIALS_CACHE: "OrderedDict[Tuple[Any, ...], List[Dict[str, Any]]]" = OrderedDict()
_TIMED_TRIALS_LOCK = RLock()
_IMPORTANCE_CACHE: "OrderedDict[Tuple[Any, ...], Dict[str, Any]]" = OrderedDict()
_IMPORTANCE_CACHE_LOCK = RLock()
_IMPORTANCE_TARGET_LOCKS = {"objective": RLock(), "cost": RLock()}
_VARIANCE_CACHE: "OrderedDict[Tuple[Any, ...], ConditionalVariance]" = OrderedDict()


def clear_one_dimensional_figure_cache() -> None:
    """Clear reusable figures, timed trials, and importance and surrogate estimates."""
    with _TRIAL_FIGURE_CACHE_LOCK:
        _TRIAL_FIGURE_CACHE.clear()
        _VARIANCE_CACHE.clear()
    with _TIMED_TRIALS_LOCK:
        _TIMED_TRIALS_CACHE.clear()
    with _IMPORTANCE_CACHE_LOCK:
        _IMPORTANCE_CACHE.clear()


def _conditional_variance(run: AbstractRun, objective_id: int, parameter: str) -> Dict[str, Any]:
    """Share one fitted surrogate across parameter and elite selections."""
    key = _trial_figure_cache_key(run, objective_id, "")
    with _TRIAL_FIGURE_CACHE_LOCK:
        estimator = _VARIANCE_CACHE.get(key)
        if estimator is None:
            estimator = ConditionalVariance(run, objective_id)
            if key is not None:
                _VARIANCE_CACHE[key] = estimator
                while len(_VARIANCE_CACHE) > TRIAL_FIGURE_CACHE_SIZE:
                    _VARIANCE_CACHE.popitem(last=False)
        else:
            _VARIANCE_CACHE.move_to_end(key)
    return estimator.evaluate(parameter)


def _timed_trials(run: AbstractRun, objective_id: int) -> List[Dict[str, Any]]:
    """Reuse timed trials for duration and both importance plots."""
    key = _trial_figure_cache_key(run, objective_id, "")
    with _TIMED_TRIALS_LOCK:
        if key is not None and key in _TIMED_TRIALS_CACHE:
            _TIMED_TRIALS_CACHE.move_to_end(key)
            return _TIMED_TRIALS_CACHE[key]
        rows = extract_trial_data(run, objective_id)
        sources = run.runs if isinstance(run, Group) else [run]
        for row in rows:
            row["configuration"] = dict(sources[row["source_index"]].get_config(row["config_id"]))
        if key is not None:
            _TIMED_TRIALS_CACHE[key] = rows
            while len(_TIMED_TRIALS_CACHE) > TRIAL_FIGURE_CACHE_SIZE:
                _TIMED_TRIALS_CACHE.popitem(last=False)
        return rows


def _importances(
    run: AbstractRun, objective_id: int, importances: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Reuse combined importance results for callers of the analysis API."""
    key = _trial_figure_cache_key(run, objective_id, "")
    with _IMPORTANCE_CACHE_LOCK:
        if key is not None and key in _IMPORTANCE_CACHE:
            _IMPORTANCE_CACHE.move_to_end(key)
            return _IMPORTANCE_CACHE[key]
        if importances is None:
            importances = calculate_importances(
                run, _timed_trials(run, objective_id), objective_id=objective_id
            )
        if key is not None:
            _IMPORTANCE_CACHE[key] = importances
            while len(_IMPORTANCE_CACHE) > TRIAL_FIGURE_CACHE_SIZE:
                _IMPORTANCE_CACHE.popitem(last=False)
        return importances


def _trial_figure_cache_key(
    run: AbstractRun,
    objective_id: Any,
    hyperparameter_name: str,
    objective_label: str = "",
) -> Any:
    """Return a data-aware key, or ``None`` for incomplete test doubles."""
    try:
        return (
            run.id,
            id(run),
            run.latest_change,
            len(run.history),
            objective_id,
            hyperparameter_name,
            objective_label,
        )
    except (AttributeError, RuntimeError):
        return None


def _cached_trials_figure(
    run: AbstractRun,
    objective_id: Any,
    hyperparameter_name: str,
    build: Callable[[], go.Figure],
    objective_label: str = "",
) -> go.Figure:
    """Reuse immutable serialized scatter bases across elite-only updates."""
    key = _trial_figure_cache_key(run, objective_id, hyperparameter_name, objective_label)
    if key is None:
        return build()
    with _TRIAL_FIGURE_CACHE_LOCK:
        cached = _TRIAL_FIGURE_CACHE.get(key)
        if cached is None:
            figure = build()
            figure.update_layout(
                uirevision=f"one-dimensional:{run.id}:{objective_id}:{hyperparameter_name}"
            )
            cached = figure.to_dict()
            _TRIAL_FIGURE_CACHE[key] = cached
            stale = [
                candidate
                for candidate in _TRIAL_FIGURE_CACHE
                if candidate[0] == run.id and candidate[1:4] != key[1:4]
            ]
            for candidate in stale:
                _TRIAL_FIGURE_CACHE.pop(candidate, None)
            while len(_TRIAL_FIGURE_CACHE) > TRIAL_FIGURE_CACHE_SIZE:
                _TRIAL_FIGURE_CACHE.popitem(last=False)
        else:
            _TRIAL_FIGURE_CACHE.move_to_end(key)
        return go.Figure(cached)


def _summarize_trials(
    trials: pd.DataFrame,
    hyperparameter: Hyperparameter,
    optimize: str,
    elite_proportion: float,
) -> Tuple[List[Dict[str, Any]], float, float]:
    """Summarize the objective by bin and determine the elite threshold."""
    if optimize == "upper":
        tail_quantile = 0.90
        threshold_quantile = 1 - elite_proportion
    else:
        tail_quantile = 0.10
        threshold_quantile = elite_proportion
    elite_threshold = float(trials["objective"].quantile(threshold_quantile))
    grouped_trials = trials.assign(
        _group=_group_parameter_values(trials["hyperparameter_value"], hyperparameter),
    )

    summary = []
    for group, group_trials in grouped_trials.groupby("_group", observed=True, sort=True):
        summary.append(
            {
                "range": str(group),
                "n": int(len(group_trials)),
                "objective_median": float(group_trials["objective"].median()),
                "objective_tail": float(group_trials["objective"].quantile(tail_quantile)),
                "objective_max": float(group_trials["objective"].max()),
            }
        )

    return summary, tail_quantile, elite_threshold


def _value_labels(values: Sequence[Any]) -> List[str]:
    labels = [str(value) for value in values]
    return labels if len(set(labels)) == len(labels) else [repr(value) for value in values]


def _trial_display_parameter(hyperparameter: Hyperparameter) -> Hyperparameter:
    """Keep Optuna's explicit None choice usable in Pandas category labels."""
    if isinstance(hyperparameter, CategoricalHyperparameter) and None in hyperparameter.choices:
        return CategoricalHyperparameter(hyperparameter.name, _value_labels(hyperparameter.choices))
    return hyperparameter


def _trials_figure(
    trials: pd.DataFrame,
    hyperparameter: Hyperparameter,
    hyperparameter_name: str,
    objective_name: str,
    color: str,
) -> go.Figure:
    """Plot every observed trial as a coverage and raw-data check."""
    figure = go.Figure(
        go.Scatter(
            x=(
                trials["hyperparameter_value"]
                if isinstance(hyperparameter, NumericalHyperparameter)
                else trials["hyperparameter_value"].map(str)
            ),
            y=trials["objective"],
            mode="markers",
            name="Trials",
            showlegend=False,
            marker={
                "color": color,
                "size": 7,
                "opacity": 0.6,
            },
            customdata=trials[["trial_number"]],
            hovertemplate=(
                f"{hyperparameter_name}: %{{x}}<br>"
                f"{objective_name}: %{{y}}<br>Trial: %{{customdata[0]}}<extra></extra>"
            ),
        )
    )
    figure.update_xaxes(title_text=hyperparameter_name)
    if getattr(hyperparameter, "log", False):
        figure.update_xaxes(type="log")
    figure.update_yaxes(title_text=objective_name)
    style_analysis(figure, show_legend=False)
    return figure


def _add_performance_summary(
    figure: go.Figure,
    trials: pd.DataFrame,
    summary: pd.DataFrame,
    hyperparameter: Hyperparameter,
    tail_percent: int,
) -> None:
    """Connect bin summaries at their centers on the original parameter axis."""
    groups = _group_parameter_values(trials["hyperparameter_value"], hyperparameter)
    categories = groups.cat.categories
    intervals = isinstance(categories, pd.IntervalIndex)
    numeric = isinstance(hyperparameter, NumericalHyperparameter)
    if intervals:
        spacing = np.geomspace if hyperparameter.log else np.linspace
        edges = spacing(hyperparameter.lower, hyperparameter.upper, len(categories) + 1)
    elif not numeric:
        figure.update_xaxes(
            type="category",
            categoryorder="array",
            categoryarray=[str(value) for value in categories],
        )
    coordinates = {str(value): index for index, value in enumerate(categories)}
    for key, field, label, color in PERFORMANCE_SERIES:
        if key == "tail":
            label = f"q{tail_percent}"
        x, y, customdata = [], [], []
        for row in summary.to_dict(orient="records"):
            index = coordinates[row["range"]]
            details = [
                row["range"],
                row["n"],
                row["objective_median"],
                row["objective_tail"],
                row["objective_max"],
            ]
            if intervals:
                left, right = edges[index], edges[index + 1]
                center = np.sqrt(left * right) if hyperparameter.log else (left + right) / 2
                x.append(float(center))
            else:
                value = categories[index]
                x.append(float(value) if numeric else str(value))
            y.append(row[field])
            customdata.append(details)
        figure.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines+markers",
                name=label,
                legendgroup=key,
                showlegend=True,
                visible="legendonly",
                line={"color": color, "width": 3},
                marker={"color": color, "size": 10, "symbol": "circle"},
                connectgaps=False,
                customdata=customdata,
                hovertemplate=(
                    "%{customdata[0]}<br>Trials: %{customdata[1]}"
                    "<br>Median: %{customdata[2]:.4g}"
                    f"<br>q{tail_percent}: %{{customdata[3]:.4g}}"
                    f"<br>Best (max): %{{customdata[4]:.4g}}<extra>{label}</extra>"
                ),
            )
        )
    figure.update_layout(
        showlegend=True,
        title_text=None,
        height=None,
        autosize=True,
        margin_b=TRIAL_PLOT_BOTTOM_MARGIN,
        legend={
            "title": {"text": "Show lines:", "side": "left"},
            "orientation": "h",
            "x": 0,
            "xanchor": "left",
            "y": 0.06,
            "yref": "container",
            "yanchor": "middle",
            "groupclick": "togglegroup",
            "itemclick": "toggle",
            "itemdoubleclick": False,
            "tracegroupgap": 0,
        },
    )


def _add_bin_means(figure: go.Figure, summary: pd.DataFrame) -> None:
    """Group each series with its equally weighted bin mean across the full plot width."""
    figure.update_layout(
        xaxis2={"overlaying": "x", "range": [0, 1], "visible": False, "fixedrange": True}
    )
    for index, (key, field, _label, color) in enumerate(PERFORMANCE_SERIES, start=1):
        trace = figure.data[index]
        values = summary[field].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if len(values):
            mean = float(values.mean())
            figure.add_trace(
                go.Scatter(
                    x=[0, 1],
                    xaxis="x2",
                    y=[mean, mean],
                    mode="lines",
                    line={"color": color, "width": 1.5, "dash": "dash"},
                    opacity=0.6,
                    name=f"{trace.name} bin mean",
                    legendgroup=key,
                    showlegend=False,
                    visible="legendonly",
                    hovertemplate=f"{trace.name} bin mean: %{{y:.4g}}<extra></extra>",
                )
            )


def _add_elite_range(figure: go.Figure, values: pd.Series) -> None:
    """Draw the elite distribution above the scatterplot on its parameter axis."""
    if values.empty:
        return

    # Anchor the marks to the top of the plotting area with a fixed pixel offset.
    position = dict(xref="x", yref="paper", ysizemode="pixel", yanchor=1)
    center = 14
    if figure.layout.xaxis.type == "category":
        markers = values.map(str).unique()
        details = f"{len(values)} elite trials across {len(markers)} observed categories"
        label_position = dict(xref="paper", x=0, xanchor="left")
    else:
        minimum, q25, median, q75, maximum = values.quantile([0, 0.25, 0.5, 0.75, 1])
        # Plotly annotations use log10 coordinates on a logarithmic axis.
        if figure.layout.xaxis.type == "log":
            label_x = (np.log10(minimum) + np.log10(maximum)) / 2
        else:
            label_x = (minimum + maximum) / 2
        label_position = dict(xref="x", x=label_x, xanchor="center")
        for start, end, width, opacity in (
            (minimum, maximum, 3, 0.2),
            (q25, q75, 7, 0.38),
        ):
            figure.add_shape(
                type="line",
                x0=start,
                x1=end,
                y0=center,
                y1=center,
                line=dict(color=ELITE_RANGE_COLOR, width=width),
                opacity=opacity,
                **position,
            )
        markers = [median]
        details = (
            f"Min–max: {minimum:.4g}–{maximum:.4g}<br>"
            f"IQR (Q25–Q75): {q25:.4g}–{q75:.4g}<br>"
            f"Median: {median:.4g} ({len(values)} elite trials)"
        )

    for value in markers:
        figure.add_shape(
            type="circle",
            xsizemode="pixel",
            xanchor=value,
            x0=-4,
            x1=4,
            y0=center - 4,
            y1=center + 4,
            fillcolor=ELITE_RANGE_COLOR,
            line=dict(color="white", width=1),
            **position,
        )

    figure.add_annotation(
        name="elite-range",
        text="Elite range",
        hovertext=details,
        captureevents=True,
        yref="paper",
        y=1,
        yshift=21,
        yanchor="bottom",
        showarrow=False,
        font=dict(size=11, color=ELITE_RANGE_COLOR),
        **label_position,
    )


def _variance_band(
    x: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> Tuple[List[Any], List[Any]]:
    """Close each contiguous section of a variance band independently."""
    x_path, y_path = [], []
    valid = np.flatnonzero(np.isfinite(upper))
    for section in np.split(valid, np.flatnonzero(np.diff(valid) > 1) + 1):
        if not len(section):
            continue
        top, bottom = upper[section], lower[section]
        positions = x[section]
        x_path.extend([*positions, *positions[::-1], None])
        y_path.extend([*top, *bottom[::-1], None])
    return x_path, y_path


def _variance_styles(
    data: Dict[str, Any], parameter_names: List[str]
) -> Tuple[List[str], List[Any], List[Any]]:
    """Use the same component colors in both variance views."""
    names = [*data["parameters"], "Residual Interactions"]
    indices = [parameter_names.index(name) for name in data["parameters"]]
    colors = [get_color(index) for index in indices] + ["#9CA3AF"]
    fills = [get_color(index, alpha=0.25) for index in indices] + ["rgba(156, 163, 175, 0.25)"]
    return names, colors, fills


def _variance_hover(
    parameter: str,
    labels: List[str],
    names: List[str],
    totals: np.ndarray,
    absolute: np.ndarray,
) -> List[str]:
    """Describe the relative shares at each support point."""
    hover = []
    for label, total, parts in zip(labels, totals, absolute):
        text = f"<b>{escape(parameter)} = {escape(label)}</b>"
        if np.isfinite(parts).all():
            for name, part in zip(names, parts):
                share = f"{part / total:.1%}" if total > 0 else "undefined"
                text += f"<br>{escape(name)}: {share}"
        else:
            text += "<br>Numerically unreliable decomposition"
        hover.append(text)
    return hover


def _variance_figure(
    hyperparameter: Hyperparameter, data: Dict[str, Any], parameter_names: List[str]
) -> go.Figure:
    """Render the relative variance contributions as a stacked area plot."""
    figure = go.Figure()
    if "error" in data:
        style_analysis(figure, height=90, show_legend=False)
        figure.update_layout(margin=dict(t=8, b=8))
        figure.update_xaxes(visible=False)
        figure.update_yaxes(visible=False)
        figure.add_annotation(
            text=escape(data["error"]), x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False
        )
        return figure

    values = data["support"]
    names, colors, fills = _variance_styles(data, parameter_names)
    numeric = isinstance(hyperparameter, NumericalHyperparameter)
    labels = _value_labels(values)
    x = np.asarray(values, dtype=float) if numeric else np.arange(len(values))
    figure.update_xaxes(title_text=hyperparameter.name)
    if not numeric or CoverageAxis(hyperparameter).step is not None:
        figure.update_xaxes(tickmode="array", tickvals=x, ticktext=labels)
    if getattr(hyperparameter, "log", False):
        figure.update_xaxes(type="log")

    totals = np.array(data["total"], dtype=float)
    absolute = np.array(
        [parts if parts is not None else [np.nan] * len(names) for parts in data["contributions"]]
    )
    relative = np.full_like(absolute, np.nan)
    np.divide(absolute, totals[:, None], out=relative, where=totals[:, None] > 0)

    cumulative = np.column_stack([np.zeros(len(x)), np.cumsum(relative, axis=1)])
    for name, fill, lower, upper in zip(names, fills, cumulative.T[:-1], cumulative.T[1:]):
        x_path, y_path = _variance_band(x, lower, upper)
        figure.add_scatter(
            x=x_path,
            y=y_path,
            name=name,
            mode="lines",
            fill="toself",
            line={"width": 0},
            fillcolor=fill,
            hoverinfo="skip",
        )
    for color, upper in zip(colors, cumulative.T[1:]):
        figure.add_scatter(
            x=x,
            y=[value if np.isfinite(value) else None for value in upper],
            mode="lines",
            line={"color": color, "width": 2, "shape": "linear"},
            connectgaps=False,
            hoverinfo="skip",
            showlegend=False,
        )
    figure.add_scatter(
        x=x,
        y=np.where(np.isfinite(cumulative[:, -1]), cumulative[:, -1], 0),
        mode="markers",
        marker={"color": "rgba(0,0,0,0)", "size": 8},
        text=_variance_hover(hyperparameter.name, labels, names, totals, absolute),
        hovertemplate="%{text}<extra></extra>",
        showlegend=False,
    )
    style_analysis(figure, height=310)
    figure.update_layout(
        height=None,
        margin=dict(t=40, b=86, r=25),
        hovermode="x",
        legend=dict(y=-0.3, traceorder="normal", itemclick=False, itemdoubleclick=False),
    )
    figure.update_yaxes(
        title_text="Share of conditional surrogate variance", tickformat=".0%", range=[0, 1]
    )
    return figure


class OneDimensionalAnalysis(DynamicPlugin):
    """Visualize one-dimensional objective and elite behavior for an Optuna study."""

    id = "one_dimensional_analysis"
    processing_version = 3
    name = "1-D Analyses"
    icon = "fas fa-chart-bar"
    activate_run_selection = True
    main_objective_input = "objective_id"
    output_view_inputs = (("variance_view_clicks", VARIANCE_VIEW_BUTTON_ID, "n_clicks"),)
    input_update_inputs = (
        ("importance_click", "one_dimensional_analysis-importance_graph-output", "clickData"),
        (
            "importance_label_click",
            "one_dimensional_analysis-importance_graph-output",
            "clickAnnotationData",
        ),
        ("cost_click", "one_dimensional_analysis-cost_importance-output", "clickData"),
        (
            "cost_label_click",
            "one_dimensional_analysis-cost_importance-output",
            "clickAnnotationData",
        ),
    )

    def _register_output_callbacks(self) -> None:
        """Register independent updates for the five plots."""
        from deepcave import app, rc, run_handler

        selection = [
            Input("global-run-selector", "value"),
            Input(self.get_internal_input_id("hyperparameter_name"), "value"),
        ]
        objective_selection = [
            *selection,
            Input(self.get_internal_input_id("objective_id"), "value"),
            Input("global-main-objective-state", "data"),
        ]

        def selected_run(run_id: str, parameter: str) -> AbstractRun:
            if run_id is None:
                raise PreventUpdate
            try:
                run = run_handler.get_run(run_id)
            except RuntimeError as error:
                raise PreventUpdate from error
            if parameter not in run.configspace or not self.check_run_compatibility(run):
                raise PreventUpdate
            return run

        def objective_inputs(
            run: AbstractRun, parameter: str, objective_id: int, objective_state: Any
        ) -> Dict[str, Any]:
            if objective_id is None:
                raise PreventUpdate
            inputs = {"objective_id": {"value": objective_id}}
            self.apply_global_main_objective(inputs, run, objective_state)
            if inputs["objective_id"]["value"] not in run.get_objective_ids():
                raise PreventUpdate
            return {
                "objective_id": inputs["objective_id"]["value"],
                "hyperparameter_name": parameter,
            }

        @app.callback(  # type: ignore
            Output(self.get_internal_output_id("parameter_duration"), "figure"),
            [
                *objective_selection,
                Input(self.get_internal_input_id("elite_proportion"), "value"),
                Input(self.get_internal_input_id("mark_elite"), "value"),
            ],
        )
        def render_duration(
            run_id: str,
            parameter: str,
            objective_id: int,
            objective_state: Any,
            elite_proportion: float,
            mark_elite: bool,
        ) -> go.Figure:
            run = selected_run(run_id, parameter)
            inputs = objective_inputs(run, parameter, objective_id, objective_state)
            elite_threshold = None
            if mark_elite:
                if elite_proportion is None:
                    raise PreventUpdate
                inputs["elite_proportion"] = elite_proportion
                elite_threshold = self._process_trials(run, inputs)["elite_threshold"]
            return self._duration_output(run, inputs, elite_threshold)

        @app.callback(  # type: ignore
            Output(self.get_internal_output_id("coverage_graph"), "figure"),
            Output(self.get_internal_output_id("coverage_metrics"), "children"),
            selection,
        )
        def render_coverage(run_id: str, parameter: str) -> Tuple[go.Figure, List[Any]]:
            return self._coverage_output(selected_run(run_id, parameter), parameter)

        # Let the browser receive the light plots before it requests the CPU-heavy fits.
        app.clientside_callback(
            """
            function(_trials, _duration, _coverage, runId, parameter, objectiveId,
                     objective, previous) {
                if (runId == null || parameter == null || objectiveId == null) {
                    return window.dash_clientside.no_update;
                }
                const selection = [runId, parameter, objectiveId, objective];
                return JSON.stringify(selection) === JSON.stringify(previous)
                    ? window.dash_clientside.no_update
                    : selection;
            }
            """,
            Output(IMPORTANCE_SELECTION_ID, "data"),
            [
                Input(self.get_internal_output_id(name), "figure")
                for name in ("trials_graph", "parameter_duration", "coverage_graph")
            ],
            [
                *(
                    State(item.component_id, item.component_property)
                    for item in objective_selection
                ),
                State(IMPORTANCE_SELECTION_ID, "data"),
            ],
        )

        def register_importance(target: str, output: str) -> None:
            @app.callback(  # type: ignore
                Output(self.get_internal_output_id(output), "figure"),
                Input(IMPORTANCE_SELECTION_ID, "data"),
            )
            def render_importance(selection: Optional[List[Any]]) -> go.Figure:
                if selection is None:
                    raise PreventUpdate
                run_id, parameter, objective_id, objective_state = selection
                run = selected_run(run_id, parameter)
                inputs = objective_inputs(run, parameter, objective_id, objective_state)
                objective_id = inputs["objective_id"]
                objective = run.get_objective(objective_id)
                assert objective is not None
                key = self._dict_as_key(
                    {
                        "importance": target,
                        "objective_id": objective_id,
                        "direction": objective.optimize,
                    }
                )
                with _IMPORTANCE_TARGET_LOCKS[target]:
                    importance = rc.get(run, self.id, key)
                    if importance is None:
                        importance = calculate_importances(
                            run,
                            _timed_trials(run, objective_id),
                            objective_id=objective_id,
                            targets=(target,),
                        )
                        rc.set(run, self.id, key, value=importance)
                return self._importance_output(run, parameter, importance, target)

        register_importance("objective", "importance_graph")
        register_importance("cost", "cost_importance")

        def render_trials(
            inputs: Dict[str, Any],
            raw_outputs: Dict[str, Any],
            runs: List[AbstractRun],
            view_inputs: Dict[str, Any],
        ) -> go.Figure:
            run = runs[0]
            return self._trial_output(
                run, {**self._clean_inputs(inputs), **view_inputs}, raw_outputs[run.id]
            )

        # Preserve the dynamic plugin's trial cache and saved control values.
        self._register_cached_output_callback(
            ("trials_graph",), self._process_trials, render_trials
        )

    def load_input_updates(self, events: Dict[str, Any]) -> Dict[str, Any]:
        """Select the parameter clicked in an importance bar or its label."""
        for name, component_id, property_name in self.input_update_inputs:
            if f"{component_id}.{property_name}" not in ctx.triggered_prop_ids:
                continue
            event = events.get(name) or {}
            if property_name == "clickAnnotationData":
                parameter = event.get("annotation", {}).get("name")
            else:
                points = event.get("points") or []
                parameter = points[0].get("customdata") if points else None
            return (
                {"hyperparameter_name": {"value": str(parameter)}} if parameter is not None else {}
            )
        return {}

    @staticmethod
    def check_run_compatibility(run: AbstractRun) -> bool:
        """Accept non-empty Optuna studies and Optuna-only groups."""
        return _is_optuna_run_or_group(run) and not run.empty() and len(run.configspace) > 0

    @staticmethod
    def get_input_layout(register: Callable) -> List[Component]:
        """
        Return the complete control toolbar as a single row.

        The globally selected run is shown in the sidebar, so only analysis-specific controls
        are rendered here.
        """
        return [
            html.Div(
                [
                    analysis_toolbar_item(
                        "Hyperparameter",
                        dbc.Select(
                            id=register("hyperparameter_name", ["value", "options"]),
                            placeholder="Select hyperparameter ...",
                        ),
                        width="18rem",
                    ),
                    analysis_toolbar_item(
                        "Elite",
                        dbc.Input(
                            id=register("elite_proportion", "value", type=float),
                            type="number",
                            value=ELITE_PROPORTION_DEFAULT,
                            debounce=True,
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
                    dbc.Checkbox(
                        id=register("mark_elite", "value", filter=True),
                        label="Mark elite trials",
                        value=False,
                    ),
                ],
                className="analysis-toolbar d-flex flex-wrap align-items-center gap-2",
            )
        ]

    @staticmethod
    def get_filter_layout(register: Callable) -> List[Any]:
        """Return no additional display filters."""
        return []

    def load_inputs(self) -> Dict[str, Dict[str, Any]]:
        """Return default values before a study is selected."""
        return {
            "objective_id": {"options": [], "value": None},
            "hyperparameter_name": {"options": [], "value": None},
            "elite_proportion": {"value": ELITE_PROPORTION_DEFAULT},
            "mark_elite": {"value": False},
        }

    def load_dependency_inputs(
        self,
        run: AbstractRun,
        _previous_inputs: Dict[str, Any],
        inputs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Populate study-dependent choices."""
        objectives = _get_objectives_without_time(run)
        objective_ids = [run.get_objective_id(objective) for objective in objectives]
        objective_value = inputs["objective_id"]["value"]
        if objective_value not in objective_ids:
            objective_value = objective_ids[0]

        hyperparameter_names = list(run.configspace.keys())
        hyperparameter_value = inputs["hyperparameter_name"]["value"]
        if hyperparameter_value not in hyperparameter_names:
            hyperparameter_value = hyperparameter_names[0]

        elite_proportion = inputs["elite_proportion"]["value"]
        if elite_proportion is None:
            elite_proportion = ELITE_PROPORTION_DEFAULT

        return {
            "objective_id": {
                "options": get_select_options(
                    [objective_display_name(objective.name) for objective in objectives],
                    objective_ids,
                ),
                "value": objective_value,
            },
            "hyperparameter_name": {
                "options": get_select_options(hyperparameter_names),
                "value": hyperparameter_value,
            },
            "elite_proportion": {"value": elite_proportion},
        }

    @staticmethod
    def process(run: AbstractRun, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Return trial summaries and both importance estimates for the analysis API."""
        outputs = OneDimensionalAnalysis._process_trials(run, inputs)
        outputs["importances"] = _importances(run, inputs["objective_id"])
        return outputs

    @staticmethod
    def _process_trials(run: AbstractRun, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Collect trials and calculate bin-level summaries."""
        hyperparameter_name = inputs["hyperparameter_name"]
        if hyperparameter_name not in run.configspace:
            raise PreventUpdate
        try:
            objective = run.get_objective(inputs["objective_id"])
        except IndexError as error:
            raise PreventUpdate from error
        if objective is None:
            raise PreventUpdate

        hyperparameter = run.configspace[hyperparameter_name]
        elite_proportion = float(inputs["elite_proportion"])
        if not 0.01 <= elite_proportion <= 0.99:
            raise ValueError("Elite trial proportion must be between 0.01 and 0.99.")

        display_parameter = _trial_display_parameter(hyperparameter)
        if display_parameter is hyperparameter:
            trials = _collect_trials(run, inputs["objective_id"], [hyperparameter_name])
        else:
            table = _get_trial_table(run, inputs["objective_id"])
            trials = table[["trial_number", "objective", hyperparameter_name]].copy()
            choices = cast(CategoricalHyperparameter, hyperparameter).choices
            labels = dict(zip(choices, _value_labels(choices)))
            trials[hyperparameter_name] = (
                trials[hyperparameter_name].map(labels).fillna(labels[None])
            )
        if trials.empty:
            raise ValueError("No successful trials are available for this analysis.")

        trials = trials.rename(columns={hyperparameter_name: "hyperparameter_value"})
        trials = trials.sort_values("trial_number").reset_index(drop=True)
        summary, tail_quantile, elite_threshold = _summarize_trials(
            trials,
            display_parameter,
            objective.optimize,
            elite_proportion,
        )
        return {
            "trials": trials.to_dict(orient="records"),
            "summary": summary,
            "tail_quantile": tail_quantile,
            "elite_threshold": elite_threshold,
        }

    @staticmethod
    def get_output_layout(register: Callable) -> List[Any]:
        """Lay out the objective, cost, and coverage plots."""

        def paired_plots(title: str, importance: str, detail: str) -> Component:
            cards = [
                html.Div(
                    dcc.Graph(
                        id=register(name, "figure"),
                        responsive=True,
                        className="one-dimensional-primary-graph",
                        style={"width": "100%"},
                        config={"toImageButtonOptions": {"scale": config.FIGURE_DOWNLOAD_SCALE}},
                    ),
                    className="analysis-card",
                    style={"alignSelf": "start"} if name == detail else {},
                )
                for name in (importance, detail)
            ]
            if detail == "trials_graph":
                card = cards[1]
                card.className += " one-dimensional-trials-card"
                card.children = [
                    card.children,
                    html.Div(
                        dbc.Button(
                            "Var.Decomp",
                            id=VARIANCE_VIEW_BUTTON_ID,
                            n_clicks=0,
                            color="secondary",
                            outline=True,
                            size="sm",
                            title="Toggle relative variance decomposition",
                        ),
                        className="one-dimensional-variance-control d-flex justify-content-end px-2",
                    ),
                ]
            return html.Section(
                [
                    html.H2(title, className="h5 mb-2"),
                    html.Div(cards, className="analysis-grid analysis-grid--one-dimensional"),
                ],
                className="mb-3",
            )

        objective = paired_plots("Objective", "importance_graph", "trials_graph")
        cost = paired_plots("Cost", "cost_importance", "parameter_duration")
        coverage = html.Section(
            [
                html.H2("Coverage", className="h5 mb-2"),
                html.Div(
                    [
                        dcc.Graph(
                            id=register("coverage_graph", "figure"),
                            responsive=True,
                            style={"height": "180px", "width": "100%"},
                            config={"displayModeBar": False, "scrollZoom": False},
                        ),
                        html.Aside(
                            id=register("coverage_metrics", "children"),
                            className="coverage-metric-stack d-flex flex-wrap gap-3 px-2",
                        ),
                    ],
                    className="analysis-card",
                    style={"backgroundColor": "#fff"},
                ),
            ]
        )
        coverage_row = html.Div(
            [coverage], className="analysis-grid analysis-grid--one-dimensional"
        )
        return [objective, cost, coverage_row, dcc.Store(id=IMPORTANCE_SELECTION_ID)]

    @staticmethod
    def load_outputs(
        run: AbstractRun,
        inputs: Dict[str, Any],
        outputs: Dict[str, Any],
    ) -> List[Any]:
        """Build all outputs for callers of the analysis API."""
        trials_figure = OneDimensionalAnalysis._trial_output(run, inputs, outputs)
        parameter = inputs["hyperparameter_name"]
        importance = _importances(run, inputs["objective_id"], outputs.get("importances"))
        coverage_figure, coverage_metrics = OneDimensionalAnalysis._coverage_output(run, parameter)
        return [
            OneDimensionalAnalysis._importance_output(
                run, parameter, importance, "objective", trials_figure.layout.margin.b
            ),
            trials_figure,
            OneDimensionalAnalysis._importance_output(run, parameter, importance, "cost"),
            OneDimensionalAnalysis._duration_output(
                run, inputs, outputs["elite_threshold"] if inputs.get("mark_elite") else None
            ),
            coverage_figure,
            coverage_metrics,
        ]

    @staticmethod
    def _trial_output(
        run: AbstractRun, inputs: Dict[str, Any], outputs: Dict[str, Any]
    ) -> go.Figure:
        """Build the selected parameter's trial plot or variance view."""
        objective = run.get_objective(inputs["objective_id"])
        if objective is None:
            raise PreventUpdate

        hyperparameter_name = inputs["hyperparameter_name"]
        hyperparameter = run.configspace[hyperparameter_name]
        parameter_names = list(run.configspace.keys())
        display_parameter = _trial_display_parameter(hyperparameter)
        trials = pd.DataFrame(outputs["trials"])
        summary = pd.DataFrame(outputs["summary"])
        if not summary.empty and "objective_max" not in summary:
            # Cached results from the alternate scatterplot omitted the per-bin maximum.
            records, _, _ = _summarize_trials(
                trials, display_parameter, objective.optimize, inputs["elite_proportion"]
            )
            summary = pd.DataFrame(records)
        tail_percent = int(round(100 * outputs["tail_quantile"]))
        label = objective_display_name(objective.name)

        trials_figure = _cached_trials_figure(
            run,
            inputs["objective_id"],
            hyperparameter_name,
            lambda: _trials_figure(
                trials,
                display_parameter,
                hyperparameter_name,
                label,
                get_color(parameter_names.index(hyperparameter_name)),
            ),
            objective_label=label,
        )
        _add_performance_summary(
            trials_figure,
            trials,
            summary,
            display_parameter,
            tail_percent,
        )
        _add_bin_means(trials_figure, summary)
        elite_threshold = outputs["elite_threshold"]
        meets_threshold = ge if objective.optimize == "upper" else le
        elite_mask = meets_threshold(trials["objective"], elite_threshold)
        elite_trials = trials.loc[elite_mask]
        elite_values = elite_trials["hyperparameter_value"]
        base_trace = trials_figure.data[0]
        base_trace.meta = {
            "elite_mask": elite_mask.tolist(),
            "trial_opacity": base_trace.marker.opacity,
        }
        _add_elite_range(trials_figure, elite_values)
        mark_elite = inputs.get("mark_elite", False)
        if mark_elite and not elite_trials.empty:
            trials_figure.add_trace(
                go.Scatter(
                    x=(
                        elite_values.map(str)
                        if trials_figure.layout.xaxis.type == "category"
                        else elite_values
                    ),
                    y=elite_trials["objective"],
                    mode="markers",
                    name="Elite trials",
                    showlegend=False,
                    marker=elite_trial_marker(base_trace.marker.color),
                    customdata=elite_trials[["trial_number"]],
                    hovertemplate=base_trace.hovertemplate,
                )
            )

        save_image(trials_figure, "one_dimensional_trials.pdf")

        if (inputs.get("variance_view_clicks") or 0) % 2:
            variance_data = _conditional_variance(run, inputs["objective_id"], hyperparameter_name)
            trials_figure = _variance_figure(hyperparameter, variance_data, parameter_names)
        return trials_figure

    @staticmethod
    def _importance_output(
        run: AbstractRun,
        parameter: str,
        importance: Dict[str, Any],
        target: str,
        margin_bottom: int = TRIAL_PLOT_BOTTOM_MARGIN,
    ) -> go.Figure:
        """Build an importance plot with the current parameter highlighted."""
        figure = importance_bar_figure(
            run,
            importance[target],
            f"{target.title()} Importance",
            importance["errors"].get(target),
            selected_parameter=parameter,
        )
        figure.update_layout(height=None)
        if target == "objective":
            figure.update_layout(margin_b=margin_bottom)
        return figure

    @staticmethod
    def _duration_output(
        run: AbstractRun, inputs: Dict[str, Any], elite_threshold: Optional[float]
    ) -> go.Figure:
        """Build the duration plot using only recorded trials."""
        hyperparameter_name = inputs["hyperparameter_name"]
        timed_trials = _timed_trials(run, inputs["objective_id"])
        elite_timed_trials = None
        if elite_threshold is not None:
            objective = run.get_objective(inputs["objective_id"])
            assert objective is not None
            meets_threshold = ge if objective.optimize == "upper" else le
            elite_timed_trials = [
                row
                for row in timed_trials
                if row["configuration"].get(hyperparameter_name) is not None
                and meets_threshold(row["objective"], elite_threshold)
            ]
        duration_figure = parameter_figure(
            run, timed_trials, hyperparameter_name, show_trend=True, elite_rows=elite_timed_trials
        )
        duration_figure.update_layout(height=None)
        return duration_figure

    @staticmethod
    def _coverage_output(run: AbstractRun, hyperparameter_name: str) -> Tuple[go.Figure, List[Any]]:
        """Build the coverage plot and its accompanying metrics."""
        _, coverage_rows = _prepared_coverage(run)
        coverage_row = next(row for row in coverage_rows if row["name"] == hyperparameter_name)
        discrete = coverage_row["cardinality"] is not None
        coverage_figure = univariate_preview_figure(coverage_row, show_gap_percentage=not discrete)
        coverage_metrics = []
        if discrete:
            cardinality = coverage_row["cardinality"]
            coverage_metrics = [
                _metric("Values Observed", f"{coverage_row['unique']} / {cardinality}"),
                _metric("Unseen Values", coverage_row["unseen_count"]),
            ]
            if coverage_row["type"] not in ("categorical", "constant"):
                largest_gap = coverage_row["largest_missing_run"] / cardinality
                coverage_metrics.insert(0, _metric("Largest Gap", f"{largest_gap:.2%}"))
        elif coverage_row["unique"]:
            largest_gap = coverage_row["max_gap"]
            # N distinct observations divide the sampling interval into N + 1 gaps.
            reference_gap = 1 / (coverage_row["unique"] + 1)
            coverage_metrics = [
                _metric("Largest Gap", f"{largest_gap:.2%}"),
                _metric("Equidistant Gap (Ref)", f"{reference_gap:.2%}"),
                _metric("Gap Ratio", f"{largest_gap / reference_gap:.1f}×"),
            ]
        return coverage_figure, coverage_metrics
