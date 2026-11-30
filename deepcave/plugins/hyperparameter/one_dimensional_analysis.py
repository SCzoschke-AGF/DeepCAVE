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

from typing import Any, Callable, Dict, List, Optional, Tuple

from collections import OrderedDict
from operator import ge, le
from threading import RLock

import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.graph_objs as go
from ConfigSpace.hyperparameters import Hyperparameter, NumericalHyperparameter
from dash import ctx, dcc, html
from dash.development.base_component import Component
from dash.exceptions import PreventUpdate

from deepcave import config
from deepcave.plugins.cost_efficiency import (
    elite_trial_marker,
    importance_bar_figure,
    parameter_figure,
)
from deepcave.plugins.dynamic import DynamicPlugin
from deepcave.plugins.hyperparameter.analysis_utils import (
    _collect_trials,
    _get_objectives_without_time,
    _group_parameter_values,
    _is_optuna_run_or_group,
)
from deepcave.plugins.hyperparameter.coverage_views import _metric, univariate_preview_figure
from deepcave.plugins.hyperparameter.search_space_coverage import _prepared as _prepared_coverage
from deepcave.runs import AbstractRun
from deepcave.runs.group import Group
from deepcave.utils.global_objective import objective_display_name
from deepcave.utils.analysis_layout import analysis_toolbar_item, style_analysis
from deepcave.utils.cost_efficiency import calculate_importances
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
TRIAL_FIGURE_CACHE_SIZE = 8

_TRIAL_FIGURE_CACHE: "OrderedDict[Tuple[Any, ...], Dict[str, Any]]" = OrderedDict()
_TRIAL_FIGURE_CACHE_LOCK = RLock()
_COST_DATA_CACHE: "OrderedDict[Tuple[Any, ...], Tuple[List[Dict[str, Any]], Dict[str, Any]]]" = (
    OrderedDict()
)


def clear_one_dimensional_figure_cache() -> None:
    """Clear reusable raw-trial figures and cost data."""
    with _TRIAL_FIGURE_CACHE_LOCK:
        _TRIAL_FIGURE_CACHE.clear()
        _COST_DATA_CACHE.clear()


def _cost_data(
    run: AbstractRun, objective_id: int, importances: Optional[Dict[str, Any]] = None
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Reuse timed trials and importance estimates across parameter and elite selections."""
    key = _trial_figure_cache_key(run, objective_id, "")
    with _TRIAL_FIGURE_CACHE_LOCK:
        if key is not None and key in _COST_DATA_CACHE:
            _COST_DATA_CACHE.move_to_end(key)
            return _COST_DATA_CACHE[key]
        rows = extract_trial_data(run, objective_id)
        sources = run.runs if isinstance(run, Group) else [run]
        for row in rows:
            row["configuration"] = dict(sources[row["source_index"]].get_config(row["config_id"]))
        if importances is None:
            importances = calculate_importances(run, rows, objective_id=objective_id)
        result = rows, importances
        if key is not None:
            _COST_DATA_CACHE[key] = result
            while len(_COST_DATA_CACHE) > TRIAL_FIGURE_CACHE_SIZE:
                _COST_DATA_CACHE.popitem(last=False)
        return result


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
        margin_b=96,
        legend={
            "title": {"text": "Show lines:", "side": "left"},
            "orientation": "h",
            "x": 0,
            "xanchor": "left",
            "y": 0.02,
            "yref": "container",
            "yanchor": "bottom",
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
        text="Elite range",
        hovertext=details,
        yref="paper",
        y=1,
        yshift=21,
        yanchor="bottom",
        showarrow=False,
        font=dict(size=11, color=ELITE_RANGE_COLOR),
        **label_position,
    )


class OneDimensionalAnalysis(DynamicPlugin):
    """Visualize one-dimensional objective and elite behavior for an Optuna study."""

    id = "one_dimensional_analysis"
    processing_version = 2
    name = "1-D Analyses"
    icon = "fas fa-chart-bar"
    help = "plugins/one_dimensional_analysis.html"
    activate_run_selection = True
    main_objective_input = "objective_id"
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
        """Collect trials and calculate bin-level summaries."""
        objective = run.get_objective(inputs["objective_id"])
        if objective is None:
            raise PreventUpdate

        hyperparameter_name = inputs["hyperparameter_name"]
        hyperparameter = run.configspace[hyperparameter_name]
        elite_proportion = float(inputs["elite_proportion"])
        if not 0.01 <= elite_proportion <= 0.99:
            raise ValueError("Elite trial proportion must be between 0.01 and 0.99.")

        trials = _collect_trials(run, inputs["objective_id"], [hyperparameter_name])
        if trials.empty:
            raise ValueError("No successful trials are available for this analysis.")

        trials = trials.rename(columns={hyperparameter_name: "hyperparameter_value"})
        trials = trials.sort_values("trial_number").reset_index(drop=True)
        summary, tail_quantile, elite_threshold = _summarize_trials(
            trials,
            hyperparameter,
            objective.optimize,
            elite_proportion,
        )
        _, importances = _cost_data(run, inputs["objective_id"])
        return {
            "importances": importances,
            "trials": trials.to_dict(orient="records"),
            "summary": summary,
            "tail_quantile": tail_quantile,
            "elite_threshold": elite_threshold,
        }

    @staticmethod
    def get_output_layout(register: Callable) -> List[Any]:
        """Group the plots under Objective, Cost and Coverage headings."""
        sections = []
        for title, importance, detail in (
            ("Objective", "importance_graph", "trials_graph"),
            ("Cost", "cost_importance", "parameter_duration"),
        ):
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
            sections.append(
                html.Section(
                    [
                        html.H2(title, className="h5 mb-2"),
                        html.Div(cards, className="analysis-grid analysis-grid--one-dimensional"),
                    ],
                    className="mb-3",
                )
            )
        coverage = html.Section(
            [
                html.H2("Coverage", className="h5 mb-2"),
                html.Div(
                    [
                        dcc.Graph(
                            id=register("coverage_graph", "figure"),
                            responsive=True,
                            style={"height": "180px", "flex": "1 1 65%", "minWidth": 0},
                            config={"displayModeBar": False, "scrollZoom": False},
                        ),
                        html.Aside(
                            id=register("coverage_metrics", "children"),
                            className="coverage-metric-stack",
                        ),
                    ],
                    className="analysis-card d-flex flex-wrap align-items-center gap-3",
                    style={"backgroundColor": "#fff"},
                ),
            ]
        )
        return [*sections, coverage]

    @staticmethod
    def load_outputs(
        run: AbstractRun,
        inputs: Dict[str, Any],
        outputs: Dict[str, Any],
    ) -> List[Any]:
        """Build the figures and coverage metrics for the selected hyperparameter."""
        objective = run.get_objective(inputs["objective_id"])
        if objective is None:
            raise PreventUpdate

        hyperparameter_name = inputs["hyperparameter_name"]
        hyperparameter = run.configspace[hyperparameter_name]
        trials = pd.DataFrame(outputs["trials"])
        summary = pd.DataFrame(outputs["summary"])
        tail_percent = int(round(100 * outputs["tail_quantile"]))
        label = objective_display_name(objective.name)

        trials_figure = _cached_trials_figure(
            run,
            inputs["objective_id"],
            hyperparameter_name,
            lambda: _trials_figure(
                trials,
                hyperparameter,
                hyperparameter_name,
                label,
                get_color(list(run.configspace.keys()).index(hyperparameter_name)),
            ),
            objective_label=label,
        )
        _add_performance_summary(
            trials_figure,
            trials,
            summary,
            hyperparameter,
            tail_percent,
        )
        _add_bin_means(trials_figure, summary)
        elite_threshold = outputs["elite_threshold"]
        meets_threshold = ge if objective.optimize == "upper" else le
        elite_trials = trials.loc[meets_threshold(trials["objective"], elite_threshold)]
        elite_values = elite_trials["hyperparameter_value"]
        _add_elite_range(trials_figure, elite_values)
        mark_elite = inputs.get("mark_elite", False)
        if mark_elite and not elite_trials.empty:
            base_trace = trials_figure.data[0]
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

        timed_trials, importance = _cost_data(
            run, inputs["objective_id"], outputs.get("importances")
        )
        importance_figure = importance_bar_figure(
            run,
            importance["objective"],
            "Objective Importance",
            importance["errors"].get("objective"),
            selected_parameter=hyperparameter_name,
        )
        importance_figure.update_layout(height=None, margin_b=trials_figure.layout.margin.b)
        cost_figure = importance_bar_figure(
            run,
            importance["cost"],
            "Cost Importance",
            importance["errors"].get("cost"),
            selected_parameter=hyperparameter_name,
        )
        elite_timed_trials = (
            [
                row
                for row in timed_trials
                if row["configuration"].get(hyperparameter_name) is not None
                and meets_threshold(row["objective"], elite_threshold)
            ]
            if mark_elite
            else None
        )
        duration_figure = parameter_figure(
            run, timed_trials, hyperparameter_name, show_trend=True, elite_rows=elite_timed_trials
        )
        cost_figure.update_layout(height=None)
        duration_figure.update_layout(height=None)
        _, coverage_rows = _prepared_coverage(run)
        coverage_row = next(row for row in coverage_rows if row["name"] == hyperparameter_name)
        discrete = coverage_row["cardinality"] is not None
        coverage_figure = univariate_preview_figure(coverage_row, show_gap_percentage=True)
        coverage_metrics = []
        if not discrete and coverage_row["unique"]:
            largest_gap = coverage_row["max_gap"]
            # N distinct observations divide the sampling interval into N + 1 gaps.
            reference_gap = 1 / (coverage_row["unique"] + 1)
            coverage_metrics = [
                _metric("Largest Gap", f"{largest_gap:.2%}"),
                _metric("Equidistant Gap (Ref)", f"{reference_gap:.2%}"),
                _metric("Gap Ratio", f"{largest_gap / reference_gap:.1f}×"),
            ]
        return [
            importance_figure,
            trials_figure,
            cost_figure,
            duration_figure,
            coverage_figure,
            coverage_metrics,
        ]
