"""Single-run objective summary with trial duration and fANOVA total effects."""

from typing import Any, Callable, Dict, List, Optional

import math
from bisect import insort
from decimal import Decimal

import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import ClientsideFunction, Input, Output, dcc, html
from dash.development.base_component import Component
from plotly.subplots import make_subplots

from lighthouse import config, interactive
from lighthouse.plugins.cost_efficiency import importance_bar_figure, importance_figures
from lighthouse.plugins.objective.cost_over_time import CostOverTime, performance_cost_data
from lighthouse.plugins.objective.performance_cost import PerformanceCost
from lighthouse.runs import AbstractRun
from lighthouse.runs.group import Group
from lighthouse.utils.global_objective import objective_display_names
from lighthouse.utils.analysis_layout import analysis_card, analysis_graph, style_analysis_panel
from lighthouse.utils.cost_efficiency import (
    calculate_importances,
    importance_comparison,
    select_elite_indices,
)
from lighthouse.utils.layout import get_select_options
from lighthouse.utils.styled_plotty import get_color, save_image


IMPORTANCE_OPTIONS = [
    {"label": "Objective Importance", "value": "objective"},
    {"label": "Cost Importance", "value": "cost"},
    {"label": "Cost vs. Objective Importance", "value": "comparison"},
]
GRAPH_ID = "run_overview-graph-output"
HIGHLIGHT_ID = "run_overview-highlight_mode-input"
TOP_PERCENT_ID = "run_overview-top_percent-input"
COST_IMPORTANCE_LABEL = "Cost Total Effect Importance"
OBJECTIVE_IMPORTANCE_LABEL = "Objective Total Effect Importance"


def _elite_band_figure(
    run: AbstractRun, rows: List[Dict[str, Any]], objective_id: int, percent: float
) -> go.Figure:
    """Plot the elite objective bounds after each completed trial."""
    objective = run.get_objective(objective_id)
    maximize = objective.optimize == "upper"
    completed = sorted(rows, key=lambda row: run.history[row["history_id"]].end_time)
    elite_fraction = Decimal(str(percent)) / 100
    ranked: List[float] = []
    lower, upper = [], []
    for count, row in enumerate(completed, start=1):
        insort(ranked, row["objective"])
        elite_count = max(1, int(count * elite_fraction))
        lower.append(ranked[-elite_count] if maximize else ranked[0])
        upper.append(ranked[-1] if maximize else ranked[elite_count - 1])

    figure = go.Figure()
    trial_numbers = list(range(1, len(completed) + 1))
    for name, values, color in (
        ("Max", upper, get_color(0)),
        ("Min", lower, "#1e3a8a"),
    ):
        figure.add_scatter(
            x=trial_numbers,
            y=values,
            name=name,
            mode="lines" if len(completed) > 1 else "markers",
            line={"color": color, "dash": "solid"},
        )
    style_analysis_panel(figure, height=500, bottom=65, show_legend=bool(completed))
    figure.update_xaxes(title_text="Completed trials", dtick=1 if len(completed) < 10 else None)
    figure.update_yaxes(title_text=objective_display_names(run)[objective_id], automargin=True)
    if not completed:
        figure.add_annotation(
            text="No valid completed trials available.",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
        )
    return figure


class RunOverview(CostOverTime):
    """Summarize the globally selected run without additional comparison runs."""

    id = "run_overview"
    processing_version = 2
    name = "Run Overview"
    activate_run_selection = True
    allow_additional_runs = False
    output_view_inputs = (("top_percent", TOP_PERCENT_ID, "value"),)

    @interactive
    def register_callbacks(self) -> None:
        """Update the performance graph locally when its highlighting changes."""
        from lighthouse import app

        super().register_callbacks()
        app.clientside_callback(
            ClientsideFunction(namespace="runOverview", function_name="highlight"),
            Output(GRAPH_ID, "figure"),
            Input(self.get_internal_output_id("graph_base"), "data"),
            Input(HIGHLIGHT_ID, "value"),
            Input(TOP_PERCENT_ID, "value"),
        )

    def _process_raw_outputs(
        self,
        inputs: Dict[str, Any],
        raw_outputs: Dict[str, Any],
        selected_runs: Optional[List[AbstractRun]] = None,
        view_inputs: Optional[Dict[str, Any]] = None,
    ) -> Any:
        return super()._process_raw_outputs(
            inputs, raw_outputs, selected_runs, {**(view_inputs or {}), "browser_highlight": True}
        )

    @staticmethod
    def check_run_compatibility(run: AbstractRun) -> bool:
        """Accept individual runs supported by the shared trajectory analysis."""
        return not isinstance(run, Group)

    def check_runs_compatibility(self, runs: List[AbstractRun]) -> None:
        """Initialize objective and budget controls from the active run."""
        if not runs:
            return
        run = runs[0]
        self.objective_options = get_select_options(
            objective_display_names(run), run.get_objective_ids()
        )
        self.budget_options = get_select_options(run.get_budgets(human=True), run.get_budget_ids())

    @staticmethod
    def get_input_layout(register: Callable) -> List[Component]:
        """Select trial highlighting and its top-percent threshold in a compact toolbar."""
        return [
            html.Div(
                [
                    dbc.Select(
                        id=register("budget_id", ["value", "options"], type=int),
                        style={"display": "none"},
                    ),
                    html.Div(
                        "Highlight",
                        className="multi-metrics-field__label mb-0",
                    ),
                    dcc.Tabs(
                        id=HIGHLIGHT_ID,
                        value="pareto",
                        persistence=True,
                        persistence_type="local",
                        mobile_breakpoint=0,
                        className="importances-tab-list",
                        content_style={"display": "none"},
                        children=[
                            dcc.Tab(
                                label=label,
                                value=value,
                                className="importances-tab",
                                selected_className="importances-tab-selected",
                            )
                            for label, value in (
                                ("None", "none"),
                                ("Pareto front", "pareto"),
                                ("Elite trials", "top"),
                            )
                        ],
                    ),
                    html.Div(
                        [
                            dbc.InputGroup(
                                [
                                    dbc.InputGroupText("Elite trials (top N %)"),
                                    dbc.Input(
                                        id=TOP_PERCENT_ID,
                                        type="number",
                                        min=0.1,
                                        max=100,
                                        step=0.1,
                                        value=5,
                                        persistence=True,
                                        persistence_type="local",
                                    ),
                                ],
                                size="sm",
                                className="flex-nowrap",
                                style={"width": "12rem", "maxWidth": "100%"},
                            ),
                            dbc.Switch(
                                id=register("deactivate_tooltips", "value", filter=True),
                                label="Hide tooltips",
                                value=True,
                                className="mb-0",
                            ),
                        ],
                        className="ms-auto d-flex flex-wrap justify-content-end align-items-center gap-2",
                    ),
                ],
                className=(
                    "analysis-toolbar cost-over-time-toolbar "
                    "d-flex flex-wrap align-items-center gap-2"
                ),
            )
        ]

    @staticmethod
    def get_filter_layout(register: Callable) -> List[Component]:
        """Register the cached-data view selector rendered below the importance plot."""
        register("importance_view", ["value", "options"])
        return []

    def load_inputs(self) -> Dict[str, Any]:
        """Reuse the objective and budget defaults with objective importance selected."""
        inputs = super().load_inputs()
        inputs.pop("elite_fraction")
        inputs.pop("show_pareto")
        inputs["deactivate_tooltips"] = {"value": True}
        inputs["importance_view"] = {
            "value": "objective",
            "options": IMPORTANCE_OPTIONS,
        }
        return inputs

    @staticmethod
    def process(run: AbstractRun, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Estimate objective and duration total effects from the selected trials."""
        outputs = {"performance_cost": performance_cost_data(run, inputs)}
        rows = [dict(row) for row in outputs["performance_cost"]["trials"]]
        for row in rows:
            row["configuration"] = dict(run.get_config(row["config_id"]))
        outputs["importances"] = calculate_importances(
            run, rows, objective_id=inputs["objective_id"], total_effect=True
        )
        return outputs

    @staticmethod
    def get_output_layout(register: Callable) -> Component:  # type: ignore[override]
        """Embed complete analysis figures so their native layout is preserved."""
        importance_view = html.Div(
            [
                html.Div("Importance", className="multi-metrics-field__label"),
                dbc.RadioItems(
                    id="run_overview-importance_view-input",
                    value="objective",
                    options=IMPORTANCE_OPTIONS,
                    className="multi-metrics-segmented",
                ),
            ],
            className="multi-metrics-field mx-3 mb-3",
        )
        return html.Div(
            [
                analysis_card(
                    "Performance vs. Computational Cost",
                    analysis_graph(GRAPH_ID, 500, config.FIGURE_DOWNLOAD_SCALE),
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            analysis_card(
                                "Total Effect Importance",
                                html.Div(
                                    [
                                        analysis_graph(
                                            register("objective_importance", "figure"),
                                            500,
                                            config.FIGURE_DOWNLOAD_SCALE,
                                        ),
                                        importance_view,
                                    ]
                                ),
                            ),
                            md=6,
                        ),
                        dbc.Col(
                            analysis_card(
                                "Elite Band Over Trials",
                                analysis_graph(
                                    register("elite_band", "figure"),
                                    500,
                                    config.FIGURE_DOWNLOAD_SCALE,
                                ),
                            ),
                            md=6,
                        ),
                    ],
                ),
                dcc.Store(id=register("graph_base", "data")),
            ]
        )

    @staticmethod
    def load_outputs(
        run: AbstractRun, inputs: Dict[str, Any], outputs: Dict[str, Any]
    ) -> Dict[str, Any]:  # type: ignore[override]
        """Combine trial duration and objective distribution above feature importance."""
        importance = outputs["importances"]
        importance_view = inputs.get("importance_view", "objective")
        if importance_view == "comparison":
            _, importance_figure = importance_figures(
                run,
                {
                    "importances": importance,
                    "comparison": importance_comparison(
                        importance["cost"], importance["objective"]
                    ),
                },
                cost_label=COST_IMPORTANCE_LABEL,
                objective_label=OBJECTIVE_IMPORTANCE_LABEL,
            )
        else:
            target = "cost" if importance_view == "cost" else "objective"
            importance_figure = importance_bar_figure(
                run,
                importance[target],
                COST_IMPORTANCE_LABEL if target == "cost" else OBJECTIVE_IMPORTANCE_LABEL,
                importance["errors"].get(target),
            )
        rows = outputs["performance_cost"]["trials"]
        percent = min(100, max(0.1, float(inputs.get("top_percent") or 5)))
        elite_band = _elite_band_figure(run, rows, inputs["objective_id"], percent)
        lower_outputs = {
            "objective_importance": {"figure": importance_figure},
            "elite_band": {"figure": elite_band},
        }
        browser_highlight = inputs.get("browser_highlight", False)
        highlight_mode = "pareto" if browser_highlight else inputs.get("highlight_mode", "pareto")
        deactivate_tooltips = inputs.get("deactivate_tooltips", True)
        performance = PerformanceCost.load_outputs(
            run,
            {
                **inputs,
                "show_pareto": highlight_mode == "pareto",
                "deactivate_tooltips": True,
            },
            outputs["performance_cost"],
        )
        top_threshold = None
        if highlight_mode == "top" and rows:
            objective = run.get_objective(inputs["objective_id"])
            indices = select_elite_indices(
                rows, fraction=percent / 100, maximize=objective.optimize == "upper"
            )
            elite_values = [rows[index]["objective"] for index in indices]
            top_threshold = (
                min(elite_values) if objective.optimize == "upper" else max(elite_values)
            )
            trials = performance.data[0]
            performance.add_trace(
                go.Scatter(
                    x=[trials.x[index] for index in indices],
                    y=[trials.y[index] for index in indices],
                    customdata=[trials.customdata[index] for index in indices],
                    hoverinfo="none",
                    mode="markers",
                    marker={"color": get_color(0), "size": 9},
                    name=f"Top {percent:g}%",
                )
            )
        figure = make_subplots(
            rows=1,
            cols=2,
            shared_yaxes=True,
            column_widths=[0.8, 0.18],
            horizontal_spacing=0.02,
        )
        figure.update_layout(performance.layout)
        figure.update_layout(height=500)
        for trace in performance.data:
            figure.add_trace(trace, row=1, col=1)
        values = [row["objective"] for row in outputs["performance_cost"]["trials"]]
        color = get_color(0)
        figure.add_trace(
            go.Histogram(
                y=values,
                orientation="h",
                nbinsy=40,
                name="Trials",
                showlegend=False,
                marker={
                    "color": color,
                    "cornerradius": "25%",
                    "line": {"color": "#4f46b8", "width": 1},
                },
                hovertemplate="Objective: %{y}<br>Trials: %{x}<extra></extra>",
            ),
            row=1,
            col=2,
        )
        figure.update_xaxes(
            title_text="Trials",
            showticklabels=False,
            ticks="",
            showgrid=False,
            rangemode="tozero",
            row=1,
            col=2,
        )
        figure.update_yaxes(
            title_text=None, showticklabels=False, ticks="", row=1, col=2
        )
        if values:
            objective = run.get_objective(inputs["objective_id"])
            best_value = max(values) if objective.optimize == "upper" else min(values)
            markers = [(best_value, f"{best_value:.6g}")]
            if top_threshold is not None and top_threshold != best_value:
                markers.append((top_threshold, f"{top_threshold:.6g}"))
            lower_marker = min(value for value, _ in markers) if len(markers) > 1 else None
            for value, label in markers:
                if highlight_mode in ("none", "pareto"):
                    best_duration = min(
                        row["duration"] for row in rows if row["objective"] == value
                    )
                    durations = [row["duration"] for row in rows]
                    logarithmic = figure.layout.xaxis.type == "log"
                    axis_values = (
                        [math.log10(duration) for duration in durations]
                        if logarithmic else durations
                    )
                    lower, upper = min(axis_values), max(axis_values)
                    padding = (upper - lower) * 0.05 if upper > lower else 0.5
                    # Fix the right edge so the data-anchored line joins the histogram exactly.
                    figure.update_xaxes(range=[lower - padding, upper + padding], row=1, col=1)
                    right_edge = 10 ** (upper + padding) if logarithmic else upper + padding
                    figure.add_shape(
                        type="line",
                        x0=best_duration,
                        x1=right_edge,
                        xref="x",
                        y0=value,
                        y1=value,
                        yref="y",
                        line={"dash": "dash", "color": color},
                    )
                figure.add_shape(
                    type="line",
                    x0=figure.layout.xaxis.domain[1] if highlight_mode in ("none", "pareto") else 0,
                    x1=1,
                    xref="paper",
                    y0=value,
                    y1=value,
                    yref="y",
                    line={"dash": "dash", "color": color},
                )
                figure.add_annotation(
                    text=label,
                    x=figure.layout.xaxis2.domain[0],
                    xref="paper",
                    xanchor="left",
                    y=value,
                    yref="y",
                    yanchor="top" if value == lower_marker else "bottom",
                    yshift=-6 if value == lower_marker else 6,
                    showarrow=False,
                    font={"color": color, "size": 12},
                    bgcolor="rgba(255,255,255,0.85)",
                    borderpad=2,
                )
            if top_threshold is not None and top_threshold != best_value:
                figure.add_annotation(
                    text=f"Δ {abs(best_value - top_threshold):.6g}",
                    x=1,
                    xref="paper",
                    xanchor="right",
                    y=(best_value + top_threshold) / 2,
                    yref="y",
                    yanchor="middle",
                    showarrow=False,
                    font={"color": color, "size": 12},
                    bgcolor="rgba(255,255,255,0.85)",
                    borderpad=2,
                )
        if deactivate_tooltips:
            figure.update_layout(hovermode=False)
            importance_figure.update_layout(hovermode=False)
            elite_band.update_layout(hovermode=False)
        save_image(figure, "run_overview.pdf")
        if browser_highlight:
            elite_order = []
            if rows:
                elite_order = select_elite_indices(
                    rows, fraction=1, maximize=objective.optimize == "upper"
                )
                figure.add_trace(
                    go.Scatter(
                        mode="markers",
                        marker=performance.data[1].marker,
                        hoverinfo="none",
                        visible=False,
                    ),
                    row=1,
                    col=1,
                )
            figure.update_layout(
                meta={"elite_order": elite_order},
                uirevision=f"{run.id}:{inputs['objective_id']}:{inputs['budget_id']}",
            )
            return {
                "graph_base": {"data": figure},
                **lower_outputs,
            }
        return {
            "graph": {"figure": figure},
            **lower_outputs,
        }
