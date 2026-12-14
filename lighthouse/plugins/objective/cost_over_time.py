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

#  noqa: D400
"""
# CostOverTime

This module provides utilities for visualizing the cost over time.

Visualized changes can be regarding to number of configurations or time.
It includes a corresponding plugin class.

## Classes
    - CostOverTime: A plugin to provide a visualization for the cost over time.
"""

from typing import Any, Callable, Dict, List, Optional

import dash_bootstrap_components as dbc
import numpy as np
import plotly.graph_objs as go
from dash import dcc, html
from dash.development.base_component import Component
from dash.exceptions import PreventUpdate
from plotly.subplots import make_subplots

from lighthouse import config, interactive
from lighthouse.constants import COMBINED_BUDGET
from lighthouse.plugins.cost_efficiency import elite_figure
from lighthouse.plugins.dynamic import DynamicPlugin
from lighthouse.plugins.objective.performance_cost import PerformanceCost
from lighthouse.runs import AbstractRun
from lighthouse.runs.exceptions import NotMergeableError
from lighthouse.runs.status import Status
from lighthouse.utils.global_objective import (
    apply_main_objective_direction,
    is_user_attr_objective,
    objective_display_name,
    objective_display_names,
    resolve_main_objective_id,
)
from lighthouse.utils.analysis_layout import (
    analysis_card,
    analysis_graph,
    analysis_toolbar_item,
    style_analysis,
    style_analysis_panel,
)
from lighthouse.utils.layout import get_select_options
from lighthouse.utils.performance_cost import (
    extract_trial_data,
    filter_trial_data,
    prepare_plot_data,
)
from lighthouse.utils.run_comparison import (
    DISTRIBUTION_MODE_ID,
    SEARCH_SPACE_HEIGHT,
    STATE_ID,
    comparison_layout,
    comparison_state,
    prepare_distribution,
    register_comparison_callbacks,
    search_space_figure,
)
from lighthouse.utils.styled_plotty import (
    get_hovertext_from_config,
    save_image,
)


def performance_cost_data(run: AbstractRun, inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Reuse valid trial durations and the selected trajectory budget for cost comparisons."""
    objective = run.get_objective(inputs["objective_id"])
    assert objective is not None
    budget = run.get_budget(inputs["budget_id"])
    rows = extract_trial_data(run, inputs["objective_id"])
    if budget == COMBINED_BUDGET:
        highest = {}
        for row in rows:
            highest[row["config_id"]] = max(
                highest.get(row["config_id"], row["budget"]), row["budget"]
            )
        rows = [row for row in rows if row["budget"] == highest[row["config_id"]]]
    else:
        rows = filter_trial_data(rows, budget)
    return prepare_plot_data(rows, maximize=objective.optimize == "upper")


def _derived_objective_direction(run: AbstractRun, state: Dict[str, Any]) -> Dict[int, str]:
    """Return the sidebar's direction override for a derived metric in this run."""
    value, direction = state.get("value"), state.get("direction")
    if is_user_attr_objective(value) and direction in ("upper", "lower"):
        objective_id = resolve_main_objective_id(run, value)
        if objective_id is not None:
            return {objective_id: direction}
    return {}


def _matching_objective_id(
    run: AbstractRun, name: str, direction: str, state: Dict[str, Any]
) -> Optional[int]:
    overrides = _derived_objective_direction(run, state)
    return next(
        (
            index
            for index, objective in enumerate(run.get_objectives())
            if objective.name == name and overrides.get(index, objective.optimize) == direction
        ),
        None,
    )


class CostOverTime(DynamicPlugin):
    """
    A plugin to provide a visualization for the cost over time.

    Properties
    ----------
    objective_options : List[Dict[str, Any]]
        A list of dictionaries of the objective options.
    budget_options : List[Dict[str, Any]]
        A list of dictionaries of the budget options.
    """

    id = "cost_over_time"
    processing_version = 1
    main_objective_input = "objective_id"
    name = "Multi-Run Comparison"
    icon = "fas fa-chart-line"
    allow_additional_runs = True
    output_view_inputs = (("comparison_state", STATE_ID, "data"),)

    @interactive
    def register_callbacks(self) -> None:
        """Extend the existing selection callbacks with compact comparison controls."""
        super().register_callbacks()
        if self.allow_additional_runs:
            register_comparison_callbacks(self)

    def _process_raw_outputs(
        self,
        inputs: Dict[str, Dict[str, str]],
        raw_outputs: Dict[str, Any],
        selected_runs: Optional[List[AbstractRun]] = None,
        view_inputs: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Use responsive cards in the app while preserving the combined figure API."""
        return super()._process_raw_outputs(
            inputs,
            raw_outputs,
            selected_runs,
            {**(view_inputs or {}), "comparison_panels": True},
        )

    @property
    def optuna_runs(self) -> List[AbstractRun]:
        """Return the loaded Optuna studies available to this plugin."""
        return [run for run in self.runs if run.prefix == "Optuna"]

    @staticmethod
    def check_run_compatibility(run: AbstractRun) -> bool:
        """Accept individual Optuna studies as the global basis."""
        return run.prefix == "Optuna"

    @staticmethod
    def get_additional_run_input_layout(register: Callable) -> Component:
        """Display the primary and additional runs in one comparison panel."""
        return comparison_layout(register)

    def get_additional_run_candidates(
        self, active_run: AbstractRun, objective_state: Any = None
    ) -> List[AbstractRun]:
        """Return Optuna studies with the selected metric and the same budget stages."""
        return [
            run
            for run in self.optuna_runs
            if run.id != active_run.id
            and self.check_additional_run_compatibility(active_run, run, objective_state)
        ]

    def check_additional_run_compatibility(
        self, active_run: AbstractRun, candidate: AbstractRun, objective_state: Any = None
    ) -> bool:
        """Match the selected objective by name and optimization direction."""
        state = objective_state if isinstance(objective_state, dict) else {}
        objective_id = resolve_main_objective_id(active_run, state.get("value")) or 0
        objective = active_run.get_objective(objective_id)
        assert objective is not None
        direction = _derived_objective_direction(active_run, state).get(
            objective_id, objective.optimize
        )
        return (
            active_run.get_budgets(include_combined=False)
            == candidate.get_budgets(include_combined=False)
            and _matching_objective_id(candidate, objective.name, direction, state) is not None
        )

    def _apply_global_main_objectives(
        self, inputs: Dict[str, Any], runs: List[AbstractRun], state: Any
    ) -> Dict[str, Dict[str, Any]]:
        """Keep the primary metric fixed while assigning local objective IDs to other runs."""
        if not self.allow_additional_runs:
            return super()._apply_global_main_objectives(inputs, runs, state)

        primary, *additional = runs
        state = state if isinstance(state, dict) else {}
        value = state.get("value")
        primary_id = resolve_main_objective_id(primary, value) or 0
        inputs["objective_id"]["value"] = primary_id
        self.apply_global_main_objective(inputs, primary, state, include_cache_signature=True)
        objective = primary.get_objective(primary_id)
        assert objective is not None

        overrides = {}
        for run in additional:
            objective_id = _matching_objective_id(run, objective.name, objective.optimize, state)
            if objective_id is None:
                raise PreventUpdate
            if objective_id in _derived_objective_direction(run, state):
                apply_main_objective_direction(run, value, state.get("direction"))
            overrides[run.id] = {"objective_id": {**inputs["objective_id"], "value": objective_id}}
        return overrides

    def check_runs_compatibility(self, runs: List[AbstractRun]) -> None:
        """Populate the available objectives and budgets from the primary Optuna study."""
        if not runs or not self.check_run_compatibility(runs[0]):
            raise NotMergeableError("No Optuna studies are loaded.")
        primary = runs[0]
        self.objective_options = get_select_options(
            objective_display_names(primary), primary.get_objective_ids()
        )
        self.budget_options = get_select_options(
            primary.get_budgets(human=True), primary.get_budget_ids()
        )

    @staticmethod
    def get_input_layout(register: Callable) -> List[Component]:
        """
        Get the layout for the input block.

        Parameters
        ----------
        register : Callable
            Method to register (user) variables.
            The register_input function is located in the Plugin superclass.

        Returns
        -------
        List[Component]
            Layouts for the input block.
        """
        return [
            html.Div(
                [
                    dbc.Select(
                        id=register("budget_id", ["value", "options"], type=int),
                        style={"display": "none"},
                    ),
                    dbc.Checkbox(
                        id=register("show_pareto", "value", filter=True),
                        label="Pareto front",
                        value=True,
                        className="mb-0 cost-over-time__pareto",
                    ),
                    analysis_toolbar_item(
                        "Elite trials",
                        dbc.Select(
                            id=register("elite_fraction", "value", filter=True),
                            options=[
                                {"label": f"Top {percent}%", "value": str(percent / 100)}
                                for percent in (1, 5, 10, 20)
                            ],
                            value="0.05",
                        ),
                        width="10rem",
                    ),
                ],
                className="analysis-toolbar cost-over-time-toolbar",
            ),
        ]

    @staticmethod
    def get_filter_layout(register: Callable) -> List[Any]:
        """Return no separate filter card; the controls live in the comparison toolbar."""
        return []

    def load_inputs(self) -> Dict[str, Any]:
        """
        Load the content for the defined inputs in 'get_input_layout' and 'get_filter_layout'.

        This method is necessary to pre-load contents for the inputs.
        So, if the plugin is called for the first time or there are no results in the cache,
        the plugin gets its content from this method.

        Returns
        -------
        Dict[str, Any]
            The content to be filled.
        """
        return {
            "objective_id": {
                "options": self.objective_options,
                "value": self.objective_options[0]["value"],
            },
            "budget_id": {
                "options": self.budget_options,
                "value": (
                    self.budget_options[0]["value"]
                    if len(self.budget_options) == 1
                    else self.budget_options[-2]["value"]
                ),
            },
            "show_pareto": {"value": True},
            "elite_fraction": {"value": "0.05"},
        }

    @staticmethod
    def process(run, inputs) -> Dict[str, Any]:  # type: ignore
        """
        Return raw data based on a run and input data.

        Warning
        -------
        The returned data must be JSON serializable.

        Note
        ----
        The passed inputs are cleaned and therefore differs compared to 'load_inputs'
        or 'load_dependency_inputs'.
        Please see '_clean_inputs' for more information.

        Parameters
        ----------
        run : AbstractRun
            The selected run to process.
        inputs : Dict[str, Any]
            The input data.

        Returns
        -------
        Dict[str, Any]
            A serialized dictionary.
        """
        budget = run.get_budget(inputs["budget_id"])
        objective = run.get_objective(inputs["objective_id"])

        times, costs_mean, costs_std, ids, config_ids = run.get_trajectory(
            objective=objective, budget=budget
        )
        objective_id = run.get_objective_id(objective)
        objective_values = [
            float(trial.costs[objective_id])
            for trial in run.history
            if trial.status == Status.SUCCESS
            and trial.budget == budget
            and trial.costs[objective_id] is not None
            and np.isfinite(trial.costs[objective_id])
        ]

        return {
            "objective_id": objective_id,
            "times": times,
            "costs_mean": costs_mean,
            "costs_std": costs_std,
            "ids": ids,
            "config_ids": config_ids,
            "objective_values": objective_values,
            "performance_cost": performance_cost_data(run, inputs),
        }

    @staticmethod
    def get_output_layout(register: Callable) -> Component:
        """
        Get the layout for the output block.

        Parameters
        ----------
        register : Callable
            Method to register outputs.
            The register_output function is located in the Plugin superclass.

        Returns
        -------
        Component
            Responsive plot cards in comparison order.
        """
        distribution_source = register("distribution", "data")
        layout = html.Div(
            [
                analysis_card(
                    title,
                    analysis_graph(
                        (
                            distribution_source + "-graph"
                            if name == "distribution"
                            else register(name, "figure")
                        ),
                        420,
                        config.FIGURE_DOWNLOAD_SCALE,
                    ),
                )
                for name, title in (
                    ("distribution", "Objective Distribution"),
                    ("running_best", "Running Best"),
                    ("performance_cost", "Performance vs. Computational Cost"),
                    ("elite", "Elite Trials"),
                )
            ],
            className="run-comparison-grid",
        )
        header = layout.children[0].children[0]
        header.children = [
            html.Span(header.children),
            dbc.RadioItems(
                id=DISTRIBUTION_MODE_ID,
                options=[
                    {"label": "Count", "value": "count"},
                    {"label": "Probability", "value": "probability"},
                ],
                value="probability",
                className="multi-metrics-segmented run-comparison__distribution-mode",
            ),
        ]
        header.className += " run-comparison__distribution-header"
        layout.children[0].children.append(dcc.Store(id=distribution_source))
        search_space = analysis_graph(
            register("search_space", ["figure", "style"]),
            SEARCH_SPACE_HEIGHT,
            config.FIGURE_DOWNLOAD_SCALE,
        )
        layout.children.append(
            analysis_card(
                "Search Space Comparison",
                html.Div(search_space, className="run-comparison__search-space-scroll"),
                modifier="run-comparison__search-space",
            )
        )
        return layout

    @staticmethod
    def load_outputs(runs, inputs, outputs, *, trajectory_only=False) -> go.Figure:  # type: ignore
        """
        Read in the raw data and prepare them for the layout.

        Note
        ----
        The passed inputs are cleaned and therefore differs compared to 'load_inputs'
        or 'load_dependency_inputs'.
        Please see '_clean_inputs' for more information.

        Parameters
        ----------
        runs :
            The selected runs.
        inputs :
            The input and filter values from the user.
        outputs :
            The raw outputs from the runs.
        trajectory_only : bool, optional
            Render only the distribution and trajectory for embedding in other views.

        Returns
        -------
        go.Figure
            The output figure.
        """
        objective = None

        if not runs:
            return go.Figure()

        figure = make_subplots(
            rows=1 if trajectory_only else 2,
            cols=2,
            row_heights=[1] if trajectory_only else [0.45, 0.55],
            column_widths=[0.45, 0.55],
            subplot_titles=(
                ("Objective Distribution", "Running Best")
                if trajectory_only
                else (
                    "Objective Distribution",
                    "Running Best",
                    "Performance vs. Computational Cost",
                    "Elite Trials",
                )
            ),
            horizontal_spacing=0.1,
            vertical_spacing=0.15,
        )
        state = comparison_state([run.id for run in runs], inputs.get("comparison_state") or {})
        visible_cost_rows = []
        visible_elite_rows = []
        for run in runs:
            objective_id = outputs[run.id].get("objective_id", inputs["objective_id"])
            run_inputs = {**inputs, "objective_id": objective_id}
            objective = run.get_objective(objective_id)
            ids = outputs[run.id]["ids"]
            x = ids

            y = np.array(outputs[run.id]["costs_mean"])
            y_err = np.array(outputs[run.id]["costs_std"])
            y_upper = list(y + y_err)
            y_lower = list(y - y_err)
            y_list = list(y)

            hovertext = None
            hoverinfo = "skip"
            symbol = None
            mode = "lines"
            if len(run.history) > 0:
                hovertext = [
                    get_hovertext_from_config(run, trial.config_id, trial.budget)
                    for id, trial in enumerate(run.history)
                    if id in ids
                ]
                hoverinfo = "text"
                symbol = "circle"
                mode = "lines+markers"

            color = state["colors"][run.id]
            objective_values = outputs[run.id]["objective_values"]
            figure.add_trace(
                go.Histogram(
                    x=objective_values,
                    name=run.name,
                    marker_color=color,
                    opacity=0.55,
                    nbinsx=40,
                    bingroup="objective-distribution",
                    legendgroup=run.id,
                    showlegend=False,
                ),
                row=1,
                col=1,
            )
            if objective_values:
                best_value = (
                    max(objective_values)
                    if objective.optimize == "upper"
                    else min(objective_values)
                )
                figure.add_vline(
                    x=best_value,
                    line_dash="dash",
                    line_color=color,
                    name=run.id,
                    visible=run.id not in state["hidden"],
                    row=1,
                    col=1,
                )

            figure.add_trace(
                go.Scatter(
                    x=x,
                    y=y_list,
                    name=run.name,
                    line_shape="hv",
                    line=dict(color=color),
                    hovertext=hovertext,
                    hoverinfo=hoverinfo,
                    marker=dict(symbol=symbol, color=color),
                    mode=mode,
                    legendgroup=run.id,
                    showlegend=True,
                ),
                row=1,
                col=2,
            )

            # Older trajectory caches do not contain cost data. Populate this inexpensive
            # subset directly from the selected run without invalidating the trajectory cache.
            if not trajectory_only:
                cost_data = outputs[run.id].get("performance_cost")
                if cost_data is None:
                    cost_data = performance_cost_data(run, run_inputs)
                visible_cost_rows.extend(cost_data["trials"])
                if cost_data["trials"]:
                    cost_figure = PerformanceCost.load_outputs(run, run_inputs, cost_data)
                    for trace in cost_figure.data:
                        trace.legendgroup = run.id
                        trace.showlegend = False
                        trace.name = f"{run.name} · {trace.name}"
                        if trace.mode == "lines+markers":
                            trace.marker.color = color
                            trace.line.color = color
                        else:
                            trace.marker.color = color
                        figure.add_trace(trace, row=2, col=1)
                    elite, _summary = elite_figure(
                        run, run_inputs, cost_data["trials"], objective.optimize == "upper"
                    )
                    visible_elite_rows.extend(
                        {"duration": duration, "objective": value}
                        for duration, value in zip(elite.data[0].x, elite.data[0].y)
                    )
                    for trace in elite.data:
                        trace.legendgroup = run.id
                        trace.showlegend = False
                        trace.marker.color = color
                        if trace.mode == "lines+markers":
                            trace.line.color = color
                        trace.name = f"{run.name} · {trace.name}"
                        figure.add_trace(trace, row=2, col=2)

            figure.add_trace(
                go.Scatter(
                    x=x,
                    y=y_upper,
                    mode="lines",
                    line=dict(color=color, width=0),
                    line_shape="hv",
                    hoverinfo="skip",
                    showlegend=False,
                    legendgroup=run.id,
                    marker=dict(symbol=None),
                ),
                row=1,
                col=2,
            )

            figure.add_trace(
                go.Scatter(
                    x=x,
                    y=y_lower,
                    mode="lines",
                    fill="tonexty",
                    fillcolor=color.rsplit(",", 1)[0] + ", 0.2)",
                    line=dict(color=color, width=0),
                    line_shape="hv",
                    hoverinfo="skip",
                    showlegend=False,
                    legendgroup=run.id,
                    marker=dict(symbol=None),
                ),
                row=1,
                col=2,
            )

        for trace in figure.data:
            trace.visible = trace.legendgroup not in state["hidden"]
            trace.meta = {
                "run_id": trace.legendgroup,
                "comparison_opacity": trace.opacity if trace.opacity is not None else 1,
            }

        if objective is None:
            raise PreventUpdate

        figure.update_xaxes(title_text=objective_display_name(objective.name), row=1, col=1)
        figure.update_yaxes(title_text="Trials", row=1, col=1)
        figure.update_xaxes(
            title_text="Number of evaluated trials", type="linear", row=1, col=2
        )
        figure.update_yaxes(title_text=objective_display_name(objective.name), row=1, col=2)
        if not trajectory_only:
            figure.update_xaxes(
                title_text="Trial duration [s]",
                type=prepare_plot_data(visible_cost_rows)["xaxis_type"],
                row=2,
                col=1,
            )
            figure.update_yaxes(title_text=objective_display_name(objective.name), row=2, col=1)
            figure.update_xaxes(
                title_text="Trial duration [s]",
                type=prepare_plot_data(visible_elite_rows)["xaxis_type"],
                row=2,
                col=2,
            )
            figure.update_yaxes(title_text=objective_display_name(objective.name), row=2, col=2)
            if not visible_cost_rows:
                figure.add_annotation(
                    text="No valid completed trials with duration data available.",
                    x=0.5,
                    y=0.5,
                    xref="x3 domain",
                    yref="y3 domain",
                    showarrow=False,
                )
                figure.add_annotation(
                    text="No valid elite trials available.",
                    x=0.5,
                    y=0.5,
                    xref="x4 domain",
                    yref="y4 domain",
                    showarrow=False,
                )
        figure.update_layout(
            barmode="overlay",
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.12,
                xanchor="center",
                x=0.5,
                groupclick="togglegroup",
            ),
            margin={**config.FIGURE_MARGIN, "b": 120},
            font=dict(size=config.FIGURE_FONT_SIZE),
        )
        style_analysis(
            figure,
            height=500 if trajectory_only else 1050 + 24 * max(0, len(runs) - 2),
            show_legend=not trajectory_only,
        )
        if not trajectory_only:
            save_image(figure, "cost_over_time.pdf")

        if inputs.get("comparison_panels") and not trajectory_only:
            panels = comparison_figures(figure, inputs)
            search_space = search_space_figure(runs, state)
            panel_width = max(180, 28 * len(runs) + 80)
            panels["search_space"] = {
                "figure": search_space,
                "style": {
                    "width": "100%",
                    "height": f"{SEARCH_SPACE_HEIGHT}px",
                    "minWidth": f"{panel_width * len(search_space.layout.annotations)}px",
                },
            }
            return panels

        return figure


def comparison_figures(figure: go.Figure, inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Place the existing subplot traces and axes into four independently responsive cards."""
    panels = {}
    for index, name in enumerate(("distribution", "running_best", "performance_cost", "elite"), 1):
        suffix = str(index) if index > 1 else ""
        xref = f"x{suffix}"
        panel = go.Figure()
        for trace in figure.data:
            if trace.xaxis == xref:
                data = trace.to_plotly_json()
                data.update(xaxis="x", yaxis="y", showlegend=False)
                panel.add_trace(data)
        for axis in ("x", "y"):
            settings = figure.layout[f"{axis}axis{suffix}"].to_plotly_json()
            settings.update(domain=[0, 1], anchor="y" if axis == "x" else "x")
            panel.update_layout(**{f"{axis}axis": settings})
        for shape in figure.layout.shapes:
            if shape.xref == xref:
                settings = shape.to_plotly_json()
                settings.update(xref="x", yref="y domain")
                panel.add_shape(settings)
        for annotation in figure.layout.annotations:
            if annotation.xref == f"{xref} domain":
                settings = annotation.to_plotly_json()
                settings.update(xref="x domain", yref="y domain")
                panel.add_annotation(settings)
        style_analysis_panel(panel, height=420, bottom=80, top=20)
        if name == "distribution":
            prepare_distribution(panel)
        panel.update_layout(
            barmode="overlay",
            uirevision=":".join(
                str(inputs.get(key)) for key in ("objective_id", "budget_id")
            ),
        )
        panels[name] = {"data" if name == "distribution" else "figure": panel}
    return panels
