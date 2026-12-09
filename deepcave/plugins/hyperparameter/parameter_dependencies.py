"""Sampling dependency and conditional performance views over realized trials."""

from typing import Any, Callable, Dict, List

import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from ConfigSpace.hyperparameters import FloatHyperparameter
from dash import html
from dash.development.base_component import Component
from dash.exceptions import PreventUpdate
from plotly.colors import get_colorscale

from deepcave import config
from deepcave.evaluators.parameter_dependencies import (
    conditional_effect,
    continuous_dependency,
    encode_parameter,
    orient_pair,
    pair_summary,
)
from deepcave.plugins.dynamic import DynamicPlugin
from deepcave.plugins.hyperparameter.analysis_utils import (
    _configuration_values,
    _get_objectives_without_time,
    _is_optuna_run_or_group,
)
from deepcave.runs import AbstractRun
from deepcave.runs.status import Status
from deepcave.utils.global_objective import objective_display_name
from deepcave.utils.analysis_layout import (
    analysis_card,
    analysis_graph,
    analysis_toolbar_item,
    bin_label,
    horizontal_colorbar,
    style_analysis_panel,
)
from deepcave.utils.layout import get_select_options

PLUGIN_ID = "parameter_dependencies"
DEPENDENCY_HEATMAPS = (
    ("continuous_matrix", "Continuous × Continuous"),
    ("mixed_matrix", "Continuous × Categorical"),
    ("categorical_matrix", "Categorical × Categorical"),
)
DEFAULT_BINS = 4
DEFAULT_SUPPORT = 5
PANEL_HEIGHT = 380


def collect_sampled_trials(run: AbstractRun, objective_id: int) -> pd.DataFrame:
    """Retain every realized trial for dependency, finite successes for performance.

    Failed or missing-objective trials still describe the realized sampling design.
    Conditional/inactive parameters are excluded per pair rather than listwise.
    Repeated configurations count once per trial, matching the realized trial set.
    """
    names = list(run.configspace.keys())
    configurations: Dict[int, Any] = {}
    rows = []
    for trial in run.history:
        if trial.config_id not in configurations:
            configurations[trial.config_id] = _configuration_values(run, trial.config_id)
        values = configurations[trial.config_id]
        objective = trial.costs[objective_id]
        usable = trial.status == Status.SUCCESS and objective is not None and np.isfinite(objective)
        rows.append([*(values.get(name) for name in names), float(objective) if usable else np.nan])
    return pd.DataFrame(rows, columns=[*names, "__performance_objective__"])


def selected_pair(outputs: Dict[str, Any], target: str, conditioning: str) -> Dict[str, Any]:
    """Retrieve and orient the unique aggregate for a parameter pair."""
    names = outputs["names"]
    a, b = names.index(target), names.index(conditioning)
    return orient_pair(outputs["pairs"][f"{min(a, b)}:{max(a, b)}"], reverse=a > b)


def selection_updates(events: Dict[str, Any]) -> Dict[str, Any]:
    """Translate heatmap clicks into the pair-selection controls."""
    for matrix, _ in DEPENDENCY_HEATMAPS:
        click = events.get(f"{matrix}_click")
        points = click.get("points", []) if isinstance(click, dict) else []
        if not points:
            continue
        target, conditioning = points[0].get("y"), points[0].get("x")
        if isinstance(target, str) and isinstance(conditioning, str) and target != conditioning:
            return {"target": {"value": target}, "conditioning": {"value": conditioning}}
    return {}


def _empty_figure(message: str) -> go.Figure:
    """Display an explicit unavailable result without inventing a score."""
    figure = go.Figure()
    figure.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
    style_analysis_panel(figure, height=PANEL_HEIGHT, bottom=100)
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    return figure


def matrix_figure(outputs: Dict[str, Any], matrix: str) -> go.Figure:
    """Draw the dependency heatmap for one combination of parameter types."""
    names = outputs["names"]
    continuous = outputs["continuous_names"]
    categorical = [name for name in names if name not in continuous]
    continuous_matrix = matrix == "continuous_matrix"
    if continuous_matrix:
        x_names = y_names = continuous
        metric = "MI (bits)"
    elif matrix == "mixed_matrix":
        x_names, y_names = categorical, continuous
        metric = "NMI (MI / H(Categorical))"
    else:
        x_names = y_names = categorical
        metric = "NMI"

    if not x_names or not y_names or (x_names == y_names and len(x_names) < 2):
        return _empty_figure("No parameter pairs of this type.")

    indices = {name: index for index, name in enumerate(names)}
    scores = np.full((len(y_names), len(x_names)), np.nan)
    hover = np.full((*scores.shape, 2), np.nan)
    nats_per_bit = np.log(2)
    for i, y_name in enumerate(y_names):
        for j, x_name in enumerate(x_names):
            if y_name == x_name:
                continue
            a, b = sorted((indices[y_name], indices[x_name]))
            pair = outputs["pairs"][f"{a}:{b}"]
            dependency = pair.get("continuous_dependency", pair["dependency"])
            if dependency["score"] is not None:
                mi_bits = dependency["mi_nats"] / nats_per_bit
                scores[i, j] = mi_bits if continuous_matrix else dependency["score"]
                hover[i, j] = (mi_bits, pair["dependency"]["n"])

    maximum = 1.0
    showscale = True
    colorbar = horizontal_colorbar(metric)
    colorscale = get_colorscale("Oranges")
    if continuous_matrix:
        valid = scores[np.isfinite(scores)]
        showscale = valid.size > 0
        maximum = float(valid.max(initial=0.0))
        if showscale and maximum == 0:
            # Plotly expands a degenerate range. Use a single color and a single tick.
            low_color = colorscale[0][1]
            colorscale = [[0, low_color], [1, low_color]]
            colorbar.update(tickmode="array", tickvals=[0])

    score_hover = f"{metric}: %{{z:.3f}}<br>"
    if not continuous_matrix:
        score_hover += "MI (bits): %{customdata[0]:.3f}<br>"
    figure = go.Figure(
        go.Heatmap(
            x=x_names,
            y=y_names,
            z=scores,
            texttemplate="%{z:.2f}",
            customdata=hover,
            zmin=0,
            zmax=maximum,
            colorscale=colorscale,
            showscale=showscale,
            hoverongaps=False,
            colorbar=colorbar,
            hovertemplate=(
                "%{y} × %{x}<br>" + score_hover
                + "Jointly active trials: %{customdata[1]:.0f}<extra></extra>"
            ),
        )
    )
    for i, j in np.argwhere(np.isnan(scores)):
        if x_names[j] != y_names[i]:
            figure.add_annotation(x=x_names[j], y=y_names[i], text="N/A", showarrow=False)
    style_analysis_panel(
        figure, height=max(PANEL_HEIGHT, 45 * len(y_names) + 170), bottom=140, left=65
    )
    figure.update_xaxes(type="category", tickangle=-35, automargin=True, showgrid=False)
    figure.update_yaxes(type="category", autorange="reversed", automargin=True, showgrid=False)
    return figure


def joint_figure(pair: Dict[str, Any], target: str, conditioning: str, kind: str) -> go.Figure:
    """Display relative enrichment or performance support."""
    if not pair["labels_a"] or not pair["labels_b"]:
        return _empty_figure("No jointly observed values available.")
    deviation = kind == "deviation"
    values = pair["dependency"]["deviation"] if deviation else pair["performance_counts"]
    observed = np.asarray(pair["counts"], dtype=float).T
    expected = np.asarray(pair["dependency"]["expected"], dtype=float).T
    figure = go.Figure(
        go.Heatmap(
            x=pair["labels_a"],
            y=pair["labels_b"],
            z=np.asarray(values, dtype=float).T,
            customdata=np.stack([observed, expected], axis=-1),
            colorscale="RdBu_r" if deviation else "Blues",
            zmid=0 if deviation else None,
            texttemplate="%{z:+.0%}" if deviation else "%{z:.0f}",
            hoverongaps=False,
            colorbar=horizontal_colorbar("(O − E) / E" if deviation else "Successful trials"),
            hovertemplate=(
                "%{x} × %{y}<br>"
                + (
                    "Deviation: %{z:+.1%}<br>O: %{customdata[0]:.0f}<br>E: %{customdata[1]:.2f}"
                    if deviation
                    else "Count: %{z:.0f}"
                )
                + "<extra></extra>"
            ),
        )
    )
    style_analysis_panel(figure, height=PANEL_HEIGHT, bottom=120, left=100)
    figure.update_xaxes(
        type="category",
        title_text=target,
        ticktext=[bin_label(label) for label in pair["labels_a"]],
        tickvals=pair["labels_a"],
        automargin=True,
    )
    figure.update_yaxes(
        type="category",
        title_text=conditioning,
        ticktext=[bin_label(label) for label in pair["labels_b"]],
        tickvals=pair["labels_b"],
        automargin=True,
    )
    return figure


def conditional_figure(
    pair: Dict[str, Any], effect: Dict[str, Any], target: str, conditioning: str, objective: str
) -> go.Figure:
    """Show supported conditional medians, with gaps wherever support is too low."""
    if not effect["performance_n"]:
        return _empty_figure("No successful trials with a finite objective for this pair.")
    counts = np.asarray(pair["performance_counts"], dtype=int)
    medians = np.asarray(pair["medians"], dtype=float)
    supported = np.asarray(effect["supported"], dtype=bool)
    figure = go.Figure()
    for b, label in enumerate(pair["labels_b"]):
        if counts[:, b].sum() == 0:
            continue
        figure.add_trace(
            go.Scatter(
                x=pair["labels_a"],
                y=[
                    float(value) if supported[a, b] else None
                    for a, value in enumerate(medians[:, b])
                ],
                mode="lines+markers",
                connectgaps=False,
                name=f"{conditioning}: {bin_label(label, multiline=False)}",
                customdata=counts[:, b],
                hovertemplate=(
                    "%{x}<br>Median: %{y:.6g}<br>Successful trials: %{customdata}"
                    "<extra>%{fullData.name}</extra>"
                ),
            )
        )
    style_analysis_panel(figure, height=PANEL_HEIGHT, bottom=100, show_legend=True, top=90)
    figure.update_layout(legend={"font": {"size": 10}})
    figure.update_xaxes(
        type="category",
        title_text=target,
        ticktext=[bin_label(label) for label in pair["labels_a"]],
        tickvals=pair["labels_a"],
        automargin=True,
    )
    figure.update_yaxes(title_text=f"Median {objective}", automargin=True)
    return figure


class ParameterDependencies(DynamicPlugin):
    """Separate sampling dependencies, performance interactions, and interpretability."""

    id = PLUGIN_ID
    name = "Parameter Dependencies"
    icon = "fas fa-th"
    processing_version = 2
    activate_run_selection = True
    main_objective_input = "objective_id"
    configuration_output_ids = ()
    input_update_inputs = tuple(
        (f"{matrix}_click", f"{PLUGIN_ID}-{matrix}-output", "clickData")
        for matrix, _ in DEPENDENCY_HEATMAPS
    )

    @staticmethod
    def check_run_compatibility(run: AbstractRun) -> bool:
        """Accept Optuna studies and Optuna-only groups with at least two parameters."""
        return _is_optuna_run_or_group(run) and not run.empty() and len(run.configspace) >= 2

    @staticmethod
    def get_input_layout(register: Callable) -> List[Component]:  # type: ignore[override]
        """Register local controls and expose only binning/support in the input toolbar."""
        return [
            dbc.Input(id=register("target", "value", filter=True), type="hidden"),
            dbc.Input(id=register("conditioning", "value", filter=True), type="hidden"),
            html.Div(
                [
                    analysis_toolbar_item(
                        "Adaptive bins",
                        dbc.Input(
                            id=register("n_bins", "value", type=int),
                            type="number",
                            min=2,
                            max=10,
                            step=1,
                        ),
                        "9rem",
                        "Quantile bins for numeric parameters; discrete levels are preserved "
                        "where possible. Used for NMI and the joint-cell views.",
                    ),
                    analysis_toolbar_item(
                        "Minimum trials / cell",
                        dbc.Input(
                            id=register("min_support", "value", filter=True, type=int),
                            type="number",
                            min=2,
                            max=100,
                            step=1,
                        ),
                        "12rem",
                        "Only cells with this many successful, finite-objective trials "
                        "appear in the conditional performance curves.",
                    ),
                ],
                className="analysis-toolbar d-flex flex-wrap align-items-center gap-2",
            )
        ]

    def load_inputs(self) -> Dict[str, Dict[str, Any]]:
        """Provide defaults before a study is selected."""
        return {
            "objective_id": {"value": None, "options": []},
            "target": {"value": None},
            "conditioning": {"value": None},
            "n_bins": {"value": DEFAULT_BINS},
            "min_support": {"value": DEFAULT_SUPPORT},
        }

    def load_input_updates(self, events: Dict[str, Any]) -> Dict[str, Any]:
        """Consume pair-selection events using the shared input callback."""
        return selection_updates(events)

    def load_dependency_inputs(
        self,
        run: AbstractRun,  # type: ignore[override]  # activate_run_selection passes one run.
        _previous_inputs: Dict[str, Any],
        inputs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Retain a clicked pair only while both parameters belong to the study."""
        names = run.configspace.keys()
        target = inputs["target"]["value"]
        conditioning = inputs["conditioning"]["value"]
        if target not in names or conditioning not in names or target == conditioning:
            target = conditioning = None
        objectives = _get_objectives_without_time(run)
        objective_ids = [run.get_objective_id(objective) for objective in objectives]
        objective_id = inputs["objective_id"]["value"]
        return {
            "target": {"value": target},
            "conditioning": {"value": conditioning},
            "objective_id": {
                "options": get_select_options(
                    [objective_display_name(objective.name) for objective in objectives],
                    objective_ids,
                ),
                "value": objective_id if objective_id in objective_ids else objective_ids[0],
            },
        }

    @staticmethod
    def process(run: AbstractRun, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Aggregate all unordered pairs once; target/support changes only redraw."""
        n_bins = int(inputs["n_bins"])
        if not 2 <= n_bins <= 10:
            raise ValueError("Adaptive bins must be between 2 and 10.")
        names = list(run.configspace.keys())
        table = collect_sampled_trials(run, int(inputs["objective_id"]))
        encoded = {
            name: encode_parameter(table[name], run.configspace[name], n_bins) for name in names
        }
        continuous_names = [
            name for name in names if isinstance(run.configspace[name], FloatHyperparameter)
        ]
        continuous = set(continuous_names)
        objective = table["__performance_objective__"].to_numpy(dtype=float)
        pairs = {}
        for a, name_a in enumerate(names):
            for b in range(a + 1, len(names)):
                codes_a, labels_a = encoded[name_a]
                name_b = names[b]
                codes_b, labels_b = encoded[name_b]
                pair = pair_summary(codes_a, codes_b, labels_a, labels_b, objective)
                if name_a in continuous or name_b in continuous:
                    feature, target = (name_a, name_b) if name_b in continuous else (name_b, name_a)
                    active = (codes_a >= 0) & (codes_b >= 0)
                    mi, score = continuous_dependency(
                        table.loc[active, feature], table.loc[active, target], feature not in continuous
                    )
                    pair["continuous_dependency"] = {"mi_nats": mi, "score": score}
                pairs[f"{a}:{b}"] = pair
        return {
            "names": names,
            "continuous_names": continuous_names,
            "pairs": pairs,
            "n_trials": len(table),
        }

    @staticmethod
    def get_output_layout(register: Callable) -> Component:
        """Arrange the dependency explanation separately from conditional effects."""

        def graph(name: str) -> Component:
            return analysis_graph(
                register(name, "figure"), PANEL_HEIGHT, config.FIGURE_DOWNLOAD_SCALE
            )

        return html.Div(
            [
                html.H5("Parameter Dependencies"),
                html.P(
                    "Compare scores within each heatmap. Click a pair to inspect its trials.",
                    className="text-muted",
                ),
                dbc.Row(
                    [
                        dbc.Col(analysis_card(title, graph(matrix)), xs=12, xl=4)
                        for matrix, title in DEPENDENCY_HEATMAPS
                    ],
                    className="g-3",
                ),
                html.Div(id=register("pair_title", "children"), className="mt-3 mb-2 fw-bold"),
                dbc.Row(
                    [
                        dbc.Col(
                            analysis_card(
                                "Support / coverage · successful trials per cell", graph("support")
                            ),
                            xs=12,
                            xl=4,
                        ),
                        dbc.Col(
                            analysis_card(
                                "Observed vs expected under independence", graph("deviation")
                            ),
                            xs=12,
                            xl=4,
                        ),
                        dbc.Col(
                            analysis_card(
                                "Conditional performance · supported medians", graph("conditional")
                            ),
                            xs=12,
                            xl=4,
                        ),
                    ],
                    className="g-3",
                ),
            ]
        )

    @staticmethod
    def load_outputs(
        run: AbstractRun,  # type: ignore[override]  # activate_run_selection passes one run.
        inputs: Dict[str, Any],
        outputs: Dict[str, Any],
    ) -> List[Any]:
        """Render the dependency heatmaps and details for the selected pair."""
        target, conditioning = inputs["target"], inputs["conditioning"]
        objective = run.get_objective(int(inputs["objective_id"]))
        if objective is None:
            raise PreventUpdate
        min_support = int(inputs["min_support"])
        if not 2 <= min_support <= 100:
            raise ValueError("Minimum trials per cell must be between 2 and 100.")
        heatmaps = [matrix_figure(outputs, matrix) for matrix, _ in DEPENDENCY_HEATMAPS]
        names = outputs["names"]
        if target not in names or conditioning not in names or target == conditioning:
            message = "Click a heatmap cell to select a parameter pair."
            empty = _empty_figure("")
            return [*heatmaps, message, empty, empty, empty]
        pair = selected_pair(outputs, target, conditioning)
        effect = conditional_effect(pair, objective.optimize, min_support)
        return [
            *heatmaps,
            f"{target} × {conditioning}",
            joint_figure(pair, target, conditioning, "support"),
            joint_figure(pair, target, conditioning, "deviation"),
            conditional_figure(
                pair, effect, target, conditioning, objective_display_name(objective.name)
            ),
        ]
