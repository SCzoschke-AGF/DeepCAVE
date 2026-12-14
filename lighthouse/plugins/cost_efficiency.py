"""Shared figures for parameter importance and trial duration."""

from typing import Any, Dict, List, Optional

from html import escape

import plotly.graph_objects as go
from ConfigSpace.hyperparameters import NumericalHyperparameter

from lighthouse.plugins.objective.performance_cost import PerformanceCost
from lighthouse.runs import AbstractRun
from lighthouse.utils.analysis_layout import style_analysis
from lighthouse.utils.cost_efficiency import duration_trend, elite_summary, select_elite_indices
from lighthouse.utils.performance_cost import prepare_plot_data
from lighthouse.utils.styled_plotty import get_color


def _empty_figure(message: str) -> go.Figure:
    """Use the standard annotated empty plot for unavailable estimates or trial data."""
    figure = go.Figure()
    figure.add_annotation(
        text=escape(message), x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False
    )
    style_analysis(figure, show_legend=False)
    return figure


def importance_bar_figure(
    run: AbstractRun,
    values: Dict[str, float],
    label: str,
    error: Optional[str] = None,
    *,
    selected_parameter: Optional[str] = None,
) -> go.Figure:
    """Render importance bars with selectable parameter labels."""
    colors = {name: get_color(index) for index, name in enumerate(run.configspace.keys())}
    if values:
        names = sorted(values, key=lambda name: (-values[name], name))
        figure = go.Figure(
            go.Bar(
                x=[values[name] for name in names],
                y=names,
                orientation="h",
                customdata=names,
                marker_color=[colors[name] for name in names],
                hovertemplate=f"%{{y}}<br>{label}: %{{x:.4f}}<extra></extra>",
            )
        )
        style_analysis(figure, show_legend=False, height=max(500, 140 + 28 * len(names)))
        figure.update_layout(
            xaxis_title=label,
            yaxis=dict(
                autorange="reversed",
                showticklabels=False,
                categoryorder="array",
                categoryarray=names,
            ),
            margin_l=max(75, 7 * max(map(len, names)) + 16),
        )
        # Native annotation click events make even zero-length bars selectable by name.
        for name in names:
            figure.add_annotation(
                name=name,
                text=escape(name),
                x=0,
                xref="paper",
                xanchor="right",
                xshift=-5,
                y=name,
                yref="y",
                yanchor="middle",
                showarrow=False,
                captureevents=True,
                font=dict(size=12, weight=700 if name == selected_parameter else None),
            )
    else:
        figure = _empty_figure(error or f"{label} unavailable.")

    return figure


def importance_figures(
    run: AbstractRun,
    outputs: Dict[str, Any],
    parameter: Optional[str] = None,
    *,
    cost_label: str = "Cost Importance",
    objective_label: str = "Objective Importance",
) -> List[go.Figure]:
    """Prepare horizontal cost importance bars and the objective-versus-cost comparison."""
    importance = outputs["importances"]
    colors = {name: get_color(index) for index, name in enumerate(run.configspace.keys())}
    cost, objective = importance["cost"], importance["objective"]
    cost_figure = importance_bar_figure(
        run, cost, cost_label, importance["errors"].get("cost")
    )

    comparison = outputs["comparison"]
    names = comparison["parameters"]
    if not names:
        return [
            cost_figure,
            _empty_figure(
                importance["errors"].get("objective")
                or importance["errors"].get("cost")
                or "No comparable importance estimates available."
            ),
        ]
    scatter = go.Figure(
        go.Scatter(
            x=[cost[name] for name in names],
            y=[objective[name] for name in names],
            customdata=names,
            text=names,
            mode="markers",
            marker_size=12,
            marker_color=[colors[name] for name in names],
            marker_line={
                "color": "black",
                "width": [2 if name == parameter else 0 for name in names],
            },
            hovertemplate=f"%{{text}}<br>{cost_label}: %{{x:.4f}}"
            f"<br>{objective_label}: %{{y:.4f}}<extra></extra>",
        )
    )
    style_analysis(scatter, show_legend=False)
    scatter.update_layout(xaxis_title=cost_label, yaxis_title=objective_label)
    return [cost_figure, scatter]


def elite_trial_marker(color: str) -> Dict[str, Any]:
    """Style highlighted observations consistently across trial plots."""
    return {
        "color": color,
        "size": 10,
        "symbol": "diamond",
        "opacity": 1,
        "line": {"color": "#334155", "width": 1.5},
    }


def parameter_figure(
    run: AbstractRun,
    rows: List[Dict[str, Any]],
    parameter: Optional[str],
    show_trend: bool = False,
    elite_rows: Optional[List[Dict[str, Any]]] = None,
    target: str = "duration",
    target_label: Optional[str] = None,
) -> go.Figure:
    """Show observations for numeric parameters or distributions in declared category order."""
    label = target_label or ("Trial duration [s]" if target == "duration" else "Objective")
    unit = " s" if target == "duration" else ""
    if parameter is None or parameter not in run.configspace:
        return _empty_figure("Select a hyperparameter to inspect observed trials.")
    observed = [row for row in rows if row["configuration"].get(parameter) is not None]
    if not observed:
        return _empty_figure("No valid completed trials with this parameter active.")
    hp = run.configspace[parameter]
    color = get_color(list(run.configspace.keys()).index(parameter))
    values = [row["configuration"][parameter] for row in observed]
    durations = [row[target] for row in observed]
    hover = [
        f"Trial {row['trial_id']}<br>{escape(parameter)}: {escape(str(value))}"
        f"<br>{escape(label)}: {row[target]:.4g}"
        for row, value in zip(observed, values)
    ]
    if isinstance(hp, NumericalHyperparameter):
        trace = go.Scatter(
            x=values,
            y=durations,
            mode="markers",
            marker_color=color,
            marker={"size": 7, "opacity": 0.3},
            hovertext=hover,
            hoverinfo="text",
        )
    else:
        trace = go.Box(
            x=[str(value) for value in values],
            y=durations,
            boxpoints="all",
            jitter=0.3,
            pointpos=0,
            marker_color=color,
            hovertext=hover,
            hoverinfo="text",
        )
    figure = go.Figure(trace)
    if show_trend and isinstance(hp, NumericalHyperparameter):
        trend = duration_trend(observed, parameter, target=target)
        if trend["x"]:
            # Blend the parameter's RGB color with black to retain its hue.
            red, green, blue = (
                round(int(channel) * 0.65) for channel in str(color)[5:-1].split(",")[:3]
            )
            figure.add_trace(
                go.Scatter(
                    x=trend["x"] + trend["x"][::-1],
                    y=trend["upper"] + trend["lower"][::-1],
                    mode="lines",
                    fill="toself",
                    fillcolor="rgba(148,163,184,0.2)",
                    line_width=0,
                    hoverinfo="skip",
                    name="25th–75th percentile",
                )
            )
            figure.add_trace(
                go.Scatter(
                    x=trend["x"],
                    y=trend["median"],
                    mode="lines",
                    line={"color": f"rgb({red}, {green}, {blue})", "width": 3},
                    name="Binned median",
                    hovertemplate=f"Binned median: %{{y:.4g}}{unit}<extra></extra>",
                )
            )
    if elite_rows:
        elite = [row for row in elite_rows if row["configuration"].get(parameter) is not None]
        figure.add_trace(
            go.Scatter(
                x=[
                    (
                        row["configuration"][parameter]
                        if isinstance(hp, NumericalHyperparameter)
                        else str(row["configuration"][parameter])
                    )
                    for row in elite
                ],
                y=[row[target] for row in elite],
                mode="markers",
                name="Elite trials",
                marker=elite_trial_marker(color),
                hovertext=[
                    f"Elite trial {row['trial_id']}<br>Objective: {row['objective']:.4g}"
                    f"<br>{escape(parameter)}: "
                    f"{escape(str(row['configuration'][parameter]))}"
                    f"<br>Trial duration: {row['duration']:.4g} s"
                    for row in elite
                ],
                hoverinfo="text",
            )
        )
    style_analysis(figure, show_legend=False)
    figure.update_layout(xaxis_title=parameter, yaxis_title=label)
    figure.update_yaxes(
        type=prepare_plot_data(observed)["xaxis_type"] if target == "duration" else "linear"
    )
    if isinstance(hp, NumericalHyperparameter):
        figure.update_xaxes(type="log" if getattr(hp, "log", False) else "linear")
    else:
        categories = getattr(hp, "choices", getattr(hp, "sequence", values))
        figure.update_xaxes(
            type="category",
            categoryorder="array",
            categoryarray=[str(value) for value in categories],
        )
    return figure


def elite_figure(
    run: AbstractRun, inputs: Dict[str, Any], rows: List[Dict[str, Any]], maximize: bool
) -> List[Any]:
    """Render only the elite set and its Pareto front with native drilldown."""
    order = select_elite_indices(rows, fraction=1.0, maximize=maximize)
    ranks = {index: rank for rank, index in enumerate(order, 1)}
    indices = select_elite_indices(rows, float(inputs.get("elite_fraction") or 0.05), maximize)
    elite = [rows[index] for index in indices]
    plot_data = prepare_plot_data(elite, maximize)
    figure = PerformanceCost.load_outputs(run, inputs, plot_data)
    if elite:
        trace = figure.data[0]
        trace.name = "Elite trials"
        trace.marker.color = get_color(0)
        trace.marker.opacity = 0.7
        trace.hovertext = [
            f"{hover}<br>Objective rank: {ranks[index]} / {len(rows)}"
            f" (top {100 * ranks[index] / len(rows):.1f}%)"
            for hover, index in zip(trace.hovertext, indices)
        ]
    stats = elite_summary(elite)
    summary = "No valid elite trials available."
    if elite:
        ratio = (
            f"{stats['ratio']:.2f}×" if stats["ratio"] is not None else "undefined (zero minimum)"
        )
        summary = (
            f"Elite trials: {stats['count']} · Min: {stats['minimum']:.4g} s · "
            f"Median: {stats['median']:.4g} s · Max: {stats['maximum']:.4g} s · "
            f"Cost ratio (max/min): {ratio}"
        )
    return [figure, summary]
