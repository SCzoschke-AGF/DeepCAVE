"""Focused, read-only diagnostic views for the search-space coverage suite."""

from typing import Any, Callable, Dict, List, Optional

from html import escape

import numpy as np
import plotly.graph_objects as go
from dash import dash_table, dcc, html
from dash.dash_table import FormatTemplate
from dash.dash_table.Format import Format, Scheme
from plotly.colors import sample_colorscale, unlabel_rgb
from scipy.stats import kstest

from deepcave.evaluators.coverage import (
    DEFAULT_BINS,
    CoverageAxis,
    CoverageData,
    _pair_grid,
    _pair_projection,
)
from deepcave.evaluators.pairwise_geometry import pair_geometry
from deepcave.runs.group import Group
from deepcave.utils.sampling import mapped_method

PREFIX = "search_space_coverage"
OCCUPANCY_EMPTY = "#e8bbbf"
OCCUPANCY_COLORS = ("#d5ebe5", "#a9d1c5", "#68ab98", "#2f7563")
OCCUPANCY_SCALE = [
    [0, OCCUPANCY_EMPTY],
    *zip(np.linspace(0.2, 1, len(OCCUPANCY_COLORS)).tolist(), OCCUPANCY_COLORS),
]
UNIVARIATE_BAR = "#5b897d"
UNIVARIATE_REFERENCE = "#b87512"
DISCREPANCY_METRICS = {
    "mixed_mmd": "Full search space",
    "centered": "Centered",
    "l2_star": "L2-star",
    "wrap_around": "Wrap-around",
}
GROWTH_METRICS = {
    "p95_radius": "p95 coverage radius",
    "max_radius": "Max coverage radius",
    "centered_discrepancy": "Centered discrepancy",
    "pairwise_occupancy": "Pairwise occupancy",
    "marginal_max_gap": "Marginal max gap",
}
PAIR_METRICS = {
    "max_radius": "Covering Radius",
    "coverage_at_reference_radius": "Coverage at Ref. Radius",
    "observed_dd": "Distribution Discrepancy (DD)",
}
PAIR_METRIC_REFERENCES = {"max_radius": "reference_max_radius", "observed_dd": "reference_dd"}
DD_TOOLTIP = (
    "Measures the maximum absolute difference between the observed trial mass and the expected "
    "mass under a uniform distribution over the legal search space. Depending on the parameter "
    "types, the discrepancy is calculated using Star Discrepancy, Total Variation Distance, or "
    "Mixed Discrepancy. Unlike geometric coverage metrics, DD also accounts for repeated trials "
    "and the overrepresentation of individual regions."
)
UNSUPPORTED_GEOMETRY = "Unsupported search space geometry"
PAIR_PLOT_HEIGHT = 510
CELL_DENSITY_LEVELS = [
    (0, "0 · Empty", "#e7d3b2"),
    (1, "1 · Sparse", "#bdd8cf"),
    (3, "2–3 · Moderate", "#7cae9f"),
    (np.inf, "4+ · Dense", "#47857a"),
]
PAIR_METRIC_SCALES = {
    "occupancy": {"higher_is_better": True, "upper": 1.0, "power": 1.0},
    "coverage_at_reference_radius": {"higher_is_better": True, "upper": 1.0, "power": 1.0},
    "observed_dd": {"higher_is_better": False, "upper": 1.0, "power": 1.0},
    "max_radius": {"higher_is_better": False, "upper": 1.0, "power": 0.5},
}
PAIR_CONCERN_COLORS = [
    [0.0, "#faf7f0"],
    [0.25, "#f3d9bd"],
    [0.5, "#dfa16b"],
    [0.75, "#ae593e"],
    [1.0, "#682c35"],
]


def _pair_severity(values: np.ndarray, metric: str) -> np.ndarray:
    """Map fixed mathematical metric domains to concern, independently of the run.

    Coverage and occupancy are fractions. Pairwise radii are fractions of the diagonal.
    Only positive differences contribute to concern. A square root makes small radius gaps visible.
    """
    scale = PAIR_METRIC_SCALES[metric]
    severity = np.clip(values / scale["upper"], 0, 1)
    if scale["higher_is_better"]:
        severity = 1 - severity
    return severity ** scale["power"]


def _pair_text_color(severity: float) -> str:
    """Choose the higher-contrast text color against the actual warm cell color."""
    color = sample_colorscale(PAIR_CONCERN_COLORS, [severity])[0]
    channels = np.array(unlabel_rgb(color)) / 255
    linear = np.where(channels <= 0.04045, channels / 12.92, ((channels + 0.055) / 1.055) ** 2.4)
    luminance = float(linear @ [0.2126, 0.7152, 0.0722])
    return "#ffffff" if 1.05 / (luminance + 0.05) > (luminance + 0.05) / 0.05 else "#000000"


def _pair_legend() -> Any:
    gradient = ", ".join(f"{color} {position * 100:g}%" for position, color in PAIR_CONCERN_COLORS)
    return html.Div(
        [
            html.Span("Coverage concern"),
            html.Span("Low"),
            html.Span(
                className="coverage-pair-concern-ramp",
                style={"background": f"linear-gradient(to right, {gradient})"},
                **{"aria-hidden": "true"},
            ),
            html.Span("High"),
        ],
        className="coverage-pair-concern-legend",
        title=(
            "Darker cells need more attention. Fixed scales across runs: "
            "One minus coverage at the reference radius; sqrt(radius); "
            "positive difference between observed and reference DD."
        ),
    )


def _id(name: str) -> str:
    return f"{PREFIX}-{name}"


def _number(value: Any, percent: bool = False) -> str:
    if value is None:
        return "Unavailable"
    if percent:
        return f"{100 * value:.2f}%"
    return f"{value:.4g}" if isinstance(value, (float, np.floating)) else str(value)


def _metric(
    label: str, value: Any, hint: Optional[str] = None, tooltip: Optional[str] = None
) -> Any:
    return html.Div(
        [
            html.Span(label, className="coverage-metric-label"),
            html.Strong(value, className="coverage-metric-value"),
            html.Small(hint) if hint else None,
        ],
        className="coverage-metric" + (" coverage-metric-gap" if label == "Largest gap" else ""),
        title=tooltip,
    )


def _card(title: str, children: List[Any]) -> Any:
    return html.Section([html.H3(title), *children], className="coverage-card")


def _table(rows: List[Dict], columns: Optional[List[str]] = None, **kwargs: Any) -> Any:
    columns = (
        columns if columns is not None else list(dict.fromkeys(k for row in rows for k in row))
    )
    return dash_table.DataTable(
        data=rows,
        columns=[
            {
                "name": name.replace("_", " ").title(),
                "id": name,
                **(
                    {"type": "numeric", "format": FormatTemplate.percentage(2)}
                    if name
                    in (
                        "range_fraction",
                        "occupancy",
                        "coverage_at_reference_radius",
                        "relative_deviation",
                    )
                    else (
                        {"type": "numeric", "format": Format(precision=4, scheme=Scheme.fixed)}
                        if name == "distance"
                        else {}
                    )
                ),
            }
            for name in columns
        ],
        sort_action="native",
        style_table={"overflowX": "auto"},
        style_cell={"textAlign": "left", "padding": "8px", "whiteSpace": "normal"},
        page_size=kwargs.pop("page_size", 10),
        **kwargs,
    )


def _figure(figure: go.Figure, x: str, y: str) -> go.Figure:
    figure.update_layout(
        template="plotly_white",
        xaxis_title=x,
        yaxis_title=y,
        height=330,
        margin=dict(l=55, r=25, t=25, b=55),
        legend=dict(orientation="h", y=1.12, x=0),
    )
    return figure


def _graph(figure: go.Figure, x: str, y: str) -> Any:
    return dcc.Graph(
        figure=_figure(figure, x, y),
        responsive=True,
        style={"height": "330px"},
        config={"displaylogo": False},
    )


def _sampling_methods(run: Any, attribute: Optional[str]) -> List[str]:
    """List mapped sampler values from the active trial histories."""
    if not attribute:
        return []
    methods = set()
    for source in run.runs if isinstance(run, Group) else [run]:
        if source.prefix != "Optuna":
            continue
        study_attrs = source.meta.get("optuna_user_attrs", {})
        for trial in source.history:
            method = mapped_method(attribute, study_attrs, trial.additional.get("user_attrs", {}))
            if method is not None:
                methods.add(str(method))
    return sorted(methods)


def _definition_range(lower: Any, upper: Any) -> str:
    if lower is None or upper is None:
        return "—"
    return f"{lower:.12g} – {upper:.12g}"


def _definition_table(marginals: List[Dict]) -> Any:
    columns = ["parameter", "type", "search_space", "observed_range", "distribution", "step"]
    if any(m["conditional"] for m in marginals):
        columns.append("conditional")
    if any(m["probabilities"] for m in marginals):
        columns.append("probabilities")
    rows = []
    for m in marginals:
        distribution = m["distribution"].removesuffix("Float").removesuffix("Integer")
        distribution = distribution.replace("LogUniform", "Log-uniform")
        badge_class = (
            "coverage-chip coverage-chip--log" if distribution == "Log-uniform" else "coverage-chip"
        )
        rows.append(
            {
                "parameter": m["name"],
                "type": f'<span class="coverage-chip">{escape(m["type"])}</span>',
                "search_space": (
                    _definition_range(m["lower"], m["upper"])
                    if m["lower"] is not None
                    else ", ".join(map(str, m["choices"]))
                ),
                "observed_range": _definition_range(m["observed_min"], m["observed_max"]),
                "distribution": f'<span class="{badge_class}">{escape(distribution)}</span>',
                "step": m["step"],
                **({"conditional": m["conditional"]} if "conditional" in columns else {}),
                **(
                    {"probabilities": ", ".join(f"{p:.4g}" for p in m["probabilities"] or [])}
                    if "probabilities" in columns
                    else {}
                ),
            }
        )
    font = "system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
    monospace = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
    return dash_table.DataTable(
        id=_id("definition-table"),
        data=rows,
        columns=[
            {
                "name": name.replace("_", " ").title(),
                "id": name,
                **({"presentation": "markdown"} if name in ("type", "distribution") else {}),
                **({"type": "numeric"} if name == "step" else {}),
            }
            for name in columns
        ],
        markdown_options={"html": True},
        sort_action="native",
        page_size=10,
        style_table={"overflowX": "auto"},
        style_cell={
            "fontFamily": font,
            "fontSize": "14px",
            "textAlign": "left",
            "padding": "12px 16px",
            "whiteSpace": "nowrap",
            "height": "auto",
            "border": "none",
        },
        style_data={"borderBottom": "1px solid #eef2f6"},
        style_header={
            "fontFamily": font,
            "fontWeight": "600",
            "backgroundColor": "#f8fafc",
        },
        style_data_conditional=[
            {"if": {"column_id": "parameter"}, "fontFamily": monospace},
            *[
                {
                    "if": {"column_id": name},
                    "fontFamily": monospace,
                    "fontVariantNumeric": "tabular-nums",
                    "textAlign": "right",
                }
                for name in ("search_space", "observed_range", "step", "probabilities")
            ],
            *[
                {"if": {"column_id": name, "row_index": i}, "fontFamily": font, "textAlign": "left"}
                for i, m in enumerate(marginals)
                for name in ("search_space",)
                if m["lower"] is None
            ],
        ],
        style_cell_conditional=[
            {"if": {"column_id": name}, "minWidth": "150px"}
            for name in ("search_space", "observed_range")
        ],
    )


def _overview(data: CoverageData, marginals: List[Dict], sampler: str) -> Any:
    info = data.overview
    metrics = [
        _metric(
            "Successful trials",
            f"{info['trials']:,}",
            f"{info.get('total_trials', info['trials']):,} recorded · "
            f"{info.get('total_trials', info['trials']) - info['trials']:,} excluded",
        ),
        _metric("Parameters", info["parameters"]),
        _metric("Sampler", sampler),
    ]
    return html.Div(
        [
            html.Div(metrics, className="coverage-metric-grid"),
            html.Div(
                [
                    (
                        html.P("No conditional parameters", className="coverage-search-space-note")
                        if not info["conditional"]
                        else None
                    ),
                    _definition_table(marginals),
                ],
                className="coverage-search-space",
            ),
        ]
    )


def _ecdf_figure(row: Dict) -> go.Figure:
    integer = row["type"] == "integer"
    observed_x, observed_y = row["ecdf_x"], row["ecdf_y"]
    expected_x = row["expected_cdf_x"] if integer else [0, 1]
    expected_y = row["expected_cdf_y"] if integer else [0, 1]
    if integer:
        # Duplicate the first support value to show its initial jump from zero.
        if observed_x:
            observed_x, observed_y = [observed_x[0], *observed_x], [0, *observed_y]
        expected_x, expected_y = [expected_x[0], *expected_x], [0, *expected_y]
    return go.Figure(
        [
            go.Scatter(
                x=observed_x,
                y=observed_y,
                name="Observed ECDF",
                mode="lines",
                line=dict(color="#7067ff", shape="hv"),
            ),
            go.Scatter(
                x=expected_x,
                y=expected_y,
                name="Expected CDF",
                mode="lines",
                line=dict(
                    color="#94a3b8",
                    width=1,
                    dash="dash",
                    shape="hv" if integer else "linear",
                ),
            ),
        ]
    )


def _distribution_figure(row: Dict) -> go.Figure:
    """Use the same quiet histogram and reference in previews and details."""
    return go.Figure(
        [
            go.Bar(
                x=row["labels"],
                y=row["frequencies"],
                name="Observed",
                marker=dict(color="#7067ff", line=dict(width=0)),
                **({"width": 0.72 / row["bins"]} if row["cardinality"] is None else {}),
            ),
            go.Scatter(
                x=row["labels"],
                y=row["expected"],
                name="Expected",
                mode="lines",
                line=dict(color="#94a3b8", width=1, dash="dash"),
            ),
        ]
    )


def _add_largest_gap(figure: go.Figure, row: Dict, show_percentage: bool = False) -> None:
    """Anchor a gap bracket and trial rug to exact, unsampled CDF coordinates."""
    if row["cardinality"] is not None:
        return
    orange = "#f4511e"
    gap = row["largest_gap"]
    coordinates = row["trial_coordinates"]
    boundaries = (gap["lower"], gap["upper"]) if gap else ()
    observed_boundaries = (
        [gap[side] for side in ("lower", "upper") if gap[f"{side}_observed"]] if gap else []
    )
    colors = [orange if x in observed_boundaries else "#a39bc4" for x in coordinates]
    figure.update_layout(
        xaxis=dict(anchor="free", position=0, ticklabelstandoff=2),
        yaxis=dict(domain=[0.18, 1]),
        yaxis2=dict(
            anchor="x",
            domain=[0, 0.12],
            range=[0, 1],
            visible=False,
            fixedrange=True,
        ),
    )
    figure.add_trace(
        go.Scatter(
            x=coordinates,
            y=[0.5] * len(coordinates),
            yaxis="y2",
            name="Observed trials",
            mode="markers",
            showlegend=False,
            marker=dict(
                symbol="line-ns",
                size=[12 if x in observed_boundaries else 8 for x in coordinates],
                color=colors,
                line=dict(
                    color=colors,
                    width=[2.5 if x in observed_boundaries else 1 for x in coordinates],
                ),
            ),
            cliponaxis=False,
            hovertemplate="Observed trial<br>Sampling coordinate: %{x:.6g}<extra></extra>",
        )
    )
    if gap is None:
        return
    lower, upper = boundaries
    lower_kind = "observed trial" if gap["lower_observed"] else "search-space boundary"
    upper_kind = "observed trial" if gap["upper_observed"] else "search-space boundary"
    tooltip = (
        "Largest uncovered interval"
        f"<br>Lower boundary: {gap['lower_value']:.6g} ({lower_kind})"
        f"<br>Upper boundary: {gap['upper_value']:.6g} ({upper_kind})"
        f"<br>Width in original units: {gap['upper_value'] - gap['lower_value']:.6g}"
        f"<br>Width: {100 * gap['width']:.2f}% of transformed search space"
    )
    figure.add_shape(
        type="rect",
        x0=lower,
        x1=upper,
        y0=0.18,
        y1=1,
        yref="paper",
        fillcolor="rgba(244,81,30,0.045)",
        line=dict(width=0),
        layer="below",
    )
    for side, boundary in zip(("lower", "upper"), boundaries):
        figure.add_shape(
            type="line",
            x0=boundary,
            x1=boundary,
            y0=0,
            y1=1.1,
            yref="paper",
            line=dict(
                color=orange,
                width=1,
                dash="dash",
            ),
        )
        if not gap[f"{side}_observed"]:
            figure.add_annotation(
                x=boundary,
                y=1.28,
                yref="paper",
                text="Search-space boundary",
                showarrow=False,
                xanchor="left" if side == "lower" else "right",
                yanchor="bottom",
                font=dict(color=orange, size=9),
                hovertext=tooltip,
            )
    figure.add_shape(
        type="line",
        x0=lower,
        x1=upper,
        y0=1.1,
        y1=1.1,
        yref="paper",
        line=dict(color=orange, width=1),
    )
    figure.add_shape(
        type="path",
        path=(f"M {lower},1.05 L {lower},1.15 " f"M {upper},1.05 L {upper},1.15"),
        yref="paper",
        line=dict(color=orange, width=1),
    )
    figure.add_annotation(
        x=(lower + upper) / 2,
        y=1.17,
        yref="paper",
        text=(
            f"<b>Largest gap · {gap['width']:.2%}</b>" if show_percentage else "<b>Largest gap</b>"
        ),
        showarrow=False,
        yanchor="bottom",
        font=dict(color=orange, size=10),
        hovertext=tooltip,
    )
    # A transparent filled trace makes the interval itself a hover target.
    ymax = max([1e-12, *figure.data[0].y, *figure.data[1].y]) * 1.05
    figure.update_layout(yaxis=dict(range=[0, ymax]))
    figure.add_trace(
        go.Scatter(
            x=[lower, upper, upper, lower, lower],
            y=[0, 0, ymax, ymax, 0],
            name="Largest gap",
            mode="lines",
            line=dict(width=0),
            fill="toself",
            fillcolor="rgba(244,81,30,0.001)",
            hoveron="fills",
            text=tooltip,
            hoverinfo="text",
            showlegend=False,
            cliponaxis=False,
        )
    )


def univariate_preview_figure(
    row: Dict, mode: str = "distribution", *, show_gap_percentage: bool = False
) -> go.Figure:
    """Build the compact univariate plot with an optional visible gap percentage."""
    continuous = row["cardinality"] is None
    ecdf = mode == "ecdf" and (continuous or row["type"] == "integer")
    if ecdf:
        figure = _ecdf_figure(row)
    else:
        figure = _distribution_figure(row)
    figure.update_layout(
        template="plotly_white",
        height=180,
        margin=dict(l=8, r=10, t=42, b=26),
        showlegend=False,
        bargap=0.28,
        font=dict(size=10, color="#64748b"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            fixedrange=True,
            showgrid=False,
            nticks=6,
            title=None,
            ticklabelstandoff=12,
        ),
        yaxis=dict(
            fixedrange=True,
            rangemode="tozero",
            showgrid=False,
            showticklabels=False,
            zeroline=False,
            showline=False,
        ),
    )
    if continuous:
        # Uniform CDF coordinates can be labelled in the original parameter units.
        ticks = np.linspace(0, 1, 5)
        if not ecdf and row["distribution"] in ("UniformFloat", "LogUniformFloat"):
            values = (
                np.exp(np.log(row["lower"]) + ticks * np.log(row["upper"] / row["lower"]))
                if row["distribution"] == "LogUniformFloat"
                else row["lower"] + ticks * (row["upper"] - row["lower"])
            )
            figure.update_xaxes(tickvals=ticks, ticktext=[f"{v:.3g}" for v in values])
        figure.update_xaxes(range=[0, 1])
    elif ecdf:
        figure.update_xaxes(type="linear")
    else:
        figure.update_xaxes(type="category")
    if ecdf:
        figure.update_yaxes(range=[0, 1.05])
    _add_largest_gap(figure, row, show_percentage=show_gap_percentage)
    if show_gap_percentage and not continuous:
        if row["type"] in ("categorical", "constant"):
            label, count = "Unseen values", row["unseen_count"]
        else:
            label, count = "Largest gap", row["largest_missing_run"]
        figure.add_annotation(
            x=1,
            y=1,
            xref="paper",
            yref="paper",
            text=f"<b>{label} · {count / row['cardinality']:.2%}</b>",
            xanchor="right",
            yanchor="bottom",
            showarrow=False,
            font=dict(color="#f4511e", size=10),
        )
    return figure


def _univariate_overview(data: CoverageData, marginals: List[Dict]) -> Any:
    """Group parameter diagnostics and show their shared occupancy legend."""
    if not marginals:
        return html.P("No parameters available.", className="mb-0")

    label_width = max(138, max(len(row["name"]) for row in marginals) * 7 + 20)
    columns_width = 930 if any(row["cardinality"] is None for row in marginals) else 732
    width = label_width + columns_width
    sections = [
        (
            "Continuous parameters",
            "fas fa-infinity",
            _continuous_univariate_overview(data, marginals, label_width / width),
        ),
        (
            "Discrete parameters",
            "fas fa-layer-group",
            _discrete_univariate_overview(
                [row for row in marginals if row["cardinality"] is not None], label_width / width
            ),
        ),
    ]
    return html.Div(
        [
            html.Div(
                [
                    html.Section(
                        [
                            html.H3(
                                [html.I(className=icon, **{"aria-hidden": "true"}), title],
                                className="coverage-univariate-heading",
                            ),
                            dcc.Graph(
                                figure=figure,
                                responsive=True,
                                style={"height": figure.layout.height},
                                config={"displayModeBar": False},
                            ),
                        ],
                        style={"minWidth": width},
                    )
                    for title, icon, figure in sections
                    if figure is not None
                ],
                className="coverage-univariate-sections",
            ),
            html.Div(
                [
                    html.Strong("Legend"),
                    html.Span(
                        [html.I(className="coverage-univariate-empty"), "Empty / missing support"]
                    ),
                    html.Span(
                        [
                            html.I(
                                [
                                    html.I(style={"backgroundColor": color})
                                    for color in OCCUPANCY_COLORS
                                ],
                                className="coverage-univariate-scale",
                            ),
                            "Occupied / stronger support (higher count)",
                        ]
                    ),
                    html.Span(
                        [
                            html.I(className="coverage-univariate-reference"),
                            "Reference (ideal uniform equidistant distribution)",
                        ]
                    ),
                ],
                className="coverage-univariate-legend",
            ),
        ],
        className="coverage-overview-plot",
    )


def _univariate_figure(
    names: List[str],
    columns: List[tuple[str, tuple[float, float], Optional[str]]],
    label_fraction: float,
    row_height: int,
) -> go.Figure:
    """Set up aligned Plotly columns on a shared parameter axis."""
    figure = go.Figure()
    for i, name in enumerate(names):
        if i % 2:
            figure.add_shape(
                type="rect",
                xref="paper",
                yref="y",
                x0=0,
                x1=1,
                y0=i - 0.5,
                y1=i + 0.5,
                fillcolor="rgba(120, 139, 158, 0.07)",
                line_width=0,
                layer="below",
            )
        if label_fraction:
            figure.add_annotation(
                x=0,
                xref="paper",
                xshift=5,
                xanchor="left",
                y=i,
                text=escape(name),
                showarrow=False,
                font_size=13,
            )

    figure.update_layout(
        template="plotly_white",
        height=62 + row_height * len(names),
        margin=dict(l=8, r=8, t=35, b=27, autoexpand=False),
        font=dict(size=11),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(range=[len(names) - 0.5, -0.75], visible=False, fixedrange=True),
        showlegend=False,
        hovermode="closest",
    )
    figure.add_shape(
        type="line",
        xref="paper",
        yref="y",
        x0=0,
        x1=1,
        y0=-0.5,
        y1=-0.5,
        line=dict(color="rgba(120, 139, 158, 0.25)", width=1),
        layer="below",
    )
    for column, (title, domain, hint) in enumerate(columns, start=1):
        left, right = (label_fraction + x * (1 - label_fraction) for x in domain)
        figure.update_layout(
            **{
                f"xaxis{column}": dict(
                    domain=[left, right],
                    range=[0, 1],
                    fixedrange=True,
                    showgrid=False,
                    zeroline=False,
                    showticklabels=False,
                    tickfont_size=10,
                    ticks="",
                )
            }
        )
        figure.add_annotation(
            x=left,
            xref="paper",
            xanchor="left",
            align="left",
            borderpad=0,
            borderwidth=0,
            y=1,
            yref="paper",
            yshift=23,
            text=f"<b>{title}</b>" + ("  ⓘ" if hint else ""),
            hovertext=hint,
            showarrow=False,
            font_size=12,
        )
    if label_fraction:
        figure.add_annotation(
            x=0,
            xref="paper",
            xshift=5,
            xanchor="left",
            y=1,
            yref="paper",
            yshift=23,
            text="<b>Parameter</b>",
            showarrow=False,
            font_size=12,
        )
    return figure


def _occupancy_strength(counts: np.ndarray) -> np.ndarray:
    strongest = max(1, counts.max())
    return np.where(counts > 0, 0.2 + 0.8 * counts / strongest, 0)


def _univariate_occupancy(figure: go.Figure, index: int, counts: np.ndarray, **kwargs: Any) -> None:
    figure.add_heatmap(
        y=[index - 0.22, index + 0.22],
        z=[_occupancy_strength(counts)],
        xgap=2 if len(counts) <= 80 else 0,
        colorscale=OCCUPANCY_SCALE,
        zmin=0,
        zmax=1,
        showscale=False,
        **kwargs,
    )


def _univariate_metric(
    figure: go.Figure,
    column: int,
    values: List[Optional[float]],
    references: Optional[List[Optional[float]]] = None,
    formatter: Optional[Callable[[float], str]] = None,
    range_multiplier: float = 1.65,
) -> None:
    """Draw a shared scale, using row-specific markers when benchmarks differ."""
    xref = f"x{column}"
    references = references or []

    def format_value(value: Optional[float]) -> str:
        if value is None:
            return "—"
        if formatter is not None:
            return formatter(value)
        return f"{100 * value:.3f}".rstrip("0").rstrip(".") + "%"

    labels = [format_value(value) for value in values]
    reference_labels = [format_value(value) for value in references]
    reference_hover = "<br>Reference: %{customdata}" if references else ""
    figure.add_bar(
        x=values,
        y=list(range(len(values))),
        xaxis=xref,
        orientation="h",
        width=0.46,
        marker_color=UNIVARIATE_BAR,
        text=labels,
        textposition="none",
        customdata=reference_labels or None,
        hovertemplate=f"%{{text}}{reference_hover}<extra></extra>",
    )
    for i, (value, label) in enumerate(zip(values, labels)):
        figure.add_annotation(
            xref=xref,
            x=value or 0,
            xshift=6,
            xanchor="left",
            y=i,
            text=label,
            showarrow=False,
            font_size=11,
        )

    markers = [(i, target) for i, target in enumerate(references) if target is not None]
    shared = len(markers) == len(references) and len({target for _, target in markers}) == 1
    for i, target in markers[:1] if shared else markers:
        top = -0.73 if shared else i - 0.43
        figure.add_shape(
            type="line",
            xref=xref,
            x0=target,
            x1=target,
            y0=top,
            y1=len(values) - 0.5 if shared else i + 0.45,
            line=dict(color=UNIVARIATE_REFERENCE, width=1, dash="3px,3px"),
        )
        figure.add_annotation(
            xref=xref,
            x=target,
            xshift=4,
            xanchor="left",
            y=top,
            yanchor="middle",
            text=f'<span style="color: {UNIVARIATE_REFERENCE}"><b>{reference_labels[i]}</b></span>',
            showarrow=False,
            font_size=10,
        )

    upper = max((value for value in values + references if value is not None), default=0)
    figure.layout[f"xaxis{column}"].range = [0, (upper or 0.01) * range_multiplier]


def _nearest_trial_coverage(coordinates: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute coverage breakpoints and mean distance from sorted, nonempty coordinates."""
    # Each trial covers one segment up to either adjacent midpoint or search-space edge.
    # A segment of length d contributes min(radius, d) to the covered share.
    lengths = np.r_[coordinates[0], np.repeat(np.diff(coordinates) / 2, 2), 1 - coordinates[-1]]
    breakpoints, multiplicities = np.unique(lengths[lengths > 0], return_counts=True)
    radii = np.r_[0.0, breakpoints]
    slopes = np.cumsum(multiplicities[::-1])[::-1]
    covered = np.r_[0.0, np.minimum(np.cumsum(np.diff(radii) * slopes), 1.0)]
    covered[-1] = 1.0
    mean = float(np.dot(lengths, lengths) / 2)
    return radii, covered, mean


def _continuous_univariate_overview(
    data: CoverageData, marginals: List[Dict], label_fraction: float
) -> Optional[go.Figure]:
    rows = []
    for column, (axis, marginal) in enumerate(zip(data.axes, marginals)):
        if marginal["cardinality"] is not None:
            continue
        coordinates = np.asarray(marginal["trial_coordinates"])
        ks = marginal["ks"]
        if len(coordinates) and marginal["distribution"] not in ("UniformFloat", "LogUniformFloat"):
            # Compare coverage across the parameter bounds for non-uniform samplers as well.
            valid = np.isfinite(data.points[:, column])
            values = np.asarray(
                [config[axis.name] for config, keep in zip(data.values, valid) if keep]
            )
            coordinates = np.sort(axis.hp.to_vector(values))
            ks = float(kstest(coordinates, "uniform").statistic)
        rows.append((axis, coordinates, ks))

    if not rows:
        return None

    rows.sort(key=lambda row: (row[2] if row[2] is not None else np.inf, row[0].name))
    figure = _univariate_figure(
        [axis.name for axis, _, _ in rows],
        [
            (
                "Occupancy (bins)",
                (0, 0.19),
                "Trial counts in equal-width bins of the normalized parameter range.",
            ),
            (
                "Coverage curve",
                (0.22, 0.42),
                "Share of the normalized range within the given radius of a trial.<br>"
                "The dot shows coverage at 1× the ideal radius, or 1/(2n) for n valid trials.<br>"
                "The dashed ideal curve reaches 100% at 1×.",
            ),
            (
                "Max. Covering Radius",
                (0.50, 0.66),
                "Largest distance to the nearest trial across the normalized range.<br>"
                "Inner gaps contribute half their length and edge gaps their full length.<br>"
                "Ideal: 1/(2n) for n trials.",
            ),
            (
                "Average Distance",
                (0.67, 0.80),
                "Wie weit ist ein beliebiger Punkt durchschnittlich vom nächsten "
                "Trial entfernt?<br>"
                "Average distance from a uniformly chosen point to the nearest trial.<br>"
                "It equals the area above the coverage curve. Ideal: 1/(4n) for n valid trials.",
            ),
            (
                "KS Distance",
                (0.84, 1),
                "Largest absolute difference between the empirical and uniform CDFs of the<br>"
                "normalized trial values. Ideal: 1/(2n).",
            ),
        ],
        label_fraction,
        43,
    )
    curves = {
        axis.name: _nearest_trial_coverage(coordinates)
        for axis, coordinates, _ in rows
        if len(coordinates)
    }
    radius_limit = max(
        (
            max(1.0, 2 * len(coordinates) * curves[axis.name][0][-1])
            for axis, coordinates, _ in rows
            if len(coordinates)
        ),
        default=1.0,
    )
    radius_ticks = [0, 1] if radius_limit <= 12 else [1]
    if radius_limit >= 1.5:
        radius_ticks.append(radius_limit)
    radius_tick_labels = [str(radius) for radius in radius_ticks[:-1]]
    radius_tick_labels.append(f"{radius_ticks[-1]:.1f}×")
    figure.layout.xaxis2.update(
        range=[0, radius_limit],
        showticklabels=bool(curves),
        tickmode="array",
        tickvals=radius_ticks,
        ticktext=radius_tick_labels,
        title=dict(text="Radius relative to Ref.", font_size=9, standoff=2) if curves else None,
    )
    maxima, means = [], []
    label_on_right = radius_limit >= 1.5
    counts = [len(coordinates) for _, coordinates, _ in rows]
    for i, (axis, coordinates, _) in enumerate(rows):
        count = counts[i]
        if not count:
            maxima.append(None)
            means.append(None)
            figure.add_annotation(x=0.5, y=i, text="No valid trials", showarrow=False)
            continue

        edges = np.linspace(0, 1, min(count, DEFAULT_BINS) + 1)
        frequencies, _ = np.histogram(coordinates, bins=edges)
        native_edges = axis.hp.to_value(edges)
        intervals = []
        for j, frequency in enumerate(frequencies):
            closing = "]" if j == len(frequencies) - 1 else ")"
            intervals.append(
                [
                    f"[{native_edges[j]:.6g}, {native_edges[j + 1]:.6g}{closing}",
                    f"[{edges[j]:.6g}, {edges[j + 1]:.6g}{closing}",
                    int(frequency),
                ]
            )
        _univariate_occupancy(
            figure,
            i,
            frequencies,
            x=edges,
            customdata=[intervals],
            meta=escape(axis.name),
            hovertemplate=(
                "<b>%{meta}</b><br>Original parameter interval: %{customdata[0]}"
                "<br>Normalized interval: %{customdata[1]}<br>Trial count: %{customdata[2]}"
                "<extra></extra>"
            ),
        )

        radii, covered, mean = curves[axis.name]
        maxima.append(float(radii[-1]))
        means.append(mean)
        relative_radii = 2 * count * radii
        ideal_coverage = float(np.interp(1.0, relative_radii, covered))
        if relative_radii[-1] < radius_limit:
            relative_radii, covered = np.r_[relative_radii, radius_limit], np.r_[covered, 1.0]

        yref = f"y{i + 2}"
        span = len(rows) + 0.25
        figure.update_layout(
            **{
                f"yaxis{i + 2}": dict(
                    domain=[1 - (i + 1.19) / span, 1 - (i + 0.31) / span],
                    range=[0, 1],
                    anchor="x2",
                    fixedrange=True,
                    showgrid=False,
                    zeroline=False,
                    showticklabels=False,
                )
            }
        )
        radius_hover = "Radius relative to Ref.: %{x:.3~f}×<br>Covered search space: %{y:.1%}"
        figure.add_scatter(
            x=relative_radii,
            y=covered,
            xaxis="x2",
            yaxis=yref,
            mode="lines",
            line=dict(color=OCCUPANCY_COLORS[-1], width=1.5),
            fill="tozeroy",
            fillcolor="rgba(94, 171, 152, 0.14)",
            hovertemplate=radius_hover + "<extra></extra>",
        )
        reference_x, reference_y = [0, 1], [0, 1]
        if radius_limit > 1:
            reference_x.append(radius_limit)
            reference_y.append(1)
        figure.add_scatter(
            x=reference_x,
            y=reference_y,
            xaxis="x2",
            yaxis=yref,
            mode="lines",
            line=dict(color=UNIVARIATE_REFERENCE, width=1, dash="dash"),
            hovertemplate=radius_hover + "<extra>Ideal reference</extra>",
        )
        figure.add_shape(
            type="line",
            xref="x2",
            yref=yref,
            x0=1,
            x1=1,
            y0=0,
            y1=1,
            line=dict(color=UNIVARIATE_REFERENCE, width=1, dash="dot"),
            layer="below",
        )
        figure.add_scatter(
            x=[1],
            y=[ideal_coverage],
            xaxis="x2",
            yaxis=yref,
            mode="markers",
            marker=dict(size=7, color=UNIVARIATE_BAR, line=dict(color="white", width=1)),
            cliponaxis=False,
            hovertemplate="Coverage at Ideal Radius: %{y:.1%}<extra></extra>",
        )
        figure.add_annotation(
            xref="x2",
            yref=yref,
            x=1,
            y=max(0.24, ideal_coverage - 0.21),
            xanchor="left" if label_on_right else "right",
            xshift=8 if label_on_right else -8,
            text=f"{ideal_coverage:.1%}",
            showarrow=False,
            bgcolor="rgba(94, 171, 152, 0.14)",
            borderpad=2,
            font_size=11,
        )

    ideal_radii = [0.5 / n if n else None for n in counts]
    _univariate_metric(figure, 3, maxima, ideal_radii)
    _univariate_metric(figure, 4, means, [0.25 / n if n else None for n in counts])
    _univariate_metric(figure, 5, [ks for _, _, ks in rows], ideal_radii)
    return figure


def _discrete_univariate_overview(rows: List[Dict], label_fraction: float) -> Optional[go.Figure]:
    if not rows:
        return None

    figure = _univariate_figure(
        [row["name"] for row in rows],
        [
            ("Occupancy (categories)", (0.04, 0.31), "Trial counts for each admissible value."),
            (
                "Min support rel. to uniform",
                (0.38, 0.66),
                "Least observed value's frequency divided by its uniform share.",
            ),
            (
                "TVD",
                (0.72, 1),
                "Total variation distance between observed and uniform frequencies.",
            ),
        ],
        label_fraction,
        35,
    )
    minimum_support, distances = [], []
    for i, row in enumerate(rows):
        size = row["cardinality"]
        counts = np.asarray(row["frequencies"])
        if row["frequency_table_complete"]:
            _univariate_occupancy(
                figure,
                i,
                counts,
                x=np.linspace(0, min(size / 6, 1), size + 1),
                text=[[escape(label) for label in row["labels"]]],
                customdata=[counts],
                meta=escape(row["name"]),
                hovertemplate=(
                    "<b>%{meta}</b><br>Value: %{text}<br>Trial count: %{customdata}<extra></extra>"
                ),
            )
        else:
            figure.add_annotation(
                x=0.5,
                y=i,
                text=f"{row['unique']:,} of {size:,} values visited",
                showarrow=False,
            )
        if row["active_trials"]:
            probabilities = counts / row["active_trials"]
            minimum_support.append(
                0.0 if row["unseen_count"] else float(probabilities.min() * size)
            )
            omitted = size - len(counts)
            distances.append(float((np.abs(probabilities - 1 / size).sum() + omitted / size) / 2))
        else:
            minimum_support.append(None)
            distances.append(None)

    _univariate_metric(figure, 2, minimum_support, [1.0] * len(rows))
    _univariate_metric(figure, 3, distances)
    return figure


def _univariate(row: Dict, mode: str = "distribution") -> Any:
    discrete = row["cardinality"] is not None
    metrics = [
        _metric(
            "Coverage",
            _number(row["coverage"], True),
            "Visited values" if discrete else "Occupied bins",
        ),
        _metric("Unique values", f"{row['unique']:,} / {row['active_trials']:,}"),
    ]
    if row["type"] in ("continuous", "integer", "ordinal"):
        metrics.extend(
            [
                *(
                    [_metric("Largest gap", _number(row["max_gap"], True), "In sampling space")]
                    if row["type"] != "integer"
                    else []
                ),
                (
                    _metric("Values visited", f"{row['unique']} / {row['cardinality']}")
                    if discrete
                    else _metric("Bins occupied", f"{row['occupied_bins']} / {row['bins']}")
                ),
                *(
                    [
                        _metric(
                            "Edge gaps",
                            f"{_number(row['edge_left'], True)} / {_number(row['edge_right'], True)}",
                            "Left / right",
                        )
                    ]
                    if row["type"] != "integer"
                    else []
                ),
                (
                    _metric("KS statistic", _number(row["ks"]))
                    if not discrete
                    else _metric("Largest gap (adjacent values)", row["largest_missing_run"])
                ),
            ]
        )
    if discrete:
        metrics.append(_metric("Unseen values", row["unseen_count"]))
    if row["type"] == "integer":
        metrics.append(_metric("KS distance", _number(row["ks"]), "Descriptive; no p-value"))
    if mode == "ecdf" and (not discrete or row["type"] == "integer"):
        figure = _ecdf_figure(row)
        plot = _graph(
            figure,
            "Value" if row["type"] == "integer" else "Sampling coordinate",
            "Cumulative probability",
        )
        figure.update_xaxes(type="linear")
        if not discrete:
            figure.update_xaxes(range=[0, 1])
        figure.update_yaxes(range=[0, 1.05])
    else:
        figure = _distribution_figure(row)
        plot = _graph(figure, "Value" if discrete else "Sampling coordinate", "Trials")
    figure.update_layout(bargap=0.28, legend=dict(y=1.35), margin=dict(t=70))
    figure.update_yaxes(showgrid=False, zeroline=False, nticks=3)
    if not discrete:
        figure.update_xaxes(range=[0, 1])
    _add_largest_gap(figure, row)
    details = [
        html.P(
            f"{row['active_trials']:,} active · {row['inactive_trials']:,} inactive trials. "
            f"Transformation: {row['transformation']}. "
            f"Largest raw gap: {_number(row['raw_max_gap'])}."
        ),
        html.P(
            "Expected frequencies describe the defined distribution; "
            "constraints can alter marginals. "
            "KS is descriptive for adaptive or repeated trials."
        ),
    ]
    if row["type"] == "integer":
        details.append(
            html.P(
                "Integer ECDF and expected CDF use the valid discrete support. "
                "KS distance is the maximum absolute CDF difference on that support; "
                "no continuous-distribution KS p-value is computed."
            )
        )
        if not row["ecdf_complete"]:
            details.append(
                html.P(
                    "Large integer support: CDF plots show selected valid support values. "
                    "The KS distance is evaluated exactly."
                )
            )
    if discrete:
        details.append(
            _table(
                [
                    {"value": label, "observed": n, "expected": exp, "relative_deviation": dev}
                    for label, n, exp, dev in zip(
                        row["labels"],
                        row["frequencies"],
                        row["expected"],
                        row["relative_deviation"],
                    )
                ]
            )
        )
        if row["unseen"]:
            details.append(html.P("Unseen: " + ", ".join(row["unseen"][:50])))
        if not row["frequency_table_complete"]:
            details.append(html.P("Large discrete range: frequencies list visited values only."))
    return html.Div(
        [
            html.Div(
                [
                    html.Aside(metrics, className="coverage-metric-stack"),
                    html.Div(plot, className="coverage-plot"),
                ],
                className="coverage-diagnostic",
            ),
            html.Details(
                [html.Summary("Parameter details"), *details], className="coverage-details"
            ),
        ]
    )


def _pair_figure(figure: go.Figure, x: str = "", y: str = "", matrix: bool = False) -> go.Figure:
    """Keep a fixed plot area with bottom padding for the axis labels."""
    _figure(figure, x, y)
    figure.update_layout(
        height=PAIR_PLOT_HEIGHT,
        margin=dict(l=135 if matrix else 55, r=15, t=10, b=80, autoexpand=False),
        showlegend=False,
        xaxis=dict(domain=[0, 1], automargin=False),
        yaxis=dict(domain=[0, 1], automargin=False),
    )
    return figure


def _pair_panel(
    title: str,
    summary: Any,
    plot: Any,
    class_name: str = "coverage-pair-panel",
    title_id: Optional[str] = None,
) -> Any:
    return html.Section(
        [
            html.H4(
                title,
                title=title,
                className="coverage-pair-panel-header",
                **({"id": title_id} if title_id is not None else {}),
            ),
            plot,
            html.Footer(summary, className="coverage-pair-panel-footer"),
        ],
        className=class_name,
    )


def _pair_graph(figure: go.Figure) -> Any:
    return dcc.Graph(
        figure=figure,
        responsive=True,
        style={"height": f"{PAIR_PLOT_HEIGHT}px"},
        className="coverage-pair-plot-row",
        config={"displaylogo": False},
    )


def _pair_summary(data: CoverageData, x: str, y: str, result: Optional[Dict]) -> Any:
    names = [axis.name for axis in data.axes]
    if x == y or x not in names or y not in names:
        return []
    columns = [names.index(x), names.index(y)]
    if any(data.axes[column].kind == "constant" for column in columns):
        return []
    active = np.isfinite(data.points[:, columns]).all(axis=1)
    pair = next((p for p in (result or {}).get("pairs", []) if {p["x"], p["y"]} == {x, y}), {})
    geometry = pair_geometry(data, columns, active, include_discrepancy="dd_method" not in pair)
    reference = geometry.get("reference")
    dd = geometry.get("dd", pair)
    detail = escape(geometry["detail"])
    unsupported = geometry.get("unsupported", False)
    reference_hint = ""
    if reference:
        reference_hint = (
            "<br>Amber marks a deterministic space-filling benchmark with the same number "
            "of valid joint-active trials. Optimality is not guaranteed."
        )
    elif geometry["max_radius"] is not None:
        reference_hint = "<br>A continuous reference requires a single legal rectangle."
    dd_hint = (
        "Distribution Discrepancy (DD)<br>Maximum difference in trial mass from the uniform "
        "target over the legal pair projection.<br>The amber line marks Reference DD at the "
        "same trial budget."
    )
    if dd.get("dd_detail"):
        dd_hint += "<br>" + escape(dd["dd_detail"])
    figure = _univariate_figure(
        [""],
        [
            (
                "Coverage Curve",
                (0, 0.44),
                "Share of legal support within the radius of a "
                "nearest observed trial. Distance is Euclidean and normalized by the pair "
                "diagonal. A categorical mismatch spans one axis. A radius of 100% equals "
                "the full diagonal.<br>"
                + detail
                + reference_hint,
            ),
            (
                PAIR_METRICS["max_radius"],
                (0.47, 0.64),
                "Smallest common radius covering the legal "
                "pair projection.<br>" + detail + reference_hint,
            ),
            (
                "Average Distance",
                (0.65, 0.82),
                "Mean distance to the nearest trial, equal to "
                "the area above the coverage curve.<br>" + detail + reference_hint,
            ),
            ("DD", (0.83, 1), dd_hint),
        ],
        0,
        55,
    )
    figure.update_annotations(font_size=10)
    figure.update_layout(
        yaxis2=dict(visible=False, fixedrange=True, domain=[0.08, 0.58], anchor="x", range=[0, 1]),
    )
    if geometry["max_radius"] is not None:
        radii, values = geometry["radii"], geometry["covered"]
        limit = max(float(radii[-1]), 0.01)
        extend_curve = radii[-1] < limit
        if extend_curve:
            radii = np.r_[radii, limit]
            values = np.r_[values, 1.0]
        figure.layout.xaxis.update(
            range=[0, limit],
            showticklabels=True,
            tickmode="array",
            tickvals=[0, limit],
            tickformat=".2%",
            anchor="y2",
        )
        figure.add_scatter(
            x=radii,
            y=values,
            xaxis="x",
            yaxis="y2",
            mode="lines",
            line=dict(
                color=OCCUPANCY_COLORS[-1],
                width=1.5,
                shape="hv" if geometry["step_curve"] else "linear",
            ),
            fill="tozeroy",
            fillcolor="rgba(94, 171, 152, 0.14)",
            hovertemplate="Radius: %{x:.2%}<br>Covered search space: %{y:.1%}<extra></extra>",
        )
    else:
        figure.add_annotation(
            x=0,
            xref="paper",
            xanchor="left",
            y=0,
            yref="paper",
            yshift=-9,
            text=UNSUPPORTED_GEOMETRY if unsupported else detail,
            hovertext=detail if unsupported else None,
            showarrow=False,
        )
    if reference:
        radius, covered = reference["radius"], reference["coverage"]
        figure.add_scatter(
            x=radii,
            y=np.r_[reference["covered"], 1.0] if extend_curve else reference["covered"],
            xaxis="x",
            yaxis="y2",
            mode="lines",
            line=dict(
                color=UNIVARIATE_REFERENCE,
                width=1,
                dash="dash",
                shape="hv" if reference["step_curve"] else "linear",
            ),
            hovertemplate="Radius: %{x:.2%}<br>Covered search space: %{y:.1%}"
            "<extra>Balanced reference</extra>",
        )
        figure.add_shape(
            type="line",
            xref="x",
            yref="y2",
            x0=radius,
            x1=radius,
            y0=0,
            y1=1,
            line=dict(color=UNIVARIATE_REFERENCE, width=1, dash="dot"),
        )
        figure.add_scatter(
            x=[radius],
            y=[covered],
            xaxis="x",
            yaxis="y2",
            mode="markers",
            marker=dict(size=7, color=UNIVARIATE_BAR, line=dict(color="white", width=1)),
            cliponaxis=False,
            hovertemplate="Coverage at Ref. Radius: %{y:.1%}<extra></extra>",
        )
        on_right = radius < limit / 2
        figure.add_annotation(
            xref="x",
            yref="y2",
            x=radius,
            y=max(0.24, covered - 0.21),
            xanchor="left" if on_right else "right",
            xshift=8 if on_right else -8,
            text=f"{covered:.1%}",
            showarrow=False,
            bgcolor="rgba(94, 171, 152, 0.14)",
            borderpad=2,
            font_size=11,
        )
    for column, key, benchmark in (
        (2, "max_radius", "radius"),
        (3, "mean", "mean"),
    ):
        _univariate_metric(
            figure,
            column,
            [geometry.get(key)],
            [reference[benchmark]] if reference else None,
            formatter="{:.2%}".format,
            range_multiplier=3,
        )
    reference_dd = dd.get("reference_dd")
    _univariate_metric(
        figure,
        4,
        [dd.get("observed_dd")],
        [reference_dd] if reference_dd is not None else None,
        formatter="{:.2%}".format,
        range_multiplier=3,
    )
    return dcc.Graph(
        figure=figure,
        responsive=True,
        style={"height": figure.layout.height, "minWidth": 0},
        className="coverage-overview-plot",
        config={"displayModeBar": False},
    )


def _pair_matrix(result: Optional[Dict], metric: str, names: List[str]) -> go.Figure:
    if result is None:
        return _pair_figure(
            _empty_figure(
                "Run pairwise analysis to populate the matrix. "
                "A selected scatter is available immediately."
            ),
            matrix=True,
        )
    reference_key = PAIR_METRIC_REFERENCES.get(metric)
    metric_name = "DD" if metric == "observed_dd" else PAIR_METRICS.get(metric, metric)
    values = np.full((len(names), len(names)), np.nan)
    lookup = {name: i for i, name in enumerate(names)}
    unsupported = []
    unavailable = []
    for row in result["pairs"]:
        x, y = row["x"], row["y"]
        if x not in lookup or y not in lookup:
            continue
        if metric in ("max_radius", "coverage_at_reference_radius") and row.get("radius_unsupported"):
            reason = escape(row["radius_detail"])
            unsupported.extend(((x, y, reason), (y, x, reason)))
        value = row.get(metric)
        if reference_key is not None:
            reference = row.get(reference_key)
            if value is not None and reference is not None:
                value -= reference
            else:
                reason = row.get("dd_detail") if metric == "observed_dd" else None
                if reason or value is not None:
                    reason = escape(reason or f"Reference {metric_name} is unavailable.")
                    markers = (
                        unsupported if metric == "observed_dd" and row.get("dd_unsupported")
                        else unavailable
                    )
                    markers.extend(((x, y, reason), (y, x, reason)))
                value = None
        if value is not None:
            i, j = lookup[x], lookup[y]
            values[i, j] = values[j, i] = value
    value_format = ".0%" if metric in ("occupancy", "coverage_at_reference_radius") else ".1%"
    severity = _pair_severity(values, metric)
    figure = go.Figure(
        go.Heatmap(
            x=names,
            y=names,
            z=severity,
            customdata=values * 100 if reference_key is not None else values,
            colorscale=PAIR_CONCERN_COLORS,
            hoverongaps=False,
            zmin=0,
            zmax=1,
            showscale=False,
            hoverinfo="none",
        )
    )
    for markers, symbol, label in (
        (unsupported, "x", UNSUPPORTED_GEOMETRY),
        (unavailable, "circle-open", f"{metric_name} unavailable"),
    ):
        if not markers:
            continue
        x, y, reasons = zip(*markers)
        figure.add_scatter(
            x=x,
            y=y,
            text=reasons,
            mode="markers",
            marker=dict(symbol=symbol, color="#64748b", size=8),
            showlegend=False,
            hovertemplate=f"%{{x}} × %{{y}}<br>{label}<br>%{{text}}<extra></extra>",
        )
    if len(names) <= 12:
        for i, j in np.argwhere(np.isfinite(values)):
            value = values[i, j]
            label = (
                f"{value * 100:+.1f}" if reference_key is not None else format(value, value_format)
            )
            figure.add_annotation(
                x=names[j],
                y=names[i],
                text=label,
                showarrow=False,
                font=dict(size=12, color=_pair_text_color(float(severity[i, j]))),
            )
    _pair_figure(figure, matrix=True)
    figure.update_layout(
        yaxis=dict(autorange="reversed", showgrid=False, zeroline=False),
        xaxis=dict(tickangle=-35, showgrid=False, zeroline=False),
    )
    return figure


def _scatter_axis(data: CoverageData, column: int, indices: np.ndarray, count: int) -> tuple:
    """Locate coverage cell edges and observations in the same plotting coordinates."""
    axis = data.axes[column]
    if axis.size is None:
        values = data.points[indices, column].tolist()
        edges = np.linspace(0, 1, count + 1)
        options = dict(type="linear", range=[0, 1])
    else:
        if axis.kind in ("categorical", "ordinal", "constant"):
            cuts = np.array([(cell * axis.size + count - 1) // count for cell in range(count + 1)])
            values = [str(data.values[k][axis.name]) for k in indices]
            edges = cuts - 0.5
            options = dict(
                type="category",
                range=[-0.5, axis.size - 0.5],
                categoryorder="array",
                categoryarray=list(map(str, axis.choices)),
            )
        else:
            values = [data.values[k][axis.name] for k in indices]
            # Shift equal-width edges by half the smallest nonzero gap to a lattice rank.
            # This keeps ranks on a bin boundary inside the bin assigned by _pair_grid.
            offset = np.gcd(axis.size, count) / (2 * count)
            edges = axis.hp.lower + (np.linspace(0, axis.size, count + 1) - offset) * axis.step
            ticks = np.unique(np.linspace(0, axis.size - 1, min(axis.size, 6), dtype=int))
            options = dict(
                type="linear",
                range=[float(edges[0]), float(edges[-1])],
                tickmode="array",
                tickvals=axis.values_at(ticks),
            )
    return values, edges, options


def _cell_performance(
    data: CoverageData,
    columns: List[int],
    indices: np.ndarray,
    shape: tuple,
    costs: List[Any],
    statistic: str,
    optimize: str,
) -> tuple:
    """Aggregate finite objectives using exactly the coverage grid's cell assignment."""
    cells = []
    for column, count in zip(columns, shape):
        axis = data.axes[column]
        if axis.size is not None:
            ranks = axis.ranks([data.values[k][axis.name] for k in indices])
            cells.append(np.minimum(count - 1, ranks * count // axis.size))
        else:
            cells.append(np.minimum(count - 1, (data.points[indices, column] * count).astype(int)))
    grouped: Dict[tuple, List[float]] = {}
    for index, cell in zip(indices, zip(*cells)):
        value = costs[index]
        if value is not None and np.isfinite(value):
            grouped.setdefault(cell, []).append(float(value))
    aggregate = np.median if statistic == "median" else np.min if optimize == "lower" else np.max
    valid_cells = sorted(grouped)
    return np.asarray(valid_cells, dtype=int).reshape(-1, 2), np.asarray(
        [aggregate(grouped[cell]) for cell in valid_cells], dtype=float
    )


def _cell_coordinates(
    data: CoverageData, columns: List[int], cells: np.ndarray, edges: List[np.ndarray]
) -> List[List[Any]]:
    """Locate cell hover targets in numeric or categorical plotting coordinates."""
    coordinates = []
    for dimension, column in enumerate(columns):
        axis = data.axes[column]
        centers = (edges[dimension][:-1] + edges[dimension][1:]) / 2
        coordinates.append(
            [
                (
                    str(axis.choices[int(round(centers[cell[dimension]]))])
                    if axis.kind in ("categorical", "ordinal", "constant")
                    else float(centers[cell[dimension]])
                )
                for cell in cells
            ]
        )
    return coordinates


def _cell_tiles(
    grid: np.ndarray,
    edges: List[np.ndarray],
    highlight_empty: bool,
    performance_shapes: Optional[List[Dict]] = None,
) -> List[Dict]:
    """Draw rounded, spaced tiles in the actual coverage coordinates, including categories."""
    performance_colors = {
        (shape["x0"], shape["y0"]): shape["fillcolor"] for shape in (performance_shapes or [])
    }
    shapes = []
    for i, j in np.ndindex(grid.shape):
        count = grid[i, j]
        color = next(color for limit, _, color in CELL_DENSITY_LEVELS if count <= limit)
        if count == 0 and not highlight_empty:
            color = "#f4f5f7"
        elif count > 0 and performance_shapes is not None:
            color = performance_colors.get((float(edges[0][i]), float(edges[1][j])), "#e7ecf0")
        x0, x1 = float(edges[0][i]), float(edges[0][i + 1])
        y0, y1 = float(edges[1][j]), float(edges[1][j + 1])
        dx, dy = (x1 - x0) * 0.025, (y1 - y0) * 0.025
        x0, x1, y0, y1 = x0 + dx, x1 - dx, y0 + dy, y1 - dy
        rx, ry = (x1 - x0) * 0.1, (y1 - y0) * 0.1
        shapes.append(
            dict(
                type="path",
                xref="x",
                yref="y",
                layer="below",
                line=dict(width=0),
                fillcolor=color,
                path=(
                    f"M {x0 + rx},{y0} L {x1 - rx},{y0} Q {x1},{y0} {x1},{y0 + ry} "
                    f"L {x1},{y1 - ry} Q {x1},{y1} {x1 - rx},{y1} "
                    f"L {x0 + rx},{y1} Q {x0},{y1} {x0},{y1 - ry} "
                    f"L {x0},{y0 + ry} Q {x0},{y0} {x0 + rx},{y0} Z"
                ),
            )
        )
    return shapes


def _cell_legend(
    coloring: str,
    highlight_empty: bool,
    performance_trace: Optional[go.Scatter] = None,
    reference_radius: Optional[float] = None,
) -> Any:
    """Build the legend for the selected cell coloring."""
    if coloring == "none":
        return html.Div(className="coverage-cell-legend", **{"aria-hidden": "true"})
    levels = CELL_DENSITY_LEVELS
    scale = []
    heading = "Trials per cell"
    if coloring in ("performance", "coverage-radius"):
        if coloring == "performance":
            heading = "Cell performance"
            levels = [CELL_DENSITY_LEVELS[0]]
        else:
            heading = "Reference coverage radius"
            if reference_radius is not None:
                heading += f" · {reference_radius:.2%}"
            levels = []
        if performance_trace is not None:
            marker = performance_trace.marker
            low, high = marker.cmin, marker.cmax
            gradient = ", ".join(
                f"{color} {position * 100:g}%" for position, color in marker.colorscale
            )
            scale = [
                html.Small(performance_trace.name),
                html.Div(
                    className="coverage-cell-performance-scale",
                    style={"background": f"linear-gradient(to right, {gradient})"},
                    role="img",
                    **{"aria-label": (f"{performance_trace.name}: {low:.4g} to {high:.4g}")},
                ),
                html.Div(
                    [html.Span(f"{low:.4g}"), html.Span(f"{high:.4g}")],
                    className="coverage-cell-performance-limits",
                ),
            ]
    return html.Aside(
        [
            html.H5(heading),
            *scale,
            html.Div(
                [
                    html.Div(
                        [
                            html.Span(
                                className="coverage-cell-swatch",
                                style={
                                    "backgroundColor": (
                                        "#f4f5f7" if limit == 0 and not highlight_empty else color
                                    )
                                },
                                **{"aria-hidden": "true"},
                            ),
                            html.Span(label),
                        ],
                        className="coverage-cell-legend-item",
                    )
                    for limit, label, color in levels
                ],
                className="coverage-cell-legend-items",
            ),
        ],
        className="coverage-cell-legend",
    )


def _cell_rectangles(cells: np.ndarray, edges: List[np.ndarray], colors: List[str]) -> List[Dict]:
    return [
        dict(
            type="rect",
            xref="x",
            yref="y",
            layer="below",
            line=dict(width=0),
            fillcolor=color,
            x0=float(edges[0][i]),
            x1=float(edges[0][i + 1]),
            y0=float(edges[1][j]),
            y1=float(edges[1][j + 1]),
        )
        for (i, j), color in zip(cells, colors)
    ]


def _performance_cells(
    data: CoverageData,
    columns: List[int],
    cells: np.ndarray,
    costs: np.ndarray,
    edges: List[np.ndarray],
    label: str,
    optimize: str,
) -> tuple:
    """Color exact cell bounds and provide objective values on hover and a color scale."""
    low, high = float(costs.min()), float(costs.max())
    if low == high:
        low, high = low - 0.5, high + 0.5
    scale = "Viridis_r" if optimize == "lower" else "Viridis"
    colors = sample_colorscale(scale, ((costs - low) / (high - low)).tolist())
    shapes = _cell_rectangles(cells, edges, colors)
    coordinates = _cell_coordinates(data, columns, cells, edges)
    trace = go.Scatter(
        x=coordinates[0],
        y=coordinates[1],
        mode="markers",
        name=label,
        marker=dict(
            size=20,
            opacity=0,
            color=costs,
            colorscale=scale,
            cmin=low,
            cmax=high,
            showscale=False,
        ),
        customdata=costs,
        hovertemplate=escape(label) + ": %{customdata:.4g}<extra></extra>",
        showlegend=False,
    )
    return trace, shapes


def _radius_axis(axis: CoverageAxis) -> Dict[str, Any]:
    """Label an axis using its coordinates in the pairwise distance metric."""
    options: Dict[str, Any] = dict(
        type="linear", range=[0, 1], constrain="domain", showgrid=False, zeroline=False
    )
    if axis.size is not None:
        ranks = np.unique(np.linspace(0, axis.size - 1, min(axis.size, 6), dtype=int))
        ticks = ranks / max(1, axis.size - 1)
        if axis.kind == "categorical":
            ticks = ranks
            options["range"] = [-0.5, axis.size - 0.5]
        options.update(
            tickmode="array", tickvals=ticks, ticktext=list(map(str, axis.values_at(ranks)))
        )
    return options


def _radius_performance_figure(
    data: CoverageData,
    columns: List[int],
    result: Optional[Dict],
    objective_values: Optional[List[Any]],
    objective_label: Optional[str],
    optimize: str,
    trial_markers: str,
    elite_indices: Optional[List[int]],
) -> tuple:
    """Draw objective-colored disks at the reference radius in the pair projection."""
    x, y = [data.axes[column] for column in columns]
    figure = _pair_figure(go.Figure(), x.name, y.name)
    figure.update_xaxes(**_radius_axis(x))
    figure.update_yaxes(**_radius_axis(y), scaleanchor="x", scaleratio=1)
    pair = next(
        (
            row
            for row in (result or {}).get("pairs", [])
            if {row["x"], row["y"]} == {x.name, y.name}
        ),
        {},
    )
    active = np.isfinite(data.points[:, columns]).all(axis=1)
    radius = pair.get("reference_max_radius")
    if "reference_max_radius" not in pair:
        reference = pair_geometry(data, columns, active).get("reference")
        radius = reference["radius"] if reference else None

    costs = np.asarray(objective_values, dtype=float)
    if objective_values:
        active &= np.isfinite(costs)
    if not objective_values or not active.any():
        figure.add_annotation(
            text="No finite objective values for this parameter pair.",
            showarrow=False,
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
        )
        return figure, None, radius

    indices = np.flatnonzero(active)
    order = np.argsort(costs[indices] * (-1 if optimize == "lower" else 1), kind="stable")
    indices = indices[order]
    costs = costs[indices]
    points = _pair_projection(data, columns, active).points[order]
    low, high = float(costs.min()), float(costs.max())
    if low == high:
        low, high = low - 0.5, high + 0.5
    scale = "Viridis_r" if optimize == "lower" else "Viridis"
    colors = sample_colorscale(scale, ((costs - low) / (high - low)).tolist())
    elites = set(elite_indices or [])
    if trial_markers == "elites":
        colors = [color if index in elites else "#b8b8b8" for index, color in zip(indices, colors)]
    if radius is None:
        figure.add_annotation(
            text="Reference coverage radius is unavailable for this pair.",
            showarrow=False,
            x=0.5,
            y=1,
            xref="paper",
            yref="paper",
            yanchor="top",
            bgcolor="rgba(255,255,255,0.9)",
        )
    elif radius > 0:
        # The reported pair radius is normalized by the unit-square diagonal.
        r = float(radius * np.sqrt(2))
        figure.update_layout(
            shapes=[
                dict(
                    type="circle",
                    x0=cx - r,
                    x1=cx + r,
                    y0=cy - r,
                    y1=cy + r,
                    fillcolor=color,
                    line=dict(width=0),
                    layer="below",
                )
                for (cx, cy), color in zip(points, colors)
            ]
        )

    trace = go.Scatter(
        x=points[:, 0],
        y=points[:, 1],
        mode="markers",
        name=objective_label or "Objective",
        marker=dict(
            size=7,
            color=colors if radius == 0 and trial_markers == "elites" else costs,
            colorscale=scale,
            cmin=low,
            cmax=high,
            showscale=False,
            line=dict(color="white", width=1),
            opacity=[
                1 if radius == 0 or trial_markers == "all" or index in elites else 0
                for index in indices
            ],
        ),
        customdata=[
            [str(data.values[index][x.name]), str(data.values[index][y.name]), cost]
            for index, cost in zip(indices, costs)
        ],
        hovertemplate=(
            f"{escape(x.name)}: %{{customdata[0]}}<br>{escape(y.name)}: %{{customdata[1]}}<br>"
            f"{escape(objective_label or 'Objective')}: %{{customdata[2]:.4g}}<extra></extra>"
        ),
    )
    figure.add_trace(trace)
    return figure, trace, radius


def _pair_supports_ideal_binning(data: CoverageData, x: str, y: str) -> bool:
    """Offer ideal binning for distinct axes with continuous support."""
    continuous = {axis.name for axis in data.axes if axis.size is None}
    return x != y and x in continuous and y in continuous


def _scatter(
    data: CoverageData,
    x: str,
    y: str,
    result: Optional[Dict] = None,
    highlight_empty: bool = True,
    elite_indices: Optional[List[int]] = None,
    elite_label: Optional[str] = None,
    objective_values: Optional[List[Any]] = None,
    objective_label: Optional[str] = None,
    performance_statistic: str = "best",
    objective_optimize: str = "lower",
    cell_coloring: str = "density",
    trial_markers: str = "all",
    ideal_binning: bool = False,
) -> Any:
    names = [axis.name for axis in data.axes]
    if x not in names or y not in names:
        return _pair_panel(
            "Parameter pair",
            "Select two parameters to inspect their sampled projection.",
            _pair_graph(_pair_figure(_empty_figure("Select two parameters."))),
            class_name="coverage-pair-scatter-panel",
        )
    i, j = names.index(x), names.index(y)
    columns = [i, j]
    if cell_coloring == "coverage-radius":
        figure, trace, radius = _radius_performance_figure(
            data,
            columns,
            result,
            objective_values,
            objective_label,
            objective_optimize,
            trial_markers,
            elite_indices,
        )
        legend = _cell_legend(cell_coloring, False, trace, radius)
        if radius and any(
            data.axes[column].kind == "categorical" and (data.axes[column].size or 0) > 2
            for column in columns
        ):
            legend.children.append(
                html.Small(
                    "Circles use category positions as a visual guide. "
                    "All category mismatches have the same distance."
                )
            )
        return _pair_panel(
            f"{x} × {y}" + (f" · {elite_label}" if elite_label else ""),
            None,
            html.Div([_pair_graph(figure), legend], className="coverage-pair-scatter"),
            class_name="coverage-pair-scatter-panel",
        )
    indices = (
        np.flatnonzero(np.isfinite(data.points[:, columns]).all(axis=1))
        if ideal_binning and _pair_supports_ideal_binning(data, x, y)
        else np.array([], dtype=int)
    )
    grid = None
    if len(indices):
        trial_count = len(indices)
        shape = (trial_count, trial_count)
        points = data.points[np.ix_(indices, columns)]
        trial_cells = np.minimum(trial_count - 1, (points * trial_count).astype(int))
        # Empty cells share the plot background. Store only the cells hit by trials.
        occupied_cells, counts = np.unique(trial_cells, axis=0, return_counts=True)
    else:
        grid, active = _pair_grid(data, columns, (result or {}).get("bins", DEFAULT_BINS))
        indices = np.flatnonzero(active)
        shape = grid.shape
    x_values, x_edges, x_options = _scatter_axis(data, i, indices, shape[0])
    y_values, y_edges, y_options = _scatter_axis(data, j, indices, shape[1])
    edges = [x_edges, y_edges]
    cell_coloring = (
        cell_coloring if cell_coloring in ("none", "density", "performance") else "density"
    )
    trial_markers = trial_markers if trial_markers in ("none", "all", "elites") else "all"
    if cell_coloring == trial_markers == "none":
        trial_markers = "all"
    figure = go.Figure()
    performance_trace = None
    performance_shapes: List[Dict] = []
    if cell_coloring == "performance":
        note = None
        if not objective_values:
            note = objective_label or "No optimization objective"
        else:
            cells, values = _cell_performance(
                data,
                columns,
                indices,
                shape,
                objective_values,
                performance_statistic,
                objective_optimize,
            )
            statistic_label = "Median" if performance_statistic == "median" else "Best Trial"
            label = f"{objective_label or 'Objective'} · {statistic_label}"
            if len(values):
                performance_trace, performance_shapes = _performance_cells(
                    data,
                    columns,
                    cells,
                    values,
                    edges,
                    label,
                    objective_optimize,
                )
                figure.add_trace(performance_trace)
            else:
                note = "No finite objective values for this parameter pair."
        if note:
            figure.add_annotation(
                text=escape(note),
                x=0,
                y=1,
                xref="paper",
                yref="paper",
                xanchor="left",
                yanchor="top",
                showarrow=False,
                bgcolor="rgba(255,255,255,0.85)",
                font=dict(size=11, color="#475569"),
            )
    if cell_coloring == "density":
        density_cells = occupied_cells if grid is None else np.argwhere(grid >= 0)
        density_counts = counts if grid is None else grid.ravel()
        coordinates = _cell_coordinates(data, columns, density_cells, edges)
        figure.add_trace(
            go.Scatter(
                x=coordinates[0],
                y=coordinates[1],
                mode="markers",
                marker=dict(size=4 if grid is None else 20, opacity=0),
                customdata=density_counts,
                hovertemplate="Trials per cell: %{customdata}<extra></extra>",
                showlegend=False,
            )
        )
    if trial_markers != "none":
        elite_set = set(elite_indices or [])
        selected = [
            position
            for position, index in enumerate(indices)
            if trial_markers == "all" or index in elite_set
        ]
        figure.add_trace(
            go.Scattergl(
                x=[x_values[position] for position in selected],
                y=[y_values[position] for position in selected],
                mode="markers",
                name="Elite trials" if trial_markers == "elites" else "Trials",
                marker=(
                    dict(
                        size=10,
                        symbol="diamond",
                        color="#f59e0b",
                        line=dict(color="#92400e", width=1),
                    )
                    if trial_markers == "elites"
                    else dict(size=6, opacity=0.85, color="#3730a3")
                ),
                customdata=[
                    [
                        str(data.values[indices[p]][x]),
                        str(data.values[indices[p]][y]),
                        int(indices[p]) + 1,
                    ]
                    for p in selected
                ],
                hoverinfo="none",
            )
        )
    _pair_figure(figure, x, y)
    background = "#ffffff"
    if cell_coloring != "none":
        if grid is None:
            background = CELL_DENSITY_LEVELS[0][2] if highlight_empty else "#f4f5f7"
            colors = (
                [CELL_DENSITY_LEVELS[level][2] for level in np.searchsorted([0, 1, 3], counts)]
                if cell_coloring == "density"
                else ["#e7ecf0"] * len(occupied_cells)
            )
            shapes = _cell_rectangles(occupied_cells, edges, colors) + performance_shapes
        else:
            shapes = _cell_tiles(
                grid,
                edges,
                highlight_empty,
                performance_shapes if cell_coloring == "performance" else None,
            )
        figure.update_layout(shapes=shapes)
    figure.update_layout(plot_bgcolor=background, paper_bgcolor="#ffffff")
    figure.update_xaxes(**x_options)
    figure.update_yaxes(**y_options)
    for update_axis in (figure.update_xaxes, figure.update_yaxes):
        update_axis(
            showgrid=False,
            gridcolor="#eef2f6",
            gridwidth=1,
            zeroline=False,
            showline=True,
            linecolor="#cbd5e1",
            linewidth=1,
            tickfont=dict(color="#475569"),
            title_font=dict(color="#334155"),
        )
    return _pair_panel(
        f"{x} × {y}" + (f" · {elite_label}" if elite_label else ""),
        None,
        html.Div(
            [_pair_graph(figure), _cell_legend(cell_coloring, highlight_empty, performance_trace)],
            className="coverage-pair-scatter",
        ),
        class_name="coverage-pair-scatter-panel",
    )


def _empty_figure(message: str) -> go.Figure:
    figure = _figure(go.Figure(), "", "")
    figure.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    return figure


def _global_comparison(
    baseline: Optional[Dict], key: str, uniformity: bool = False, trials: Optional[int] = None
) -> Any:
    """Keep each random reference beside the metric it actually evaluates."""
    metric = (baseline or {}).get("metrics", {}).get(key, {})
    percentile = metric.get("percentile")
    if not baseline or percentile is None:
        return html.Small(
            "Run or recompute random comparisons for matching trials and reference settings."
        )
    coverage = 100 - percentile
    if uniformity:
        usual = 5 <= coverage <= 95
        status = "Consistent with random sampling" if usual else "Outside the usual random range"
        size = f"of {trials:,} trials" if trials is not None else "of the same size"
        explanation = (
            "The observed uniformity is within the usual range for "
            + (
                f"{trials:,} random trials."
                if trials is not None
                else "random designs of the same size."
            )
            if usual
            else ("More" if coverage > 95 else "Less")
            + f" uniform than typical random designs {size}."
        )
        if key == "mixed_mmd":
            explanation = (
                "The observed distribution is within the usual range for "
                + (
                    f"{trials:,} random trials."
                    if trials is not None
                    else "random designs of the same size."
                )
                if usual
                else ("Closer to" if coverage > 95 else "Further from")
                + f" the reference distribution than typical random designs {size}."
            )
        return html.Div(
            [
                html.Strong(status, className="coverage-uniformity-status"),
                html.P(explanation),
            ],
            className="coverage-uniformity-comparison",
            title=(
                "The usual random range spans the 5th to 95th percentiles. "
                "Each random design has the same trial count. Ties count half. "
                "Values outside this range can also occur by chance in random sampling. "
                "This comparison describes the sampling distribution, not optimization performance."
            ),
        )
    rank = int(round(coverage))
    suffix = "th" if 10 <= rank % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(rank % 10, "th")
    interpretation = (
        "Unusually good coverage"
        if coverage > 95
        else "Unusually poor coverage" if coverage < 5 else "Within usual random range"
    )
    return html.Div(
        [
            html.Strong(f"{rank}{suffix} percentile vs random"),
            html.Small(interpretation),
        ],
        className="coverage-global-comparison",
        title=(
            f"Coverage percentile: higher is better. Better coverage than about {coverage:.0f}% "
            f"of {baseline['designs']:,} random designs of the same trial count; ties count half. "
            f"Random median: {_number(metric.get('median'))}. "
            f"Random 5–95%: {_number(metric.get('lower'))} – {_number(metric.get('upper'))}. "
            "The 5–95% range is an orientation, not a universal quality threshold."
        ),
    )


def _uniformity_scope(result: Dict, metric: str = "centered") -> Any:
    """Expose the included parameters by mouse, keyboard, or touch."""
    mixed = metric == "mixed_mmd"
    parameters = result.get("mixed_parameters" if mixed else "parameters")
    label = "Search-space parameters" if mixed else "Continuous parameters"
    if parameters is not None:
        label = (
            f"{len(parameters)} "
            + ("parameter" if mixed else "continuous parameter")
            + ("s" if len(parameters) != 1 else "")
            if parameters
            else "No varying parameters" if mixed else "No eligible continuous parameters"
        )
    explanation = result.get("mixed_reason" if mixed else "reason") or (
        "Only unconditional continuous parameters are included: " + ", ".join(parameters)
        if parameters
        else "Parameter scope is unavailable in this stored result."
    )
    if mixed and parameters:
        kinds = result.get("mixed_parameter_types", {})
        conditional = result.get("mixed_conditional_parameters", [])
        explanation = (
            "All varying parameters are included: "
            + ", ".join(
                name
                + " ("
                + kinds.get(name, "parameter")
                + (", conditional" if name in conditional else "")
                + ")"
                for name in parameters
            )
            + ". Constants do not affect the comparison."
        )
    return html.Details(
        [
            html.Summary([label, html.Span(" ⓘ", **{"aria-hidden": "true"})], title=explanation),
            html.Div(explanation),
        ],
        className="coverage-uniformity-scope",
    )


def _module_summary(
    analysis: str,
    result: Optional[Dict],
    baseline: Optional[Dict] = None,
    metric: str = "centered",
) -> Any:
    if result is None:
        return html.Small("Results appear after an explicit start.")
    if analysis == "discrepancy":
        rows = result.get("checkpoints", [])
        reference = []
        if rows:
            count = rows[-1]["trials"]
            used = result.get("mixed_trials", count) if metric == "mixed_mmd" else count
            reference.append(
                f"{used:,} of {count:,} trials used" if used < count else f"{count:,} trials"
            )
        if baseline:
            reference.append(f"{baseline['designs']:,} random reference designs")
        return html.Div(
            [
                _uniformity_scope(result, metric),
                (
                    _global_comparison(
                        baseline,
                        "centered_discrepancy" if metric == "centered" else metric,
                        uniformity=True,
                        trials=rows[-1]["trials"] if rows else None,
                    )
                    if result.get(metric) is not None
                    else html.Small(
                        result.get("mixed_reason" if metric == "mixed_mmd" else "reason")
                        or "Recalculate sampling uniformity to evaluate this method."
                    )
                ),
                (
                    dcc.Graph(
                        figure=_relative_discrepancy_figure(result, baseline, metric),
                        responsive=True,
                        style={"height": "170px"},
                        config={"displayModeBar": False},
                    )
                    if baseline and result.get(metric) is not None
                    else None
                ),
                (
                    html.Small(" · ".join(reference), className="coverage-uniformity-reference")
                    if reference
                    else None
                ),
            ],
            className="coverage-discrepancy-summary",
        )
    if analysis == "radius":
        return html.Div(
            [
                html.Div(
                    [
                        _metric(label, _number(result[key]), "Lower is better"),
                        _global_comparison(baseline, baseline_key),
                    ]
                )
                for key, label, baseline_key in (
                    ("p95", "p95 distance", "p95_radius"),
                    ("max", "Maximum sampled distance", "max_radius"),
                )
            ]
        )
    return None


def _relative_discrepancy_figure(result: Dict, baseline: Dict, metric: str) -> go.Figure:
    """Show coverage ranks on a fixed scale, independently of absolute discrepancy."""
    rows = result.get("checkpoints", [])
    bands = baseline.get("discrepancy_bands", [])
    if not rows or [row["trials"] for row in rows] != [row["trials"] for row in bands]:
        figure = _empty_figure("Recompute discrepancy and random comparisons for matching trials.")
        figure.update_layout(height=170, margin=dict(l=35, r=15, t=20, b=35))
        return figure
    ranks = [
        (
            100 - row[metric]["percentile"]
            if row.get(metric, {}).get("percentile") is not None
            else None
        )
        for row in bands
    ]
    figure = go.Figure(
        go.Scatter(
            x=[row["trials"] for row in rows],
            y=ranks,
            mode="lines+markers",
            line=dict(color="#315cd6", width=2),
            marker=dict(size=[4] * (len(rows) - 1) + [7]),
            name="Relative distribution" if metric == "mixed_mmd" else "Relative uniformity",
            customdata=[
                (
                    (
                        "Outside the usual random range"
                        if rank < 5 or rank > 95
                        else "Within the usual random range"
                    )
                    if rank is not None
                    else "Reference unavailable"
                )
                for rank in ranks
            ],
            hovertemplate="%{x} trials<br>%{customdata}<extra></extra>",
        )
    )
    figure.update_layout(
        template="plotly_white",
        height=170,
        margin=dict(l=95, r=15, t=25, b=35),
        title=dict(
            text=(
                "Distribution relative to random"
                if metric == "mixed_mmd"
                else "Uniformity relative to random"
            ),
            font=dict(size=12),
            x=0,
        ),
        showlegend=False,
    )
    figure.update_xaxes(title_text="Trials", title_font=dict(size=11), nticks=5, showgrid=False)
    figure.update_yaxes(
        range=[0, 100],
        tickvals=[0, 50, 100],
        ticktext=(
            ["Further from reference", "Random median", "Closer to reference"]
            if metric == "mixed_mmd"
            else ["Less uniform", "Random median", "More uniform"]
        ),
        tickfont=dict(size=10),
        fixedrange=True,
        showgrid=False,
        zeroline=False,
    )
    if metric == "mixed_mmd":
        figure.update_layout(margin=dict(l=130))
    for boundary in (5, 95):
        figure.add_hline(y=boundary, line_color="#e2e8f0", line_dash="dot", line_width=1)
    figure.add_hline(y=50, line_color="#94a3b8", line_dash="dash", line_width=1)
    return figure


def _discrepancy_figure(result: Dict, baseline: Optional[Dict], metric: str) -> go.Figure:
    rows = result.get("checkpoints", [])
    if not rows:
        return _empty_figure("Recompute discrepancy to see its trajectory.")
    if not any(row.get(metric) is not None for row in rows):
        return _empty_figure(
            result.get("mixed_reason" if metric == "mixed_mmd" else "reason")
            or "Unavailable for this search space."
        )
    figure = go.Figure()
    bands = (baseline or {}).get("discrepancy_bands", [])
    if bands and [row["trials"] for row in rows] == [row["trials"] for row in bands]:
        if any(row.get(metric, {}).get("median") is not None for row in bands):
            x = [row["trials"] for row in bands]
            figure.add_trace(
                go.Scatter(
                    x=x,
                    y=[row[metric]["upper"] for row in bands],
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            figure.add_trace(
                go.Scatter(
                    x=x,
                    y=[row[metric]["lower"] for row in bands],
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(100,116,139,0.18)",
                    name="Random 5–95%",
                    hoverinfo="skip",
                )
            )
            figure.add_trace(
                go.Scatter(
                    x=x,
                    y=[row[metric]["median"] for row in bands],
                    mode="lines",
                    line=dict(color="#64748b", dash="dash"),
                    name="Random median",
                    hovertemplate="%{x} trials<br>Random median: %{y:.5g}<extra></extra>",
                )
            )
    figure.add_trace(
        go.Scatter(
            x=[row["trials"] for row in rows],
            y=[row.get(metric) for row in rows],
            mode="lines+markers",
            line=dict(color="#315cd6"),
            name="Observed",
            hovertemplate="%{x} trials<br>Observed: %{y:.5g}<extra></extra>",
        )
    )
    _figure(
        figure,
        "Trials",
        (
            "MMD distance to reference distribution"
            if metric == "mixed_mmd"
            else DISCREPANCY_METRICS[metric] + " discrepancy (lower is better)"
        ),
    )
    figure.update_yaxes(type="linear" if metric == "mixed_mmd" else "log")
    return figure


def _discrepancy_details(
    result: Optional[Dict], baseline: Optional[Dict] = None, metric: str = "centered"
) -> Any:
    if not result:
        return html.P("Run the discrepancy module to see its details.")
    mixed = metric == "mixed_mmd"
    parameters = result.get("mixed_parameters" if mixed else "parameters")
    comparison = (
        (baseline or {})
        .get("metrics", {})
        .get("centered_discrepancy" if metric == "centered" else metric, {})
    )
    values = [
        _metric(
            "MMD distance" if mixed else DISCREPANCY_METRICS[metric] + " discrepancy",
            _number(result.get(metric)),
            (
                "Smaller values indicate a closer match to the reference distribution."
                if mixed
                else "Smaller values indicate a more uniform distribution."
            ),
        )
    ]
    if comparison.get("median") is not None:
        values.extend(
            [
                _metric("Random median", _number(comparison["median"])),
                _metric(
                    "Random 5–95%",
                    _number(comparison["lower"]) + " – " + _number(comparison["upper"]),
                ),
            ]
        )
    definition = {
        "mixed_mmd": "MMD compares the joint distribution of all varying parameters with valid "
        "reference configurations. Ordered sampling coordinates use Gaussian kernels; "
        "categories use equality. Two inactive values match, while an active and an inactive "
        "value do not. Conditions, forbidden combinations, and configured sampling weights "
        "are respected when drawing the references.",
        "centered": "Centered uses a uniformity measure symmetric about the centre "
        "of the normalized space.",
        "l2_star": "L2-star aggregates squared differences between the trial fraction "
        "in origin-anchored boxes and each box's volume, then takes the square root.",
        "wrap_around": "Wrap-around evaluates uniformity with a periodic treatment "
        "of the normalized boundaries.",
    }[metric]
    return html.Div(
        [
            html.H3("Method & raw values"),
            html.Div(values, className="coverage-metric-grid"),
            html.P(definition),
            (
                html.P(
                    (
                        "Closer to the reference distribution than about "
                        if mixed
                        else "More uniform than about "
                    )
                    + f"{100 - comparison['percentile']:.0f}% "
                    f"of {baseline['designs']:,} random designs of the same trial count. "
                    "Ties count half; this rank is descriptive, not an optimization score."
                )
                if baseline and comparison.get("percentile") is not None
                else None
            ),
            dcc.Graph(
                figure=_discrepancy_figure(result, baseline, metric),
                responsive=True,
                config={"displaylogo": False},
            ),
            html.P(
                result.get("mixed_reason" if mixed else "reason")
                or (
                    ("Included parameters: " if mixed else "Unconditional continuous parameters: ")
                    + ", ".join(parameters)
                    if parameters
                    else "Parameter scope is unavailable in this stored result."
                )
            ),
            html.P(
                f"The comparison uses {result.get('mixed_trials', 0):,} sampled trials and "
                f"{result.get('mixed_reference_samples', 0):,} shared reference configurations. "
                f"The Gaussian kernel width is {result.get('mixed_kernel_scale', 0.2):g}. "
                "Reference work is bounded; larger histories use reproducible subsets at each "
                "checkpoint, with the same rule applied to observed and random designs. "
                "The vertical axis is linear so an exact match at zero remains visible."
                if mixed
                else "Coordinates follow the configured sampling distributions, including log scales. "
                "The vertical axis is logarithmic. Discrepancy can rise when adding trials. "
                "It measures uniformity, not objective quality."
            ),
            html.Small(
                "The band contains the central 90% of random designs at each trial count."
                if (baseline or {}).get("discrepancy_bands")
                else "Run random comparisons to add a median and 5–95% band for this metric."
            ),
            html.P(
                "Agreement with the reference distribution does not prove that the search space "
                "is sufficiently explored or that optimization is successful. "
                "The relative chart compares designs separately at each trial count. "
                "A falling relative position can coincide with decreasing absolute discrepancy. "
                "Dotted guides mark the 5th and 95th percentiles; the dashed line marks the random median."
            ),
        ]
    )


def _radius_details(result: Optional[Dict]) -> Any:
    if not result:
        return html.P("Run coverage radius to see its distance distribution and uncovered regions.")
    return html.Div(
        [
            html.H3("Coverage Radius"),
            html.P(
                "At 95% of reference points, the nearest trial is within the p95 distance. "
                "The maximum is the largest distance found among sampled reference points. "
                "Distances are normalized; they are not percentages of covered volume."
            ),
            html.Div(
                [
                    _metric(
                        key.upper() if key.startswith("p") else key.title(), _number(result[key])
                    )
                    for key in ("median", "p90", "p95", "p99", "max")
                ],
                className="coverage-metric-grid coverage-radius-metrics",
            ),
            _graph(
                go.Figure(go.Bar(x=result["histogram_x"], y=result["histogram_y"])),
                "Distance to nearest trial",
                "Reference samples",
            ),
            html.Details(
                [
                    html.Summary("Distance definition"),
                    html.P(result["metric"]),
                    html.P(
                        f"{result['reference_samples']:,} reference samples. "
                        "Regions are sampled candidates."
                    ),
                ]
            ),
        ]
    )


def _region_detail(region: Dict, index: int, names: List[str]) -> Any:
    return html.Div(
        [
            html.H4(f"Region {index + 1}"),
            _metric("Distance", _number(region["distance"])),
            html.Dl(
                [
                    html.Div(
                        [
                            html.Dt(name),
                            html.Dd(_number(region[name]) if name in region else "Inactive"),
                        ]
                    )
                    for name in names
                ],
                className="coverage-definition-list",
            ),
        ]
    )


def _baseline_details(result: Optional[Dict]) -> Any:
    if not result:
        return html.P("Run the random baseline to compare against equivalent random designs.")
    cards = []
    for key, metric in result["metrics"].items():
        title = GROWTH_METRICS.get(key, key.replace("_", " ").title())
        if metric.get("mean") is None:
            cards.append(_card(title, [html.P("Unavailable for this search space.")]))
            continue
        observed, lower, upper = metric["observed"], metric["lower"], metric["upper"]
        figure = go.Figure(
            [
                go.Scatter(
                    x=[lower, upper],
                    y=[0, 0],
                    mode="lines",
                    line=dict(width=14, color="#cbd5e1"),
                    name="Random 5–95%",
                ),
                go.Scatter(
                    x=[metric["mean"]],
                    y=[0],
                    mode="markers",
                    marker=dict(symbol="line-ns", size=20, color="#475569"),
                    name="Random mean",
                ),
                go.Scatter(
                    x=[observed],
                    y=[0],
                    mode="markers",
                    marker=dict(size=12, color="#315cd6"),
                    name="Observed",
                ),
            ]
        )
        _figure(figure, "", "")
        figure.update_layout(height=105, margin=dict(l=25, r=25, t=5, b=35), showlegend=False)
        figure.update_yaxes(visible=False, range=[-1, 1])
        if key == "pairwise_occupancy":
            figure.update_xaxes(tickformat=".0%", autorange="reversed")
        cards.append(
            _card(
                title,
                [
                    html.Div(
                        [html.Span("Better coverage"), html.Span("Worse coverage")],
                        className="coverage-range-labels",
                    ),
                    dcc.Graph(
                        figure=figure,
                        responsive=True,
                        style={"height": "105px"},
                        config={"displayModeBar": False},
                    ),
                    html.P(
                        f"Random 5–95%: {_number(lower)} – {_number(upper)} · "
                        f"Observed: {_number(observed)}"
                    ),
                    html.Strong(f"{metric['percentile']:.0f}th percentile"),
                    html.Small(
                        " · Standardized deviation: "
                        + _number(metric.get("standardized_deviation"))
                    ),
                ],
            )
        )
    return html.Div(
        [
            html.H3("Random Baseline"),
            html.P(
                f"{result['designs']} random designs · seed {result['seed']}. "
                "Percentile measures random values below the observed metric; ties count half."
            ),
            html.Div(cards, className="coverage-baseline-grid"),
            html.Details(
                [
                    html.Summary("Detailed values"),
                    _table([{"metric": key, **value} for key, value in result["metrics"].items()]),
                    html.P(
                        "Discrepancy projection: "
                        + (", ".join(result["discrepancy_parameters"]) or "unavailable")
                    ),
                ]
            ),
        ]
    )


def _compatible_growth(realised: Optional[Dict], random: Optional[Dict]) -> bool:
    if not random or random.get("result") is None:
        return False
    if not realised or realised.get("result") is None:
        return True  # The random job includes its own realised trajectory.
    return (
        realised.get("run_id") == random.get("run_id")
        and realised.get("fingerprint") == random.get("fingerprint")
        and realised.get("version") == random.get("version")
        and all(
            realised.get("options", {}).get(key) == random.get("options", {}).get(key)
            for key in ("reference_samples", "seed")
        )
    )


def _growth_figure(
    realised: Optional[Dict], random: Optional[Dict], metric: str, overlay: bool
) -> go.Figure:
    result = (realised or {}).get("result") or (random or {}).get("result")
    if result is None:
        return _empty_figure("Run coverage growth to see the realised trajectory.")
    rows = result["checkpoints"]
    if not any(row.get(metric) is not None for row in rows):
        return _empty_figure(
            "This metric is unavailable in the stored result. "
            "Recompute if it predates the extended growth analysis."
        )
    figure = go.Figure()
    if overlay and random is not None and _compatible_growth(realised, random):
        bands = random["result"]["bands"]
        if any(b.get(metric, {}).get("mean") is not None for b in bands):
            x = [b["trials"] for b in bands]
            figure.add_trace(
                go.Scatter(
                    x=x,
                    y=[b.get(metric, {}).get("upper") for b in bands],
                    line=dict(width=0),
                    showlegend=False,
                )
            )
            figure.add_trace(
                go.Scatter(
                    x=x,
                    y=[b.get(metric, {}).get("lower") for b in bands],
                    fill="tonexty",
                    line=dict(width=0),
                    name="Random 5–95%",
                )
            )
            figure.add_trace(
                go.Scatter(
                    x=x,
                    y=[b.get(metric, {}).get("mean") for b in bands],
                    name="Random mean",
                    line=dict(dash="dash"),
                )
            )
    figure.add_trace(
        go.Scatter(
            x=[r["trials"] for r in rows],
            y=[r.get(metric) for r in rows],
            name="Realised",
            mode="lines+markers",
        )
    )
    _figure(figure, "Sampled trials", GROWTH_METRICS[metric])
    if metric in ("pairwise_occupancy", "marginal_max_gap"):
        figure.update_yaxes(tickformat=".0%")
    return figure
