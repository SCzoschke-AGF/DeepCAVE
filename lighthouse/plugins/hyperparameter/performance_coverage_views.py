"""Queued CHR and full-space candidate rankings with shared KDE interpretation."""

from typing import Any, Dict, Iterable

import json
from collections import Counter
from itertools import chain, islice
from threading import RLock
from urllib.parse import quote
from uuid import uuid4

import dash_bootstrap_components as dbc
import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, State, ctx, dash_table, dcc, html, no_update
from dash.dash_table.Format import Format, Scheme, Sign
from dash.exceptions import PreventUpdate
from scipy.special import expit

from lighthouse.evaluators.candidate_geometry import BIN_COUNT
from lighthouse.evaluators.candidate_selection import configuration_key, select_distance_candidates
from lighthouse.evaluators.coverage_candidates import (
    candidate_options,
    score_coverage_candidates,
    scoring_source_key,
)
from lighthouse.plugins.hyperparameter.coverage_planning_views import (
    optuna_export_study,
    plan_toml,
)
from lighthouse.plugins.hyperparameter.coverage_views import _empty_figure, _id
from lighthouse.utils.global_objective import objective_display_name, resolve_main_objective_id

_JOB_LOCK = RLock()
_RANKING_PAGE_SIZE = 8
_FULL_SPACE_TABS = ("full_space", "incumbent_distance")
_RANKING_TABS = (
    (
        "overall",
        "Best Candidates",
        "Highest-scoring candidates across all identified coverage gaps.",
    ),
    ("holes", "Best per Gap", "Highest-scoring candidate from each coverage gap."),
    ("full_space", "Best Candidates", "Highest-scoring candidates across the entire search space."),
    (
        "incumbent_distance",
        "Incumbent Distance",
        "Highest-scoring candidates selected evenly across five distance strata relative to the incumbent.",
    ),
)
_SETTINGS = (
    ("pool_size", "CHR candidate pool", 2000, 1, 10000),
    ("holes", "Coverage gaps", 15, 1, 100),
    ("reference_samples", "CHR reference samples", 2048, 32, 16384),
    ("seed", "CHR seed", 42, 0, 2**32 - 2),
    ("global_pool_size", "Full-space candidate pool", 10000, 1, 100000),
    ("global_seed", "Full-space seed", 42, 0, 2**32 - 2),
    ("number_of_candidates", "Number of candidates", 20, 1, 100000),
)


def run_performance_analysis(
    run: Any, objective_id: int, directory: str, options: Any = None
) -> Dict[str, Any]:
    """Worker entry point; the dashboard never imports a benchmark script."""
    try:
        return score_coverage_candidates(run, objective_id, directory, options)
    except (ValueError, RuntimeError, FloatingPointError, ImportError, TimeoutError) as error:
        # RQ's generic failure state otherwise loses the actionable fit error in the UI.
        return {"error": str(error), "objective_id": objective_id}


def _export_label() -> list:
    return [html.I(className="fas fa-download", **{"aria-hidden": "true"}), "Export TOML"]


def ranking_columns(tab: str = "overall") -> list:
    """Share score columns and expose geometry for the corresponding views."""
    columns = [
        {"id": "rank", "name": "Rank", "type": "numeric"},
        {
            "id": "good_probability",
            "name": "Top-20% probability",
            "type": "numeric",
            "format": Format(precision=2, scheme=Scheme.percentage),
        },
        {
            "id": "kde_score",
            "name": "KDE score",
            "type": "numeric",
            "format": Format(precision=2, scheme=Scheme.fixed),
        },
        {
            "id": "relative_score",
            "name": "KDE vs. reference",
            "type": "numeric",
            "format": Format(precision=2, scheme=Scheme.fixed, sign=Sign.positive),
        },
    ]
    if tab not in _FULL_SPACE_TABS:
        columns.extend(
            [
                {"id": "hole_id", "name": "Coverage gap"},
                {
                    "id": "hole_radius",
                    "name": "Gap radius",
                    "type": "numeric",
                    "format": Format(precision=4, scheme=Scheme.fixed),
                },
            ]
        )
    elif tab == "incumbent_distance":
        columns.extend(
            [
                {
                    "id": "distance",
                    "name": "Incumbent distance (RMS)",
                    "type": "numeric",
                    "format": Format(precision=4, scheme=Scheme.fixed),
                },
                {"id": "bin", "name": "Distance stratum", "type": "numeric"},
            ]
        )
    # RTL table layout places Dash's leading selection column on the right.
    return columns[::-1]


def performance_panel() -> Any:
    """Build the right column without changing the covering-array controls."""
    advanced = html.Details(
        [
            html.Summary([html.Span("☷", **{"aria-hidden": "true"}), " Advanced"]),
            html.Div(
                [
                    html.H5("Candidate search settings"),
                    html.Div(
                        [
                            html.Label(
                                [
                                    label,
                                    dbc.Input(
                                        id=_id(f"performance-{name}-setting"),
                                        type="number",
                                        value=default,
                                        min=low,
                                        max=high,
                                        step=1,
                                        debounce=True,
                                        size="sm",
                                    ),
                                ]
                            )
                            for name, label, default, low, high in _SETTINGS
                        ],
                        className="coverage-candidate-settings",
                    ),
                ],
                className="coverage-planning-advanced-content",
            ),
        ],
        className="coverage-planning-advanced coverage-performance-advanced",
    )
    return html.Section(
        [
            dcc.Store(id=_id("performance-data")),
            dcc.Store(id=_id("performance-view")),
            dcc.Store(id=_id("performance-export-selection")),
            dcc.Store(id=_id("performance-ranking-page")),
            html.Div(
                [
                    html.Div(
                        [
                            html.Span(
                                html.I(className="fas fa-chart-bar"),
                                className="coverage-performance-icon",
                                **{"aria-hidden": "true"},
                            ),
                            html.H3("Performance scoring of coverage candidates"),
                        ],
                        className="coverage-performance-title",
                    ),
                    dbc.Button(
                        "Compute",
                        id=_id("performance-run"),
                        n_clicks=0,
                        color="primary",
                        size="sm",
                    ),
                    advanced,
                ],
                className="coverage-performance-header",
            ),
            html.Div(id=_id("performance-status"), role="status", **{"aria-live": "polite"}),
            html.Div(
                [
                    html.Div([html.Span(label), html.Strong("—", id=_id(f"performance-{name}"))])
                    for name, label in (
                        ("holes", "Coverage gaps analyzed"),
                        ("candidates", "Generated candidates"),
                        ("reference", "Reference"),
                        ("top", "Best candidate vs. reference"),
                    )
                ],
                className="coverage-performance-metrics",
            ),
            html.Div(
                [
                    html.H5("KDE score (Log Density Ratio) distribution"),
                    dcc.Graph(
                        id=_id("performance-chart"),
                        figure=performance_figure(None),
                        config={"displayModeBar": False},
                        responsive=True,
                        style={"height": "165px"},
                    ),
                    html.Div(
                        [
                            html.H4("Candidate rankings"),
                            html.Div(
                                dbc.Button(
                                    _export_label(),
                                    color="secondary",
                                    outline=True,
                                    size="sm",
                                    disabled=True,
                                    title=(
                                        "Select trials using the checkboxes "
                                        "to export their parameters."
                                    ),
                                ),
                                id=_id("performance-export"),
                                className="coverage-candidate-export",
                            ),
                        ],
                        className="coverage-candidate-rankings-header",
                    ),
                    html.Div(
                        [
                            html.Div(
                                [html.H5("Coverage Gaps"), html.H5("Full Search Space")],
                                className="coverage-candidate-tab-groups",
                            ),
                            dcc.Tabs(
                                id=_id("performance-tab"),
                                value="overall",
                                children=[
                                    dcc.Tab(
                                        id=_id(f"performance-tab-{value}"),
                                        label=label,
                                        value=value,
                                        className="coverage-candidate-tab",
                                        selected_className="coverage-candidate-tab-selected",
                                    )
                                    for value, label, _ in _RANKING_TABS
                                ],
                                className="coverage-candidate-tabs",
                            ),
                            *[
                                dbc.Tooltip(tooltip, target=_id(f"performance-tab-{value}"))
                                for value, _, tooltip in _RANKING_TABS
                            ],
                        ],
                        className="coverage-candidate-controls",
                    ),
                    dash_table.DataTable(
                        id=_id("performance-ranking"),
                        data=[],
                        columns=ranking_columns(),
                        cell_selectable=True,
                        row_selectable="multi",
                        selected_rows=[],
                        selected_row_ids=[],
                        page_action="none",
                        sort_action="native",
                        sort_by=[],
                        tooltip_header={
                            "good_probability": (
                                "Modelled membership in the best trial group, using the KDE "
                                "densities and actual good/bad group sizes. "
                                "Uncalibrated model estimate."
                            ),
                        },
                        style_table={"overflowX": "auto"},
                        style_as_list_view=True,
                        style_cell={
                            "fontSize": "11px",
                            "padding": "6px 7px",
                            "textAlign": "left",
                            "borderBottom": "1px solid #eeedf6",
                            "fontFamily": "inherit",
                            "color": "#393853",
                            "height": "29px",
                        },
                        style_header={
                            "backgroundColor": "#f8f7fd",
                            "fontWeight": "600",
                            "color": "#696287",
                            "fontSize": "10px",
                        },
                        style_cell_conditional=[
                            {
                                "if": {"column_id": c},
                                "textAlign": "right",
                                "fontVariantNumeric": "tabular-nums",
                            }
                            for c in (
                                "kde_score",
                                "relative_score",
                                "good_probability",
                                "hole_radius",
                                "distance",
                                "bin",
                            )
                        ],
                        style_data_conditional=[
                            {
                                "if": {"state": "active"},
                                "backgroundColor": "#f0e9ff",
                                "border": "1px solid #d8c8f5",
                            },
                            {
                                "if": {
                                    "filter_query": "{good_probability} > 0.5",
                                    "column_id": ["good_probability", "kde_score"],
                                },
                                "color": "#13944c",
                            },
                            {
                                "if": {
                                    "filter_query": "{relative_score} > 0",
                                    "column_id": "relative_score",
                                },
                                "color": "#13944c",
                            },
                            {
                                "if": {
                                    "filter_query": "{relative_score} < 0",
                                    "column_id": "relative_score",
                                },
                                "color": "#a14b78",
                            },
                        ],
                    ),
                    dbc.Pagination(
                        id=_id("performance-pagination"),
                        active_page=1,
                        max_value=1,
                        fully_expanded=False,
                        first_last=True,
                        previous_next=True,
                        size="sm",
                        class_name="justify-content-end mt-2 mb-0",
                    ),
                    html.P(
                        id=_id("performance-pool-summary"),
                        className="coverage-performance-interpretation",
                    ),
                ],
                className="coverage-performance-body",
            ),
            html.Div(id=_id("performance-details"), className="coverage-candidate-details"),
            html.Small(
                "Score = log p(x | good) − log p(x | bad); good = best 20% of completed trials; "
                "bad = remaining 80% of completed trials. "
                "The best observed trial is an in-sample reference, not independent validation. "
                "Scores are neither predicted objective values nor success probabilities. "
                "Top-20% probability uses the actual good/bad group sizes and is an "
                "uncalibrated KDE model estimate.",
                className="coverage-performance-footnote",
            ),
            html.Section(
                [
                    html.H4("How candidates are selected"),
                    html.P(
                        "A candidate is a parameter configuration that has not been tried yet. "
                        "All four views use the same KDE model (kernel density estimation). "
                        "It learns which parameter combinations are typical of the best 20% "
                        "of completed trials and which are typical of the remaining trials. "
                        "A higher score means a candidate looks more like the better group."
                    ),
                    html.H5("Coverage Gaps"),
                    html.Ol(
                        [
                            html.Li(
                                "Find gaps: Sample points across the search space and measure "
                                "their distance to the nearest tried configuration. Points "
                                "with large distances mark coverage gaps: regions with "
                                "little previous exploration. Objective values do not "
                                "influence this step."
                            ),
                            html.Li(
                                "Generate candidates: Keep untried configurations inside "
                                "these gaps, giving larger gaps more candidates. Then "
                                "score the candidates with the KDE model."
                            ),
                            html.Li(
                                "Best Candidates ranks all gap candidates by KDE score. "
                                "Best per Gap keeps the highest-scoring candidate from each "
                                "gap with candidates, then ranks those candidates by KDE score."
                            ),
                        ]
                    ),
                    html.H5("Full Search Space"),
                    html.Ol(
                        [
                            html.Li(
                                "Best Candidates ranks the entire full-space candidate pool "
                                "by KDE score, regardless of distance to the incumbent."
                            ),
                            html.Li(
                                "Incumbent Distance groups candidates into five distance strata "
                                "around the best observed configuration. Distances use normalized "
                                "parameters and the spread of the best 10% of trials sets the scale. "
                                "Stratum 1 is closest and stratum 5 includes candidates beyond "
                                "that spread. The generator aims for 1,000 candidates per stratum."
                            ),
                            html.Li(
                                "The distance view cycles through strata 1 to 5 and takes "
                                "the highest-scoring remaining candidate from each. It skips "
                                "exhausted strata and selects up to the requested number of "
                                "unique configurations. With enough candidates, a selection "
                                "of 20 contains four from each stratum."
                            ),
                        ]
                    ),
                    html.P(
                        "Select configurations across views to export them together. "
                        "Their actual performance is only known after running new trials."
                    ),
                ],
                className="coverage-candidate-procedures",
            ),
        ],
        className="coverage-card coverage-performance",
    )


def performance_figure(result: Any, tab: str = "overall") -> go.Figure:
    """Histogram of the entire pool's relative scores, with a zero reference."""
    candidates = candidate_pool(result, tab) if result else []
    if not candidates:
        figure = _empty_figure(
            "No unseen candidates in this pool."
            if result
            else "Select Compute to generate and score candidates."
        )
        figure.update_layout(height=165)
        return figure
    values = np.asarray([c["relative_score"] for c in candidates])
    counts, edges = np.histogram(values, bins=min(36, max(1, int(np.sqrt(len(values))))))
    centers = (edges[:-1] + edges[1:]) / 2
    figure = go.Figure(
        go.Bar(
            x=centers.tolist(),
            y=counts.tolist(),
            width=(np.diff(edges) * 0.92).tolist(),
            marker_color=[
                f"rgba(139, 94, 207, {0.3 + 0.6 * i / max(1, len(centers) - 1)})"
                for i in range(len(centers))
            ],
            hovertemplate="Relative KDE score: %{x:.4g}<br>Candidates: %{y}<extra></extra>",
        )
    )
    figure.add_vline(
        x=0,
        line_dash="dash",
        line_color="#995deb",
        line_width=1.4,
        annotation_text="Best observed trial<br>(Reference)",
        annotation_position="top left" if np.median(values) < 0 else "top right",
    )
    lower, upper = min(0, edges[0]), max(0, edges[-1])
    padding = 0.04 * (upper - lower)
    figure.update_layout(
        template="plotly_white",
        height=165,
        showlegend=False,
        margin={"l": 22, "r": 15, "t": 24, "b": 40},
        bargap=0.06,
        font={"family": "inherit", "size": 10, "color": "#70678e"},
        xaxis={
            "title": "KDE score relative to reference",
            "range": [lower - padding, upper + padding],
            "showgrid": True,
            "gridcolor": "#f4f1fa",
            "zeroline": False,
        },
        yaxis={"showticklabels": False, "showgrid": False, "zeroline": False},
    )
    return figure


def candidate_pool(result: Dict, tab: str) -> list:
    """Keep the augmented full-space pool separate from CHR candidates."""
    return (
        result.get("full_space_candidates", []) if tab in _FULL_SPACE_TABS else result["candidates"]
    )


def ranking_candidates(result: Dict, tab: str) -> list:
    """Rank the requested view using the already scored candidates."""
    pool = candidate_pool(result, tab)
    if tab == "incumbent_distance":
        if not pool:
            return []
        if "distance_candidates" in result:
            return result["distance_candidates"]
        return select_distance_candidates(pool, result["options"]["number_of_candidates"])
    ordered = sorted(pool, key=lambda c: (-c["kde_score"], c["id"]))
    if tab == "holes":
        best: Dict[str, Dict] = {}
        for candidate in ordered:
            best.setdefault(candidate["hole_id"], candidate)
        return list(best.values())
    return ordered


def ranking_rows(result: Dict, ranked: list, page: int, sort_by: list) -> list:
    """Sort the complete ranking and serialize only the requested page."""
    labels = {h["id"]: f"Gap {i + 1}" for i, h in enumerate(result["holes"])}
    model = result["model"]
    log_prior_odds = np.log(len(model["good_trials"]) / len(model["bad_trials"]))
    entries: Iterable[tuple] = enumerate(ranked, 1)
    if sort_by:
        column = sort_by[0]["column_id"]

        def sort_value(entry: tuple) -> Any:
            rank, candidate = entry
            if column == "rank":
                return rank
            if column == "hole_id":
                return labels.get(candidate.get("hole_id"), "")
            # Probability is monotone in the KDE score for this fitted model.
            value = candidate.get("kde_score" if column == "good_probability" else column)
            return float("-inf") if value is None else value

        entries = iter(sorted(entries, key=sort_value, reverse=sort_by[0]["direction"] == "desc"))
    start = page * _RANKING_PAGE_SIZE
    return [
        {
            "id": c["id"],
            "rank": rank,
            "distance": c.get("distance"),
            "bin": c.get("bin"),
            "kde_score": c["kde_score"],
            "good_probability": float(expit(c["kde_score"] + log_prior_odds)),
            "relative_score": c["relative_score"],
            "hole_id": labels.get(c.get("hole_id")),
            "hole_radius": c.get("hole_radius"),
        }
        for rank, c in islice(entries, start, start + _RANKING_PAGE_SIZE)
    ]


def candidate_details(result: Dict, identifier: Any) -> Any:
    """Show actual raw/relative scores, CHR geometry, and a full configuration."""
    candidate = next(
        (
            c
            for c in chain(result["candidates"], result.get("full_space_candidates", []))
            if c["id"] == identifier
        ),
        None,
    )
    if candidate is None:
        return html.P("Select a candidate to inspect its score and configuration.")
    c = candidate

    def group(title: str, rows: list) -> Any:
        return html.Div(
            [
                html.H5(title),
                html.Dl([html.Div([html.Dt(label), html.Dd(value)]) for label, value in rows]),
            ]
        )

    if "hole_id" in c:
        hole_number = next(i + 1 for i, h in enumerate(result["holes"]) if h["id"] == c["hole_id"])
        search_title = "Coverage contribution"
        search_rows = [
            ("Coverage gap", f"Gap {hole_number} · {c['hole_id']}"),
            ("Original gap radius", f"{c['hole_radius']:.5g}"),
            ("Distance to gap center", f"{c['center_distance']:.5g}"),
            ("Radius reduction at center", f"{c['radius_reduction']:.5g}"),
        ]
    else:
        sampling = result["global_sampling"]
        search_title = "Full-space search"
        search_rows = [
            (
                "Evaluated unseen configurations",
                f"{result.get('supply', {}).get('final_count', sampling['count']):,}",
            ),
            ("Requested initial pool size", f"{sampling['requested']:,}"),
            ("Seed", str(sampling["seed"])),
        ]
        if "distance" in c:
            search_rows.extend(
                [
                    ("KDE rank", str(c.get("kde_rank", "—"))),
                    ("Distance to incumbent (RMS)", f"{c['distance']:.5g}"),
                    ("Distance stratum", str(c["bin"])),
                ]
            )
    config_group = group("Configuration", [(k, str(v)) for k, v in c["configuration"].items()][:5])
    config_group.children.append(
        html.Details(
            [
                html.Summary("Show full config"),
                html.Pre(json.dumps(c["configuration"], indent=2)),
            ],
            className="coverage-candidate-full-config",
        )
    )
    return [
        html.Div(
            html.H4("Selected candidate details"),
            className="coverage-candidate-details-header",
        ),
        html.Div(
            [
                group(
                    "Score interpretation",
                    [
                        ("Original KDE score", f"{c['kde_score']:.5g}"),
                        ("Reference KDE score", f"{c['reference_score']:.5g}"),
                        ("Relative KDE score", f"{c['relative_score']:+.5g}"),
                        ("Percentile in current pool", f"{c['percentile']:.1f}%"),
                        (
                            f"Trial #{c['reference_trial_number']} · "
                            f"{objective_display_name(result['model']['objective'])}",
                            f"{c['reference_objective']:.6g}",
                        ),
                    ],
                ),
                group(search_title, search_rows),
                config_group,
            ],
            className="coverage-candidate-detail-columns",
        ),
    ]


def _pool_summary(result: Dict, tab: str, rows: list) -> str:
    if tab == "holes":
        missing = len(result["holes"]) - len(rows)
        return f"Gaps without a generated candidate: {missing:,}." if missing else ""
    if tab not in _FULL_SPACE_TABS:
        return ""
    sampling = result.get("global_sampling")
    if sampling is None:
        return "Select Compute to generate full-space candidates."
    summary = []
    if sampling["count"] < sampling["requested"]:
        summary.append(
            "No unseen configurations remain in the finite search space."
            if sampling["stop_reason"] == "finite_space_exhausted"
            else f"Requested {sampling['requested']:,}; sampling limit reached after "
            f"{sampling['draws']:,} valid draws."
        )
    if supply := result.get("supply"):
        summary.append(
            f"Initial: {supply['initial_count']:,} · Added: {supply['added_count']:,}"
            f" · Pool: {supply['final_count']:,}."
        )
    if tab == "incumbent_distance":
        if not rows and result.get("full_space_candidates"):
            return " ".join([*summary, "Select Compute to prepare incumbent distances."])
        requested = result["options"]["number_of_candidates"]
        counts = Counter(row["bin"] for row in rows)
        strata = range(1, BIN_COUNT + 1)
        allocation = " · ".join(f"{b}: {counts[b]:,}" for b in strata)
        summary.append(f"Selected {len(rows):,} of {requested:,} · By stratum: {allocation}.")
        quota, extra = divmod(requested, BIN_COUNT)
        limited = [str(b) for b in strata if counts[b] < quota + (b <= extra)]
        if limited:
            summary.append(f"Limited candidate supply in strata {', '.join(limited)}.")
    return " ".join(summary)


def register_performance_callbacks(app: Any, jobs: Any, run_handler: Any) -> None:
    """Explicit refresh queues work; tab and row interactions use cached results."""
    directory = jobs.directory / "_coverage_candidates"

    @app.callback(  # type: ignore[untyped-decorator]
        Output(_id("performance-data"), "data"),
        Output(_id("performance-status"), "children"),
        Output(_id("performance-run"), "disabled"),
        Output(_id("performance-view"), "data"),
        Input(_id("performance-run"), "n_clicks"),
        Input(_id("context"), "data"),
        Input(_id("tick"), "n_intervals"),
        Input("global-main-objective-state", "data"),
        *[Input(_id(f"performance-{name}-setting"), "value") for name, *_ in _SETTINGS],
        State("global-run-selector", "value"),
        State(_id("performance-view"), "data"),
    )
    def performance_job(
        clicks: Any,
        context: Any,
        tick: Any,
        objective_state: Any,
        pool_size: Any,
        holes: Any,
        reference_samples: Any,
        seed: Any,
        global_pool_size: Any,
        global_seed: Any,
        number_of_candidates: Any,
        active_run: str,
        previous: Any,
    ) -> Any:
        if not context or context["run_id"] != active_run:
            raise PreventUpdate
        run = run_handler.get_run(active_run)
        objective_id = resolve_main_objective_id(run, (objective_state or {}).get("value"))
        error = None
        try:
            options = candidate_options(
                dict(
                    pool_size=pool_size,
                    holes=holes,
                    reference_samples=reference_samples,
                    seed=seed,
                    global_pool_size=global_pool_size,
                    global_seed=global_seed,
                    number_of_candidates=number_of_candidates,
                )
            )
        except ValueError as exception:
            options, error = {}, str(exception)
        if objective_id is None:
            view = {"run_id": run.id, "objective_id": None, "error": error}
            if view == previous:
                raise PreventUpdate
            return view, "Select a Main Objective in the sidebar.", True, view
        source_key = scoring_source_key(run, objective_id)
        with _JOB_LOCK:
            entry = jobs.poll(run.id, "candidate_scoring")
            running = entry.get("status") == "running"
            if (
                not error
                and clicks
                and _id("performance-run") in ctx.triggered_prop_ids.values()
                and not running
            ):
                try:
                    if not jobs.queue.ready():
                        raise RuntimeError(
                            "No analysis worker is available. Start a worker and retry."
                        )
                    job_id = f"coverage-candidates-{uuid4().hex}"
                    jobs.queue.enqueue(
                        run_performance_analysis,
                        args=[run, objective_id, str(directory), options],
                        job_id=job_id,
                        meta={
                            "display_name": "Coverage candidate KDE scoring",
                            "run_name": run.name,
                            "run_id": run.id,
                            "plugin_id": "search_space_coverage",
                            "analysis": "candidate_scoring",
                            "link": "/plugins/search_space_coverage",
                        },
                    )
                    entry.update(
                        status="running",
                        error=None,
                        job={
                            "id": job_id,
                            "fingerprint": source_key,
                            "trial_count": len(run.history),
                            "options": options,
                        },
                    )
                except Exception as exception:
                    entry.update(status="failed", error=str(exception))
                jobs._write(run.id, "candidate_scoring", entry)
            running = entry.get("status") == "running"
            result = entry.get("result")
            if result and result.get("objective_id") != objective_id:
                result = None
            if result and result.get("error"):
                error, result = result["error"], None
            if result and (
                result.get("source_key") != source_key or result.get("options") != options
            ):
                result = None
            status = error or (
                "Detecting coverage gaps, sampling and scoring candidates…"
                if running
                else (str(entry.get("error")) if entry.get("status") == "failed" else "")
            )
            view = {
                "run_id": run.id,
                "objective_id": objective_id,
                "source_key": source_key,
                "options": options,
                "result_key": result.get("cache_key") if result else None,
                "status": status,
                "computed_at": entry.get("computed_at"),
                "revision": context.get("revision"),
            }
            if previous == view:
                raise PreventUpdate
            payload = {
                "run_id": run.id,
                "objective_id": objective_id,
                "cache_key": result.get("cache_key") if result else None,
            }
            unchanged = previous and all(
                previous.get(key) == view.get(key)
                for key in ("run_id", "objective_id", "result_key")
            )
            return no_update if unchanged else payload, status, running or not bool(options), view

    def current_result(payload: Any, context: Any) -> Any:
        if not payload or not context or payload.get("run_id") != context.get("run_id"):
            return None
        result = jobs.read_candidate_result(context["run_id"])
        if (
            result
            and "candidates" in result
            and result.get("cache_key") == payload.get("cache_key")
            and result.get("source_key")
            == scoring_source_key(run_handler.get_run(context["run_id"]), result["objective_id"])
        ):
            return result
        return None

    @app.callback(  # type: ignore[untyped-decorator]
        Output(_id("performance-chart"), "figure"),
        Input(_id("performance-data"), "data"),
        Input(_id("performance-tab"), "value"),
        State(_id("context"), "data"),
    )
    def performance_chart(payload: Any, tab: str, context: Any) -> go.Figure:
        return performance_figure(current_result(payload, context), tab)

    @app.callback(  # type: ignore[untyped-decorator]
        Output(_id("performance-holes"), "children"),
        Output(_id("performance-candidates"), "children"),
        Output(_id("performance-reference"), "children"),
        Output(_id("performance-top"), "children"),
        Output(_id("performance-ranking"), "data"),
        Output(_id("performance-ranking"), "active_cell"),
        Output(_id("performance-pagination"), "active_page"),
        Output(_id("performance-ranking"), "selected_rows"),
        Output(_id("performance-ranking"), "selected_row_ids"),
        Output(_id("performance-ranking"), "columns"),
        Output(_id("performance-pool-summary"), "children"),
        Output(_id("performance-ranking"), "sort_by"),
        Output(_id("performance-ranking-page"), "data"),
        Output(_id("performance-pagination"), "max_value"),
        Input(_id("performance-data"), "data"),
        Input(_id("performance-tab"), "value"),
        Input(_id("performance-pagination"), "active_page"),
        Input(_id("performance-ranking"), "sort_by"),
        State(_id("context"), "data"),
        State(_id("performance-export-selection"), "data"),
    )
    def performance_results(
        payload: Any,
        tab: str,
        page: Any,
        sort_by: Any,
        context: Any,
        selection: Any,
    ) -> Any:
        result = current_result(payload, context)
        columns = ranking_columns(tab)
        if not result:
            return "—", "—", "—", "—", [], None, 1, [], [], columns, "", [], None, 1
        scope = {"run_id": context["run_id"], "cache_key": result["cache_key"]}
        selection = selection or {}
        is_current = selection.get("scope") == scope
        keys = selection.get("keys", []) if is_current else []
        pool = candidate_pool(result, tab)
        sort_prop = f"{_id('performance-ranking')}.sort_by"
        changes = set(ctx.triggered_prop_ids)
        ranked = ranking_candidates(result, tab)
        page_count = max(1, (len(ranked) + _RANKING_PAGE_SIZE - 1) // _RANKING_PAGE_SIZE)
        table_change = bool(changes) and changes <= {
            f"{_id('performance-pagination')}.active_page",
            sort_prop,
        }
        sort_by = (sort_by or []) if table_change else []
        page = min(max(1, page or 1), page_count) if table_change and sort_prop not in changes else 1
        rows = ranking_rows(result, ranked, page - 1, sort_by)
        wanted = set(keys)
        page_ids = {row["id"] for row in rows}
        selected_ids = set()
        if wanted:
            selected_ids = {
                c["id"]
                for c in pool
                if c["id"] in page_ids and configuration_key(c["configuration"]) in wanted
            }
        selected_rows = [i for i, row in enumerate(rows) if row["id"] in selected_ids]
        top = max((c["relative_score"] for c in pool), default=None)
        return (
            f"{len(result['holes']):,}",
            f"{len(pool):,}",
            f"Best observed trial #{result['reference_trial_number']}",
            f"{top:+.3f}" if top is not None else "—",
            rows,
            None,
            page,
            selected_rows,
            [rows[i]["id"] for i in selected_rows],
            columns,
            _pool_summary(result, tab, ranked),
            sort_by,
            {"scope": scope, "tab": tab, "page": page, "sort_by": sort_by},
            page_count,
        )

    @app.callback(  # type: ignore[untyped-decorator]
        Output(_id("performance-export-selection"), "data"),
        Input(_id("performance-ranking"), "selected_rows"),
        Input(_id("performance-data"), "data"),
        State(_id("context"), "data"),
        State(_id("performance-tab"), "value"),
        State(_id("performance-pagination"), "active_page"),
        State(_id("performance-ranking"), "sort_by"),
        State(_id("performance-ranking"), "data"),
        State(_id("performance-ranking-page"), "data"),
        State(_id("performance-export-selection"), "data"),
    )
    def performance_select(
        checked: Any,
        payload: Any,
        context: Any,
        tab: str,
        page: Any,
        sort_by: Any,
        displayed: Any,
        rendered: Any,
        selection: Any,
    ) -> Any:
        result = current_result(payload, context)
        if not result:
            return None
        scope = {"run_id": context["run_id"], "cache_key": result["cache_key"]}
        selection = selection or {}
        is_current = selection.get("scope") == scope
        keys = selection.get("keys", []) if is_current else []
        if f"{_id('performance-data')}.data" in ctx.triggered_prop_ids:
            return no_update if is_current else {"scope": scope, "keys": []}
        # A click during a pending page or sort change may refer to the old rows.
        if rendered != {"scope": scope, "tab": tab, "page": page, "sort_by": sort_by or []}:
            raise PreventUpdate
        displayed_ids = {row["id"] for row in displayed or []}
        configs = {
            c["id"]: configuration_key(c["configuration"])
            for c in candidate_pool(result, tab)
            if c["id"] in displayed_ids
        }
        checked_indices = set(checked or [])
        visible_keys = {
            i: configs[row["id"]] for i, row in enumerate(displayed or []) if row["id"] in configs
        }
        checked_keys = [key for i, key in visible_keys.items() if i in checked_indices]
        unchecked_keys = set(visible_keys.values()) - set(checked_keys)
        kept = [key for key in keys if key not in unchecked_keys]
        updated = list(dict.fromkeys(kept + checked_keys))
        if updated == keys:
            raise PreventUpdate
        return {"scope": scope, "keys": updated}

    @app.callback(  # type: ignore[untyped-decorator]
        Output(_id("performance-export"), "children"),
        Input(_id("performance-export-selection"), "data"),
        Input(_id("performance-data"), "data"),
        State(_id("context"), "data"),
    )
    def performance_export(selection: Any, payload: Any, context: Any) -> Any:
        result = current_result(payload, context) if selection and selection.get("keys") else None
        trials = []
        if (
            result
            and selection
            and selection.get("scope")
            == {"run_id": context["run_id"], "cache_key": result["cache_key"]}
        ):
            keys = dict.fromkeys(selection.get("keys", []))
            if keys:
                configs = {
                    configuration_key(c["configuration"]): c["configuration"]
                    for c in result["candidates"] + result.get("full_space_candidates", [])
                }
                trials = [{"parameters": configs[key]} for key in keys if key in configs]
        title = "Select trials using the checkboxes to export their parameters."
        if trials:
            try:
                study = optuna_export_study(run_handler.get_run(context["run_id"]))
                return html.A(
                    _export_label(),
                    href="data:application/toml;charset=utf-8,"
                    + quote(
                        plan_toml({"trials": trials}, study, sampling_method="objective_guided"),
                        safe="",
                    ),
                    download="coverage-candidates.toml",
                    className="btn btn-outline-secondary btn-sm",
                    title=f"Export {len(trials):,} selected configurations as TOML",
                )
            except ValueError as error:
                title = str(error)
        return dbc.Button(
            _export_label(), color="secondary", outline=True, size="sm", disabled=True, title=title
        )

    @app.callback(  # type: ignore[untyped-decorator]
        Output(_id("performance-details"), "children"),
        Input(_id("performance-ranking"), "active_cell"),
        Input(_id("performance-data"), "data"),
        Input(_id("performance-ranking"), "data"),
        State(_id("context"), "data"),
    )
    def performance_detail(cell: Any, payload: Any, rows: Any, context: Any) -> Any:
        result = current_result(payload, context)
        if not result:
            return ""
        identifier = cell.get("row_id") if cell else None
        if identifier is None and rows:
            identifier = rows[0]["id"]
        return candidate_details(result, identifier)
