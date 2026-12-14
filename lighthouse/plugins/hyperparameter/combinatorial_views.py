"""Compact strength profiles and on-demand combinatorial coverage diagnoses."""

from typing import Any, Dict, Optional

from math import prod

from dash import dcc, html

from lighthouse.plugins.hyperparameter.combinatorial_groups import diagnostic_cell, group_diagnostics
from lighthouse.plugins.hyperparameter.coverage_views import _id


def _percent(value: float) -> str:
    if value == 1:
        return "100%"
    if 0 < value < 0.001:
        return "<0.1%"
    return ">99.9%" if value > 0.999 else f"{100 * value:.1f}%"


def _next_cell(row: Dict) -> Optional[Dict]:
    return next(
        (cell for cell in row["cells"] if cell["strength"] == row["observed_strength"] + 1),
        None,
    )


def _cell_label(cell: Dict, trials: int) -> tuple:
    if cell["status"] == "computed":
        return (
            _percent(cell["coverage"]),
            "complete" if cell["missing"] == 0 else "partial",
            f"{cell['covered']:,} / {cell['total']:,} combinations · "
            f"{cell['complete_groups']:,} / {cell['groups']:,} fully covered {cell['strength']}-parameter combinations",
        )
    if cell["status"] == "trial_limit":
        return (
            "—",
            "unavailable",
            f"Full coverage needs at least {cell['required_trials']:,} trials; "
            f"{trials:,} sampled trials are available.",
        )
    if cell["status"] == "not_computed":
        return "…", "unavailable", "Not evaluated after stopping this resolution's calculation."
    return "…", "unavailable", "Not computed: exact enumeration exceeds the work limit."


def _configuration_cells(row: Dict, parameters: int, trials: int) -> list:
    """Count full binned configurations independently of next-strength coverage."""
    cell = _next_cell(row)
    label = "—"
    if cell:
        label, _, title = _cell_label(cell, trials)
    else:
        title = (
            "All strengths covered" if row["observed_strength"] == parameters else "Not computed"
        )
    points = row.get("discretization", {}).get("points")
    unique = f"{len({tuple(point) for point in points}):,}" if points is not None else "—"
    return [
        html.Span(
            unique,
            className="coverage-strength-count",
            title=(
                "Unique full configurations after feature binning; repetitions count once."
                if points is not None
                else "Unique full configurations unavailable in this saved result."
            ),
        ),
        html.Span(
            f"{prod(int(size) for size in row['levels'].values()):,}",
            className="coverage-strength-count",
            title=f"All possible configurations at maximum strength t = {parameters}.",
        ),
        html.Span(
            html.Strong(label),
            className="coverage-strength-coverage",
            title=title,
        ),
    ]


def _estimated_trials_cell(row: Dict) -> Any:
    """Display a sufficient plan size only after the heuristic closes every gap."""
    estimate = row.get("trial_estimate")
    label = "Not computed"
    title = "Refresh coverage to estimate additional trials needed to reach the next strength."
    if estimate:
        count = estimate["trials"]
        if count is not None:
            exact = estimate["optimality_proven"]
            label = ("" if exact else "≈ ") + f"{count:,}"
            title = (
                "Proven minimum additional trials."
                if exact
                else "Additional trials in a validated heuristic plan that reaches full coverage "
                "at the next strength. A smaller plan may exist."
            )
        else:
            label = estimate["status"]
            title = estimate.get("reason", "No complete plan found within the planning limits.")
            if estimate["status"] == "Incomplete":
                title = (
                    "No complete plan found within the planning limits. "
                    f"{estimate['proposed_trials']:,} proposed trials do not close every gap. "
                    f"Termination: {title}."
                )
    return html.Span(
        label,
        className="coverage-strength-count",
        title=title,
    )


def combinatorial_view(result: Optional[Dict]) -> Any:
    """Compare achieved strength and remaining coverage at each resolution."""
    if not result:
        return []
    options = []
    for row in result["rows"]:
        strength = row["observed_strength"]
        configuration_cells = _configuration_cells(row, len(result["parameters"]), result["trials"])
        options.append(
            {
                "value": row["resolution"],
                "label": html.Span(
                    [
                        html.Strong(
                            f"{row['resolution']} levels", className="coverage-strength-resolution"
                        ),
                        html.Span(
                            [
                                html.Span(
                                    [
                                        html.Strong(
                                            f"t {'≥' if row['strength_is_lower_bound'] else '='} {strength}",
                                            className="coverage-strength-badge",
                                        ),
                                        html.Span(
                                            f"/{len(result['parameters'])}",
                                            className="coverage-strength-total",
                                        ),
                                    ],
                                    className="coverage-strength-value",
                                ),
                            ],
                            className="coverage-strength-achieved",
                        ),
                        configuration_cells[2],
                        _estimated_trials_cell(row),
                        *configuration_cells[:2],
                    ],
                    className="coverage-strength-row",
                ),
            }
        )
    return html.Div(
        [
            html.Div(
                [
                    html.Div(
                        [
                            html.Span("Parameter resolution"),
                            html.Span("Achieved strength"),
                            html.Span("Coverage at next strength"),
                            html.Span("Minimum trials to next strength"),
                            html.Span("Observed configurations"),
                            html.Span("Possible configurations"),
                        ],
                        className="coverage-strength-row coverage-strength-head",
                    ),
                    dcc.Checklist(
                        id=_id("combinatorial-resolution"),
                        options=options,
                        value=[],
                        persistence=True,
                        persistence_type="memory",
                        labelStyle={"display": "flex", "alignItems": "center"},
                        className="coverage-strength-options",
                    ),
                    html.Div(
                        combinatorial_resolution_detail(None, None),
                        id=_id("combinatorial-resolution-detail"),
                    ),
                ],
                className="coverage-strength-profile",
            ),
        ]
    )


def combinatorial_resolution_detail(result: Optional[Dict], resolution: Any) -> Any:
    """Extend the selected coverage row with its next-strength gap diagnosis."""
    row = next(
        (row for row in (result or {}).get("rows", []) if row["resolution"] == resolution), None
    )
    if not row:
        return None
    cell = diagnostic_cell(result, row)
    if cell is None:
        return html.Section(
            "Coverage gaps have not been computed for this strength.",
            className="coverage-strength-detail",
            **{"data-resolution": resolution},
        )
    return html.Section(
        group_diagnostics(result, row, cell),
        className="coverage-strength-detail",
        **{"data-resolution": resolution},
    )
