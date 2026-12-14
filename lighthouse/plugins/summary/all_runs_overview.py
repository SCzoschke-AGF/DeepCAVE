"""Compare runs using descriptive statistics over successful trials."""

from typing import Any, Dict, List, Optional, Tuple, Union

import json
import math
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import datetime
from html import escape
from numbers import Real
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, median, pstdev

import dash_bootstrap_components as dbc
from dash import ALL, Input, Output, Patch, State, ctx, dash_table, dcc, html, no_update
from dash.dash_table.Format import Format, Scheme
from dash.exceptions import PreventUpdate

from lighthouse import interactive
from lighthouse.layouts.optuna_metadata import study_metadata_url
from lighthouse.plugins import Plugin
from lighthouse.plugins.summary.study_lineage import lineage_layout, register_lineage_callbacks
from lighthouse.runs import AbstractRun
from lighthouse.runs.converters.optuna import optuna_objective_names
from lighthouse.runs.objective import Objective
from lighthouse.runs.status import Status
from lighthouse.runs.trial import Trial
from lighthouse.utils.global_objective import OBJECTIVE_LABELS_STORE_ID, objective_labels
from lighthouse.utils.optuna import (
    get_optuna_snapshot_path,
    resolve_optuna_database,
)
from lighthouse.utils.study_lineage import (
    LINEAGE_FILENAME,
    imported_study_reference,
    read_lineages,
    same_study,
    snapshot_study_card,
    study_key,
    study_model_family,
    study_reference,
    topological_rows,
)

STATISTICS = {
    "min": min,
    "max": max,
    "avg": mean,
    "median": median,
    "std": pstdev,
    "range": lambda values: max(values) - min(values),
}
BASE_COLUMNS = [
    {"id": "run", "name": "Run", "type": "text"},
    {"id": "path", "name": "Path", "type": "text"},
    {"id": "optimizer", "name": "Optimizer", "type": "text"},
    {"id": "sampler", "name": "Sampler", "type": "text"},
    {"id": "successful", "name": "Successful Trials", "type": "numeric"},
    {"id": "duration", "name": "Total Trial Duration (s)", "type": "numeric"},
]
DEFAULT_COLUMNS = ["successful"]
DEFAULT_GROUP_TARGET = json.dumps([json.dumps(["objective", "Objective0"]), "max"])
COLUMNS_CACHE_KEY = "all_runs_columns"
CELL_SELECTION_STYLES = [
    {
        "if": {"state": state},
        "backgroundColor": "var(--run-selected)",
        "border": "1px solid var(--run-border)",
    }
    for state in ("active", "selected")
]


@dataclass
class OptunaStudyOverview:
    """Study metadata and scalar totals, without materializing Optuna trials."""

    path: Path
    name: str
    objectives: List[Objective]
    history: List[Trial] = field(default_factory=list)
    metadata_url: Optional[str] = None
    study_attributes: Dict[str, Any] = field(default_factory=dict)
    database: Optional[Path] = None
    study_name: Optional[str] = None
    study_id: Optional[int] = None
    successful_count: int = 0
    total_duration: Optional[float] = None
    start_datetime: Optional[str] = None
    user_attribute_names: List[str] = field(default_factory=list)
    trial_attribute_names: List[str] = field(default_factory=list)
    prefix = "Optuna"

    def get_meta(self) -> Dict[str, Any]:
        """Expose study metadata while keeping trial attributes in their original data."""
        return {"optuna_user_attrs": self.study_attributes}

    def get_objectives(self) -> List[Objective]:
        """Match the importer's objective names and duration column."""
        return self.objectives

    def trial_attribute_values(self, names: List[str]) -> Dict[str, List[Any]]:
        """Read the selected trial attributes in trial order."""
        values: Dict[str, List[Any]] = defaultdict(list)
        if names:
            placeholders = ", ".join("?" for _ in names)
            with closing(sqlite3.connect(self.database)) as connection:
                for key, value in connection.execute(
                    "SELECT a.key, a.value_json FROM trial_user_attributes a "
                    "JOIN trials t ON t.trial_id = a.trial_id "
                    f"WHERE t.study_id = ? AND a.key IN ({placeholders}) ORDER BY t.number",
                    (self.study_id, *names),
                ):
                    values[key].append(json.loads(value))
        return values

    def metric_samples(self, metrics: List[str]) -> Dict[str, List[float]]:
        """Read only requested values, without parameters, distributions, or trial objects."""
        values: Dict[str, List[float]] = {}
        if not metrics:
            return values
        with closing(sqlite3.connect(self.database)) as connection:
            for metric in metrics:
                source, name = json.loads(metric)
                if source == "user_attr":
                    samples = (
                        json.loads(value)
                        for (value,) in connection.execute(
                            "SELECT a.value_json FROM trial_user_attributes a "
                            "JOIN trials t ON t.trial_id = a.trial_id "
                            "WHERE t.study_id = ? AND t.state = 'COMPLETE' AND a.key = ?",
                            (self.study_id, name),
                        )
                    )
                elif name == "Time" and name == self.objectives[-1].name:
                    samples = (
                        _trial_duration(start, end)
                        for start, end in connection.execute(
                            "SELECT datetime_start, datetime_complete FROM trials "
                            "WHERE study_id = ? AND state = 'COMPLETE'",
                            (self.study_id,),
                        )
                    )
                else:
                    index = next(
                        i for i, objective in enumerate(self.objectives) if objective.name == name
                    )
                    samples = (
                        value
                        for (value,) in connection.execute(
                            "SELECT v.value FROM trial_values v "
                            "JOIN trials t ON t.trial_id = v.trial_id "
                            "WHERE t.study_id = ? AND t.state = 'COMPLETE' "
                            "AND v.objective = ? AND v.value_type = 'FINITE'",
                            (self.study_id, index),
                        )
                    )
                values[metric] = [float(value) for value in samples if _numeric(value)]
        return values


def _trial_duration(start: Optional[str], end: Optional[str]) -> Optional[float]:
    if start is None or end is None:
        return None
    duration = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
    return duration if duration >= 0 else None


def _load_optuna_overviews(database: Path, working_directory: Path) -> List[OptunaStudyOverview]:
    """Read metadata and grouped totals with a fixed number of SQLite queries."""
    with closing(sqlite3.connect(database)) as connection:
        connection.create_function("trial_duration", 2, _trial_duration)
        studies = {
            study_id: OptunaStudyOverview(
                path=get_optuna_snapshot_path(database, name, working_directory),
                name=name,
                objectives=[],
                database=database,
                study_name=name,
                study_id=study_id,
                metadata_url=study_metadata_url(database, name),
            )
            for study_id, name in connection.execute(
                "SELECT study_id, study_name FROM studies ORDER BY study_name"
            )
        }
        names = {
            study_id: json.loads(value)
            for study_id, value in connection.execute(
                "SELECT study_id, value_json FROM study_system_attributes WHERE key = 'study:metric_names'"
            )
        }
        for study_id, key, value in connection.execute(
            "SELECT study_id, key, value_json FROM study_user_attributes"
        ):
            studies[study_id].study_attributes[key] = json.loads(value)
        directions = defaultdict(list)
        for study_id, direction in connection.execute(
            "SELECT study_id, direction FROM study_directions ORDER BY study_id, objective"
        ):
            directions[study_id].append(direction)
        for study_id, study in studies.items():
            study_directions = directions[study_id]
            objective_names = optuna_objective_names(
                len(study_directions),
                names.get(study_id),
                study.study_attributes.get("objective_metric"),
            )
            study.objectives.extend(
                Objective(name, optimize="lower" if direction == "MINIMIZE" else "upper")
                for name, direction in zip(objective_names, study_directions)
            )
            study.objectives.append(Objective("Time"))
        for study_id, count, duration, start in connection.execute(
            "SELECT study_id, SUM(CASE WHEN state = 'COMPLETE' THEN 1 ELSE 0 END), "
            "SUM(CASE WHEN state = 'COMPLETE' THEN trial_duration(datetime_start, datetime_complete) END), "
            "MIN(datetime_start) FROM trials GROUP BY study_id"
        ):
            studies[study_id].successful_count = count
            studies[study_id].total_duration = duration
            studies[study_id].start_datetime = start
        for study_id, key in connection.execute(
            "SELECT DISTINCT t.study_id, a.key FROM trial_user_attributes a "
            "JOIN trials t ON t.trial_id = a.trial_id"
        ):
            studies[study_id].trial_attribute_names.append(key)
        for study_id, key in connection.execute(
            "SELECT DISTINCT t.study_id, a.key FROM trial_user_attributes a "
            "JOIN trials t ON t.trial_id = a.trial_id WHERE t.state = 'COMPLETE' "
            "AND CASE WHEN json_valid(a.value_json) THEN json_type(a.value_json) END IN ('integer', 'real') "
            "AND CAST(a.value_json AS REAL) BETWEEN -1.7976931348623157e308 AND 1.7976931348623157e308"
        ):
            studies[study_id].user_attribute_names.append(key)
    return list(studies.values())


def _numeric(value: Any) -> bool:
    """Accept finite scalar numbers, excluding booleans and structured values."""
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def summarize_runs(
    runs: List[Union[AbstractRun, OptunaStudyOverview]], selected: Optional[List[str]] = None
) -> Dict[str, Any]:
    """Discover columns, calculating only requested statistics over successful trials."""
    rows = []
    metrics: Dict[str, str] = {}
    study_attributes: Dict[str, str] = {}
    trial_attributes: Dict[str, str] = {}
    sources = {}
    selected_metrics = {json.loads(key)[0] for key in selected or [] if key.startswith("[")}
    for run in runs:
        successful = [trial for trial in run.history if trial.status == Status.SUCCESS]
        meta = run.get_meta()
        sampler = meta.get("optuna_original_sampler", meta.get("optuna_sampler"))
        if isinstance(run, OptunaStudyOverview):
            stored_sampler = run.study_attributes.get("optuna_sampler")
            sampler = (
                stored_sampler.strip()
                if isinstance(stored_sampler, str) and stored_sampler.strip()
                else "Unknown sampler"
            )
        row = {
            "id": str(run.path),
            "run": run.name,
            "path": str(run.path or ""),
            "optimizer": run.prefix,
            "sampler": sampler,
            "successful": len(successful),
            "metadata_url": getattr(run, "metadata_url", None),
            "database": (
                str(run.database) if isinstance(run, OptunaStudyOverview) and run.database else None
            ),
            "study_name": getattr(run, "study_name", None),
            "start_datetime": getattr(run, "start_datetime", None),
        }
        if isinstance(run, OptunaStudyOverview) and run.database and run.study_name is not None:
            row["lineage_study"] = study_reference(str(run.database), run.study_name, run.study_id)
        elif reference := imported_study_reference(run):
            row["lineage_study"] = reference
            row["lineage_card"] = snapshot_study_card(run, successful)
        elif run.path:
            row["lineage_study"] = {
                **study_reference(str(run.path), run.name, None),
                "optimizer": run.prefix,
            }
            row["lineage_card"] = {
                "successful": len(successful),
                "best": [],
                "sampling": [run.prefix],
                "objectives": [objective.name for objective in run.get_objectives()],
                "model_family": study_model_family(run.get_meta()),
            }
        durations = [
            trial.end_time - trial.start_time
            for trial in successful
            if _numeric(trial.start_time)
            and _numeric(trial.end_time)
            and trial.end_time >= trial.start_time
        ]
        row["duration"] = sum(durations) if durations else None
        if isinstance(run, OptunaStudyOverview):
            row["successful"] = run.successful_count
            row["duration"] = run.total_duration
            sources[row["id"]] = {
                "database": str(run.database),
                "study_id": run.study_id,
                "objectives": [objective.name for objective in run.objectives],
                "user_attributes": run.user_attribute_names,
                "trial_attributes": run.trial_attribute_names,
            }
        for name, value in meta.get("optuna_user_attrs", {}).items():
            key = json.dumps(["study_attr", name])
            study_attributes[key] = name
            row[key] = (
                json.dumps(value, ensure_ascii=False)
                if isinstance(value, (dict, list, bool))
                else value
            )
        trial_names = (
            run.trial_attribute_names
            if isinstance(run, OptunaStudyOverview)
            else dict.fromkeys(
                name for trial in run.history for name in trial.additional.get("user_attrs", {})
            )
        )
        requested_names = []
        for name in trial_names:
            key = json.dumps(["trial_attr", name])
            trial_attributes[key] = name
            if selected is None or key in selected:
                requested_names.append(name)
        if requested_names:
            trial_values = (
                run.trial_attribute_values(requested_names)
                if isinstance(run, OptunaStudyOverview)
                else {
                    name: [
                        attrs[name]
                        for trial in run.history
                        if name in (attrs := trial.additional.get("user_attrs", {}))
                    ]
                    for name in requested_names
                }
            )
            for name, samples in trial_values.items():
                distinct = []
                for value in samples:
                    if value not in distinct:
                        distinct.append(value)
                display_value = distinct[0] if len(distinct) == 1 else distinct
                row[json.dumps(["trial_attr", name])] = (
                    display_value
                    if isinstance(display_value, str)
                    else json.dumps(display_value, ensure_ascii=False)
                )
        values: Dict[str, List[float]] = {}
        promoted = meta.get("user_attr_objectives", {})
        for index, objective in enumerate(run.get_objectives()):
            source = "user_attr" if promoted.get(objective.name) == index else "objective"
            metric = json.dumps([source, objective.name])
            metrics[metric] = (
                f"{objective.name} ({'user attribute' if source == 'user_attr' else 'objective'})"
            )
            values[metric] = (
                [
                    float(trial.costs[index])
                    for trial in successful
                    if index < len(trial.costs) and _numeric(trial.costs[index])
                ]
                if selected is None or metric in selected_metrics
                else []
            )
        if isinstance(run, OptunaStudyOverview):
            for name in run.user_attribute_names:
                metric = json.dumps(["user_attr", name])
                metrics[metric] = f"{name} (user attribute)"
                values[metric] = []
        for trial in successful:
            for name, value in trial.additional.get("user_attrs", {}).items():
                if name in promoted or not _numeric(value):
                    continue
                metric = json.dumps(["user_attr", name])
                metrics[metric] = f"{name} (user attribute)"
                samples = values.setdefault(metric, [])
                if selected is None or metric in selected_metrics:
                    samples.append(float(value))
        if isinstance(run, OptunaStudyOverview):
            requested = [
                metric for metric in values if selected is None or metric in selected_metrics
            ]
            if requested:
                values.update(run.metric_samples(requested))
        for metric, samples in values.items():
            for statistic, aggregate in STATISTICS.items():
                key = json.dumps([metric, statistic])
                if selected is None or key in selected:
                    row[key] = aggregate(samples) if samples else None
        rows.append(row)

    columns = [dict(column) for column in BASE_COLUMNS]
    study_options = [
        {"label": name, "value": key}
        for key, name in sorted(study_attributes.items(), key=lambda item: item[1].casefold())
    ]
    columns.extend(
        {"id": item["value"], "name": item["label"], "type": "any"} for item in study_options
    )
    trial_options = [
        {"label": name, "value": key}
        for key, name in sorted(trial_attributes.items(), key=lambda item: item[1].casefold())
    ]
    columns.extend(
        {"id": item["value"], "name": f"{item['label']} (trial)", "type": "text"}
        for item in trial_options
    )
    for metric, name in sorted(metrics.items(), key=lambda item: item[1].casefold()):
        columns.extend(
            {
                "id": json.dumps([metric, statistic]),
                "name": f"{name} · {statistic}",
                "type": "numeric",
            }
            for statistic in STATISTICS
        )
    rows.sort(key=lambda row: row["start_datetime"] or "", reverse=True)
    return {
        "rows": rows,
        "columns": columns,
        "study_attributes": study_options,
        "trial_attributes": trial_options,
        "sources": sources,
        "computed_columns": [
            column["id"]
            for column in columns
            if column["id"] not in {item["id"] for item in BASE_COLUMNS}
            and (column["type"] == "numeric" or column["id"] in trial_attributes)
            and (selected is None or column["id"] in selected)
        ],
        "metrics": [{"label": name, "value": metric} for metric, name in metrics.items()],
    }


def load_overview_runs(
    handler: Any, database_value: Optional[str] = None
) -> Tuple[List[Union[AbstractRun, OptunaStudyOverview]], List[str]]:
    """Load imported runs, available directories, and all studies in the selected database."""
    runs: Dict[str, Union[AbstractRun, OptunaStudyOverview]] = {
        str(run.path): run for run in handler.get_runs(apply_filter=False)
    }
    errors = []
    if database_value:
        try:
            database = resolve_optuna_database(database_value, handler.get_working_directory())
            for study in _load_optuna_overviews(database, handler.get_working_directory()):
                path = str(study.path)
                if path in runs:
                    study.name = runs[path].name
                runs[path] = study
        except Exception as exception:
            errors.append(f"Could not read the Optuna database: {exception}")
    for path in handler.get_available_run_paths():
        if path in runs or not handler.is_run(path):
            continue
        run = handler.update_run(path)
        if run is None:
            errors.append(f"Could not load {path}.")
        else:
            runs[path] = run
    return list(runs.values()), errors


def load_selected_statistics(
    handler: Any, data: Dict[str, Any], selected: List[str]
) -> Dict[str, Any]:
    """Fill requested statistics and trial attribute lists that have not been loaded."""
    available = {column["id"] for column in data["columns"] if column["type"] == "numeric"}
    available.update(item["value"] for item in data.get("trial_attributes", []))
    needed = [
        key
        for key in selected
        if key in available
        and key not in data.get("computed_columns", [])
        and key not in {column["id"] for column in BASE_COLUMNS}
    ]
    if not needed:
        return data
    updated_rows = []
    for row in data["rows"]:
        source = data.get("sources", {}).get(row["id"])
        if source:
            run = OptunaStudyOverview(
                path=Path(row["id"]),
                name=row["run"],
                objectives=[Objective(name) for name in source["objectives"]],
                database=Path(source["database"]),
                study_id=source["study_id"],
                user_attribute_names=source["user_attributes"],
                trial_attribute_names=source.get("trial_attributes", []),
            )
        else:
            run = handler.update_run(row["id"])
        additions = summarize_runs([run], selected=needed)["rows"][0] if run is not None else {}
        updated_rows.append({**row, **{key: additions.get(key) for key in needed}})
    return {
        **data,
        "rows": updated_rows,
        "computed_columns": data.get("computed_columns", []) + needed,
    }


def _database_revision(database_value: Optional[str], handler: Any) -> Optional[List[Any]]:
    """Reuse a summary until SQLite or its write-ahead log changes."""
    if not database_value:
        return None
    database = resolve_optuna_database(database_value, handler.get_working_directory())
    revision: List[Any] = [str(database), str(handler.get_working_directory())]
    for path in (database, Path(str(database) + "-wal")):
        if path.exists():
            stat = path.stat()
            revision.append([stat.st_mtime_ns, stat.st_size])
        else:
            revision.append(None)
    return revision


def _column_display_name(column: Dict, labels: Dict[str, str]) -> str:
    """Resolve metric labels without changing the saved statistic column IDs."""
    key = column["id"]
    if not labels or column["type"] != "numeric" or not key.startswith("["):
        return column["name"]
    metric, statistic = json.loads(key)
    source, name = json.loads(metric)
    if name not in labels:
        return column["name"]
    source_label = "user attribute" if source == "user_attr" else "objective"
    return f"{labels[name]} ({source_label}) · {statistic}"


def table_view(data: Optional[Dict[str, Any]], selected: Optional[List[str]]) -> Tuple[List, List]:
    """Project cached summary rows onto the selected columns without loading runs again."""
    data = data or {"rows": [], "columns": BASE_COLUMNS}
    available = {column["id"]: column for column in data["columns"]}
    columns = [dict(available[key]) for key in ["run"] + (selected or []) if key in available]
    labels = objective_labels()
    for column in columns:
        column["name"] = _column_display_name(column, labels)
        column["deletable"] = column["id"] != "run"
        if column["type"] == "numeric":
            column["format"] = (
                Format(precision=0, scheme=Scheme.fixed)
                if column["id"] == "successful"
                else Format(precision=6, scheme=Scheme.decimal_or_exponent)
            )
    return columns, data["rows"]


def group_filter_rows(
    data: Optional[Dict[str, Any]],
    enabled: bool,
    group_by: Optional[List[str]],
    target: Optional[str],
    statistic: str,
) -> List[Dict]:
    """Keep one original row per group; ties retain the first row in default date order."""
    data = data or {"rows": [], "columns": []}
    rows = data["rows"]
    if not enabled or not group_by or not target or statistic not in {"min", "max"}:
        return rows
    numeric = {column["id"] for column in data["columns"] if column["type"] == "numeric"}
    if target not in numeric:
        return rows
    deferred = numeric - {column["id"] for column in BASE_COLUMNS}
    deferred.update(item["value"] for item in data.get("trial_attributes", []))
    if any(
        key in deferred and key not in data.get("computed_columns", [])
        for key in [*group_by, target]
    ):
        return rows  # Keep the current rows visible while a required column is loaded.
    winners = {}
    for row in rows:
        group, value = tuple(row.get(key) for key in group_by), row.get(target)
        if any(
            value is None or (isinstance(value, float) and not math.isfinite(value))
            for value in group
        ) or not _numeric(value):
            continue
        previous = winners.get(group)
        if previous is None or (
            value > previous[target] if statistic == "max" else value < previous[target]
        ):
            winners[group] = row
    selected_ids = {row["id"] for row in winners.values()}
    return [row for row in rows if row["id"] in selected_ids]


def group_lineage_rows(
    rows: List[Dict], lineages: Dict, expanded: List[str], sort_by: List[Dict]
) -> List[Dict]:
    """Show available endpoints and list their expanded ancestors in descending lineage depth."""
    by_study = defaultdict(list)
    for row in rows:
        if study := row.get("lineage_study"):
            by_study[study_key(study)].append(row)

    endpoints = {}
    endpoint_colors = {}
    grouped_ids = set()
    for lineage_index, lineage in enumerate(lineages.values()):
        nodes, edges = lineage["nodes"], lineage["edges"]
        parents = defaultdict(list)
        for edge in edges.values():
            parents[edge["child"]].append(edge["parent"])
        levels = topological_rows(nodes, edges)
        ordered = [key for level in levels for key in level]
        ancestors = {}
        available = {}
        hidden = set()
        for key in ordered:
            ancestors[key] = set(parents[key])
            for parent in parents[key]:
                ancestors[key].update(ancestors[parent])
            available[key] = [
                row for row in by_study[key]
                if same_study(row["lineage_study"], nodes[key]["study"])
            ]
            if available[key]:
                hidden.update(ancestors[key])
                grouped_ids.update(row["id"] for row in available[key])
        predecessor_order = [key for level in reversed(levels) for key in level]
        for key in ordered:
            if not available[key] or key in hidden:
                continue
            predecessors = {
                row["id"]: row for parent in predecessor_order if parent in ancestors[key]
                for row in available[parent]
            }
            for row in available[key]:
                run_id = row["id"]
                endpoints.setdefault(run_id, {}).update(predecessors)
                endpoint_colors.setdefault(run_id, lineage_index % 5)

    top_level = [row for row in rows if row["id"] not in grouped_ids or row["id"] in endpoints]
    for sort in reversed(sort_by):
        column = sort["column_id"]
        present = [row for row in top_level if row.get(column) is not None]
        missing = [row for row in top_level if row.get(column) is None]
        present.sort(
            key=lambda row: (isinstance(row[column], str), row[column]),
            reverse=sort["direction"] == "desc",
        )
        top_level = present + missing

    displayed = []
    for row in top_level:
        run_id = row["id"]
        predecessors = endpoints.get(run_id)
        color = endpoint_colors.get(run_id)
        if not predecessors:
            marker = "" if color is None else f'<span data-lineage-color="{color}"></span>'
            displayed.append({**row, "lineage_expander": marker})
            continue
        is_expanded = run_id in expanded
        action = "Collapse" if is_expanded else "Expand"
        label = escape(f"{action} predecessors of {row['run']}")
        button = (
            f'<button type="button" class="all-runs-lineage-expander" '
            f'data-lineage-color="{color}" '
            f'data-lineage-run="{escape(run_id)}" aria-expanded="{str(is_expanded).lower()}" '
            f'aria-label="{label}"></button>'
        )
        displayed.append({**row, "lineage_expander": button})
        if is_expanded:
            displayed.extend(
                {
                    **predecessor,
                    "id": json.dumps([run_id, predecessor_id]),
                    "run_id": predecessor_id,
                    "lineage_expander": (
                        '<span class="all-runs-lineage-predecessor" '
                        f'data-lineage-color="{color}"></span>'
                    ),
                }
                for predecessor_id, predecessor in predecessors.items()
            )
    return displayed


def column_choices(data: Optional[Dict[str, Any]], query: str, selected: List[str]) -> List[Any]:
    """Group searchable attributes and reveal statistics inside each attribute."""
    query = (query or "").strip().casefold()
    labels = objective_labels()
    groups = []
    base = [
        {"label": column["name"], "value": column["id"]}
        for column in BASE_COLUMNS
        if column["id"] != "run" and query in column["name"].casefold()
    ]
    if base:
        groups.append(
            html.Details(
                [
                    html.Summary("Run information"),
                    dcc.Checklist(
                        id={"type": "all-runs-column-choice", "metric": "base"},
                        options=base,
                        value=[item["value"] for item in base if item["value"] in selected],
                        labelStyle={"display": "flex"},
                        className="all-runs-column-checklist",
                    ),
                ],
                open=True,
            )
        )
    for source, title in [("study", "Study attributes"), ("trial", "Trial attributes")]:
        options = [
            item
            for item in (data or {}).get(f"{source}_attributes", [])
            if query in item["label"].casefold()
        ]
        if not options:
            continue
        groups.append(
            html.Details(
                [
                    html.Summary(f"{title} ({len(options)})"),
                    dcc.Checklist(
                        id={"type": "all-runs-column-choice", "metric": f"{source}_attr"},
                        options=options,
                        value=[item["value"] for item in options if item["value"] in selected],
                        labelStyle={"display": "flex"},
                        className="all-runs-column-checklist",
                    ),
                ],
                open=True,
            )
        )
    for source, title in [("objective", "Objectives"), ("user_attr", "User attributes")]:
        attributes = []
        for metric in sorted(
            (data or {}).get("metrics", []), key=lambda item: item["label"].casefold()
        ):
            kind, name = json.loads(metric["value"])
            label = labels.get(name, name)
            if kind != source or (query not in name.casefold() and query not in label.casefold()):
                continue
            options = [
                {"label": statistic, "value": json.dumps([metric["value"], statistic])}
                for statistic in STATISTICS
            ]
            chosen = [item["value"] for item in options if item["value"] in selected]
            attributes.append(
                html.Details(
                    [
                        html.Summary(
                            [
                                html.Span(label, title=name),
                            ]
                        ),
                        dcc.Checklist(
                            id={"type": "all-runs-column-choice", "metric": metric["value"]},
                            options=options,
                            value=chosen,
                            labelStyle={"display": "flex"},
                            className="all-runs-column-checklist",
                        ),
                    ],
                    className="all-runs-metric-choice",
                )
            )
        if attributes:
            groups.append(
                html.Details(
                    [
                        html.Summary(f"{title} ({len(attributes)})"),
                        *attributes,
                    ],
                    open=True,
                )
            )
    return groups or [html.Div("No matching columns.", className="text-muted p-3")]


class AllRunsOverview(Plugin):
    """Study comparison and selection independent of the active analytical run."""

    id = "all_runs_overview"
    name = "Load Runs"
    icon = "fas fa-table"
    requires_run = False

    @interactive
    def register_callbacks(self) -> None:
        """Load on demand and update visible columns using the browser's summary store."""
        from lighthouse import app, c, run_handler

        def lineage_cache_path() -> Path:
            from lighthouse import config

            return config.CACHE_DIR / LINEAGE_FILENAME

        register_lineage_callbacks(app, lineage_cache_path)

        @app.callback(Output("all-runs-columns", "data"), Input("all-runs-columns", "id"))
        def restore_columns(_: Optional[str] = None) -> List[str]:
            selected = c.get(COLUMNS_CACHE_KEY)
            return DEFAULT_COLUMNS if selected is None else selected

        @app.callback(
            Output("all-runs-all-studies", "style"),
            Output("all-runs-selected-studies", "style"),
            Output("all-runs-study-lineage", "style"),
            Input("all-runs-tabs", "active_tab"),
        )
        def show_studies(tab: str) -> Any:
            return tuple(
                {"display": "block" if tab == panel else "none"}
                for panel in ("all-studies", "selected-studies", "study-lineage")
            )

        @app.callback(
            Output("all-runs-group-by", "options"),
            Output("all-runs-group-target", "options"),
            Input("all-runs-data", "data"),
            Input(OBJECTIVE_LABELS_STORE_ID, "data"),
        )
        def group_filter_options(data: Optional[Dict], _labels: Optional[Dict] = None) -> Any:
            if not data:
                raise PreventUpdate
            columns = (data or {}).get("columns", [])
            labels = objective_labels()
            groups = [
                {"label": _column_display_name(column, labels), "value": column["id"]}
                for column in columns
            ]
            targets = [
                {"label": _column_display_name(column, labels), "value": column["id"]}
                for column in columns
                if column["type"] == "numeric"
            ]
            return groups, targets

        @app.callback(
            Output("all-runs-group-by", "disabled"),
            Output("all-runs-group-target", "disabled"),
            Output("all-runs-group-statistic", "disabled"),
            Input("all-runs-group-enabled", "value"),
            Input("all-runs-group-lineage", "value"),
        )
        def toggle_group_filter(enabled: bool, by_lineage: bool = False) -> Any:
            disabled = not enabled or by_lineage
            return disabled, disabled, disabled

        @app.callback(
            Output("all-runs-table", "sort_action"),
            Output("all-runs-table", "page_action"),
            Output("all-runs-group-enabled", "disabled"),
            Input("all-runs-group-lineage", "value"),
        )
        def configure_lineage_grouping(by_lineage: bool) -> tuple:
            return ("custom", "none", True) if by_lineage else ("native", "native", False)

        app.clientside_callback(
            """function(toggle, byLineage, expanded) {
                if (!byLineage) return [];
                const trigger = dash_clientside.callback_context.triggered_id;
                if (trigger !== "all-runs-lineage-toggle" || !toggle) {
                    return dash_clientside.no_update;
                }
                const remaining = (expanded || []).filter(id => id !== toggle.id);
                return toggle.expanded ? [...remaining, toggle.id] : remaining;
            }""",
            Output("all-runs-lineage-expanded", "data"),
            Input("all-runs-lineage-toggle", "data"),
            Input("all-runs-group-lineage", "value"),
            State("all-runs-lineage-expanded", "data"),
            prevent_initial_call=True,
        )

        @app.callback(
            Output("all-runs-view-count", "children"),
            Input("all-runs-table", "derived_virtual_data"),
        )
        def count_visible_runs(rows: Optional[List[Dict]]) -> str:
            count = len({row.get("run_id", row["id"]) for row in rows or []})
            return f"{count} {'run' if count == 1 else 'runs'}"

        @app.callback(
            Output("all-runs-selection-count", "children"),
            Output("all-runs-selection-count", "data-selection"),
            Input("general-selected-runs", "data"),
            Input("all-runs-table", "selected_rows"),
            Input("all-runs-table", "derived_virtual_indices"),
        )
        def describe_selection(
            paths: Optional[List[str]],
            selected: Optional[List[int]],
            displayed: Optional[List[int]],
        ) -> Tuple[str, str]:
            return (
                f"{len(paths)} selected" if paths else "",
                json.dumps({"selected": selected or [], "displayed": displayed or []}),
            )

        @app.callback(
            Output("all-runs-active-group", "hidden"),
            Output("all-runs-group-chips", "children"),
            Input("all-runs-data", "data"),
            Input("all-runs-group-enabled", "value"),
            Input("all-runs-group-by", "value"),
            Input("all-runs-group-target", "value"),
            Input("all-runs-group-statistic", "value"),
            Input("all-runs-group-lineage", "value"),
            Input(OBJECTIVE_LABELS_STORE_ID, "data"),
        )
        def show_group_chips(
            data: Optional[Dict],
            enabled: bool,
            group_by: Optional[List[str]],
            target: Optional[str],
            statistic: str,
            by_lineage: bool = False,
            _labels: Optional[Dict] = None,
        ) -> Any:
            if by_lineage:
                return False, [
                    html.Span(
                        [
                            "Lineage",
                            html.Button(
                                "×",
                                id={"type": "all-runs-group-remove", "group": "lineage"},
                                type="button",
                                **{"aria-label": "Remove lineage grouping"},
                            ),
                        ],
                        className="all-runs-group-chip",
                    )
                ]
            if not enabled or not group_by or not target:
                return True, []
            metric_labels = objective_labels()
            labels = {
                column["id"]: _column_display_name(column, metric_labels)
                for column in (data or {}).get("columns", [])
            }
            if any(key not in labels for key in [*group_by, target]):
                return True, []
            target_name = labels[target]
            if target.startswith("["):
                name = json.loads(json.loads(target)[0])[1]
                target_name = metric_labels.get(name, name)
            chips = [html.Span(labels[key], className="all-runs-group-chip") for key in group_by]
            chips.append(
                html.Span(
                    f"{target_name} · {statistic}",
                    title=labels[target],
                    className="all-runs-group-chip",
                )
            )
            return False, chips

        @app.callback(
            Output("all-runs-group-by", "value"),
            Output("all-runs-group-lineage", "value"),
            Input("all-runs-group-reset", "n_clicks"),
            Input({"type": "all-runs-group-remove", "group": ALL}, "n_clicks"),
            prevent_initial_call=True,
        )
        def reset_grouping(
            clicks: Optional[int], remove_clicks: Optional[List[Optional[int]]] = None
        ) -> tuple:
            if isinstance(ctx.triggered_id, dict):
                if any(remove_clicks or []):
                    return no_update, False
                raise PreventUpdate
            if not clicks:
                raise PreventUpdate
            return [], False

        @app.callback(
            Output("all-runs-data", "data"),
            Output("all-runs-status", "children"),
            Input("all-runs-load", "n_clicks"),
            Input("general-optuna-discovery", "data"),
            State("all-runs-columns", "data"),
            State("all-runs-data", "data"),
            State("all-runs-group-enabled", "value"),
            State("all-runs-group-by", "value"),
            State("all-runs-group-target", "value"),
            prevent_initial_call=True,
        )
        def load_runs(
            n_clicks: Optional[int],
            discovery: Optional[Dict],
            selected: Optional[List[str]] = None,
            current: Optional[Dict] = None,
            group_enabled: bool = False,
            group_by: Optional[List[str]] = None,
            target: Optional[str] = None,
        ) -> Any:
            if not n_clicks and discovery is None:
                raise PreventUpdate
            if discovery and discovery.get("error"):
                return (
                    summarize_runs([], selected=[]),
                    "Choose a valid Optuna database to load studies.",
                )
            database_value = (discovery or {}).get("database")
            required = list(restore_columns() if selected is None else selected)
            if group_enabled:
                required.extend(
                    key for key in [*(group_by or []), target] if key and key not in required
                )
            revision = _database_revision(database_value, run_handler)
            if revision is not None and current and current.get("database_revision") == revision:
                summary = load_selected_statistics(run_handler, current, required)
                errors = current.get("load_errors", [])
            else:
                runs, errors = load_overview_runs(run_handler, database_value)
                summary = summarize_runs(runs, selected=required)
                summary["database_revision"] = revision
                summary["load_errors"] = errors
            message = f"{len(summary['rows'])} runs loaded"
            if not summary["rows"]:
                message += " No studies found. Choose an Optuna database above."
            if errors:
                message += " " + " ".join(errors)
            return no_update if summary is current else summary, message

        @app.callback(
            Output("all-runs-data", "data", allow_duplicate=True),
            Input("all-runs-columns", "data"),
            Input("all-runs-group-enabled", "value"),
            Input("all-runs-group-by", "value"),
            Input("all-runs-group-target", "value"),
            State("all-runs-data", "data"),
            prevent_initial_call=True,
        )
        def load_statistics(
            selected: Optional[List[str]],
            enabled: bool = False,
            group_by: Optional[List[str]] = None,
            target: Optional[str] = None,
            data: Optional[Dict] = None,
        ) -> Any:
            if not data:
                raise PreventUpdate
            required = list(selected or [])
            if enabled:
                required.extend(
                    key for key in [*(group_by or []), target] if key and key not in required
                )
            updated = load_selected_statistics(run_handler, data, required)
            return no_update if updated is data else updated

        @app.callback(
            Output("all-runs-table", "columns"),
            Output("all-runs-table", "data"),
            Input("all-runs-data", "data"),
            Input("all-runs-columns", "data"),
            Input("all-runs-group-enabled", "value"),
            Input("all-runs-group-by", "value"),
            Input("all-runs-group-target", "value"),
            Input("all-runs-group-statistic", "value"),
            Input("all-runs-group-lineage", "value"),
            Input("all-runs-lineage-expanded", "data"),
            Input("all-runs-table", "sort_by"),
            Input("lineage-change", "data"),
            State("all-runs-table", "data"),
            Input(OBJECTIVE_LABELS_STORE_ID, "data"),
            Input("all-runs-search", "value"),
        )
        def select_columns(
            data: Optional[Dict[str, Any]],
            selected: Optional[List[str]],
            enabled: bool = False,
            group_by: Optional[List[str]] = None,
            target: Optional[str] = None,
            statistic: str = "max",
            by_lineage: bool = False,
            expanded: Optional[List[str]] = None,
            sort_by: Optional[List[Dict]] = None,
            _lineage_change: Optional[Dict] = None,
            current_rows: Optional[List[Dict]] = None,
            _labels: Optional[Dict] = None,
            search: Optional[str] = None,
        ) -> Any:
            columns, rows = table_view(data, selected)
            if not by_lineage:
                rows = group_filter_rows(data, enabled, group_by, target, statistic)
            term = (search or "").strip().casefold()
            if term:
                rows = [row for row in rows if term in row["run"].casefold()]
            if by_lineage and rows:
                rows = group_lineage_rows(
                    rows, read_lineages(lineage_cache_path()), expanded or [], sort_by or []
                )
                columns.insert(
                    0, {"id": "lineage_expander", "name": "", "presentation": "markdown"}
                )
            if current_rows is not None and [row["id"] for row in rows] == [
                row["id"] for row in current_rows
            ]:
                changes = Patch()
                changed = False
                for index, row in enumerate(rows):
                    for key, value in row.items():
                        if key not in current_rows[index] or current_rows[index][key] != value:
                            changes[index][key] = value
                            changed = True
                    for key in current_rows[index].keys() - row.keys():
                        del changes[index][key]
                        changed = True
                return columns, changes if changed else no_update
            return columns, rows

        @app.callback(
            Output("all-runs-metadata-navigation", "href"),
            Input("all-runs-table", "active_cell"),
            State("all-runs-table", "derived_viewport_data"),
            prevent_initial_call=True,
        )
        def open_run_metadata(active_cell: Optional[Dict], rows: Optional[List[Dict]]) -> str:
            if not active_cell or active_cell.get("column_id") != "run":
                raise PreventUpdate
            index = active_cell.get("row")
            if not isinstance(index, int) or not rows or not 0 <= index < len(rows):
                raise PreventUpdate
            url = rows[index].get("metadata_url")
            if not url:
                raise PreventUpdate
            return url

        @app.callback(
            Output("all-runs-table", "style_data_conditional"),
            Input("all-runs-table", "sort_by"),
        )
        def highlight_sorted_columns(sort_by: Optional[List[Dict[str, str]]]) -> List[Dict]:
            return [
                {"if": {"column_id": column["column_id"]}, "backgroundColor": "var(--run-hover)"}
                for column in sort_by or []
            ] + CELL_SELECTION_STYLES

        @app.callback(
            Output("all-runs-column-tree", "children"),
            Input("all-runs-data", "data"),
            Input("all-runs-column-search", "value"),
            Input("all-runs-columns-toggle", "n_clicks"),
            State("all-runs-columns", "data"),
            Input(OBJECTIVE_LABELS_STORE_ID, "data"),
        )
        def render_column_choices(
            data: Optional[Dict[str, Any]],
            query: str,
            clicks: int,
            selected: Optional[List[str]],
            _labels: Optional[Dict] = None,
        ) -> List[Any]:
            return column_choices(data, query, restore_columns() if selected is None else selected)

        @app.callback(
            Output("all-runs-columns", "data", allow_duplicate=True),
            Input({"type": "all-runs-column-choice", "metric": ALL}, "value"),
            Input("all-runs-column-remove", "data"),
            State({"type": "all-runs-column-choice", "metric": ALL}, "id"),
            State({"type": "all-runs-column-choice", "metric": ALL}, "options"),
            State("all-runs-columns", "data"),
            prevent_initial_call=True,
        )
        def update_column_choices(
            values: List[List[str]],
            removal: Optional[Dict],
            ids: List[Dict],
            options: List[List[Dict]],
            selected: Optional[List[str]],
        ) -> Any:
            trigger = ctx.triggered_id
            if selected is None:
                raise PreventUpdate
            if trigger == "all-runs-column-remove" and removal:
                updated = [key for key in selected if key != removal["column"]]
            elif isinstance(trigger, dict):
                index = next((i for i, item in enumerate(ids) if item == trigger), None)
                if index is None:
                    raise PreventUpdate
                visible = {option["value"] for option in options[index]}
                chosen = values[index] or []
                updated = [key for key in selected if key not in visible or key in chosen]
                updated.extend(key for key in chosen if key not in updated)
            else:
                raise PreventUpdate
            if updated == selected:
                return no_update
            c.set(COLUMNS_CACHE_KEY, value=updated)
            return updated

    def __call__(
        self,
        render_button: bool = False,
        database_controls: Optional[List[Any]] = None,
        selected_studies: Optional[List[Any]] = None,
    ) -> List[Any]:
        """Render the database picker, overview, and selected-study management tabs."""
        columns, rows = table_view(None, DEFAULT_COLUMNS)
        return [
            html.H1(self.name),
            *(database_controls or []),
            dcc.Location(id="all-runs-metadata-navigation", refresh=True),
            html.Div(
                dbc.Tabs(
                    [
                        dbc.Tab(label="Select Runs", tab_id="all-studies"),
                        dbc.Tab(label="Study Lineage", tab_id="study-lineage"),
                        dbc.Tab(label="Configurations", tab_id="selected-studies"),
                    ],
                    id="all-runs-tabs",
                    active_tab="all-studies",
                ),
                className="all-runs-tabs",
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.H2("Runs", className="all-runs-table-title"),
                                    html.Span(
                                        "0 runs",
                                        id="all-runs-view-count",
                                        className="all-runs-view-count",
                                    ),
                                    html.Span(
                                        id="all-runs-selection-count",
                                        className="all-runs-selection-count",
                                        role="status",
                                        **{"data-selection": "{}"},
                                    ),
                                ],
                                className="all-runs-toolbar-title",
                            ),
                            html.Details(
                                [
                                    html.Summary(
                                        [
                                            html.I(className="fas fa-columns me-2"),
                                            "Columns",
                                            html.I(className="fas fa-chevron-down ms-2"),
                                        ],
                                        id="all-runs-columns-toggle",
                                        n_clicks=0,
                                    ),
                                    html.Div(
                                        [
                                            html.Label(
                                                "Search columns",
                                                htmlFor="all-runs-column-search",
                                                className="visually-hidden",
                                            ),
                                            dbc.Input(
                                                id="all-runs-column-search",
                                                type="search",
                                                placeholder="Search columns",
                                                value="",
                                            ),
                                            html.Div(
                                                id="all-runs-column-tree",
                                                className="all-runs-column-tree",
                                            ),
                                            html.Div(
                                                "Select columns to show in the table.",
                                                className="all-runs-column-footer",
                                            ),
                                        ],
                                        className="all-runs-column-panel",
                                    ),
                                ],
                                className="all-runs-column-menu",
                            ),
                            html.Details(
                                [
                                    html.Summary(
                                        [
                                            html.I(className="fas fa-layer-group me-2"),
                                            "Group by",
                                            html.I(className="fas fa-chevron-down ms-2"),
                                        ]
                                    ),
                                    html.Div(
                                        [
                                            dbc.Row(
                                                [
                                                    dbc.Col(
                                                        [
                                                            dbc.Label(
                                                                "Group by",
                                                                html_for="all-runs-group-by",
                                                            ),
                                                            dcc.Dropdown(
                                                                id="all-runs-group-by",
                                                                options=[],
                                                                value=[],
                                                                multi=True,
                                                                placeholder="Select columns",
                                                                disabled=True,
                                                            ),
                                                        ],
                                                        md=12,
                                                    ),
                                                    dbc.Col(
                                                        [
                                                            dbc.Label(
                                                                "Target column",
                                                                html_for="all-runs-group-target",
                                                            ),
                                                            dcc.Dropdown(
                                                                id="all-runs-group-target",
                                                                options=[
                                                                    {
                                                                        "label": "Objective0 (objective) · max",
                                                                        "value": DEFAULT_GROUP_TARGET,
                                                                    }
                                                                ],
                                                                value=DEFAULT_GROUP_TARGET,
                                                                placeholder="Select a numeric column",
                                                                disabled=True,
                                                            ),
                                                        ],
                                                        md=12,
                                                    ),
                                                    dbc.Col(
                                                        [
                                                            dbc.Label(
                                                                "Statistic",
                                                                html_for="all-runs-group-statistic",
                                                            ),
                                                            dbc.Select(
                                                                id="all-runs-group-statistic",
                                                                options=[
                                                                    {
                                                                        "label": value,
                                                                        "value": value,
                                                                    }
                                                                    for value in ("max", "min")
                                                                ],
                                                                value="max",
                                                                disabled=True,
                                                            ),
                                                        ],
                                                        md=6,
                                                    ),
                                                    dbc.Col(
                                                        dbc.Switch(
                                                            id="all-runs-group-enabled",
                                                            label="Group filter",
                                                            value=True,
                                                            className="mb-0 text-nowrap",
                                                        ),
                                                        md=6,
                                                        className="pb-2",
                                                    ),
                                                ],
                                                className="g-2 align-items-end",
                                            ),
                                        ],
                                        className="all-runs-column-panel all-runs-group-panel",
                                    ),
                                ],
                                id="all-runs-group-menu",
                                className="all-runs-column-menu",
                            ),
                            dbc.Switch(
                                id="all-runs-group-lineage",
                                label="Group by Lineage",
                                value=False,
                                className="mb-0 text-nowrap",
                            ),
                            dcc.Store(id="all-runs-columns"),
                            dcc.Store(id="all-runs-column-remove"),
                        ],
                        className="all-runs-toolbar",
                    ),
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.I(className="fas fa-search", **{"aria-hidden": "true"}),
                                    html.Label(
                                        "Runs filtern",
                                        htmlFor="all-runs-search",
                                        className="visually-hidden",
                                    ),
                                    dcc.Input(
                                        id="all-runs-search",
                                        type="search",
                                        placeholder="Runs filtern...",
                                        debounce=0.2,
                                    ),
                                ],
                                className="all-runs-search",
                            ),
                            html.Div(
                                [
                                    html.Div(
                                        id="all-runs-group-chips",
                                        className="all-runs-group-chips",
                                    ),
                                    html.Button(
                                        "Reset",
                                        id="all-runs-group-reset",
                                        n_clicks=0,
                                        type="button",
                                        className="all-runs-group-reset",
                                        **{"aria-label": "Reset grouping"},
                                    ),
                                ],
                                id="all-runs-active-group",
                                className="all-runs-active-group",
                                hidden=True,
                            ),
                        ],
                        className="all-runs-filters",
                    ),
                    html.Div(
                        [
                            dcc.Store(id="all-runs-data"),
                            dcc.Store(id="all-runs-lineage-toggle"),
                            dcc.Store(id="all-runs-lineage-expanded", data=[]),
                            dash_table.DataTable(
                                id="all-runs-table",
                                columns=columns,
                                data=rows,
                                row_selectable="multi",
                                selected_rows=[],
                                sort_action="native",
                                sort_mode="multi",
                                markdown_options={"html": True},
                                page_action="native",
                                page_size=25,
                                fill_width=False,
                                style_table={"overflowX": "auto"},
                                style_cell={
                                    "fontFamily": "var(--run-font)",
                                    "fontSize": "13px",
                                    "textAlign": "left",
                                    "padding": "0 10px",
                                    "height": "36px",
                                    "minWidth": "188px",
                                    "width": "188px",
                                    "maxWidth": "188px",
                                    "overflow": "hidden",
                                    "textOverflow": "ellipsis",
                                    "whiteSpace": "nowrap",
                                    "color": "var(--run-text)",
                                    "backgroundColor": "var(--run-bg)",
                                    "border": "none",
                                    "borderBottom": "1px solid var(--run-divider)",
                                },
                                style_cell_conditional=[
                                    {
                                        "if": {"column_id": "run"},
                                        "width": "340px",
                                        "minWidth": "340px",
                                        "maxWidth": "340px",
                                    },
                                    {
                                        "if": {"column_id": "successful"},
                                        "width": "140px",
                                        "minWidth": "140px",
                                        "maxWidth": "140px",
                                    },
                                    {
                                        "if": {"column_id": "lineage_expander"},
                                        "width": "28px",
                                        "minWidth": "28px",
                                        "maxWidth": "28px",
                                        "padding": "0",
                                        "textAlign": "center",
                                    },
                                    {
                                        "if": {"column_type": "numeric"},
                                        "textAlign": "right",
                                    },
                                ],
                                style_header={
                                    "fontWeight": "500",
                                    "backgroundColor": "var(--run-header)",
                                    "borderBottom": "1px solid var(--run-border)",
                                },
                                style_data_conditional=CELL_SELECTION_STYLES,
                            ),
                        ],
                    ),
                ],
                id="all-runs-all-studies",
                className="all-runs-grid",
            ),
            html.Div(
                selected_studies or [],
                id="all-runs-selected-studies",
                style={"display": "none"},
            ),
            lineage_layout(),
        ]
