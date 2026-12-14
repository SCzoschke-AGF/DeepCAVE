"""Display original Optuna study and trial metadata without search-space conversion."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import json
import pickle
import sqlite3
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path

import dash_bootstrap_components as dbc
from dash import dcc, html

from lighthouse.utils.hash import string_to_hash
from lighthouse.utils.optuna import SNAPSHOT_FILENAME, list_optuna_studies, resolve_optuna_database
from lighthouse.utils.study_lineage import imported_study_reference, read_lineages, same_study


def study_metadata_url(database: Path | str, study_name: str) -> str:
    """Identify a study within its source database without exposing file paths in URLs."""
    storage = str(database)
    if "://" not in storage:
        storage = str(Path(storage).resolve())
    identifier = string_to_hash(f"{storage}\0{study_name}")
    return f"/runs/optuna/{identifier}"


@contextmanager
def _study_storage(database: Path):
    import optuna

    storage = optuna.storages.RDBStorage(
        url=f"sqlite:///{database.as_posix()}", skip_table_creation=True
    )
    try:
        yield storage
    finally:
        storage.remove_session()
        storage.engine.dispose()


@contextmanager
def _open_study(source: Path, name: str):
    import optuna

    if source.is_dir():
        # Snapshot directories are resolved only through Lighthouse's loaded Optuna runs.
        with (source / SNAPSHOT_FILENAME).open("rb") as file:
            study = pickle.load(file)
        if study.study_name != name:
            raise ValueError("This snapshot no longer contains the referenced Optuna study.")
        yield study, study._storage
    else:
        with _study_storage(source) as storage:
            yield optuna.load_study(study_name=name, storage=storage), storage


def _trial_metadata(trial: Any) -> Dict[str, Any]:
    from optuna.distributions import distribution_to_json

    duration = trial.duration
    return {
        "number": trial.number,
        "trial_id": trial._trial_id,
        "state": trial.state.name,
        "values": trial.values,
        "datetime_start": trial.datetime_start,
        "datetime_complete": trial.datetime_complete,
        "duration_seconds": duration.total_seconds() if duration is not None else None,
        "params": trial.params,
        "distributions": {
            name: json.loads(distribution_to_json(distribution))
            for name, distribution in trial.distributions.items()
        },
        "user_attrs": trial.user_attrs,
        "system_attrs": trial.system_attrs,
        "intermediate_values": trial.intermediate_values,
    }


def read_study_metadata(
    database: Path, study_name: str, *, include_trial_details: bool = True
) -> Dict[str, Any]:
    """Read study attributes and trial information directly from the source database."""
    with _open_study(database, study_name) as (study, storage):
        study_id = study._study_id
        if include_trial_details:
            trials = [_trial_metadata(trial) for trial in study.get_trials(deepcopy=False)]
        elif database.is_dir():
            trials = [
                {"number": trial.number, "state": trial.state.name}
                for trial in study.get_trials(deepcopy=False)
            ]
        else:
            with closing(sqlite3.connect(database)) as connection:
                trials = [
                    {"number": number, "state": state}
                    for number, state in connection.execute(
                        "SELECT number, state FROM trials WHERE study_id = ? ORDER BY number",
                        (study_id,),
                    )
                ]
        return {
            "study": {
                "name": study.study_name,
                "study_id": study_id,
                "database": str(database),
                "directions": [direction.name for direction in study.directions],
                "metric_names": study.metric_names,
                "trial_count": len(trials),
                "trial_states": dict(Counter(trial["state"] for trial in trials)),
            },
            "user_attrs": study.user_attrs,
            "system_attrs": storage.get_study_system_attrs(study_id),
            "trials": trials,
        }


def _metadata_value(value: Any) -> Any:
    """Preserve complete values and render structured attributes as nested tables."""
    if isinstance(value, dict):
        return _metadata_table(value, nested=True) if value else "—"
    if isinstance(value, (list, tuple)):
        if any(isinstance(item, (dict, list, tuple)) for item in value):
            return html.Ol([html.Li(_metadata_value(item)) for item in value], className="mb-0")
        return ", ".join(str(_metadata_value(item)) for item in value) if value else "—"
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _metadata_table(values: Dict[str, Any], nested: bool = False) -> dbc.Table:
    """Display metadata as attribute/value rows, with readable keys and wrapping values."""
    rows = [
        html.Tr(
            [
                html.Th(str(key), scope="row"),
                html.Td(_metadata_value(value)),
            ]
        )
        for key, value in values.items()
    ]
    children = (
        []
        if nested
        else [
            html.Thead(html.Tr([html.Th("Attribute", scope="col"), html.Th("Value", scope="col")]))
        ]
    )
    children.append(html.Tbody(rows or [html.Tr(html.Td("—", colSpan=2))]))
    return dbc.Table(
        children,
        bordered=False,
        className="optuna-metadata-table" + (" optuna-metadata-table--nested" if nested else ""),
    )


def _resolve_study(
    identifier: str, handler: Any, database_value: Optional[str], lineage_filename: Optional[Path]
):
    error = ValueError("Select an Optuna database in General first.")
    if database_value:
        try:
            database = resolve_optuna_database(database_value, handler.get_working_directory())
            for name in list_optuna_studies(database):
                if study_metadata_url(database, name).rsplit("/", 1)[-1] == identifier:
                    return database, name
            error = ValueError("This study is not available in the selected Optuna database.")
        except (ValueError, sqlite3.Error) as exc:
            error = exc
    if lineage_filename is None:
        raise error

    for lineage in read_lineages(lineage_filename).values():
        study = lineage["nodes"].get(identifier, {}).get("study")
        if not study:
            continue
        path, name = Path(study["storage"]), study["name"]
        if path.is_absolute() and path.is_file():
            try:
                with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
                    row = connection.execute(
                        "SELECT study_id FROM studies WHERE study_name = ?", (name,)
                    ).fetchone()
                if row is not None and study["study_id"] in (None, row[0]):
                    return path, name
            except sqlite3.Error:
                pass
        for run in handler.get_runs(apply_filter=False):
            ref = imported_study_reference(run)
            if ref and same_study(study, ref):
                return run.path, name
        if path.is_absolute() and path.is_dir() and str(path) in handler.get_available_run_paths():
            run = handler.update_run(str(path))
            ref = imported_study_reference(run) if run else None
            if ref and same_study(study, ref):
                return run.path, name
        raise ValueError("The referenced Optuna study is unavailable.")
    raise error


def optuna_trial_details(
    identifier: str,
    number: Optional[int],
    handler: Any,
    database_value: Optional[str],
    lineage_filename: Optional[Path] = None,
) -> Any:
    """Render the full metadata of the selected trial."""
    if number is None:
        return None
    try:
        database, name = _resolve_study(identifier, handler, database_value, lineage_filename)
        with _open_study(database, name) as (study, storage):
            trial_id = storage.get_trial_id_from_study_id_trial_number(study._study_id, number)
            return _metadata_table(_trial_metadata(storage.get_trial(trial_id)))
    except Exception as exception:
        return dbc.Alert(str(exception), color="warning")


def optuna_metadata_page(
    identifier: str,
    handler: Any,
    database_value: Optional[str],
    lineage_filename: Optional[Path] = None,
) -> List[Any]:
    """Render metadata for a study in the configured database or a stored lineage."""
    back = dcc.Link(
        "← All Runs Overview", href="/plugins/all_runs_overview", className="mb-3 d-inline-block"
    )
    try:
        database, name = _resolve_study(identifier, handler, database_value, lineage_filename)
        metadata = read_study_metadata(database, name, include_trial_details=False)
    except Exception as exception:
        return [back, html.H1("Run Metadata"), dbc.Alert(str(exception), color="warning")]

    return [
        back,
        html.H1(name, className="h3 text-break"),
        html.H3("Study", className="mt-4"),
        _metadata_table(metadata["study"]),
        html.H3("Study user attributes", className="mt-4"),
        _metadata_table(metadata["user_attrs"]),
        html.H3("Study system attributes", className="mt-4"),
        _metadata_table(metadata["system_attrs"]),
        html.H3(f"Trials ({len(metadata['trials'])})", className="mt-4"),
        dcc.Dropdown(
            id={"type": "optuna-metadata-trial", "study": identifier},
            options=[
                {"label": f"Trial {trial['number']} · {trial['state']}", "value": trial["number"]}
                for trial in metadata["trials"]
            ],
            placeholder="Select a trial",
            disabled=not metadata["trials"],
        ),
        dcc.Loading(
            html.Div(
                id={"type": "optuna-metadata-trial-details", "study": identifier},
                className="mt-3",
            )
        ),
    ]
