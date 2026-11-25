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
# GeneralLayout

This module provides the General Layout.

It handles different callbacks of the layout.

## Classes
    - GeneralLayout: Provide different utilities to handle callbacks for the layout.
"""

from typing import Any, Dict, List, Optional

from pathlib import Path

import dash_bootstrap_components as dbc
from dash import ctx, dcc, html, no_update
from dash.dependencies import ALL, Input, Output, State
from dash.development.base_component import Component
from dash.exceptions import PreventUpdate

from deepcave import app, c, notification, queue, rc, run_handler
from deepcave.layouts import Layout
from deepcave.runs import NotMergeableError, Status
from deepcave.runs.converters.optuna import OptunaRun
from deepcave.runs.handler import (
    DATA_SEED_ATTRIBUTE_CACHE_KEY,
    MODEL_SEED_ATTRIBUTE_CACHE_KEY,
    OPTUNA_SAMPLER_ATTRIBUTE_CACHE_KEY,
    RUN_ABBREV_AS_NAME_CACHE_KEY,
    RUN_ABBREV_ATTRIBUTES_CACHE_KEY,
    get_run_abbreviation,
)
from deepcave.utils.global_objective import (
    OBJECTIVE_LABELS_CACHE_KEY,
    OBJECTIVE_LABELS_STORE_ID,
    main_objective_options,
)
from deepcave.utils.hash import string_to_hash
from deepcave.utils.layout import help_button
from deepcave.utils.optuna import (
    create_optuna_snapshot,
    list_optuna_studies,
    resolve_optuna_database,
)

OPTUNA_DISCOVERY_STORE_ID = "general-optuna-discovery"
GROUP_HYDRATION_STORE_ID = "general-group-hydration"
CACHE_CLEARED_TRIGGER_ID = "general-cache-cleared-trigger"
SAMPLER_ATTRIBUTE_ID = "general-sampler-attribute"
RUN_ABBREV_ATTRIBUTES_ID = "general-run-abbrev-attributes"
RUN_ABBREV_AS_NAME_ID = "general-run-abbrev-as-name"
MODEL_SEED_ATTRIBUTE_ID = "general-model-seed-attribute"
DATA_SEED_ATTRIBUTE_ID = "general-data-seed-attribute"
SCOPED_METADATA_IDS = {SAMPLER_ATTRIBUTE_ID, MODEL_SEED_ATTRIBUTE_ID, DATA_SEED_ATTRIBUTE_ID}
OPTUNA_METADATA_FIELDS = (
    ("Sampler", SAMPLER_ATTRIBUTE_ID, OPTUNA_SAMPLER_ATTRIBUTE_CACHE_KEY),
    ("Model Seed", MODEL_SEED_ATTRIBUTE_ID, MODEL_SEED_ATTRIBUTE_CACHE_KEY),
    ("Data Seed", DATA_SEED_ATTRIBUTE_ID, DATA_SEED_ATTRIBUTE_CACHE_KEY),
)
SQLITE_EXTENSIONS = {".db", ".sqlite", ".sqlite3"}


class GeneralLayout(Layout):
    """
    Provide different utilities to handle callbacks for the general layout.

    Properties
    ----------
    logger : Logger
        A logger used for debug information of the groups.
    """

    def register_callbacks(self) -> None:
        """Register if there were any callbacks."""
        self._callback_browse_optuna_database()
        self._callback_discover_optuna_studies()
        for _label, component_id, cache_key in OPTUNA_METADATA_FIELDS:
            self._callback_metadata_attribute(component_id, cache_key)
        self._callback_metadata_attribute(
            RUN_ABBREV_ATTRIBUTES_ID, RUN_ABBREV_ATTRIBUTES_CACHE_KEY, multi=True
        )
        self._callback_run_abbrev_as_name()
        self._callback_objective_labels()
        self._callback_display_selected_runs()
        self._callback_manage_run()
        self._callback_display_groups()
        self._callback_manage_groups()
        self._callback_clear_cache()

    def _callback_browse_optuna_database(self) -> None:
        """Browse server-side directories without changing the run working directory."""
        outputs = [
            Output("general-optuna-browser", "is_open"),
            Output("general-optuna-browser-directory", "value"),
            Output("general-optuna-browser-entries", "children"),
            Output("general-optuna-database-input", "value"),
            Output("general-optuna-browser-error", "children"),
        ]
        inputs = [
            Input("general-optuna-browse-button", "n_clicks"),
            Input("general-optuna-browser-parent", "n_clicks"),
            Input("general-optuna-browser-close", "n_clicks"),
            Input("general-optuna-browser-directory", "value"),
            Input({"type": "general-optuna-browser-entry", "path": ALL}, "n_clicks"),
        ]
        states = [State("general-optuna-database-input", "value")]

        @app.callback(outputs, inputs, states)  # type: ignore
        def callback(_browse, _parent, _close, directory, entry_clicks, database_value):
            """Navigate directories or select a validated local SQLite file."""
            trigger = ctx.triggered_id
            if trigger is None:
                return False, no_update, no_update, c.get("optuna_database") or "", ""
            if trigger == "general-optuna-browser-close":
                return False, no_update, no_update, no_update, ""

            try:
                if trigger == "general-optuna-browse-button":
                    working_dir = run_handler.get_working_directory()
                    try:
                        directory = resolve_optuna_database(
                            database_value or "", working_dir
                        ).parent
                    except (OSError, ValueError):
                        directory = working_dir
                elif trigger == "general-optuna-browser-parent":
                    directory = Path(directory).expanduser().parent
                elif isinstance(trigger, dict):
                    # Replacing the listing also changes the wildcard inputs without a click.
                    if not any(entry_clicks):
                        raise PreventUpdate
                    path = Path(trigger["path"])
                    if not path.is_dir():
                        if path.suffix.lower() not in SQLITE_EXTENSIONS:
                            raise ValueError("Select a .db, .sqlite or .sqlite3 file.")
                        database = resolve_optuna_database(
                            str(path), run_handler.get_working_directory()
                        )
                        return False, no_update, no_update, str(database), ""
                    directory = path
                elif trigger != "general-optuna-browser-directory" or not directory:
                    raise PreventUpdate

                path = Path(directory).expanduser().resolve(strict=True)
                if not path.is_dir():
                    raise ValueError(f"Not a directory: {path}")
                entries = []
                for entry in path.iterdir():
                    if entry.is_dir():
                        entries.append((True, entry))
                    elif entry.is_file() and entry.suffix.lower() in SQLITE_EXTENSIONS:
                        entries.append((False, entry))
                entries.sort(key=lambda item: (not item[0], item[1].name.casefold()))
                children = [
                    dbc.Button(
                        [
                            html.I(className=f"fas fa-{'folder' if is_dir else 'database'} me-2"),
                            entry.name,
                        ],
                        id={"type": "general-optuna-browser-entry", "path": str(entry)},
                        n_clicks=0,
                        color="link",
                        className="text-start text-break w-100",
                        title=str(entry),
                    )
                    for is_dir, entry in entries
                ]
                if not children:
                    children = [html.Div("No folders or SQLite files found.", className="p-2")]
                return True, str(path), children, no_update, ""
            except (OSError, ValueError) as exception:
                return True, no_update, [], no_update, str(exception)

    def _callback_discover_optuna_studies(self) -> None:
        """Discover studies whenever the SQLite database path changes."""
        outputs = [
            Output("general-optuna-database-status", "children"),
            Output("general-optuna-database-status", "className"),
            Output(OPTUNA_DISCOVERY_STORE_ID, "data"),
        ]
        inputs = [
            Input("general-optuna-database-input", "value"),
            Input("general-working-directory", "data"),
        ]

        @app.callback(outputs, inputs)  # type: ignore
        def callback(
            database_value: str,
            working_dir: str,
        ):
            """Validate the database and trigger loading its studies into the overview."""
            if not database_value or not database_value.strip() or working_dir is None:
                return "", "d-none", None

            try:
                database = resolve_optuna_database(database_value, Path(working_dir))
                study_names = list_optuna_studies(database)
            except Exception as exception:
                discovery = {
                    "database": None,
                    "studies": [],
                    "error": str(exception),
                }
                return (
                    str(exception),
                    "small text-danger mt-1",
                    discovery,
                )

            c.set("optuna_database", value=str(database))

            if len(study_names) == 0:
                message = "No Optuna studies found in this database."
                discovery = {"database": str(database), "studies": [], "error": message}
                return message, "small text-warning mt-1", discovery

            discovery = {
                "database": str(database),
                "input": database_value,
                "studies": study_names,
                "error": None,
            }
            return "", "d-none", discovery

    def _callback_metadata_attribute(
        self, component_id: str, cache_key: str, multi: bool = False
    ) -> None:
        """Offer user attributes from loaded runs, including trial attributes for Sampler."""

        @app.callback(  # type: ignore
            Output(component_id, "options"),
            Output(component_id, "value"),
            Input("general-selected-runs", "data"),
            Input(component_id, "value"),
        )
        def callback(_run_paths: List[str], selected_attribute: Any) -> Any:
            """List available keys while retaining a preference for future imports."""
            if multi:
                selected_attribute = selected_attribute or []
            if ctx.triggered_id == component_id:
                if c.get(cache_key) != selected_attribute:
                    if component_id == SAMPLER_ATTRIBUTE_ID:
                        run_handler.set_optuna_sampler_attribute(selected_attribute)
                    else:
                        c.set(cache_key, value=selected_attribute)
            else:
                # General is mounted in the root layout. Its initial field value may
                # predate a saved preference, so hydrate before accepting user changes.
                selected_attribute = c.get(cache_key)
                if multi:
                    selected_attribute = selected_attribute or []
            attributes = {
                name
                for run in run_handler.runs.values()
                for name in run.get_meta().get("optuna_user_attrs", {})
            }
            if component_id in SCOPED_METADATA_IDS:
                attributes = {f"study:{name}" for name in attributes}
                attributes.update(
                    f"trial:{name}"
                    for run in run_handler.runs.values()
                    for trial in run.history
                    for name in trial.additional.get("user_attrs", {})
                )
            if selected_attribute:
                if multi:
                    attributes.update(selected_attribute)
                else:
                    attributes.add(selected_attribute)
            options = [
                {
                    "label": (
                        name.replace("study:", "Study: ", 1).replace("trial:", "Trial: ", 1)
                        if component_id in SCOPED_METADATA_IDS
                        else name
                    ),
                    "value": name,
                }
                for name in sorted(attributes)
            ]
            return options, selected_attribute

    def _callback_run_abbrev_as_name(self) -> None:
        """Apply display names after the attribute selection has been persisted."""

        @app.callback(  # type: ignore
            Output(RUN_ABBREV_AS_NAME_ID, "value"),
            Input(RUN_ABBREV_AS_NAME_ID, "value"),
            Input(RUN_ABBREV_ATTRIBUTES_ID, "value"),
            Input("general-selected-runs", "data"),
        )
        def callback(enabled: bool, _attributes: Any, _run_paths: Any) -> bool:
            """Restore the saved checkbox and update names before refreshing the table."""
            if ctx.triggered_id != RUN_ABBREV_AS_NAME_ID:
                enabled = bool(c.get(RUN_ABBREV_AS_NAME_CACHE_KEY))
            enabled = bool(enabled)
            run_handler.set_optuna_run_abbrev_as_name(enabled)
            return enabled

    def _callback_objective_labels(self) -> None:
        """Edit app-wide display labels for objectives from the selected studies."""

        @app.callback(
            Output("general-objective-label-metric", "options"),
            Input("general-selected-runs", "data"),
        )
        def objective_label_options(paths: List[str]) -> List[Dict[str, str]]:
            names = set(c.get(OBJECTIVE_LABELS_CACHE_KEY) or {})
            for path in paths or []:
                run = run_handler.runs.get(path)
                if run is not None:
                    names.update(
                        option["label"] for option in main_objective_options(run, use_labels=False)
                    )
            return [{"label": name, "value": name} for name in sorted(names, key=str.casefold)]

        @app.callback(
            Output("general-objective-label-text", "value"),
            Input("general-objective-label-metric", "value"),
            Input(OBJECTIVE_LABELS_STORE_ID, "data"),
        )
        def load_objective_label(
            name: Optional[str], labels: Optional[Dict[str, str]]
        ) -> str:
            return (labels or {}).get(name, "") if name else ""

        @app.callback(
            Output(OBJECTIVE_LABELS_STORE_ID, "data"),
            Output("general-objective-label-status", "children"),
            Input("general-objective-label-text", "n_submit"),
            Input("general-objective-label-text", "n_blur"),
            State("general-objective-label-metric", "value"),
            State("general-objective-label-text", "value"),
            prevent_initial_call=True,
        )
        def save_objective_label(
            submissions: Optional[int],
            blurs: Optional[int],
            name: Optional[str],
            value: Optional[str],
        ) -> tuple:
            if not submissions and not blurs:
                raise PreventUpdate
            label = (value or "").strip()
            if not name:
                if not label:
                    raise PreventUpdate
                return no_update, "Choose an objective before saving a label."
            labels = dict(c.get(OBJECTIVE_LABELS_CACHE_KEY) or {})
            if (value or "") == labels.get(name, ""):
                raise PreventUpdate
            if label:
                labels[name] = label
            else:
                labels.pop(name, None)
            c.set(OBJECTIVE_LABELS_CACHE_KEY, value=labels)
            return labels, f"Saved label for {name}." if label else f"Restored the name {name}."

    def _callback_display_selected_runs(self) -> None:
        """Display the selected runs."""
        outputs = [
            Output("general-selected-runs-container", "children"),
            Output("general-selected-runs-count", "children"),
        ]
        inputs = [
            Input("general-selected-runs", "data"),
            Input(SAMPLER_ATTRIBUTE_ID, "value"),
            Input(RUN_ABBREV_ATTRIBUTES_ID, "value"),
            Input(RUN_ABBREV_AS_NAME_ID, "value"),
        ]

        @app.callback(outputs, inputs)  # type: ignore
        def callback(
            run_paths: List[str],
            sampler_attribute: Optional[str] = None,
            abbrev_attributes: Optional[List[str]] = None,
            use_abbrev_as_name: bool = False,
        ):
            """
            Display the selected runs.

            Parameters
            ----------
            run_paths : List[str]
                The run paths.
            sampler_attribute : Optional[str]
                Triggers a refresh after the sampler attribute selection changes.
            abbrev_attributes : Optional[List[str]]
                User attributes joined in selection order to form the run abbreviation.
            use_abbrev_as_name : bool
                Triggers a refresh after the central display-name preference is applied.
            """
            rows = []

            for i, run_path in enumerate(run_paths or []):
                run_name = run_handler.get_run_name(run_path)
                run = run_handler.runs.get(run_path)
                successful_trials = (
                    sum(trial.status == Status.SUCCESS for trial in run.history)
                    if run is not None
                    else "—"
                )
                hyperparameters = len(run.configspace) if run is not None else "—"
                sampler = (
                    (run.get_meta().get("optuna_sampler") or "Unknown") if run is not None else "—"
                )
                if isinstance(sampler, list):
                    sampler = str(sampler)
                study_name = get_run_abbreviation(run, abbrev_attributes)

                rows.append(
                    html.Tr(
                        [
                            html.Td(
                                [
                                    html.Div(run_name, className="general-run-name"),
                                ],
                            ),
                            html.Td(
                                dbc.Badge(
                                    str(study_name),
                                    color="success",
                                    pill=True,
                                    className="text-wrap",
                                )
                                if study_name is not None and study_name != ""
                                else "—"
                            ),
                            html.Td(successful_trials),
                            html.Td(hyperparameters),
                            html.Td(sampler),
                            html.Td(
                                [
                                    dbc.Button(
                                        [
                                            html.I(
                                                className="far fa-trash-alt",
                                                **{"aria-hidden": "true"},
                                            ),
                                            html.Span(
                                                f"Remove {run_name}", className="visually-hidden"
                                            ),
                                        ],
                                        id={"type": "general-dynamic-remove-run", "index": i},
                                        color="danger",
                                        outline=True,
                                        size="sm",
                                        title=f"Remove {run_name}",
                                        className="general-run-remove",
                                    ),
                                    dcc.Store(
                                        id={
                                            "type": "general-dynamic-selected-run-path",
                                            "index": i,
                                        },
                                        data=run_path,
                                    ),
                                ],
                                className="general-run-actions",
                            ),
                        ],
                    )
                )

            count = len(rows)
            if not rows:
                rows = [
                    html.Tr(html.Td("No runs selected.", colSpan=6, className="general-runs-empty"))
                ]

            table = html.Table(
                [
                    html.Thead(
                        html.Tr(
                            [
                                html.Th("Run Name", scope="col"),
                                html.Th("Run Abbrev.", scope="col", className="general-run-batch"),
                                html.Th(
                                    "Successful Trials", scope="col", className="general-run-trials"
                                ),
                                html.Th(
                                    "Hyperparameters",
                                    scope="col",
                                    className="general-run-hyperparameters",
                                ),
                                html.Th("Sampler", scope="col", className="general-run-sampler"),
                                html.Th("Actions", scope="col", className="general-run-actions"),
                            ]
                        )
                    ),
                    html.Tbody(rows),
                ],
                className="general-runs-table",
                **{"aria-label": "Selected runs"},
            )
            return table, f"{count} {'run' if count == 1 else 'runs'}"

    def _callback_manage_run(self) -> None:
        """Keep the overview checkboxes and the selected studies in sync."""
        outputs = [
            Output({"type": "general-dynamic-remove-run", "index": ALL}, "n_clicks"),
            Output("general-selected-runs", "data"),
            Output("general-optuna-import-trigger", "data"),
            Output("all-runs-table", "selected_rows"),
        ]

        inputs = [
            Input({"type": "general-dynamic-remove-run", "index": ALL}, "n_clicks"),
            Input("all-runs-table", "selected_rows"),
            Input("all-runs-table", "data"),
        ]

        states = [
            State({"type": "general-dynamic-selected-run-path", "index": ALL}, "data"),
            State("general-optuna-import-trigger", "data"),
            State("general-selected-runs", "data"),
        ]

        @app.callback(outputs, inputs, states)  # type: ignore
        def callback(
            remove_n_clicks,
            selected_rows,
            rows,
            selected_run_paths,
            optuna_import_trigger,
            previous_paths,
        ):
            """Import newly checked studies; data refreshes only restore existing selections."""
            rows = rows or []
            before = list(run_handler.get_selected_run_paths())
            if (
                ctx.triggered_id == "all-runs-table"
                and "all-runs-table.selected_rows" in ctx.triggered_prop_ids
                and "all-runs-table.data" not in ctx.triggered_prop_ids
            ):
                selected = set(selected_rows or [])
                # A predecessor displayed under multiple endpoints still represents one run.
                chosen, unchecked, shown = set(), set(), {}
                for index, row in enumerate(rows):
                    run_path = row.get("run_id", row["id"])
                    shown[run_path] = row
                    (chosen if index in selected else unchecked).add(run_path)
                for run_path, row in shown.items():
                    if run_path in before and run_path in unchecked:
                        run_handler.remove_run(run_path)
                    elif run_path in chosen and run_path not in before:
                        try:
                            if row.get("database") and row.get("study_name"):
                                database = resolve_optuna_database(
                                    row["database"], run_handler.get_working_directory()
                                )
                                run_id = string_to_hash(f"{OptunaRun.prefix}:{run_path}")
                                if queue.has_active_jobs_for_run(run_id):
                                    raise ValueError(
                                        "The Optuna run still has pending or running jobs. "
                                        "Wait for them or cancel them before loading it."
                                    )
                                create_optuna_snapshot(
                                    database, row["study_name"], run_handler.get_working_directory()
                                )
                                queue.delete_inactive_jobs_for_run(run_id)
                            if not run_handler.add_run(run_path):
                                notification.update(
                                    f'The study "{row["run"]}" could not be loaded.'
                                )
                        except Exception as exception:
                            self.logger.exception("Could not select study.")
                            notification.update(str(exception))
            elif isinstance(ctx.triggered_id, dict):
                for n_click, run_path in zip(remove_n_clicks, selected_run_paths):
                    if not n_click:
                        continue
                    run_handler.remove_run(run_path)
            paths = list(run_handler.get_selected_run_paths())
            if paths != before:
                run_handler.update_groups()
                c.set("last_inputs", value={})
                optuna_import_trigger = (optuna_import_trigger or 0) + 1
            checked = [
                index for index, row in enumerate(rows) if row.get("run_id", row["id"]) in paths
            ]

            return (
                [None for _ in remove_n_clicks],
                paths if paths != previous_paths else no_update,
                optuna_import_trigger if paths != before else no_update,
                checked if checked != (selected_rows or []) else no_update,
            )

    def _callback_display_groups(self) -> None:
        """Responsible of displaying the groups."""
        outputs = [
            Output("general-group-container", "children"),
            Output("general-add-group", "n_clicks"),
            Output(GROUP_HYDRATION_STORE_ID, "data"),
        ]
        inputs = [
            Input("general-add-group", "n_clicks"),
            Input("general-selected-runs-container", "children"),
            Input("general-group-trigger", "data"),
            State("general-group-container", "children"),
        ]

        # Let's take care of the groups here
        @app.callback(outputs, inputs)  # type: ignore
        def callback(n_clicks: int, _trigger1, _trigger2, children):
            """Display groups."""

            def get_layout(
                index: int,
                options: Dict[str, str],
                input_value: str = "",
                dropdown_value: Optional[List[str]] = None,
                require_configspace_congruence: bool = True,
            ) -> Component:
                """
                Get the layout for the groups.

                Parameters
                ----------
                index : int
                    The index.
                options : Dict[str, str]
                    The options.
                input_value : str, optional
                    The input value, by default "".
                dropdown_value : Optional[List[str]], optional
                    The dropdown value, by default None.
                require_configspace_congruence : bool, optional
                    Whether identical search spaces are required, by default True.

                Returns
                -------
                Component
                    The layout for the groups.
                """
                if dropdown_value is None:
                    dropdown_value = []

                return html.Div(
                    [
                        dbc.Input(
                            id={"type": "group-name", "index": index},
                            placeholder="Name",
                            type="text",
                            value=input_value,
                            size="sm",
                        ),
                        dcc.Dropdown(
                            id={"type": "group-dropdown", "index": index},
                            options=[{"label": v, "value": k} for k, v in options.items()],
                            value=dropdown_value,
                            multi=True,
                        ),
                        html.Div(
                            [
                                dbc.Checkbox(
                                    id={
                                        "type": "group-require-configspace-congruence",
                                        "index": index,
                                    },
                                    label="Require identical search spaces",
                                    value=require_configspace_congruence,
                                ),
                                help_button(
                                    "Disable this only for runs of the same model. "
                                    "Hyperparameter names, types and scales must still match; "
                                    "numeric ranges will be combined."
                                ),
                            ],
                            className="d-flex align-items-center mt-1",
                        ),
                    ],
                    className="general-group-editor",
                )

            groups = run_handler.get_selected_groups()
            configspace_congruence = run_handler.get_groups_configspace_congruence()
            selected_run_paths = run_handler.get_selected_run_paths()
            selected_runs = {p: run_handler.get_run_name(p) for p in selected_run_paths}
            index = 0

            # Load from cache if page is loaded
            children = []

            for name, paths in groups.items():
                if name is None:
                    continue

                children.append(
                    get_layout(
                        index,
                        selected_runs,
                        name,
                        paths,
                        configspace_congruence.get(name, True),
                    )
                )

                index += 1

            if n_clicks is not None and len(selected_runs) > 0:
                children.append(get_layout(index, selected_runs))

            return (
                children,
                None,
                {
                    "groups": groups,
                    "congruence": configspace_congruence,
                },
            )

    def _callback_manage_groups(self) -> None:
        """Manage the groups."""
        outputs = Output("general-group-trigger", "data")
        inputs = [
            Input({"type": "group-name", "index": ALL}, "value"),
            Input({"type": "group-dropdown", "index": ALL}, "value"),
            Input(
                {"type": "group-require-configspace-congruence", "index": ALL},
                "value",
            ),
            State("general-group-trigger", "data"),
            State(GROUP_HYDRATION_STORE_ID, "data"),
        ]

        @app.callback(outputs, inputs, prevent_initial_call=True)  # type: ignore
        def callback(group_names: List[str], all_run_paths, congruence_values, i, hydration):
            """Manage the groups."""
            # For the default group names, if no name was entered
            group_counter = 0

            groups = {}
            configspace_congruence = {}
            congruence_values = list(congruence_values or [])
            congruence_values.extend([True] * (len(group_names) - len(congruence_values)))
            for group_name, run_paths, require_congruence in zip(
                group_names, all_run_paths, congruence_values
            ):
                if group_name is None or group_name == "":
                    # Set the default group name with a counter,
                    # so the groups dont overwrite themselves
                    group_name_unavailable = True

                    groups_cache = c.get("groups")
                    if groups_cache is None:
                        continue

                    # Check to see that no group name that already exists
                    # gets picked
                    while group_name_unavailable:
                        group_name = f"Group {group_counter}"
                        assert groups_cache is not None
                        if group_name not in groups_cache.keys():
                            group_name_unavailable = False
                        else:
                            group_counter += 1

                if run_paths is None or len(run_paths) == 0:
                    continue

                valid_run_paths = []
                for run_path in run_paths:
                    if run_path in run_handler.get_selected_run_paths():
                        valid_run_paths.append(run_path)

                if len(valid_run_paths) == 0:
                    continue

                groups[group_name] = valid_run_paths
                configspace_congruence[group_name] = bool(require_congruence)

            # Sort the groups alphabetically, so when added
            # they appear ordered
            sorted_groups = dict(sorted(groups.items()))
            stored_groups = hydration.get("groups", {}) if isinstance(hydration, dict) else {}
            stored_congruence = (
                hydration.get("congruence", {}) if isinstance(hydration, dict) else {}
            )
            effective_stored_congruence = {
                name: bool(stored_congruence.get(name, True)) for name in stored_groups
            }
            if (
                sorted_groups == stored_groups
                and configspace_congruence == effective_stored_congruence
            ):
                raise PreventUpdate()

            try:
                # Now save it
                run_handler.update_groups(sorted_groups, configspace_congruence)
            except NotMergeableError as exception:
                notification.update(str(exception))

                # This will automatically trigger the group display s.t. the selection is redo.
                return i + 1

            self.logger.debug(f"Groups: {sorted_groups}")
            return (i or 0) + 1

    def _callback_clear_cache(self) -> None:
        """Responsible for clearing the cache."""
        output = [
            Output("general-clear-cache-button", "n_clicks"),
            Output(CACHE_CLEARED_TRIGGER_ID, "data"),
        ]
        input = Input("general-clear-cache-button", "n_clicks")
        state = State(CACHE_CLEARED_TRIGGER_ID, "data")

        @app.callback(output, input, state)  # type: ignore
        def callback(n_clicks, revision):
            """Clear the cache, stop all running jobs, create new run caches."""
            if n_clicks is not None:
                rc.clear()
                from deepcave.plugins.hyperparameter.analysis_utils import (
                    clear_trial_table_cache,
                )
                from deepcave.plugins.hyperparameter.configuration_neighborhood import (
                    clear_configuration_neighborhood_cache,
                )
                from deepcave.plugins.hyperparameter.one_dimensional_analysis import (
                    clear_one_dimensional_figure_cache,
                )
                from deepcave.plugins.hyperparameter.near_optimal_configurations import (
                    clear_near_optimal_analysis_cache,
                )
                from deepcave.plugins.hyperparameter.search_space_coverage import (
                    clear_coverage_cache,
                )

                clear_trial_table_cache()
                clear_configuration_neighborhood_cache()
                clear_one_dimensional_figure_cache()
                clear_near_optimal_analysis_cache()
                clear_coverage_cache()

                # Also remove last inputs
                c.set("last_inputs", value={})

                # Also: All the running jobs have to be stopped
                queue.delete_jobs()

                # `update_runs` has to be called now to create the run caches again
                run_handler.update_runs()
                notification.update("Plugin caches successfully cleared.", "success")

                revision = (revision or 0) + 1

            return None, revision or 0

    def database_controls(self) -> List[Component]:
        """Render the database picker shared by both study tabs, without a study dropdown."""
        return [
            dcc.Store(
                id="general-working-directory", data=str(run_handler.get_working_directory())
            ),
            dcc.Store(id=OPTUNA_DISCOVERY_STORE_ID, data=None),
            dbc.Card(
                [
                    dbc.CardBody(
                        [
                            html.Div(
                                [
                                    html.Span("Load Optuna Study"),
                                    html.I(className="fas fa-database text-muted"),
                                ],
                                className="d-flex justify-content-between mb-2",
                            ),
                            dbc.Label("SQLite database", html_for="general-optuna-database-input"),
                            html.Div(
                                [
                                    dbc.Input(
                                        id="general-optuna-database-input",
                                        type="text",
                                        value="",
                                        placeholder="Enter a SQLite database path",
                                        debounce=True,
                                    ),
                                    dbc.Button(
                                        [html.I(className="far fa-folder-open me-1"), "Browse"],
                                        id="general-optuna-browse-button",
                                        color="secondary",
                                        outline=True,
                                    ),
                                ],
                                className="general-optuna-row",
                            ),
                            html.Div(
                                id="general-optuna-database-status",
                                className="d-none",
                                role="status",
                            ),
                            html.Div(
                                [
                                    dbc.Button(
                                        "Load all runs", id="all-runs-load", n_clicks=0,
                                        color="primary", className="text-nowrap",
                                    ),
                                    dcc.Loading(
                                        html.Div(id="all-runs-status", className="small text-muted", role="status"),
                                        target_components={"all-runs-status": "children"},
                                    ),
                                ],
                                className="d-flex align-items-center gap-3 mt-2",
                            ),
                        ]
                    ),
                ],
                className="general-optuna-card mb-2",
            ),
            dbc.Modal(
                [
                    dbc.ModalHeader(dbc.ModalTitle("Select SQLite database"), close_button=False),
                    dbc.ModalBody(
                        [
                            dbc.Label("Directory", html_for="general-optuna-browser-directory"),
                            dbc.InputGroup(
                                [
                                    dbc.Input(id="general-optuna-browser-directory", debounce=True),
                                    dbc.Button(
                                        "Up", id="general-optuna-browser-parent", outline=True
                                    ),
                                ]
                            ),
                            html.Div(
                                id="general-optuna-browser-error",
                                className="small text-danger mt-1",
                                role="status",
                            ),
                            html.Div(
                                id="general-optuna-browser-entries",
                                className="mt-2",
                                style={"maxHeight": "50vh", "overflowY": "auto"},
                            ),
                        ]
                    ),
                    dbc.ModalFooter(dbc.Button("Cancel", id="general-optuna-browser-close")),
                ],
                id="general-optuna-browser",
                is_open=False,
                size="lg",
            ),
        ]

    def __call__(self) -> List[Component]:
        """Render selected-study management inside All Runs Overview."""
        return [
            dcc.Store(id="general-optuna-import-trigger", data=0),
            dcc.Store(id=GROUP_HYDRATION_STORE_ID, data=None),
            dcc.Store(id=CACHE_CLEARED_TRIGGER_ID, data=0),
            dcc.Store(id="general-selected-runs", data=[]),
            dcc.Store(id="general-group-trigger", data=0),
            dcc.Store(id=OBJECTIVE_LABELS_STORE_ID, data=c.get(OBJECTIVE_LABELS_CACHE_KEY) or {}),
            dbc.Card(
                dbc.CardBody(
                    [
                        html.Div(
                            [
                                html.H2(
                                    [
                                        html.I(
                                            className="fas fa-play general-card-icon",
                                            **{"aria-hidden": "true"},
                                        ),
                                        "Selected Runs",
                                    ],
                                    className="general-card-title",
                                ),
                                html.Span(
                                    "0 runs",
                                    id="general-selected-runs-count",
                                    className="general-run-count",
                                ),
                            ],
                            className="general-card-heading",
                        ),
                        html.Div(
                            id="general-selected-runs-container",
                            className="general-runs-table-wrapper",
                        ),
                    ]
                ),
                className="general-management-card general-selected-runs-card",
            ),
            html.Div(
                [
                    dbc.Card(
                        dbc.CardBody(
                            [
                                html.H2(
                                    [
                                        html.I(
                                            className="fas fa-users general-card-icon",
                                            **{"aria-hidden": "true"},
                                        ),
                                        "Groups",
                                    ],
                                    className="general-card-title",
                                ),
                                html.P(
                                    "Organize runs into groups.",
                                    className="general-card-description",
                                ),
                                dbc.Button(
                                    [
                                        html.I(
                                            className="fas fa-plus me-1", **{"aria-hidden": "true"}
                                        ),
                                        "Add Group",
                                    ],
                                    id="general-add-group",
                                    color="primary",
                                    size="sm",
                                ),
                                html.Div(id="general-group-container", children=[]),
                            ]
                        ),
                        className="general-management-card",
                    ),
                    dbc.Card(
                        dbc.CardBody(
                            [
                                html.H2(
                                    [
                                        html.I(
                                            className="fas fa-database general-card-icon",
                                            **{"aria-hidden": "true"},
                                        ),
                                        "Caches",
                                    ],
                                    className="general-card-title",
                                ),
                                html.P(
                                    "Manage cached analysis data.",
                                    className="general-card-description",
                                ),
                                dbc.Button(
                                    "Clear Plugin Caches",
                                    id="general-clear-cache-button",
                                    color="secondary",
                                    outline=True,
                                    size="sm",
                                ),
                            ]
                        ),
                        className="general-management-card",
                    ),
                ],
                className="general-management-grid",
            ),
            dbc.Card(
                dbc.CardBody(
                    [
                        html.H2(
                            "Optuna metadata (connect your user attributes)",
                            className="general-card-title mb-3",
                        ),
                        *[
                            dbc.Row(
                                [
                                    dbc.Col(
                                        dbc.Label(
                                            label,
                                            html_for=component_id,
                                            className="mb-0",
                                        ),
                                        xs=4,
                                        md=3,
                                    ),
                                    dbc.Col(
                                        dcc.Dropdown(
                                            id=component_id,
                                            options=[
                                                {
                                                    "label": attribute.replace(
                                                        "study:", "Study: ", 1
                                                    ).replace("trial:", "Trial: ", 1),
                                                    "value": attribute,
                                                }
                                                for attribute in [c.get(cache_key)]
                                                if attribute
                                            ],
                                            value=c.get(cache_key),
                                            placeholder="None",
                                            clearable=True,
                                        ),
                                        xs=8,
                                        md=9,
                                    ),
                                ],
                                className="align-items-center gx-3 gy-0 mb-2",
                            )
                            for label, component_id, cache_key in OPTUNA_METADATA_FIELDS
                        ],
                    ]
                ),
                className="general-management-card mt-2",
            ),
            dbc.Card(
                dbc.CardBody(
                    [
                        html.H2(
                            "Objective Labels (Set labels to abbreviate your technical objective names)",
                            className="general-card-title mb-3",
                        ),
                        dbc.Row(
                            [
                                dbc.Col(
                                    [
                                        dbc.Label(
                                            "Objective Label",
                                            html_for="general-objective-label-text",
                                            className="visually-hidden",
                                        ),
                                        dbc.Input(
                                            id="general-objective-label-text",
                                            placeholder="Objective Label",
                                            plaintext=True,
                                            className="general-objective-label-input",
                                        ),
                                    ],
                                    xs=4,
                                    md=3,
                                ),
                                dbc.Col(
                                    [
                                        dbc.Label(
                                            "Objective",
                                            html_for="general-objective-label-metric",
                                            className="visually-hidden",
                                        ),
                                        dcc.Dropdown(
                                            id="general-objective-label-metric",
                                            placeholder="Choose an objective",
                                        ),
                                    ],
                                    xs=8,
                                    md=9,
                                ),
                            ],
                            className="align-items-center gx-3 gy-0 mb-2",
                        ),
                        html.Div(
                            "Leave the field or press Enter to save. An empty label restores "
                            "the original name.",
                            className="small text-muted",
                        ),
                        html.Div(
                            id="general-objective-label-status", role="status", className="small"
                        ),
                    ]
                ),
                className="general-management-card mt-2",
            ),
            dbc.Card(
                dbc.CardBody(
                    [
                        html.H2(
                            [
                                "Construct Run Abbrev. from Metadata",
                                html.Button(
                                    html.I(
                                        className="fas fa-info-circle", **{"aria-hidden": "true"}
                                    ),
                                    id="general-run-abbrev-info",
                                    type="button",
                                    className="btn btn-link p-0 text-reset",
                                    **{"aria-label": "About constructing Run Abbrev."},
                                ),
                            ],
                            className="general-card-title mb-3",
                        ),
                        dbc.Popover(
                            "Select user attributes in the desired order. Values are joined with "
                            "underscores; missing values are skipped. With no selection, "
                            "Run Abbrev. remains empty. Enable the checkbox to use abbreviations "
                            "as run names. Runs without an abbreviation keep their original names.",
                            target="general-run-abbrev-info",
                            trigger="hover focus",
                            placement="top",
                            body=True,
                        ),
                        dcc.Dropdown(
                            id=RUN_ABBREV_ATTRIBUTES_ID,
                            options=[
                                {"label": attribute, "value": attribute}
                                for attribute in c.get(RUN_ABBREV_ATTRIBUTES_CACHE_KEY) or []
                            ],
                            value=c.get(RUN_ABBREV_ATTRIBUTES_CACHE_KEY) or [],
                            multi=True,
                            clearable=True,
                            placeholder="Select attributes…",
                        ),
                        dbc.Checkbox(
                            id=RUN_ABBREV_AS_NAME_ID,
                            label="Use Run Abbrev. as Run Name",
                            value=bool(c.get(RUN_ABBREV_AS_NAME_CACHE_KEY)),
                            className="mt-3",
                        ),
                    ]
                ),
                className="general-management-card mt-2",
            ),
        ]
