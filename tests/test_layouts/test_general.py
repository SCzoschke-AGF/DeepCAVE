import importlib
import sqlite3
from pathlib import Path
from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from dash import no_update
from dash.exceptions import PreventUpdate

import deepcave
from deepcave.runs import Status
from deepcave.runs.handler import RunHandler
from deepcave.runs.objective import Objective
from deepcave.utils.cache import Cache
from deepcave.utils.global_objective import main_objective_options, resolve_main_objective_id


def _walk_components(component):
    """Yield a Dash component and all descendants."""
    yield component
    children = getattr(component, "children", None)
    if children is None:
        return
    if not isinstance(children, (list, tuple)):
        children = [children]
    for child in children:
        if hasattr(child, "to_plotly_json"):
            yield from _walk_components(child)


@pytest.mark.parametrize("event", ["n_submit", "n_blur"])
def test_objective_labels_use_main_objective_choices_and_persist(monkeypatch, tmp_path, event):
    callbacks = {}
    callback_dependencies = {}

    def callback(*dependencies, **_kwargs):
        def register(function):
            callbacks[function.__name__] = function
            callback_dependencies[function.__name__] = dependencies
            return function

        return register

    name = "cv_average_precision_mean"
    run = SimpleNamespace(
        prefix="Optuna",
        meta={"user_attr_objectives": {name: 1}},
        get_objectives=lambda: [Objective("Loss"), Objective(name), Objective("Time")],
    )
    cache = Cache(tmp_path / "meta.json")
    runtime = {
        "app": SimpleNamespace(callback=callback),
        "c": cache,
        "run_handler": SimpleNamespace(runs={"selected": run}),
    }
    for key, value in runtime.items():
        monkeypatch.setattr(deepcave, key, value, raising=False)
    for key in ("notification", "queue", "rc"):
        monkeypatch.setattr(deepcave, key, None, raising=False)
    general = importlib.import_module("deepcave.layouts.general")
    for key, value in runtime.items():
        monkeypatch.setattr(general, key, value)

    layout = object.__new__(general.GeneralLayout)
    layout._callback_objective_labels()
    label_input = next(
        component
        for card in layout()
        for component in _walk_components(card)
        if getattr(component, "id", None) == "general-objective-label-text"
    )
    assert label_input.plaintext is True
    assert label_input.placeholder == "Objective Label"
    assert general.Input(label_input.id, event) in callback_dependencies[
        "save_objective_label"
    ]
    assert {option["value"] for option in callbacks["objective_label_options"](["selected"])} == {
        "Loss",
        name,
    }
    submit, blur = (1, 0) if event == "n_submit" else (0, 1)
    labels, _ = callbacks["save_objective_label"](submit, blur, name, " AP ")
    assert labels == {name: "AP"}
    assert Cache(tmp_path / "meta.json").get("objective_labels") == labels
    assert callbacks["load_objective_label"](name, labels) == "AP"
    assert main_objective_options(run)[1] == {"label": "AP", "value": f"user_attr:{name}"}
    assert resolve_main_objective_id(run, f"user_attr:{name}") == 1
    assert run.get_objectives()[1].name == name

    labels, _ = callbacks["save_objective_label"](submit * 2, blur * 2, name, "")
    assert labels == {}
    assert Cache(tmp_path / "meta.json").get("objective_labels") == {}
    assert callbacks["load_objective_label"](name, labels) == ""
    assert main_objective_options(run)[1]["label"] == name

    with pytest.raises(PreventUpdate):
        callbacks["save_objective_label"](submit * 2, blur * 2 + 1, name, "")


def test_optuna_discovery_keeps_full_study_names(monkeypatch, tmp_path):
    callbacks = []

    def register_callback(*_args, **_kwargs):
        def decorator(callback):
            callbacks.append(callback)
            return callback

        return decorator

    monkeypatch.setattr(
        deepcave,
        "app",
        SimpleNamespace(callback=register_callback),
        raising=False,
    )
    for name in ("c", "notification", "queue", "rc", "run_handler"):
        monkeypatch.setattr(deepcave, name, SimpleNamespace(), raising=False)

    general_module = importlib.import_module("deepcave.layouts.general")
    monkeypatch.setattr(general_module, "c", Cache())
    monkeypatch.setattr(
        general_module,
        "app",
        SimpleNamespace(callback=register_callback),
    )
    monkeypatch.setattr(
        general_module,
        "resolve_optuna_database",
        lambda _value, _working_dir: tmp_path / "optuna.db",
    )
    long_study_name = "xgboost_data:4897daef3195_average_precision_v1_sampler:random_" * 2
    monkeypatch.setattr(
        general_module,
        "list_optuna_studies",
        lambda _database: [long_study_name],
    )

    layout = object.__new__(general_module.GeneralLayout)
    layout._callback_discover_optuna_studies()
    message, class_name, discovery = callbacks[0]("optuna.db", str(tmp_path))

    assert message == ""
    assert class_name == "d-none"
    assert discovery["studies"] == [long_study_name]


def test_group_layout_restores_relaxed_configspace_setting(monkeypatch):
    callbacks = []

    def register_callback(*_args, **_kwargs):
        def decorator(callback):
            callbacks.append(callback)
            return callback

        return decorator

    general_module = importlib.import_module("deepcave.layouts.general")
    monkeypatch.setattr(
        general_module,
        "app",
        SimpleNamespace(callback=register_callback),
    )
    monkeypatch.setattr(
        general_module,
        "run_handler",
        SimpleNamespace(
            get_selected_groups=lambda: {"comparison": ["/run-a", "/run-b"]},
            get_selected_run_paths=lambda: ["/run-a", "/run-b"],
            get_run_name=lambda path: path.removeprefix("/"),
            get_groups_configspace_congruence=lambda: {"comparison": False},
        ),
    )

    layout = object.__new__(general_module.GeneralLayout)
    layout._callback_display_groups()
    children, _clicks, hydration = callbacks[0](None, None, None, None)
    components = [component for child in children for component in _walk_components(child)]
    checkbox = next(
        component
        for component in components
        if getattr(component, "id", None)
        == {"type": "group-require-configspace-congruence", "index": 0}
    )

    assert checkbox.value is False
    assert hydration["congruence"] == {"comparison": False}


def test_initial_run_management_callback_preserves_plugin_inputs(monkeypatch):
    callbacks = []
    writes = []

    def register_callback(*_args, **_kwargs):
        def decorator(callback):
            callbacks.append(callback)
            return callback

        return decorator

    general_module = importlib.import_module("deepcave.layouts.general")
    monkeypatch.setattr(
        general_module,
        "app",
        SimpleNamespace(callback=register_callback),
    )
    monkeypatch.setattr(
        general_module,
        "c",
        SimpleNamespace(set=lambda *keys, **kwargs: writes.append((keys, kwargs))),
    )
    monkeypatch.setattr(
        general_module,
        "run_handler",
        SimpleNamespace(get_selected_run_paths=lambda: ["/run-a"]),
    )

    layout = object.__new__(general_module.GeneralLayout)
    layout._callback_manage_run()
    monkeypatch.setattr(general_module, "ctx", SimpleNamespace(triggered_id=None))
    callbacks[0]([], [], None, [], 0, [])

    assert writes == []


def test_database_controls_omit_the_old_study_selection(general_callbacks):
    general_module, general_layout, _callbacks = general_callbacks
    layout = general_layout.database_controls()

    card = next(component for component in layout if isinstance(component, general_module.dbc.Card))
    card_ids = {getattr(component, "id", None) for component in _walk_components(card)}
    assert {
        "general-optuna-database-input",
        "general-optuna-browse-button",
        "general-optuna-database-status",
        "all-runs-status",
    } <= card_ids
    all_components = [component for child in layout for component in _walk_components(child)]
    loading = next(component for component in all_components if isinstance(component, general_module.dcc.Loading))
    assert loading.target_components == {"all-runs-status": "children"}
    all_ids = {getattr(component, "id", None) for component in all_components}
    assert "general-optuna-study-dropdown" not in all_ids
    assert "general-optuna-load-button" not in all_ids
    assert "general-working-directory-input" not in all_ids
    assert "general-available-runs-container" not in all_ids
    assert "general-converter-label" not in all_ids
    assert not any(
        isinstance(component, general_module.html.Details) for component in all_components
    )
    working_directory = next(
        component
        for component in all_components
        if getattr(component, "id", None) == "general-working-directory"
    )
    assert isinstance(working_directory, general_module.dcc.Store)
    assert working_directory.data == str(Path.cwd())
    rows = [
        component
        for component in _walk_components(card)
        if getattr(component, "className", None) == "general-optuna-row"
    ]
    assert [[child.id for child in row.children] for row in rows] == [
        ["general-optuna-database-input", "general-optuna-browse-button"],
    ]


@pytest.fixture
def general_callbacks(monkeypatch):
    for name in ("app", "c", "notification", "queue", "rc", "run_handler"):
        monkeypatch.setattr(deepcave, name, SimpleNamespace(), raising=False)
    module = importlib.import_module("deepcave.layouts.general")
    callbacks = []

    def register_callback(*_args, **_kwargs):
        def decorator(callback):
            callbacks.append(callback)
            return callback

        return decorator

    monkeypatch.setattr(module, "app", SimpleNamespace(callback=register_callback))
    monkeypatch.setattr(module, "c", Cache())
    monkeypatch.setattr(
        module, "run_handler", SimpleNamespace(
            get_working_directory=lambda: Path.cwd(), get_selected_run_paths=lambda: []
        )
    )
    layout = object.__new__(module.GeneralLayout)
    return module, layout, callbacks


def _database(path, studies):
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE studies (study_name TEXT)")
        connection.executemany("INSERT INTO studies VALUES (?)", [(name,) for name in studies])
    return path


def test_database_and_studies_are_restored_after_reload(general_callbacks, monkeypatch, tmp_path):
    module, layout, callbacks = general_callbacks
    database = _database(tmp_path / "optuna.db", ["first", "second"])
    layout._callback_discover_optuna_studies()
    discover = callbacks[0]
    discover(database.name, str(tmp_path))

    # Initial discovery with an empty input must not erase the remembered database.
    discover("", str(tmp_path))
    layout._callback_browse_optuna_database()
    monkeypatch.setattr(module, "ctx", SimpleNamespace(triggered_id=None))
    opened, _directory, _entries, restored, error = callbacks[1](None, None, None, None, [], "")
    assert opened is False
    assert restored == str(database)
    assert error == ""
    _message, _class, discovery = discover(restored, str(tmp_path))
    assert discovery["studies"] == ["first", "second"]


def test_database_restore_without_a_saved_path(general_callbacks, monkeypatch):
    module, layout, callbacks = general_callbacks
    layout._callback_browse_optuna_database()
    monkeypatch.setattr(module, "ctx", SimpleNamespace(triggered_id=None))
    assert callbacks[0](None, None, None, None, [], "") == (
        False,
        no_update,
        no_update,
        "",
        "",
    )


def test_selected_run_table_uses_real_metadata_and_preserves_remove_targets(
    general_callbacks, monkeypatch
):
    module, layout, callbacks = general_callbacks
    paths = ["/data/run-a", "/data/run-b", "/data/unavailable"]
    long_name = "xgboost_full_study_name_" * 8
    names = {paths[0]: long_name, paths[1]: "legacy run", paths[2]: "unavailable run"}
    selected = paths.copy()
    monkeypatch.setattr(
        module,
        "run_handler",
        SimpleNamespace(
            runs={
                paths[0]: SimpleNamespace(
                    get_meta=lambda: {
                        "optuna_sampler": "TPESampler",
                        "optuna_user_attrs": {
                            "experiment_label": "batch-42",
                            "model": "xgboost",
                            "dataset": 0,
                            "empty": "",
                            "unset": None,
                        },
                    },
                    history=[
                        SimpleNamespace(status=status)
                        for status in (
                            Status.SUCCESS,
                            Status.FAILED,
                            Status.SUCCESS,
                            Status.PRUNED,
                        )
                    ],
                    configspace={"x": None, "y": None, "z": None},
                ),
                paths[1]: SimpleNamespace(get_meta=lambda: {}, history=[], configspace={}),
            },
            get_run_name=lambda path: names[path],
            get_selected_run_paths=lambda: selected.copy(),
            remove_run=lambda path: selected.remove(path),
            update_groups=Mock(),
        ),
    )
    layout._callback_display_selected_runs()
    table, count = callbacks[0](paths, "experiment_label", ["experiment_label"])
    rows = table.children[1].children
    assert count == "3 runs"
    assert rows[0].children[0].children[0].children == long_name
    assert len(rows[0].children[0].children) == 1
    assert [header.children for header in table.children[0].children.children] == [
        "Run Name",
        "Run Abbrev.",
        "Successful Trials",
        "Hyperparameters",
        "Sampler",
        "Actions",
    ]
    badge = rows[0].children[1].children
    assert isinstance(badge, module.dbc.Badge)
    assert badge.children == "batch-42"
    assert badge.color == "success"
    assert badge.pill is True
    assert rows[1].children[1].children == "—"
    assert rows[2].children[1].children == "—"
    assert [cell.children for cell in rows[0].children[2:5]] == [2, 3, "TPESampler"]
    assert [cell.children for cell in rows[1].children[2:5]] == [0, 0, "Unknown"]
    assert [cell.children for cell in rows[2].children[2:5]] == ["—", "—", "—"]
    for index, row in enumerate(rows):
        button, store = row.children[5].children
        assert button.id == {"type": "general-dynamic-remove-run", "index": index}
        assert store.data == paths[index]

    for selection in (None, []):
        cleared, _ = callbacks[0](paths, "experiment_label", selection)
        assert all(row.children[1].children == "—" for row in cleared.children[1].children)

    composed, _ = callbacks[0](
        paths, "experiment_label", ["model", "missing", "empty", "unset", "dataset"]
    )
    assert composed.children[1].children[0].children[1].children.children == "xgboost_0"
    assert composed.children[1].children[1].children[1].children == "—"
    assert composed.children[1].children[2].children[1].children == "—"
    reordered, _ = callbacks[0](paths, None, ["dataset", "model", "experiment_label"])
    assert reordered.children[1].children[0].children[1].children.children == "0_xgboost_batch-42"

    layout._callback_manage_run()
    monkeypatch.setattr(module, "ctx", SimpleNamespace(
        triggered_id={"type": "general-dynamic-remove-run", "index": 1}
    ))
    result = callbacks[1]([None, 1, None], [], None, paths, 0, paths)
    assert result[1] == [paths[0], paths[2]]


@pytest.mark.parametrize("saved", [None, False, True])
def test_run_abbrev_name_checkbox_restores_and_updates_names(general_callbacks, monkeypatch, saved):
    module, layout, callbacks = general_callbacks
    attributes = ["model", "dataset"]
    module.c.set(module.RUN_ABBREV_ATTRIBUTES_CACHE_KEY, value=attributes)
    if saved is not None:
        module.c.set(module.RUN_ABBREV_AS_NAME_CACHE_KEY, value=saved)
    checkbox = next(
        component
        for child in layout()
        for component in _walk_components(child)
        if getattr(component, "id", None) == module.RUN_ABBREV_AS_NAME_ID
    )
    assert checkbox.value is bool(saved)
    meta = {
        "optuna_study_name": "original study",
        "optuna_user_attrs": {"model": "xgb", "dataset": "iris"},
    }
    run = SimpleNamespace(
        name="original study",
        prefix="Optuna",
        meta=meta,
        get_meta=lambda: meta.copy(),
        history=[],
        configspace={},
    )
    handler = object.__new__(RunHandler)
    handler.c = module.c
    handler._update_lock = RLock()
    handler.runs = {"/run": run}
    monkeypatch.setattr(module, "run_handler", handler)
    layout._callback_metadata_attribute(
        module.RUN_ABBREV_ATTRIBUTES_ID, module.RUN_ABBREV_ATTRIBUTES_CACHE_KEY, multi=True
    )
    layout._callback_run_abbrev_as_name()
    layout._callback_display_selected_runs()
    select_attributes, apply_names, display_runs = callbacks

    monkeypatch.setattr(module, "ctx", SimpleNamespace(triggered_id=None))
    _, attributes = select_attributes(["/run"], [])
    enabled = apply_names(not bool(saved), attributes, ["/run"])
    assert enabled is bool(saved)
    assert run.name == ("xgb_iris" if saved else "original study")

    monkeypatch.setattr(module, "ctx", SimpleNamespace(triggered_id=module.RUN_ABBREV_AS_NAME_ID))
    assert apply_names(True, attributes, ["/run"]) is True
    assert module.c.get(module.RUN_ABBREV_AS_NAME_CACHE_KEY) is True
    table, _ = display_runs(["/run"], None, attributes, True)
    assert table.children[1].children[0].children[0].children[0].children == "xgb_iris"

    monkeypatch.setattr(
        module, "ctx", SimpleNamespace(triggered_id=module.RUN_ABBREV_ATTRIBUTES_ID)
    )
    _, attributes = select_attributes(["/run"], ["dataset", "model"])
    assert apply_names(True, attributes, ["/run"]) is True
    assert run.name == "iris_xgb"
    _, attributes = select_attributes(["/run"], [])
    apply_names(True, attributes, ["/run"])
    assert run.name == "original study"
    table, _ = display_runs(["/run"], "model", attributes, True)
    assert table.children[1].children[0].children[1].children == "—"

    _, attributes = select_attributes(["/run"], ["model"])
    apply_names(True, attributes, ["/run"])
    assert run.name == "xgb"
    monkeypatch.setattr(module, "ctx", SimpleNamespace(triggered_id=module.RUN_ABBREV_AS_NAME_ID))
    assert apply_names(False, attributes, ["/run"]) is False
    assert run.name == "original study"
    assert module.c.get(module.RUN_ABBREV_AS_NAME_CACHE_KEY) is False


def test_run_abbrev_attributes_preserve_order_and_saved_selection(general_callbacks, monkeypatch):
    module, layout, callbacks = general_callbacks
    component_id = module.RUN_ABBREV_ATTRIBUTES_ID
    cache_key = module.RUN_ABBREV_ATTRIBUTES_CACHE_KEY
    monkeypatch.setattr(
        module,
        "run_handler",
        SimpleNamespace(
            get_working_directory=lambda: Path.cwd(),
            runs={
                "a": SimpleNamespace(
                    get_meta=lambda: {"optuna_user_attrs": {"model": "xgb", "dataset": "iris"}}
                )
            },
        ),
    )
    module.c.set(cache_key, value=["model", "dataset"])
    setting = next(
        component
        for child in layout()
        for component in _walk_components(child)
        if getattr(component, "id", None) == component_id
    )
    assert setting.multi is True
    assert setting.value == ["model", "dataset"]
    assert setting.options == [
        {"label": "model", "value": "model"},
        {"label": "dataset", "value": "dataset"},
    ]
    layout._callback_metadata_attribute(component_id, cache_key, multi=True)
    monkeypatch.setattr(module, "ctx", SimpleNamespace(triggered_id=None))
    options, selected = callbacks[0]([], [])
    assert [option["value"] for option in options] == ["dataset", "model"]
    assert selected == ["model", "dataset"]
    module.run_handler.runs.clear()
    assert callbacks[0]([], [])[1] == ["model", "dataset"]
    monkeypatch.setattr(module, "ctx", SimpleNamespace(triggered_id=component_id))
    assert callbacks[0]([], ["dataset", "model"])[1] == ["dataset", "model"]
    assert module.c.get(cache_key) == ["dataset", "model"]
    assert callbacks[0]([], None) == ([], [])
    assert module.c.get(cache_key) == []


def test_sampler_attribute_setting_lists_keys_and_restores_selection(
    general_callbacks, monkeypatch
):
    module, layout, callbacks = general_callbacks
    assert module.OPTUNA_METADATA_FIELDS == (
        ("Sampler", module.SAMPLER_ATTRIBUTE_ID, module.OPTUNA_SAMPLER_ATTRIBUTE_CACHE_KEY),
        ("Model Seed", module.MODEL_SEED_ATTRIBUTE_ID, module.MODEL_SEED_ATTRIBUTE_CACHE_KEY),
        ("Data Seed", module.DATA_SEED_ATTRIBUTE_ID, module.DATA_SEED_ATTRIBUTE_CACHE_KEY),
    )
    _label, component_id, cache_key = module.OPTUNA_METADATA_FIELDS[0]
    run = SimpleNamespace(
        get_meta=lambda: {"optuna_user_attrs": {"sampler": "tpe", "cohort": "B"}},
        history=[SimpleNamespace(additional={"user_attrs": {"sampler": "random"}})],
    )
    mapping = Mock(side_effect=lambda value: module.c.set(cache_key, value=value))
    monkeypatch.setattr(
        module,
        "run_handler",
        SimpleNamespace(
            get_working_directory=lambda: Path.cwd(),
            runs={"a": run},
            set_optuna_sampler_attribute=mapping,
        ),
    )
    module.c.set(cache_key, value="trial:sampler")
    setting = next(
        component
        for child in layout()
        for component in _walk_components(child)
        if getattr(component, "id", None) == component_id
    )
    assert setting.value == "trial:sampler"
    assert setting.options == [{"label": "Trial: sampler", "value": "trial:sampler"}]
    assert setting.clearable is True
    layout._callback_metadata_attribute(component_id, cache_key)
    monkeypatch.setattr(module, "ctx", SimpleNamespace(triggered_id=None))
    assert callbacks[0]([], None) == (
        [
            {"label": "Study: cohort", "value": "study:cohort"},
            {"label": "Study: sampler", "value": "study:sampler"},
            {"label": "Trial: sampler", "value": "trial:sampler"},
        ],
        "trial:sampler",
    )
    module.run_handler.runs.clear()
    assert callbacks[0]([], None) == (
        [{"label": "Trial: sampler", "value": "trial:sampler"}],
        "trial:sampler",
    )
    monkeypatch.setattr(module, "ctx", SimpleNamespace(triggered_id=component_id))
    assert callbacks[0]([], None) == ([], None)
    assert module.c.get(cache_key) is None
    callbacks[0]([], "study:sampler")
    assert module.c.get(cache_key) == "study:sampler"
    assert [call.args for call in mapping.call_args_list] == [(None,), ("study:sampler",)]


@pytest.mark.parametrize("field", [1, 2])
def test_seed_metadata_uses_existing_scoped_mapping_and_persistence(
    general_callbacks, monkeypatch, field
):
    module, layout, callbacks = general_callbacks
    _, component_id, cache_key = module.OPTUNA_METADATA_FIELDS[field]
    monkeypatch.setattr(
        module,
        "run_handler",
        SimpleNamespace(
            get_working_directory=lambda: Path.cwd(),
            runs={
                "a": SimpleNamespace(
                    get_meta=lambda: {"optuna_user_attrs": {"seed": 1}},
                    history=[SimpleNamespace(additional={"user_attrs": {"custom_seed": 2}})],
                )
            },
        ),
    )
    module.c.set(cache_key, value="trial:custom_seed")
    setting = next(
        component
        for child in layout()
        for component in _walk_components(child)
        if getattr(component, "id", None) == component_id
    )
    assert setting.value == "trial:custom_seed" and setting.clearable
    assert setting.options == [{"label": "Trial: custom_seed", "value": "trial:custom_seed"}]
    layout._callback_metadata_attribute(component_id, cache_key)
    monkeypatch.setattr(module, "ctx", SimpleNamespace(triggered_id=None))
    options, value = callbacks[0]([], None)
    assert value == "trial:custom_seed"
    assert {option["value"] for option in options} == {"study:seed", "trial:custom_seed"}
    monkeypatch.setattr(module, "ctx", SimpleNamespace(triggered_id=component_id))
    callbacks[0]([], "study:seed")
    assert module.c.get(cache_key) == "study:seed"
    callbacks[0]([], None)
    assert module.c.get(cache_key) is None


@pytest.mark.parametrize("paths, count", [([], "0 runs"), (None, "0 runs"), (["/run"], "1 run")])
def test_selected_run_table_empty_state_and_count(general_callbacks, monkeypatch, paths, count):
    module, layout, callbacks = general_callbacks
    monkeypatch.setattr(
        module, "run_handler", SimpleNamespace(runs={}, get_run_name=lambda _path: "Run")
    )
    layout._callback_display_selected_runs()
    table, label = callbacks[0](paths)
    assert label == count
    if not paths:
        empty_cell = table.children[1].children[0].children
        assert empty_cell.children == "No runs selected."
        assert empty_cell.colSpan == 6


def test_database_change_discovers_the_new_studies(
    general_callbacks, tmp_path
):
    _module, layout, callbacks = general_callbacks
    layout._callback_discover_optuna_studies()
    discover = callbacks[0]
    first = _database(tmp_path / "first.db", ["shared", "first-only"])
    second = _database(tmp_path / "second.sqlite3", ["shared"])

    assert discover(str(first), str(tmp_path))[2]["studies"] == ["first-only", "shared"]
    assert discover(str(second), str(tmp_path))[2]["studies"] == ["shared"]
    assert discover(first.name, str(tmp_path))[2]["database"] == str(first)


@pytest.mark.parametrize(
    "kind, expected",
    [
        ("missing", "does not exist"),
        ("directory", "not a file"),
        ("invalid", "not a database"),
        ("no-schema", "no such table"),
        ("empty", "No Optuna studies"),
        ("unreadable", "not readable"),
        ("uri", "not a storage URI"),
    ],
)
def test_database_errors_are_shown_next_to_the_selector(
    general_callbacks, monkeypatch, tmp_path, kind, expected
):
    _module, layout, callbacks = general_callbacks
    layout._callback_discover_optuna_studies()
    database = tmp_path / "test.db"
    if kind == "directory":
        database.mkdir()
    elif kind == "invalid":
        database.write_text("invalid SQLite contents")
    elif kind == "no-schema":
        database.touch()
    elif kind == "empty":
        _database(database, [])
    elif kind == "unreadable":
        database.touch()
        monkeypatch.setattr("deepcave.utils.optuna.os.access", lambda *_args: False)
    elif kind == "uri":
        database = f"sqlite:///{database}"

    message, class_name, discovery = callbacks[0](str(database), str(tmp_path))
    assert expected in message
    assert "text-danger" in class_name or "text-warning" in class_name
    assert discovery["error"] == message


def test_empty_database_input_clears_discovery_without_an_initial_error(
    general_callbacks, tmp_path
):
    _module, layout, callbacks = general_callbacks
    layout._callback_discover_optuna_studies()
    result = callbacks[0]("", str(tmp_path))
    assert result == ("", "d-none", None)


def test_browser_navigates_and_selects_sqlite_without_changing_the_working_directory(
    general_callbacks, monkeypatch, tmp_path
):
    module, layout, callbacks = general_callbacks
    handler = Mock(get_working_directory=Mock(return_value=tmp_path))
    monkeypatch.setattr(module, "run_handler", handler)
    folder = tmp_path / "data"
    folder.mkdir()
    for name in ("a.db", "b.sqlite", "c.sqlite3", "upper.DB", "skip.txt", "a.db-wal"):
        (tmp_path / name).touch()
    database = _database(folder / "studies.sqlite3", ["a", "b"])
    layout._callback_browse_optuna_database()
    browse = callbacks[0]

    monkeypatch.setattr(module, "ctx", SimpleNamespace(triggered_id="general-optuna-browse-button"))
    opened, directory, entries, value, error = browse(1, None, None, None, [], "")
    assert opened is True
    assert directory == str(tmp_path)
    assert [entry.children[1] for entry in entries] == [
        "data",
        "a.db",
        "b.sqlite",
        "c.sqlite3",
        "upper.DB",
    ]
    assert value is no_update
    assert error == ""

    monkeypatch.setattr(module, "ctx", SimpleNamespace(triggered_id=entries[0].id))
    navigated = browse(1, None, None, directory, [1, 0, 0, 0, 0], "")
    assert navigated[1] == str(folder)
    file_entry = navigated[2][0]
    assert file_entry.children[1] == database.name

    monkeypatch.setattr(
        module, "ctx", SimpleNamespace(triggered_id="general-optuna-browser-parent")
    )
    assert browse(1, 1, None, str(folder), [0], "")[1] == str(tmp_path)

    monkeypatch.setattr(module, "ctx", SimpleNamespace(triggered_id=file_entry.id))
    selected = browse(1, 1, None, str(folder), [1], "")
    assert selected[0] is False
    assert selected[3] == str(database)
    assert selected[4] == ""

    monkeypatch.setattr(module, "ctx", SimpleNamespace(triggered_id="general-optuna-browse-button"))
    assert browse(2, 1, None, str(tmp_path), [], str(database))[1] == str(folder)
    handler.set_working_directory.assert_not_called()
    handler.remove_run.assert_not_called()


@pytest.mark.parametrize("action", ["manual", "cancel", "wildcard", "unreadable"])
def test_browser_handles_manual_navigation_cancellation_and_permissions(
    general_callbacks, monkeypatch, tmp_path, action
):
    module, layout, callbacks = general_callbacks
    monkeypatch.setattr(
        module, "run_handler", SimpleNamespace(get_working_directory=lambda: tmp_path)
    )
    layout._callback_browse_optuna_database()
    browse = callbacks[0]
    if action == "manual":
        trigger = "general-optuna-browser-directory"
    elif action == "cancel":
        trigger = "general-optuna-browser-close"
    elif action == "wildcard":
        trigger = {"type": "general-optuna-browser-entry", "path": str(tmp_path)}
    else:
        trigger = "general-optuna-browser-directory"

        def deny_listing(_path):
            raise PermissionError("Directory is not accessible")

        monkeypatch.setattr(Path, "iterdir", deny_listing)
    monkeypatch.setattr(module, "ctx", SimpleNamespace(triggered_id=trigger))
    if action == "wildcard":
        with pytest.raises(PreventUpdate):
            browse(1, None, None, str(tmp_path), [0], "keep.db")
        return
    result = browse(1, None, None, str(tmp_path), [], "keep.db")
    assert result[3] is no_update
    if action == "cancel":
        assert result[0] is False
    elif action == "unreadable":
        assert result[0] is True
        assert result[2] == []
        assert "not accessible" in result[4]
    else:
        assert result[1] == str(tmp_path)


def test_loading_multiple_studies_preserves_existing_runs_and_database_selection(
    general_callbacks, monkeypatch, tmp_path
):
    module, layout, callbacks = general_callbacks
    layout._callback_manage_run()
    load = callbacks[0]
    database_dir = tmp_path / "data"
    database_dir.mkdir()
    database = _database(database_dir / "studies.db", ["first", "second"])
    selected_runs = ["/existing-run"]
    groups = {"existing-group": ["/existing-run"]}

    def add_run(path):
        selected_runs.append(path)
        return True

    handler = SimpleNamespace(
        get_working_directory=lambda: tmp_path,
        get_selected_run_paths=lambda: selected_runs.copy(),
        add_run=add_run,
        update_groups=Mock(),
        groups=groups,
    )
    monkeypatch.setattr(module, "run_handler", handler)
    monkeypatch.setattr(module, "c", SimpleNamespace(set=Mock()))
    monkeypatch.setattr(module, "notification", SimpleNamespace(update=Mock()))
    monkeypatch.setattr(
        module,
        "queue",
        SimpleNamespace(
            has_active_jobs_for_run=lambda _run_id: False, delete_inactive_jobs_for_run=Mock()
        ),
    )
    snapshot = Mock(
        return_value=SimpleNamespace(refreshed=False, imported_trials=1, skipped_trials=0)
    )
    monkeypatch.setattr(module, "create_optuna_snapshot", snapshot)

    monkeypatch.setattr(module, "ctx", SimpleNamespace(
        triggered_id="all-runs-table", triggered_prop_ids={"all-runs-table.selected_rows": "all-runs-table"}
    ))
    from deepcave.utils.optuna import get_optuna_snapshot_path

    rows = [
        {"id": str(get_optuna_snapshot_path(database, name, tmp_path)),
         "database": str(database), "study_name": name, "run": name}
        for name in ["first", "second"]
    ]
    first = load([], [0], rows, [], 0, selected_runs.copy())
    second = load([], [0, 1], rows, [], first[2], selected_runs.copy())
    assert second[1] == [
        "/existing-run",
        rows[0]["id"],
        rows[1]["id"],
    ]
    assert second[2] == 2
    assert groups == {"existing-group": ["/existing-run"]}
    assert [call.args for call in snapshot.call_args_list] == [
        (database, "first", tmp_path),
        (database, "second", tmp_path),
    ]


def test_overview_refresh_restores_checkboxes_without_selecting_or_removing_studies(
    general_callbacks, monkeypatch
):
    module, layout, callbacks = general_callbacks
    handler = SimpleNamespace(
        get_selected_run_paths=lambda: ["/selected", "/other-database"],
        add_run=Mock(), remove_run=Mock(),
    )
    monkeypatch.setattr(module, "run_handler", handler)
    monkeypatch.setattr(module, "ctx", SimpleNamespace(
        triggered_id="all-runs-table", triggered_prop_ids={"all-runs-table.data": "all-runs-table"}
    ))
    layout._callback_manage_run()
    result = callbacks[0]([], [], [{"id": "/new"}, {"id": "/selected"}], [], 0, [])
    assert result[1] == ["/selected", "/other-database"]
    assert result[3] == [1]
    handler.add_run.assert_not_called()
    handler.remove_run.assert_not_called()


def test_unchecking_a_study_preserves_selections_outside_the_overview(general_callbacks, monkeypatch):
    module, layout, callbacks = general_callbacks
    paths = ["/first", "/second", "/other-database"]
    handler = SimpleNamespace(
        get_selected_run_paths=lambda: paths.copy(),
        remove_run=lambda path: paths.remove(path), update_groups=Mock(),
    )
    monkeypatch.setattr(module, "run_handler", handler)
    monkeypatch.setattr(module, "ctx", SimpleNamespace(
        triggered_id="all-runs-table", triggered_prop_ids={"all-runs-table.selected_rows": "all-runs-table"}
    ))
    layout._callback_manage_run()
    result = callbacks[0](
        [], [1], [{"id": "/first"}, {"id": "/second"}], [], 0, paths.copy()
    )
    assert result[1] == ["/second", "/other-database"]
    assert result[2] == 1


def test_group_filter_selection_uses_displayed_rows_and_retains_hidden_studies(
    general_callbacks, monkeypatch
):
    from deepcave.plugins.summary.all_runs_overview import group_filter_rows

    module, layout, callbacks = general_callbacks
    paths = ["/hidden"]
    add_run = Mock(side_effect=lambda path: paths.append(path) or True)
    handler = SimpleNamespace(
        get_selected_run_paths=lambda: paths.copy(),
        add_run=add_run,
        remove_run=Mock(),
        update_groups=Mock(),
    )
    monkeypatch.setattr(module, "run_handler", handler)
    monkeypatch.setattr(
        module,
        "ctx",
        SimpleNamespace(
            triggered_id="all-runs-table",
            triggered_prop_ids={"all-runs-table.selected_rows": "all-runs-table"},
        ),
    )
    layout._callback_manage_run()
    data = {
        "columns": [{"id": "successful", "type": "numeric"}],
        "rows": [
            {"id": "/hidden", "family": "a", "successful": 1},
            {"id": "/winner", "family": "a", "successful": 2},
            {"id": "/other", "family": "b", "successful": 3},
        ],
    }
    visible = group_filter_rows(data, True, ["family"], "successful", "max")
    result = callbacks[0]([], [0], visible, [], 0, paths.copy())
    assert result[1] == ["/hidden", "/winner"]
    add_run.assert_called_once_with("/winner")
    monkeypatch.setattr(
        module,
        "ctx",
        SimpleNamespace(
            triggered_id="all-runs-table",
            triggered_prop_ids={"all-runs-table.data": "all-runs-table"},
        ),
    )
    restored = callbacks[0]([], [0], data["rows"], [], 1, paths.copy())
    assert restored[3] == [0, 1]
    handler.remove_run.assert_not_called()


def test_lineage_predecessor_copies_share_one_run_selection(general_callbacks, monkeypatch):
    module, layout, callbacks = general_callbacks
    paths = []
    add_run = Mock(side_effect=lambda path: paths.append(path) or True)
    remove_run = Mock(side_effect=paths.remove)
    monkeypatch.setattr(
        module,
        "run_handler",
        SimpleNamespace(
            get_selected_run_paths=paths.copy,
            add_run=add_run,
            remove_run=remove_run,
            update_groups=Mock(),
        ),
    )
    monkeypatch.setattr(
        module,
        "ctx",
        SimpleNamespace(
            triggered_id="all-runs-table",
            triggered_prop_ids={"all-runs-table.selected_rows": "all-runs-table"},
        ),
    )
    layout._callback_manage_run()
    rows = [
        {"id": "left-parent", "run_id": "/parent"},
        {"id": "right-parent", "run_id": "/parent"},
    ]
    selected = callbacks[0]([], [0], rows, [], 0, [])
    assert selected[1] == ["/parent"]
    assert selected[3] == [0, 1]
    add_run.assert_called_once_with("/parent")

    deselected = callbacks[0]([], [1], rows, [], 1, ["/parent"])
    assert deselected[1] == []
    assert deselected[3] == []
    remove_run.assert_called_once_with("/parent")


@pytest.mark.parametrize("busy", [False, True])
def test_failed_study_import_does_not_leave_its_checkbox_selected(
    general_callbacks, monkeypatch, tmp_path, busy
):
    module, layout, callbacks = general_callbacks
    database = _database(tmp_path / "study.db", ["study"])
    handler = SimpleNamespace(
        get_selected_run_paths=lambda: [], get_working_directory=lambda: tmp_path, add_run=Mock()
    )
    monkeypatch.setattr(module, "run_handler", handler)
    monkeypatch.setattr(
        module,
        "ctx",
        SimpleNamespace(
            triggered_id="all-runs-table",
            triggered_prop_ids={"all-runs-table.selected_rows": "all-runs-table"},
        ),
    )
    monkeypatch.setattr(module, "queue", SimpleNamespace(has_active_jobs_for_run=lambda _: busy))
    monkeypatch.setattr(module, "notification", SimpleNamespace(update=Mock()))
    snapshot = Mock(side_effect=ValueError("No completed trials"))
    monkeypatch.setattr(module, "create_optuna_snapshot", snapshot)
    layout.logger = Mock()
    layout._callback_manage_run()
    result = callbacks[0](
        [], [0], [{"id": "/study", "database": str(database), "study_name": "study"}],
        [], 0, [],
    )
    assert result[3] == []
    handler.add_run.assert_not_called()
    assert snapshot.call_count == (0 if busy else 1)
    assert module.notification.update.call_count == 1
