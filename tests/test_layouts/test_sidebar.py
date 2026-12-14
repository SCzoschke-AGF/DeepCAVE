import importlib
from types import SimpleNamespace

from dash import dcc, no_update

import lighthouse
from lighthouse.runs.objective import Objective
from lighthouse.utils.cache import Cache
from lighthouse.utils.sampling import SAMPLING_METHODS_CACHE_KEY, method_token


def test_configurations_plugin_is_not_exposed_in_ui():
    plugin_ids = [
        plugin.id for plugins in lighthouse.config.PLUGINS.values() for plugin in plugins
    ]

    assert "configurations" not in plugin_ids


def test_budget_analysis_is_not_exposed_in_ui():
    assert "Budget Analysis" not in lighthouse.config.PLUGINS
    plugin_ids = [
        plugin.id for plugins in lighthouse.config.PLUGINS.values() for plugin in plugins
    ]
    assert "budget_correlation" not in plugin_ids


def test_multi_metrics_comparison_replaces_pareto_front_in_ui():
    plugin_ids = [
        plugin.id for plugins in lighthouse.config.PLUGINS.values() for plugin in plugins
    ]

    assert "multi_metrics_comparison" in plugin_ids
    assert "pareto_front" not in plugin_ids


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


def test_global_run_selector_survives_page_navigation(monkeypatch):
    # Sidebar imports these runtime-only globals. They are deliberately absent in API/test mode.
    monkeypatch.setattr(lighthouse, "app", SimpleNamespace(), raising=False)
    monkeypatch.setattr(lighthouse, "queue", SimpleNamespace(), raising=False)
    sidebar_module = importlib.import_module("lighthouse.layouts.sidebar")
    sidebar_class = sidebar_module.SidebarLayout
    monkeypatch.setattr(
        sidebar_class,
        "_get_global_run_state",
        staticmethod(lambda: ([{"label": "Run B", "value": "run-b"}], "run-b")),
    )
    monkeypatch.setattr(
        sidebar_class,
        "_get_global_objective_options",
        staticmethod(
            lambda _run_id: [
                {"label": "Accuracy", "value": "objective:0"},
                {"label": "latency", "value": "user_attr:latency"},
            ]
        ),
    )

    monkeypatch.setattr(sidebar_class, "register_callbacks", lambda self: None)
    sidebar = sidebar_class(lighthouse.config.PLUGINS)
    components = list(_walk_components(sidebar.global_controls()))
    sidebar_components = list(_walk_components(sidebar()))
    selector = next(
        component
        for component in components
        if getattr(component, "id", None) == "global-run-selector"
    )
    assert selector.value == "run-b"
    assert selector.persistence is True
    assert selector.persistence_type == "local"
    load_links = [
        component
        for component in sidebar_components
        if getattr(component, "id", None)
        == {"type": "navigation-link", "plugin": "all_runs_overview"}
    ]
    assert len(load_links) == 1
    assert load_links[0].children[1] == "Load Runs"
    assert load_links[0].href == "/plugins/all_runs_overview"
    assert not any(
        getattr(component, "id", None)
        in ("global-run-selector", "global-trial-filters", "global-main-objective-selector")
        for component in sidebar_components
    )
    assert not any(
        getattr(component, "id", None) == "general-navigation-link"
        for component in sidebar_components
    )
    objective_selector = next(
        component
        for component in components
        if getattr(component, "id", None) == "global-main-objective-selector"
    )
    direction = next(
        component
        for component in components
        if getattr(component, "id", None) == "global-objective-direction"
    )

    assert objective_selector.value == "objective:0"
    assert objective_selector.persistence is True
    assert objective_selector.persistence_type == "local"
    assert direction.persistence is True
    assert direction.persistence_type == "local"


def test_global_objective_controls_are_available_without_a_runtime(monkeypatch):
    monkeypatch.setattr(lighthouse, "app", SimpleNamespace(), raising=False)
    monkeypatch.setattr(lighthouse, "queue", SimpleNamespace(), raising=False)
    sidebar_class = importlib.import_module("lighthouse.layouts.sidebar").SidebarLayout
    monkeypatch.setattr(
        sidebar_class,
        "_get_global_run_state",
        staticmethod(lambda: ([{"label": "Run B", "value": "run-b"}], "run-b")),
    )

    monkeypatch.setattr(sidebar_class, "register_callbacks", lambda self: None)
    sidebar = sidebar_class(lighthouse.config.PLUGINS)
    components = list(_walk_components(sidebar.global_controls()))

    assert any(
        getattr(component, "id", None) == "global-main-objective-selector"
        for component in components
    )


def test_main_objective_uses_study_metric_for_legacy_optuna_run(monkeypatch):
    monkeypatch.setattr(lighthouse, "app", SimpleNamespace(), raising=False)
    monkeypatch.setattr(lighthouse, "queue", SimpleNamespace(), raising=False)
    sidebar = importlib.import_module("lighthouse.layouts.sidebar").SidebarLayout
    names = ["Objective0", "accuracy", "Time"]
    meta = {
        "user_attr_objectives": {"accuracy": 1},
        "optuna_user_attrs": {"objective_metric": "cv_average_precision_mean"},
    }
    run = SimpleNamespace(
        prefix="Optuna",
        meta=meta,
        get_meta=lambda: meta,
        get_objective_names=lambda: names,
        get_objectives=lambda: [Objective(name) for name in names],
    )
    monkeypatch.setattr(lighthouse, "run_handler", SimpleNamespace(get_run=lambda _: run), raising=False)
    monkeypatch.setattr(lighthouse, "c", Cache(), raising=False)

    assert sidebar._get_global_objective_options("old-run") == [
        {"label": "cv_average_precision_mean", "value": "objective:0"},
        {"label": "accuracy", "value": "user_attr:accuracy"},
    ]
    names[0] = "Optuna metric name"
    assert sidebar._get_global_objective_options("old-run")[0]["label"] == "Optuna metric name"
    names[:] = ["Objective0", "accuracy", "Objective1", "Time"]
    assert sidebar._get_global_objective_options("old-run")[0]["label"] == "Objective0"


def test_main_objective_options_are_not_refreshed_by_the_periodic_timer(monkeypatch):
    callbacks = []

    class FakeApp:
        @staticmethod
        def callback(*dependencies, **_kwargs):
            def decorator(callback):
                callbacks.append((callback, dependencies))
                return callback

            return decorator

        @staticmethod
        def clientside_callback(*_args, **_kwargs):
            return None

    sidebar_module = importlib.import_module("lighthouse.layouts.sidebar")
    monkeypatch.setattr(sidebar_module, "app", FakeApp())

    sidebar = object.__new__(sidebar_module.SidebarLayout)
    sidebar.register_callbacks()

    _, dependencies = next(
        entry for entry in callbacks if entry[0].__name__ == "refresh_global_main_objective"
    )

    def flatten(items):
        for item in items:
            if isinstance(item, (list, tuple)):
                yield from flatten(item)
            else:
                yield item

    inputs = [
        dependency
        for dependency in flatten(dependencies)
        if dependency.__class__.__name__ == "Input"
    ]
    assert [(item.component_id, item.component_property) for item in inputs] == [
        ("global-run-selector", "value"),
        ("global-objective-labels", "data"),
    ]


def test_sampling_filter_restores_selection_uses_mapping_and_triggers_analysis_refresh(monkeypatch):
    callbacks = {}

    class FakeApp:
        @staticmethod
        def callback(*_args, **_kwargs):
            def register(function):
                callbacks[function.__name__] = function
                return function

            return register

        @staticmethod
        def clientside_callback(*_args, **_kwargs):
            pass

    module = importlib.import_module("lighthouse.layouts.sidebar")
    monkeypatch.setattr(module, "app", FakeApp())
    cache = Cache(defaults={"optuna_sampler_attribute": "trial:sampling_method"})
    random, bo = method_token("random"), method_token("bo")
    options = [{"label": "random", "value": random}, {"label": "bo", "value": bo}]
    cache.set(SAMPLING_METHODS_CACHE_KEY, value=[random])
    handler = SimpleNamespace(
        get_sampling_method_options=lambda: options,
        set_sampling_methods=lambda methods: cache.set(
            SAMPLING_METHODS_CACHE_KEY, value=methods or []
        ),
        set_active_run_id=lambda run_id: None,
    )
    monkeypatch.setattr(lighthouse, "c", cache, raising=False)
    monkeypatch.setattr(lighthouse, "run_handler", handler, raising=False)
    sidebar = object.__new__(module.SidebarLayout)
    sidebar.register_callbacks()
    monkeypatch.setattr(module, "ctx", SimpleNamespace(triggered_id="global-update"))
    result = callbacks["sampling_methods"](0, "trial:sampling_method", [], [], None)
    assert result[0] == options and result[1] == [random] and not result[2]
    assert result[3] == {"attribute": "trial:sampling_method", "methods": [random]}
    assert (
        callbacks["sampling_methods"](1, "trial:sampling_method", [random], options, result[3])
        == (no_update,) * 5
    )
    monkeypatch.setattr(module, "ctx", SimpleNamespace(triggered_id="global-sampling-methods"))
    chosen = callbacks["sampling_methods"](1, "trial:sampling_method", [bo], options, result[3])
    assert cache.get(SAMPLING_METHODS_CACHE_KEY) == [bo]
    assert callbacks["select_global_run"]("study", chosen[3], 4) == 5
    cleared = callbacks["sampling_methods"](1, "trial:sampling_method", [], options, chosen[3])
    assert cleared[3]["methods"] == []


def test_sampling_filter_layout_is_available_without_a_mapping(monkeypatch):
    monkeypatch.setattr(lighthouse, "app", SimpleNamespace(), raising=False)
    monkeypatch.setattr(lighthouse, "queue", SimpleNamespace(), raising=False)
    module = importlib.import_module("lighthouse.layouts.sidebar")
    monkeypatch.setattr(module.SidebarLayout, "register_callbacks", lambda self: None)
    monkeypatch.setattr(
        module.SidebarLayout, "_get_global_run_state", staticmethod(lambda: ([], None))
    )
    monkeypatch.setattr(
        module.SidebarLayout, "_get_global_objective_options", staticmethod(lambda run_id: [])
    )
    components = list(_walk_components(module.SidebarLayout({}).global_controls()))
    filters = next(c for c in components if getattr(c, "id", None) == "global-trial-filters")
    assert filters.open is False
    assert filters.children[0].children[-1] == "Filters"
    dropdown = next(c for c in components if getattr(c, "id", None) == "global-sampling-methods")
    assert dropdown in list(_walk_components(filters))
    assert dropdown.multi and dropdown.disabled and dropdown.placeholder == "All methods"
