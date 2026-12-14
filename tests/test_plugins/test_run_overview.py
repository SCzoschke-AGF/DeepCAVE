from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from ConfigSpace import ConfigurationSpace
from dash import dcc

import lighthouse
from lighthouse.config import Config
from lighthouse.plugins import cost_efficiency
from lighthouse.plugins.objective import cost_over_time, performance_cost
from lighthouse.plugins.summary import run_overview
from lighthouse.runs.converters.optuna import OptunaRun
from lighthouse.runs.objective import Objective
from lighthouse.runs.status import Status


@pytest.fixture
def run(monkeypatch):
    for module in (run_overview, cost_over_time, performance_cost):
        monkeypatch.setattr(module, "save_image", lambda *_: None)
    monkeypatch.setattr(performance_cost.Configurations, "get_link", lambda *_: "/config")
    study = OptunaRun(
        "overview",
        configspace=ConfigurationSpace(space={"x": (0.0, 1.0)}),
        objectives=[Objective("score", optimize="upper"), Objective("loss")],
    )
    study.path = Path("/tmp/overview")
    for index, (score, budget, status) in enumerate(
        [
            (1, 1, Status.SUCCESS),
            (4, 2, Status.SUCCESS),
            (3, 2, Status.SUCCESS),
            (2, 2, Status.FAILED),
        ]
    ):
        study.add(
            config={"x": index / 4},
            costs=[score, 5 - score],
            start_time=0,
            end_time=index + 10,
            budget=budget,
            seed=0,
            status=status,
        )
    return study


def test_summary_registration_and_single_run_controls(run):
    plugins = Config().PLUGINS
    assert [plugin.name for plugin in plugins["Summary"]] == [
        "Load Runs", "Run Metadata", "Run Overview"
    ]
    plugin = plugins["Summary"][2]
    assert plugin.activate_run_selection and not plugin.allow_additional_runs
    plugin.check_runs_compatibility([run])
    inputs = plugin.load_inputs()
    assert inputs["budget_id"]["value"] == 1
    registered = {}

    def register(name, *_args, **kwargs):
        registered[name] = kwargs
        return name

    layout = plugin.get_input_layout(register)
    assert list(registered) == ["budget_id", "deactivate_tooltips"]
    percent_group, switch = layout[0].children[3].children
    assert percent_group.children[1].value == 5
    assert switch.label == "Hide tooltips"
    assert registered["deactivate_tooltips"]["filter"] is True
    assert plugin.get_filter_layout(
        lambda name, *args: register(name, *args, filter=True)
    ) == []
    assert list(registered) == ["budget_id", "deactivate_tooltips", "importance_view"]
    assert registered["importance_view"]["filter"] is True
    assert inputs["importance_view"]["value"] == "objective"
    assert [option["value"] for option in inputs["importance_view"]["options"]] == [
        "objective", "cost", "comparison"
    ]
    assert "elite_fraction" not in inputs
    assert "xaxis" not in inputs


def test_highlight_mode_uses_tabs():
    layout = run_overview.RunOverview.get_input_layout(lambda name, *_, **__: name)
    selector = layout[0].children[2]
    assert isinstance(selector, dcc.Tabs)
    assert selector.id == run_overview.HIGHLIGHT_ID
    assert [(tab.label, tab.value) for tab in selector.children] == [
        ("None", "none"),
        ("Pareto front", "pareto"),
        ("Elite trials", "top"),
    ]
    assert selector.value == "pareto"
    assert selector.persistence and selector.persistence_type == "local"


@pytest.mark.parametrize(
    "plugin_class,uses_comparison",
    [(run_overview.RunOverview, False), (cost_over_time.CostOverTime, True)],
)
def test_callback_registration_only_requires_comparison_controls_on_comparison_page(
    monkeypatch, plugin_class, uses_comparison
):
    callbacks = {}

    def register_callback(*dependencies, **_kwargs):
        def decorator(callback):
            callbacks[callback.__name__] = dependencies
            return callback

        return decorator

    monkeypatch.setattr(lighthouse, "_api_mode", False)
    clientside_callback = Mock()
    monkeypatch.setattr(
        lighthouse,
        "app",
        SimpleNamespace(callback=register_callback, clientside_callback=clientside_callback),
        raising=False,
    )
    for name in ("c", "rc", "run_handler"):
        monkeypatch.setattr(lighthouse, name, SimpleNamespace(), raising=False)
    comparison_callbacks = Mock()
    monkeypatch.setattr(cost_over_time, "register_comparison_callbacks", comparison_callbacks)

    plugin = plugin_class()

    _outputs, inputs, _states = callbacks["plugin_output_update"]
    input_ids = [dependency.component_id for dependency in inputs]
    assert (cost_over_time.STATE_ID in input_ids) is uses_comparison
    if uses_comparison:
        comparison_callbacks.assert_called_once_with(plugin)
    else:
        comparison_callbacks.assert_not_called()
        assert run_overview.HIGHLIGHT_ID not in input_ids
        assert run_overview.TOP_PERCENT_ID in input_ids
        _, target, base, mode, percent = clientside_callback.call_args.args
        assert target.component_id == run_overview.GRAPH_ID
        assert base.component_id == plugin.get_internal_output_id("graph_base")
        assert mode.component_id == run_overview.HIGHLIGHT_ID
        assert percent.component_id == run_overview.TOP_PERCENT_ID
        (toolbar,) = plugin.get_input_layout(plugin.register_input)
        mode_control = toolbar.children[2]
        percent_control = toolbar.children[3].children[0].children[1]
        for control in (mode_control, percent_control):
            assert control.persistence is True
            assert control.persistence_type == "local"


def test_output_layout_keeps_full_figures_in_separate_graphs():
    registered = []
    layout = run_overview.RunOverview.get_output_layout(
        lambda name, *_: registered.append(name) or name
    )
    assert registered == ["objective_importance", "elite_band", "graph_base"]
    performance, lower_row, base = layout.children
    assert performance.children[0].children == "Performance vs. Computational Cost"
    assert isinstance(performance.children[1], dcc.Graph)
    assert performance.children[1].id == run_overview.GRAPH_ID
    assert isinstance(base, dcc.Store)
    assert base.id == "graph_base"
    importance, elite_band = (column.children for column in lower_row.children)
    assert importance.children[0].children == "Total Effect Importance"
    importance_graph, view_control = importance.children[1].children
    assert importance_graph.id == "objective_importance"
    assert importance_graph.style["height"] == "500px"
    assert elite_band.children[0].children == "Elite Band Over Trials"
    assert isinstance(elite_band.children[1], dcc.Graph)
    assert elite_band.children[1].id == "elite_band"
    label, selector = view_control.children
    assert label.children == "Importance"
    assert selector.id == "run_overview-importance_view-input"
    assert selector.className == "multi-metrics-segmented"
    assert selector.value == "objective"
    assert [option["value"] for option in selector.options] == ["objective", "cost", "comparison"]


@pytest.mark.parametrize("objective_id", [0, 1])
@pytest.mark.parametrize("duration", [11, 0, 0.01])
def test_overview_reuses_cost_samples_and_plots_trial_durations(
    run, monkeypatch, objective_id, duration
):
    run.history[1].start_time = run.history[1].end_time - duration
    samples = []

    def importance(_run, rows, **kwargs):
        assert kwargs["objective_id"] == objective_id
        samples.append((rows, kwargs.get("total_effect", False)))
        return {"objective": {"x": 0.75}, "cost": {"x": 0.25}, "errors": {}}

    monkeypatch.setattr(run_overview, "calculate_importances", importance)
    inputs = {"objective_id": objective_id, "budget_id": 1, "deactivate_tooltips": False}
    outputs = run_overview.RunOverview.process(run, inputs)
    (overview_rows, overview_total_effect), = samples
    assert overview_total_effect
    assert [row["history_id"] for row in overview_rows] == [1, 2]
    rendered = run_overview.RunOverview.load_outputs(run, inputs, outputs)
    figure = rendered["graph"]["figure"]
    assert figure.layout.height == 500
    scatter = next(
        trace for trace in figure.data if trace.type == "scatter" and trace.name == "Trials"
    )
    assert list(scatter.x) == pytest.approx([duration, 12])
    assert list(scatter.y) == ([4, 3] if objective_id == 0 else [1, 2])
    assert [list(row) for row in scatter.customdata] == [[0, 1], [0, 2]]
    assert scatter.hovertext is None
    assert scatter.hoverinfo == "none"
    histogram = next(trace for trace in figure.data if trace.type == "histogram")
    assert histogram.x is None
    assert list(histogram.y) == list(scatter.y)
    assert histogram.orientation == "h"
    assert "Trials: %{x}" in histogram.hovertemplate
    assert figure.layout.xaxis.domain == pytest.approx((0, 0.8))
    assert figure.layout.xaxis2.domain == pytest.approx((0.82, 1))
    assert figure.layout.yaxis.domain == figure.layout.yaxis2.domain
    assert figure.layout.yaxis2.matches == "y"
    assert figure.layout.yaxis2.title.text is None
    assert figure.layout.yaxis2.showticklabels is False
    assert figure.layout.xaxis2.showticklabels is False
    assert figure.layout.xaxis2.title.text == "Trials"
    assert figure.layout.xaxis2.type != "log"
    assert figure.layout.xaxis.title.text == "Trial duration [s]"
    assert figure.layout.yaxis.title.text == ("score" if objective_id == 0 else "loss")
    best_line, histogram_line = figure.layout.shapes
    assert best_line.xref == "x"
    assert best_line.x0 == pytest.approx(duration)
    assert best_line.x1 > max(scatter.x)
    assert histogram_line.xref == "paper"
    assert (histogram_line.x0, histogram_line.x1) == (figure.layout.xaxis.domain[1], 1)
    assert histogram_line.y0 == histogram_line.y1 == best_line.y0
    assert histogram_line.line == best_line.line
    assert best_line.yref == "y"
    assert best_line.y0 == best_line.y1 == (4 if objective_id == 0 else 1)
    assert best_line.line.dash == "dash"
    (best_label,) = figure.layout.annotations
    assert best_label.text == ("4" if objective_id == 0 else "1")
    assert best_label.xref == "paper"
    assert best_label.x == figure.layout.xaxis2.domain[0]
    assert best_label.yref == "y"
    assert best_label.y == best_line.y0
    assert best_label.yanchor == "bottom"
    assert best_label.showarrow is False
    assert figure.layout.xaxis.type == ("log" if duration == 0.01 else "linear")
    importance = rendered["objective_importance"]["figure"]
    (bars,) = importance.data
    assert list(bars.x) == [0.75]
    assert list(bars.y) == ["x"]
    assert importance.layout.xaxis.title.text == "Objective Total Effect Importance"
    assert importance.layout.annotations[0].text == "x"
    assert importance.layout.annotations[0].captureevents is True
    native = performance_cost.PerformanceCost.load_outputs(
        run, {**inputs, "deactivate_tooltips": True}, outputs["performance_cost"]
    )
    # Preserve the native trial and Pareto traces with hover disabled.
    assert [trace.to_plotly_json() for trace in figure.data[:2]] == [
        {**trace.to_plotly_json(), "xaxis": "x", "yaxis": "y"} for trace in native.data
    ]
    hidden = run_overview.RunOverview.load_outputs(run, {**inputs, "highlight_mode": "none"}, outputs)
    assert [trace.type for trace in hidden["graph"]["figure"].data] == ["scatter", "histogram"]
    assert [shape.to_plotly_json() for shape in hidden["graph"]["figure"].layout.shapes] == [
        shape.to_plotly_json() for shape in figure.layout.shapes
    ]


@pytest.mark.parametrize("objective_id", [0, 1])
@pytest.mark.parametrize("percent, count", [(5, 1), (50, 1), (100, 2)])
def test_top_percent_highlights_objective_elite_without_filtering(
    run, monkeypatch, objective_id, percent, count
):
    monkeypatch.setattr(
        run_overview, "calculate_importances",
        lambda *_, **_kwargs: {"objective": {"x": 0.75}, "cost": {"x": 0.25}, "errors": {}},
    )
    inputs = {"objective_id": objective_id, "budget_id": 1, "deactivate_tooltips": False}
    outputs = run_overview.RunOverview.process(run, inputs)
    baseline = run_overview.RunOverview.load_outputs(run, inputs, outputs)
    rendered = run_overview.RunOverview.load_outputs(
        run, {**inputs, "highlight_mode": "top", "top_percent": percent}, outputs
    )
    trials, elite, histogram = rendered["graph"]["figure"].data
    assert list(trials.x) == [11, 12]
    assert list(histogram.y) == list(trials.y)
    assert elite.name == f"Top {percent}%"
    assert elite.mode == "markers"
    assert len(elite.x) == count
    assert list(elite.customdata[0]) == [0, 1]
    assert elite.y[0] == (4 if objective_id == 0 else 1)
    assert elite.hovertext is None
    assert elite.hoverinfo == "none"
    figure = rendered["graph"]["figure"]
    if count == 1:
        # The threshold coincides with the best value; draw and label it only once.
        assert len(figure.layout.shapes) == len(figure.layout.annotations) == 1
    else:
        best_line, threshold_line = figure.layout.shapes
        assert threshold_line.y0 == threshold_line.y1 == (3 if objective_id == 0 else 2)
        assert (threshold_line.x0, threshold_line.x1, threshold_line.xref) == (0, 1, "paper")
        assert threshold_line.yref == "y"
        assert threshold_line.line.dash == "dash"
        assert threshold_line.line == best_line.line
        threshold_label = figure.layout.annotations[1]
        assert threshold_label.text == ("3" if objective_id == 0 else "2")
        assert threshold_label.x == figure.layout.xaxis2.domain[0]
        assert threshold_label.y == threshold_line.y0
        lower_label, upper_label = sorted(figure.layout.annotations[:2], key=lambda a: a.y)
        assert lower_label.yanchor == "top"
        assert lower_label.yshift == -6
        assert upper_label.yanchor == "bottom"
        assert upper_label.yshift == 6
        delta_label = figure.layout.annotations[2]
        assert delta_label.text == "Δ 1"
        assert delta_label.x == 1
        assert delta_label.xref == "paper"
        assert delta_label.xanchor == "right"
        assert delta_label.y == (3.5 if objective_id == 0 else 1.5)
        assert delta_label.yref == "y"
        assert delta_label.yanchor == "middle"
    assert rendered["objective_importance"]["figure"].to_json() == (
        baseline["objective_importance"]["figure"].to_json()
    )


@pytest.mark.parametrize(
    "highlight_mode, importance_view",
    [("pareto", "objective"), ("top", "cost"), ("none", "comparison")],
)
def test_tooltip_switch_controls_histogram_importance_and_elite_band(
    run, monkeypatch, highlight_mode, importance_view
):
    plugin = run_overview.RunOverview()
    plugin.check_runs_compatibility([run])
    assert plugin.load_inputs()["deactivate_tooltips"]["value"] is True
    (toolbar,) = plugin.get_input_layout(lambda name, *_args, **_kwargs: name)
    _, switch = toolbar.children[3].children
    assert switch.id == "deactivate_tooltips"
    assert switch.value is True
    monkeypatch.setattr(
        run_overview, "calculate_importances",
        lambda *_, **_kwargs: {"objective": {"x": 0.75}, "cost": {"x": 0.25}, "errors": {}},
    )
    inputs = {
        "objective_id": 0, "budget_id": 1, "highlight_mode": highlight_mode,
        "importance_view": importance_view,
    }
    outputs = run_overview.RunOverview.process(run, inputs)
    tooltip_builder = Mock()
    monkeypatch.setattr(performance_cost, "get_hovertext_from_config", tooltip_builder)
    disabled = run_overview.RunOverview.load_outputs(run, inputs, outputs)
    enabled = run_overview.RunOverview.load_outputs(
        run, {**inputs, "deactivate_tooltips": False}, outputs
    )
    tooltip_builder.assert_not_called()
    for rendered in (disabled, enabled):
        *scatter_traces, histogram = rendered["graph"]["figure"].data
        assert histogram.type == "histogram"
        assert "Trials: %{x}" in histogram.hovertemplate
        for trace in scatter_traces:
            assert trace.type == "scatter"
            assert trace.hovertext is None
            assert trace.hoverinfo == "none"
    for name in ("graph", "objective_importance", "elite_band"):
        assert disabled[name]["figure"].layout.hovermode is False
        assert enabled[name]["figure"].layout.hovermode is not False


def test_importance_views_reuse_computational_cost_figures(run, monkeypatch):
    calls = []

    def importance(_run, rows, **_kwargs):
        calls.append(rows)
        return {"objective": {"x": 0.75}, "cost": {"x": 0.25}, "errors": {}}

    monkeypatch.setattr(run_overview, "calculate_importances", importance)
    inputs = {
        "objective_id": 0, "budget_id": 1, "highlight_mode": "top",
        "deactivate_tooltips": False,
    }
    outputs = run_overview.RunOverview.process(run, inputs)
    cost, comparison = cost_efficiency.importance_figures(
        run,
        {
            "importances": outputs["importances"],
            "comparison": run_overview.importance_comparison({"x": 0.25}, {"x": 0.75}),
        },
        cost_label="Cost Total Effect Importance",
        objective_label="Objective Total Effect Importance",
    )
    objective = cost_efficiency.importance_bar_figure(
        run, {"x": 0.75}, "Objective Total Effect Importance"
    )
    for view, expected in (("objective", objective), ("cost", cost), ("comparison", comparison)):
        rendered = run_overview.RunOverview.load_outputs(
            run, {**inputs, "importance_view": view}, outputs
        )
        assert rendered["objective_importance"]["figure"].to_json() == expected.to_json()
    assert len(calls) == 1
    assert list(comparison.data[0].x) == [0.25]
    assert list(comparison.data[0].y) == [0.75]


@pytest.mark.parametrize(
    "objective_id, best, bounds",
    [(0, list(range(1, 21)), (20, 19)), (1, [1] * 20, (2, 1))],
)
def test_elite_band_follows_trial_completion_order_and_rounds_down(
    run, monkeypatch, objective_id, best, bounds
):
    monkeypatch.setattr(
        run_overview, "calculate_importances",
        lambda *_, **_kwargs: {"objective": {}, "cost": {}, "errors": {}},
    )
    study = OptunaRun("elite", configspace=run.configspace, objectives=run.get_objectives())
    study.path = Path("/tmp/elite")
    for score in range(20, 0, -1):
        study.add(
            config={"x": score / 20},
            costs=[score, score],
            start_time=0,
            end_time=score,
            status=Status.SUCCESS,
            budget=1,
            seed=0,
        )
    inputs = {"objective_id": objective_id, "budget_id": 0, "top_percent": 10}
    outputs = run_overview.RunOverview.process(study, inputs)
    rendered = run_overview.RunOverview.load_outputs(study, inputs, outputs)
    maximum, minimum = rendered["elite_band"]["figure"].data
    assert (maximum.name, minimum.name) == ("Max", "Min")
    assert (minimum.line.color, minimum.line.dash) == ("#1e3a8a", "solid")
    assert list(maximum.x) == list(minimum.x) == list(range(1, 21))
    assert list(maximum.y[:-1]) == list(minimum.y[:-1]) == best[:-1]
    assert (maximum.y[-1], minimum.y[-1]) == bounds

    rendered = run_overview.RunOverview.load_outputs(study, {**inputs, "top_percent": 5}, outputs)
    maximum, minimum = rendered["elite_band"]["figure"].data
    assert list(maximum.y) == list(minimum.y) == best


def test_elite_band_uses_exact_decimal_percentage(run):
    rows = [{"history_id": 0, "objective": score} for score in range(1, 751)]
    figure = run_overview._elite_band_figure(run, rows, objective_id=0, percent=9.2)
    maximum, minimum = figure.data
    assert maximum.y[-1] == 750
    assert minimum.y[-1] == 682  # The 69th best of 750 trials.


def test_importance_includes_three_way_interactions_for_both_targets():
    names = ("x", "y", "z")
    study = OptunaRun(
        "parity",
        configspace=ConfigurationSpace(space={name: ["0", "1"] for name in names}),
        objectives=[Objective("parity")],
    )
    for seed, values in product(range(25), product(range(2), repeat=3)):
        parity = sum(values) % 2
        study.add(
            config={name: str(value) for name, value in zip(names, values)},
            costs=[parity],
            start_time=0,
            end_time=1 + parity,
            budget=1,
            seed=seed,
            status=Status.SUCCESS,
        )

    importances = run_overview.RunOverview.process(
        study, {"objective_id": 0, "budget_id": 0}
    )["importances"]
    assert importances["errors"] == {}
    for target in ("cost", "objective"):
        assert importances[target] == pytest.approx(dict.fromkeys(names, 1.0))


@pytest.mark.parametrize("view", ["objective", "cost", "comparison"])
def test_unavailable_importance_is_explained(run, monkeypatch, view):
    monkeypatch.setattr(
        run_overview,
        "calculate_importances",
        lambda *_, **_kwargs: {
            "objective": {},
            "cost": {},
            "errors": {
                "objective": "Insufficient objective trials.",
                "cost": "Insufficient duration trials.",
            },
        },
    )
    inputs = {"objective_id": 0, "budget_id": 1, "importance_view": view}
    outputs = run_overview.RunOverview.process(run, inputs)
    outputs["performance_cost"]["trials"] = []
    rendered = run_overview.RunOverview.load_outputs(run, inputs, outputs)
    assert rendered["elite_band"]["figure"].layout.annotations[0].text == (
        "No valid completed trials available."
    )
    figure = rendered["objective_importance"]["figure"]
    expected = "Insufficient duration trials." if view == "cost" else "Insufficient objective trials."
    message = next(a for a in figure.layout.annotations if a.text == expected)
    assert message.xref == "paper"
    assert message.yref == "paper"
    assert rendered["graph"]["figure"].layout.annotations[0].text == (
        "No valid completed trials with duration data available."
    )


@pytest.mark.parametrize("highlight_mode", ["none", "pareto", "top"])
def test_empty_trial_distribution_has_no_best_line(run, monkeypatch, highlight_mode):
    monkeypatch.setattr(
        run_overview, "calculate_importances",
        lambda *_, **_kwargs: {"objective": {}, "cost": {}, "errors": {}},
    )
    inputs = {"objective_id": 0, "budget_id": 1, "highlight_mode": highlight_mode}
    outputs = run_overview.RunOverview.process(run, inputs)
    outputs["performance_cost"]["trials"] = []
    figure = run_overview.RunOverview.load_outputs(run, inputs, outputs)["graph"]["figure"]
    histogram = next(trace for trace in figure.data if trace.type == "histogram")
    assert list(histogram.y) == []
    assert not figure.layout.shapes
    assert len(figure.layout.annotations) == 1
    assert figure.layout.annotations[0].text == (
        "No valid completed trials with duration data available."
    )
