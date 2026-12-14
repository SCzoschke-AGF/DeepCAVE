from concurrent.futures import ThreadPoolExecutor
from math import log10, sqrt
from threading import Event
from types import SimpleNamespace

import pandas as pd
import plotly.graph_objs as go
import pytest
from ConfigSpace import ConfigurationSpace
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)
from dash import html

import lighthouse
from lighthouse import config
from lighthouse.plugins.hyperparameter import one_dimensional_analysis as analysis
from lighthouse.runs.converters.optuna import OptunaRun
from lighthouse.runs.objective import Objective
from lighthouse.utils.cache import Cache
from lighthouse.utils.run_caches import RunCaches


def test_hyperparameter_analyses_start_with_planning_and_one_dimensional_analysis():
    plugin_ids = [plugin.id for plugin in config.PLUGINS["Hyperparameter Analysis"]]

    assert plugin_ids[:2] == ["hpo_planning", "one_dimensional_analysis"]
    assert "ablation_paths" not in plugin_ids


def test_toolbar_does_not_require_an_apply_button():
    (toolbar,) = analysis.OneDimensionalAnalysis.get_input_layout(
        lambda input_id, *_args, **_kwargs: input_id
    )

    assert not any(isinstance(component, html.Button) for component in _walk_components(toolbar))


def test_every_control_shares_the_single_toolbar_row():
    registered = []
    (toolbar,) = analysis.OneDimensionalAnalysis.get_input_layout(
        lambda input_id, *_args, **_kwargs: registered.append(input_id) or input_id
    )

    assert registered == [
        "hyperparameter_name",
        "elite_proportion",
        "mark_elite",
    ]
    assert "analysis-toolbar" in toolbar.className


def _walk_components(component):
    """Yield a Dash component and all of its descendants."""
    yield component
    children = getattr(component, "children", None)
    if children is None:
        return
    if not isinstance(children, (list, tuple)):
        children = [children]
    for child in children:
        if hasattr(child, "children"):
            yield from _walk_components(child)


@pytest.mark.parametrize(
    ("hyperparameter", "values", "expected_groups"),
    [
        (
            UniformIntegerHyperparameter("integer", lower=1, upper=3),
            [1, 2, 3],
            ["1", "2", "3"],
        ),
        (
            CategoricalHyperparameter("category", choices=["a", "b"]),
            ["b", "a"],
            ["b", "a"],
        ),
    ],
)
def test_discrete_hyperparameters_keep_observed_values(
    hyperparameter,
    values,
    expected_groups,
):
    groups = analysis._group_parameter_values(pd.Series(values), hyperparameter)

    assert groups.astype(str).tolist() == expected_groups


def test_numeric_hyperparameters_use_linear_or_logarithmic_bins():
    linear = UniformFloatHyperparameter("linear", lower=1.0, upper=101.0)
    logarithmic = UniformFloatHyperparameter("logarithmic", lower=1.0, upper=100.0, log=True)

    linear_groups = analysis._group_parameter_values(
        pd.Series([1.0, 11.0, 101.0]),
        linear,
    )
    logarithmic_groups = analysis._group_parameter_values(
        pd.Series([1.0, 10.0, 100.0]),
        logarithmic,
    )

    assert len(linear_groups.cat.categories) == 10
    assert len(logarithmic_groups.cat.categories) == 10
    assert 11.0 in linear_groups.cat.categories[0]
    assert 10.0 in logarithmic_groups.cat.categories[4]


def test_minimization_uses_lower_tail_and_lower_values_as_elite():
    hyperparameter = CategoricalHyperparameter("group", choices=["a", "b"])
    trials = pd.DataFrame(
        {
            "trial_number": range(5),
            "hyperparameter_value": ["a", "a", "b", "b", "b"],
            "objective": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )

    summary, tail_quantile, threshold = analysis._summarize_trials(
        trials,
        hyperparameter,
        optimize="lower",
        elite_proportion=0.2,
    )

    assert tail_quantile == pytest.approx(0.1)
    assert threshold == pytest.approx(1.8)
    assert summary[0]["objective_tail"] == pytest.approx(1.1)
    assert summary[1]["objective_tail"] == pytest.approx(3.2)


@pytest.mark.parametrize(
    ("elite_value", "expected_elite_value"),
    [(0.2, 0.2), (None, analysis.ELITE_PROPORTION_DEFAULT)],
)
def test_dependencies_exclude_time_and_preserve_analysis_controls(
    elite_value, expected_elite_value
):
    objectives = [
        Objective("Loss", optimize="lower"),
        Objective("Accuracy", optimize="upper"),
        Objective("Time"),
    ]
    configspace = ConfigurationSpace(
        space={
            "x": (0.0, 1.0),
            "kind": ["a", "b"],
        }
    )

    class DependencyRun:
        def get_objectives(self):
            return objectives

        def get_objective_id(self, objective):
            return objectives.index(objective)

    run = DependencyRun()
    run.configspace = configspace
    inputs = {
        "objective_id": {"value": 1},
        "hyperparameter_name": {"value": "x"},
        "elite_proportion": {"value": elite_value},
    }
    previous_inputs = {
        **inputs,
        "elite_proportion": {"value": 0.1},
    }

    result = analysis.OneDimensionalAnalysis.load_dependency_inputs(
        object.__new__(analysis.OneDimensionalAnalysis),
        run,
        previous_inputs,
        inputs,
    )

    assert [option["label"] for option in result["objective_id"]["options"]] == [
        "Loss",
        "Accuracy",
    ]
    assert result["objective_id"]["value"] == 1
    assert result["elite_proportion"]["value"] == pytest.approx(expected_elite_value)


def test_variance_plots_are_rendered_after_button_click(monkeypatch):
    monkeypatch.setattr(analysis, "save_image", lambda *_args: None)
    objective = Objective("Accuracy", optimize="upper")
    hyperparameter = CategoricalHyperparameter("kind", choices=["a", "b"])
    run = SimpleNamespace(
        id="study",
        latest_change=1.0,
        configspace=ConfigurationSpace(
            space=[UniformFloatHyperparameter("x", 0.0, 1.0), hyperparameter]
        ),
        get_objective=lambda _objective_id: objective,
        get_objectives=lambda: [objective],
        history=[],
    )
    variance_data = {
        "support": ["a", "b"],
        "parameters": ["x"],
        "total": [0.5, 0],
        "contributions": [[0.5, 0], [0, 0]],
    }
    outputs = {
        "importances": {
            "objective": {"x": 0.2, "kind": 0.7},
            "cost": {"x": 0.6, "kind": 0.1},
            "errors": {},
        },
        "trials": [
            {"trial_number": 2, "hyperparameter_value": "a", "objective": 0.7},
            {"trial_number": 5, "hyperparameter_value": "b", "objective": 0.9},
        ],
        "summary": [
            {
                "range": "a",
                "n": 1,
                "elite": 0,
                "elite_rate_pct": 0.0,
                "elite_enrichment": 0.0,
                "elite_median_rank": None,
                "objective_median": 0.7,
                "objective_tail": 0.7,
            },
            {
                "range": "b",
                "n": 1,
                "elite": 1,
                "elite_rate_pct": 100.0,
                "elite_enrichment": 2.0,
                "elite_median_rank": 1.0,
                "objective_median": 0.9,
                "objective_tail": 0.9,
            },
        ],
        "tail_quantile": 0.9,
        "elite_threshold": 0.88,
        "elite_count": 1,
    }
    base_inputs = {
        "objective_id": 0,
        "hyperparameter_name": "kind",
        "elite_proportion": 0.1,
    }
    variance_calls = []

    def conditional_variance(*args):
        variance_calls.append(args)
        return variance_data

    monkeypatch.setattr(analysis, "_conditional_variance", conditional_variance)

    (
        importance_figure,
        trials_figure,
        cost_figure,
        duration_figure,
    ) = analysis.OneDimensionalAnalysis.load_outputs(run, base_inputs, outputs)
    assert variance_calls == []

    _, relative_view, *_ = analysis.OneDimensionalAnalysis.load_outputs(
        run, {**base_inputs, "variance_view_clicks": 1}, outputs
    )
    assert variance_calls == [(run, 0, "kind")]
    assert importance_figure.layout.xaxis.title.text == "Objective Importance"
    assert list(importance_figure.data[0].customdata) == ["kind", "x"]
    assert importance_figure.data[0].orientation == "h"
    assert importance_figure.layout.annotations[0].captureevents is True
    assert cost_figure.layout.xaxis.title.text == "Cost Importance"
    assert list(cost_figure.data[0].customdata) == ["x", "kind"]
    assert cost_figure.layout.annotations[0].captureevents is True
    for figure in (importance_figure, cost_figure):
        assert {label.name: label.font.weight for label in figure.layout.annotations} == {
            "kind": 700,
            "x": None,
        }
    assert "No valid completed trials" in duration_figure.layout.annotations[0].text
    assert [trace.type for trace in trials_figure.data] == ["scatter"] * 7
    assert trials_figure.data[0].marker.color == importance_figure.data[0].marker.color[0]
    assert trials_figure.data[0].marker.colorscale is None
    assert trials_figure.data[0].marker.size == 7
    assert trials_figure.data[0].marker.opacity == 0.6
    assert trials_figure.layout.font == importance_figure.layout.font
    assert trials_figure.layout.margin.t == importance_figure.layout.margin.t
    assert trials_figure.layout.margin.b == importance_figure.layout.margin.b
    assert trials_figure.layout.margin.r == importance_figure.layout.margin.r
    assert trials_figure.layout.title.text is None
    assert trials_figure.layout.height is None
    assert importance_figure.layout.height is None
    assert not any(annotation.text == "Trial" for annotation in trials_figure.layout.annotations)
    assert [trace.name for trace in trials_figure.data[:4]] == ["Trials", "q90", "Median", "Best"]
    assert [trace.mode for trace in trials_figure.data] == ["markers"] + ["lines+markers"] * 3 + [
        "lines"
    ] * 3
    assert list(trials_figure.data[1].x) == ["a", "b"]
    assert list(trials_figure.data[2].y) == pytest.approx([0.7, 0.9])
    assert trials_figure.layout.showlegend is True
    assert [trace.name for trace in trials_figure.data if trace.showlegend] == [
        "q90",
        "Median",
        "Best",
    ]
    assert trials_figure.data[0].showlegend is False
    assert trials_figure.data[0].visible is None
    for main, mean in zip(trials_figure.data[1:4], trials_figure.data[4:]):
        assert main.legendgroup == mean.legendgroup
        assert main.visible == mean.visible == "legendonly"
        assert main.line.color == mean.line.color
        assert mean.showlegend is False
        assert mean.line.dash == "dash"
    assert trials_figure.layout.legend.title.text == "Show lines:"
    assert trials_figure.layout.legend.groupclick == "togglegroup"
    assert trials_figure.layout.legend.itemclick == "toggle"
    assert trials_figure.layout.legend.itemdoubleclick is False
    assert trials_figure.layout.legend.orientation == "h"
    assert trials_figure.layout.legend.yref == "container"
    assert trials_figure.layout.legend.yanchor == "middle"
    assert "yaxis2" not in trials_figure.layout

    assert relative_view.layout.yaxis.title.text == "Share of conditional surrogate variance"
    assert relative_view.layout.yaxis.tickformat == ".0%"
    assert relative_view.layout.yaxis.range == (0, 1)
    assert relative_view.layout.height is None
    assert not relative_view.layout.updatemenus
    assert list(relative_view.layout.xaxis.ticktext) == ["a", "b"]
    assert [trace.name for trace in relative_view.data[:2]] == ["x", "Residual Interactions"]
    assert relative_view.data[0].fillcolor == analysis.get_color(1, alpha=0.25)
    assert list(relative_view.data[0].y) == [1, 0, None]
    assert relative_view.layout.hovermode is False
    assert relative_view.layout.meta == {"variance_band_count": 2}
    assert len(relative_view.data) == 4
    assert list(relative_view.data[2].y) == [1, None]
    _, restored, *_ = analysis.OneDimensionalAnalysis.load_outputs(
        run, {**base_inputs, "variance_view_clicks": 2}, outputs
    )
    assert restored == trials_figure
    assert variance_calls == [(run, 0, "kind")]


@pytest.mark.parametrize(
    ("log_scale", "label_x"), [(False, 0.1245), (True, log10(sqrt(0.123 * 0.126)))]
)
def test_elite_range_shows_minimum_maximum_iqr_and_median(monkeypatch, log_scale, label_x):
    monkeypatch.setattr(analysis, "save_image", lambda *_args: None)
    objective = Objective("Loss", optimize="lower")
    hyperparameter = UniformFloatHyperparameter("x", lower=0.01, upper=1.0, log=log_scale)
    run = SimpleNamespace(
        id=f"elite-range-{log_scale}",
        latest_change=1.0,
        configspace=ConfigurationSpace(space=[hyperparameter]),
        get_objective=lambda _objective_id: objective,
        get_objectives=lambda: [objective],
        history=[],
    )
    trials = pd.DataFrame(
        {
            "trial_number": [8, 2, 5, 1, 7, 3],
            "hyperparameter_value": [0.91, 0.123, 0.126, 0.44, 0.7, 0.2],
            "objective": [6.0, 1.0, 2.0, 4.0, 5.0, 3.0],
        }
    )
    summary, tail_quantile, elite_threshold = analysis._summarize_trials(
        trials,
        hyperparameter,
        objective.optimize,
        0.2,
    )

    _, trials_figure, *_ = analysis.OneDimensionalAnalysis.load_outputs(
        run,
        {
            "objective_id": 0,
            "hyperparameter_name": "x",
            "elite_proportion": 0.2,
        },
        {
            "importances": {"objective": {"x": 0.7}, "cost": {}, "errors": {}},
            "trials": trials.to_dict(orient="records"),
            "summary": summary,
            "tail_quantile": tail_quantile,
            "elite_threshold": elite_threshold,
        },
    )

    full_range, central_range, median = trials_figure.layout.shapes
    assert (full_range.x0, full_range.x1) == (0.123, 0.126)
    assert (central_range.x0, central_range.x1) == pytest.approx((0.12375, 0.12525))
    (label,) = trials_figure.layout.annotations
    assert label.name == "elite-range"
    assert label.captureevents is True
    assert trials_figure.data[0].meta == {
        "elite_mask": [False, True, True, False, False, False],
        "trial_opacity": 0.6,
    }
    assert "IQR (Q25–Q75)" in label.hovertext
    assert (label.xref, label.xanchor) == ("x", "center")
    assert label.x == pytest.approx(label_x)
    assert median.xanchor == pytest.approx(0.1245)
    assert all(
        (shape.xref, shape.yref, shape.ysizemode, shape.yanchor) == ("x", "paper", "pixel", 1)
        and shape.y0 > 0
        for shape in trials_figure.layout.shapes
    )


def test_combined_plot_reuses_scatter_without_accumulating_summary_traces(monkeypatch):
    monkeypatch.setattr(analysis, "save_image", lambda *_args: None)
    analysis.clear_one_dimensional_figure_cache()
    original_trials_figure = analysis._trials_figure
    calls = []

    def tracked_trials_figure(*args, **kwargs):
        calls.append(1)
        return original_trials_figure(*args, **kwargs)

    monkeypatch.setattr(analysis, "_trials_figure", tracked_trials_figure)
    objective = Objective("Accuracy", optimize="upper")
    hyperparameter = CategoricalHyperparameter("kind", choices=["a", "b"])
    run = SimpleNamespace(
        id="study",
        latest_change=1.0,
        history=[],
        configspace=ConfigurationSpace(space=[hyperparameter]),
        get_objective=lambda _objective_id: objective,
        get_objectives=lambda: [objective],
    )
    outputs = {
        "importances": {"objective": {"kind": 0.7}, "cost": {}, "errors": {}},
        "trials": [{"trial_number": 2, "hyperparameter_value": "a", "objective": 0.7}],
        "summary": [
            {
                "range": "a",
                "n": 1,
                "objective_median": 0.7,
                "objective_tail": 0.7,
                "objective_max": 0.7,
            }
        ],
        "tail_quantile": 0.9,
        "elite_threshold": 0.5,
    }

    _, trials_figure, *_ = analysis.OneDimensionalAnalysis.load_outputs(
        run,
        {
            "objective_id": 0,
            "hyperparameter_name": "kind",
            "elite_proportion": 0.1,
        },
        outputs,
    )
    _, updated_figure, *_ = analysis.OneDimensionalAnalysis.load_outputs(
        run,
        {
            "objective_id": 0,
            "hyperparameter_name": "kind",
            "elite_proportion": 0.2,
        },
        outputs,
    )
    assert len(calls) == 1
    assert len(trials_figure.data) == len(updated_figure.data) == 7
    for figure in (trials_figure, updated_figure):
        (elite_marker,) = figure.layout.shapes
        assert elite_marker.type == "circle"
        assert elite_marker.xanchor == "a"
    assert [trace.legendgroup for trace in updated_figure.data] == [
        None,
        "tail",
        "median",
        "best",
        "tail",
        "median",
        "best",
    ]

    assert list(trials_figure.layout.xaxis.categoryarray) == ["a", "b"]
    assert trials_figure.layout.xaxis.categoryorder == "array"
    assert trials_figure.layout.xaxis.automargin is True
    assert trials_figure.layout.yaxis.automargin is True

    assert trials_figure.layout.showlegend is True


@pytest.mark.parametrize(
    ("hyperparameter", "expected_centers"),
    [
        (UniformFloatHyperparameter("x", 0.0, 1.0), [0.05, 0.95]),
        (
            UniformFloatHyperparameter("x", 1.0, 100.0, log=True),
            [100**0.05, 100**0.95],
        ),
    ],
)
def test_summary_lines_use_linear_or_geometric_bin_centers(hyperparameter, expected_centers):
    trials = pd.DataFrame(
        {
            "trial_number": [0, 1, 2, 3],
            "hyperparameter_value": [hyperparameter.lower] * 2 + [hyperparameter.upper] * 2,
            "objective": [1.0, 3.0, 5.0, 7.0],
        }
    )
    summary, *_ = analysis._summarize_trials(trials, hyperparameter, "lower", 0.5)
    figure = analysis._trials_figure(trials, hyperparameter, "x", "Loss", "blue")
    analysis._add_performance_summary(figure, trials, pd.DataFrame(summary), hyperparameter, 10)

    raw, tail, median, best = figure.data
    assert list(raw.y) == [1.0, 3.0, 5.0, 7.0]
    assert tail.name == "q10"
    assert best.name == "Best"
    for trace, expected_y in ((tail, [1.2, 5.2]), (median, [2.0, 6.0]), (best, [3.0, 7.0])):
        assert trace.mode == "lines+markers"
        assert list(trace.x) == pytest.approx(expected_centers)
        assert trace.connectgaps is False
        assert list(trace.y) == pytest.approx(expected_y)
        assert list(trace.customdata[0][1:]) == [2, 2.0, 1.2, 3.0]
        assert "Best (max):" in trace.hovertemplate
        assert "Trials:" in trace.hovertemplate
    assert figure.layout.xaxis.type == ("log" if hyperparameter.log else None)


def test_discrete_numeric_summary_lines_keep_numeric_coordinates():
    hyperparameter = UniformIntegerHyperparameter("depth", 1, 3)
    trials = pd.DataFrame(
        {"trial_number": [0, 1], "hyperparameter_value": [1, 3], "objective": [4.0, 2.0]}
    )
    summary, *_ = analysis._summarize_trials(trials, hyperparameter, "lower", 0.5)
    figure = analysis._trials_figure(trials, hyperparameter, "depth", "Loss", "blue")
    analysis._add_performance_summary(figure, trials, pd.DataFrame(summary), hyperparameter, 10)
    for trace in figure.data[1:]:
        assert trace.mode == "lines+markers"
        assert list(trace.x) == [1.0, 3.0]
        assert list(trace.y) == [4.0, 2.0]


def test_output_layout_keeps_variance_control_in_objective_plot():
    registered = []
    layout = analysis.OneDimensionalAnalysis.get_output_layout(
        lambda name, *_args, **_kwargs: registered.append(name) or name
    )

    objective, cost, importance_selection = layout
    assert importance_selection.id == analysis.IMPORTANCE_SELECTION_ID
    sections = [objective, cost]
    assert [section.children[0].children for section in sections] == [
        "Objective",
        "Cost",
    ]
    objective_grid, cost_grid = [section.children[1] for section in sections]
    assert registered == [
        "importance_graph",
        "trials_graph",
        "cost_importance",
        "parameter_duration",
    ]
    for grid, graph_ids in ((objective_grid, registered[:2]), (cost_grid, registered[2:4])):
        assert grid.className == "analysis-grid analysis-grid--one-dimensional"
        graphs = [
            card.children[0] if isinstance(card.children, list) else card.children
            for card in grid.children
        ]
        assert [graph.id for graph in graphs] == graph_ids
        for card, graph in zip(grid.children, graphs):
            assert "analysis-card" in card.className.split()
            assert graph.className == "one-dimensional-primary-graph"
            assert "height" not in graph.style
            assert "minHeight" not in graph.style
    trials_graph, footer = objective_grid.children[1].children
    assert "one-dimensional-trials-card" in objective_grid.children[1].className.split()
    assert trials_graph.id == "trials_graph"
    assert trials_graph.config["displayModeBar"] is False
    assert "one-dimensional-variance-control" in footer.className.split()
    assert "justify-content-end" in footer.className.split()
    button = footer.children
    assert button.children == "Var.Decomp"
    assert analysis.OneDimensionalAnalysis.output_view_inputs == (
        ("variance_view_clicks", button.id, "n_clicks"),
    )
    duration_graph, duration_footer = cost_grid.children[1].children
    assert duration_graph.id == "parameter_duration"
    assert duration_footer.children.children == "Var.Decomp"
    assert duration_footer.children.id == analysis.DURATION_VARIANCE_VIEW_BUTTON_ID


def test_bin_means_weight_finite_bins_equally_and_share_native_legend_groups():
    summary = pd.DataFrame(
        {
            "n": [1, 100, 5, 2],
            "objective_tail": [2.0, 8.0, float("nan"), float("inf")],
            "objective_median": [1.0, 5.0, float("nan"), float("-inf")],
            "objective_max": [3.0, 11.0, float("nan"), float("nan")],
        }
    )
    figure = go.Figure([go.Scatter(name=name) for name in ("Trials", "q90", "Median", "Best")])
    analysis._add_bin_means(figure, summary)
    means = figure.data[4:]
    assert [trace.y[0] for trace in means] == pytest.approx([5.0, 3.0, 7.0])
    assert [trace.y[1] for trace in means] == pytest.approx([5.0, 3.0, 7.0])
    assert [trace.line.color for trace in means] == [
        analysis.TAIL_COLOR,
        analysis.MEDIAN_COLOR,
        analysis.BEST_COLOR,
    ]
    assert [trace.legendgroup for trace in means] == ["tail", "median", "best"]
    for trace in means:
        assert trace.line.dash == "dash"
        assert trace.line.width < 3
        assert trace.opacity < 1
        assert trace.showlegend is False
        assert list(trace.x) == [0, 1]
        assert trace.xaxis == "x2"
    assert figure.layout.xaxis2.overlaying == "x"
    assert tuple(figure.layout.xaxis2.range) == (0, 1)
    assert figure.layout.xaxis2.visible is False
    assert figure.layout.xaxis2.fixedrange is True
    assert figure.data[0].visible is None


@pytest.mark.parametrize("event_index", [0, 1, 2, 3])
def test_importance_click_selects_parameter_and_ignores_stale_events(monkeypatch, event_index):
    plugin = analysis.OneDimensionalAnalysis()
    event_name, component_id, property_name = plugin.input_update_inputs[event_index]
    context = SimpleNamespace(triggered_prop_ids={f"{component_id}.{property_name}": component_id})
    monkeypatch.setattr(analysis, "ctx", context)
    events = {"importance_click": {"points": [{"customdata": "old"}]}}
    events[event_name] = (
        {"points": [{"customdata": "kind"}]}
        if property_name == "clickData"
        else {"annotation": {"name": "kind"}}
    )
    assert plugin.load_input_updates(events) == {"hyperparameter_name": {"value": "kind"}}
    assert plugin.load_input_updates({}) == {}
    context.triggered_prop_ids = {"one_dimensional_analysis-hyperparameter_name-input.value": ""}
    assert plugin.load_input_updates(events) == {}


def test_parameter_and_elite_changes_reuse_importance_estimates(monkeypatch):
    from lighthouse.runs.converters.optuna import OptunaRun

    analysis.clear_one_dimensional_figure_cache()
    run = OptunaRun(
        "importance",
        configspace=ConfigurationSpace(space={"x": (0.0, 1.0), "kind": ["a", "b"]}),
        objectives=[Objective("score")],
    )
    for index in range(12):
        run.add(
            config={"x": index / 12, "kind": "a" if index % 2 else "b"},
            costs=[float(index)],
            start_time=0,
            end_time=index + 1,
            seed=0,
        )
    calls = []
    original = analysis.calculate_importances

    def tracked_importances(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(analysis, "calculate_importances", tracked_importances)
    fitted = []
    original_estimator = analysis.ConditionalVariance

    def tracked_estimator(*args, **kwargs):
        fitted.append(kwargs["timed_trials"])
        return original_estimator(*args, **kwargs)

    monkeypatch.setattr(analysis, "ConditionalVariance", tracked_estimator)
    inputs = {"objective_id": 0, "hyperparameter_name": "x", "elite_proportion": 0.1}
    first = analysis.OneDimensionalAnalysis.process(run, inputs)
    second = analysis.OneDimensionalAnalysis.process(
        run, {**inputs, "hyperparameter_name": "kind", "elite_proportion": 0.2}
    )
    assert calls == [1]
    third = analysis.OneDimensionalAnalysis.process(run, {**inputs, "elite_proportion": 0.2})
    assert fitted == []
    assert set(first["importances"]["objective"]) == {"x", "kind"}
    assert first["importances"] == second["importances"]
    assert {row["hyperparameter_value"] for row in second["trials"]} == {"a", "b"}

    analysis.clear_one_dimensional_figure_cache()
    cached = {key: value for key, value in first.items() if key != "importances"}
    importance, trials, cost, duration = (
        analysis.OneDimensionalAnalysis.load_outputs(run, inputs, cached)
    )
    assert importance.data[0].x is not None
    assert trials.layout.annotations[0].text == "Elite range"
    assert dict(zip(cost.data[0].y, cost.data[0].x)) == first["importances"]["cost"]
    assert duration.layout.yaxis.title.text == "Trial duration [s]"
    assert duration.layout.xaxis.title.text == "x"
    assert list(duration.data[0].y) == list(range(1, 13))
    assert [trace.name for trace in duration.data[1:]] == [
        "25th–75th percentile",
        "Binned median",
    ]
    assert calls == [1, 1]

    assert fitted == []
    clicked = {**inputs, "variance_view_clicks": 1}
    _, variance, *_ = analysis.OneDimensionalAnalysis.load_outputs(run, clicked, first)
    _, changed_parameter_variance, *_ = analysis.OneDimensionalAnalysis.load_outputs(
        run, {**clicked, "hyperparameter_name": "kind", "elite_proportion": 0.2}, second
    )
    _, changed_elite_variance, *_ = analysis.OneDimensionalAnalysis.load_outputs(
        run, {**clicked, "elite_proportion": 0.2}, third
    )
    assert fitted == [None]
    assert variance.data[0].name == "kind"
    assert changed_parameter_variance.data[0].name == "x"
    assert changed_elite_variance == variance

    _, marked_trials, _, marked_duration = analysis.OneDimensionalAnalysis.load_outputs(
        run, {**inputs, "mark_elite": True}, cached
    )
    for unmarked, marked in ((trials, marked_trials), (duration, marked_duration)):
        assert len(marked.data) == len(unmarked.data) + 1
        assert marked.data[-1].name == "Elite trials"
        assert marked.data[-1].marker.symbol == "diamond"
        assert list(marked.data[-1].x) == pytest.approx([0, 1 / 12])
    assert list(marked_trials.data[-1].y) == [0, 1]
    assert list(marked_duration.data[-1].y) == [1, 2]
    assert calls == [1, 1]

    duration_clicked = {**inputs, "duration_variance_view_clicks": 1}
    _, unchanged_trials, _, duration_variance = analysis.OneDimensionalAnalysis.load_outputs(
        run, duration_clicked, first
    )
    assert unchanged_trials == trials
    assert duration_variance.layout.yaxis.title.text == "Share of conditional duration variance"
    assert duration_variance.data[0].name == "kind"
    assert [row["duration"] for row in fitted[1]] == list(range(1, 13))
    analysis.OneDimensionalAnalysis.load_outputs(
        run, {**duration_clicked, "hyperparameter_name": "kind"}, second
    )
    assert len(fitted) == 2

    analysis.clear_one_dimensional_figure_cache()
    _, _, _, duration = analysis.OneDimensionalAnalysis.load_outputs(
        run, {**inputs, "hyperparameter_name": "kind"}, second
    )
    assert duration.layout.xaxis.title.text == "kind"
    assert duration.data[0].type == "box"
    assert calls == [1, 1]


def test_plot_callbacks_can_respond_while_objective_importance_is_running(monkeypatch, tmp_path):
    run = OptunaRun(
        "progressive-plots",
        configspace=ConfigurationSpace(space={"x": (0.0, 1.0)}),
        objectives=[Objective("score")],
    )
    for index in range(4):
        run.add(
            config={"x": index / 4},
            costs=[float(index)],
            seed=0,
            start_time=0,
            end_time=index + 1,
        )

    app = lighthouse.get_app("Independent 1-D plots")
    cache = RunCaches(SimpleNamespace(CACHE_DIR=tmp_path, DEBUG=False))
    monkeypatch.setattr(lighthouse, "_api_mode", False)
    monkeypatch.setattr(lighthouse, "app", app, raising=False)
    monkeypatch.setattr(lighthouse, "c", Cache(), raising=False)
    monkeypatch.setattr(lighthouse, "rc", cache, raising=False)
    monkeypatch.setattr(
        lighthouse, "run_handler", SimpleNamespace(get_run=lambda _: run), raising=False
    )
    plugin = analysis.OneDimensionalAnalysis()
    app.layout = html.Div(
        plugin.get_output_layout(lambda name, _: plugin.get_internal_output_id(name))
    )
    dependencies = app.server.test_client().get("/_dash-dependencies").get_json()
    selection_callback = next(
        callback
        for callback in dependencies
        if callback["output"] == f"{analysis.IMPORTANCE_SELECTION_ID}.data"
    )
    assert selection_callback["clientside_function"]
    assert selection_callback["inputs"] == [
        {"id": plugin.get_internal_output_id(name), "property": "figure"}
        for name in ("trials_graph", "parameter_duration")
    ]

    importance_started = Event()
    finish_importance = Event()
    calculated = []

    def calculate(*args, targets, **kwargs):
        (target,) = targets
        calculated.append(target)
        if target == "objective":
            importance_started.set()
            assert finish_importance.wait(timeout=10)
        return {target: {"x": 1.0}, "errors": {}}

    monkeypatch.setattr(analysis, "calculate_importances", calculate)
    values = {
        "global-run-selector.value": run.id,
        "global-main-objective-state.data": {"value": "0"},
        f"{plugin.get_internal_input_id('hyperparameter_name')}.value": "x",
        f"{plugin.get_internal_input_id('objective_id')}.value": 0,
        f"{plugin.get_internal_input_id('elite_proportion')}.value": 0.1,
        f"{plugin.get_internal_input_id('mark_elite')}.value": False,
        f"{analysis.IMPORTANCE_SELECTION_ID}.data": [run.id, "x", 0, {"value": "0"}],
    }

    def request_plot(name, changed_property=None):
        component_id = plugin.get_internal_output_id(name)
        key, callback = next(
            (key, callback)
            for key, callback in app.callback_map.items()
            if f"{component_id}.figure" in key
        )
        outputs = callback["output"]
        keys = outputs if isinstance(outputs, list) else [outputs]
        payload = [
            {"id": output.component_id, "property": output.component_property} for output in keys
        ]
        response = app.server.test_client().post(
            "/_dash-update-component",
            json={
                "output": key,
                "outputs": payload if isinstance(outputs, list) else payload[0],
                "inputs": [
                    {**item, "value": values.get(f"{item['id']}.{item['property']}")}
                    for item in callback["inputs"]
                ],
                "state": [],
                "changedPropIds": [
                    changed_property or f"{plugin.get_internal_input_id('hyperparameter_name')}.value"
                ],
            },
        )
        assert response.status_code == 200, response.data
        return response.json["response"]

    with ThreadPoolExecutor(max_workers=2) as executor:
        objective_importance = executor.submit(request_plot, "importance_graph")
        try:
            assert importance_started.wait(timeout=5)
            for plot in ("trials_graph", "parameter_duration", "cost_importance"):
                result = executor.submit(request_plot, plot).result(timeout=5)
                assert result[plugin.get_internal_output_id(plot)]["figure"]["data"]
            assert not objective_importance.done()
        finally:
            finish_importance.set()
        assert objective_importance.result(timeout=5)

    assert request_plot("cost_importance")
    assert request_plot("importance_graph")
    assert calculated == ["objective", "cost"]

    duration_id = plugin.get_internal_output_id("parameter_duration")
    duration_button = f"{analysis.DURATION_VARIANCE_VIEW_BUTTON_ID}.n_clicks"
    for clicks, title in ((1, "Share of conditional duration variance"), (2, "Trial duration [s]")):
        values[duration_button] = clicks
        figure = request_plot("parameter_duration", duration_button)[duration_id]["figure"]
        assert figure["layout"]["yaxis"]["title"]["text"] == title


def test_conditional_variance_uses_integer_support():
    hp = UniformIntegerHyperparameter("depth", 5, 9)
    figure = analysis._variance_figure(
        hp,
        {
            "support": [5, 6, 7, 8, 9],
            "parameters": ["x"],
            "total": [4e-5] * 5,
            "contributions": [[3e-5, 1e-5]] * 5,
        },
        ["depth", "x"],
    )

    assert list(figure.layout.xaxis.tickvals) == [5, 6, 7, 8, 9]
    assert list(figure.data[0].x[:5]) == [5, 6, 7, 8, 9]
    assert list(figure.data[2].x) == [5, 6, 7, 8, 9]
    assert figure.data[2].line.shape == "linear"
    assert list(figure.data[2].y) == pytest.approx([0.75] * 5)


def test_conditional_variance_accepts_none_as_an_explicit_category(monkeypatch):
    from lighthouse.runs.converters.optuna import OptunaRun

    monkeypatch.setattr(analysis, "save_image", lambda *_args: None)
    run = OptunaRun(
        "nullable category",
        configspace=ConfigurationSpace(
            space=[
                CategoricalHyperparameter("kind", [None, "a"]),
                UniformFloatHyperparameter("x", 0, 1),
            ]
        ),
        objectives=[Objective("score")],
    )
    for index in range(3):
        run.add(
            config={"kind": None, "x": index / 3},
            costs=[float(index)],
            start_time=0,
            end_time=index + 1,
            seed=0,
        )
    inputs = {"objective_id": 0, "hyperparameter_name": "kind", "elite_proportion": 0.1}

    outputs = analysis.OneDimensionalAnalysis.process(run, inputs)
    _, trials, *_ = analysis.OneDimensionalAnalysis.load_outputs(run, inputs, outputs)
    _, variance, *_ = analysis.OneDimensionalAnalysis.load_outputs(
        run, {**inputs, "variance_view_clicks": 1}, outputs
    )

    assert list(trials.data[0].x) == ["None"] * 3
    assert list(variance.layout.xaxis.ticktext) == ["None", "a"]


def test_optuna_studies_and_optuna_only_groups_are_compatible():
    optuna_run = SimpleNamespace(prefix="Optuna", empty=lambda: False, configspace={"x": 1})
    group = SimpleNamespace(
        prefix="group",
        runs=[optuna_run],
        empty=lambda: False,
        configspace={"x": 1},
    )
    mixed_group = SimpleNamespace(
        prefix="group",
        runs=[optuna_run, SimpleNamespace(prefix="other")],
        empty=lambda: False,
        configspace={"x": 1},
    )

    assert analysis.OneDimensionalAnalysis.check_run_compatibility(optuna_run)
    assert analysis.OneDimensionalAnalysis.check_run_compatibility(group)
    assert not analysis.OneDimensionalAnalysis.check_run_compatibility(mixed_group)
