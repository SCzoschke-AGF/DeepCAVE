from types import SimpleNamespace
from unittest.mock import Mock

import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import pytest
from ConfigSpace import ConfigurationSpace, Constant
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)
from dash import dcc
from plotly.colors import get_colorscale, sample_colorscale

from lighthouse import config
from lighthouse.plugins.hyperparameter import analysis_utils
from lighthouse.plugins.hyperparameter import two_dimensional_analysis as analysis
from lighthouse.runs.converters.optuna import OptunaRun
from lighthouse.runs.objective import Objective
from lighthouse.runs.status import Status
from lighthouse.runs.trial import Trial


def test_plugin_is_registered_directly_after_one_dimensional_analysis():
    plugin_ids = [plugin.id for plugin in config.PLUGINS["Hyperparameter Analysis"]]

    one_dimensional_index = plugin_ids.index("one_dimensional_analysis")
    assert plugin_ids[one_dimensional_index + 1] == "two_dimensional_analysis"


def test_cache_key_is_versioned_for_contour_geometry():
    plugin = object.__new__(analysis.TwoDimensionalAnalysis)
    inputs = {"feature": {"value": "x"}}
    legacy_key = super(analysis.TwoDimensionalAnalysis, plugin)._dict_as_key(inputs)

    assert plugin._dict_as_key(inputs) == f"{legacy_key}-v{analysis.CACHE_SCHEMA_VERSION}"


def test_analysis_does_not_subscribe_to_planning_state():
    assert analysis.TwoDimensionalAnalysis.output_view_inputs == (
        ("trial_color_mode", analysis.TRIAL_COLOR_MODE_ID, "value"),
    )
    assert analysis.TwoDimensionalAnalysis.output_view_states == ()


def _walk_components(component):
    """Yield a Dash component and all of its descendants."""
    yield component
    children = getattr(component, "children", None)
    if children is None:
        return
    if not isinstance(children, (list, tuple)):
        children = [children]
    for child in children:
        if hasattr(child, "to_plotly_json"):
            yield from _walk_components(child)


def test_toolbar_has_one_bin_control_for_both_selectors():
    registered = []
    (controls,) = analysis.TwoDimensionalAnalysis.get_input_layout(
        lambda name, *_args, **_kwargs: registered.append(name) or name
    )
    assert registered == [
        "hyperparameter_name_1",
        "hyperparameter_name_2",
        analysis.BIN_COUNT_INPUT,
        "elite_proportion",
    ]
    assert "analysis-toolbar" in controls.className.split()
    x_controls, y_controls, bins_group, elite_controls = controls.children
    for index, (axis, selector_group) in enumerate(zip("XY", (x_controls, y_controls)), start=1):
        label_text, selector = selector_group.children[0].children
        label = label_text.children
        assert label.children == f"Hyperparameter {axis}"
        assert isinstance(selector, dbc.Select)
        assert label.htmlFor == selector.id == f"hyperparameter_name_{index}"
    bin_label, decrease, bins, increase = bins_group.children
    assert bins.id == analysis.BIN_COUNT_INPUT
    assert bin_label.children.htmlFor == bins.id
    assert bins.type == "number"
    assert bins.debounce is True
    assert (bins.min, bins.max, bins.step, bins.value) == (
        analysis.MIN_BINS,
        analysis.MAX_BINS,
        1,
        analysis.N_BINS,
    )
    assert [decrease.id, increase.id] == [f"{bins.id}-decrement", f"{bins.id}-increment"]
    elite_group, _elite_help = elite_controls.children
    elite_label, elite_input = elite_group.children
    assert elite_label.children.children == "Elite"
    assert elite_label.children.htmlFor == elite_input.id == "elite_proportion"
    # The input and output regions coexist; all mounts and controls must have unique IDs.
    output = analysis.TwoDimensionalAnalysis.get_output_layout(lambda name, *_args: name)
    components = [c for root in [controls, *output] for c in _walk_components(root)]
    ids = [str(c.id) for c in components if hasattr(c, "id")]
    assert len(ids) == len(set(ids))


def test_interactions_are_top_left_next_to_trials_above_the_binned_views():
    registered = []
    grid, cost, interaction_selection = analysis.TwoDimensionalAnalysis.get_output_layout(
        lambda name, prop: registered.append((name, prop)) or name
    )
    assert grid.className == "analysis-grid analysis-grid--two-dimensional"
    assert registered == [
        ("trials_graph", "figure"),
    ]
    assert interaction_selection.id == analysis.INTERACTION_SELECTION_ID
    interactions, scatter, pair_view, coverage = grid.children
    assert "two-dimensional-trials-card" in scatter.className
    assert "two-dimensional-pair-view" in pair_view.className
    assert [
        card.children[0].children[0].children[0].children
        for card in (interactions, scatter, pair_view)
    ] == [
        "fANOVA · Feature interactions",
        "Observed trials",
        "Cell performance · Best trial",
    ]
    trials_graph = scatter.children[1]
    assert isinstance(trials_graph, dcc.Graph)
    assert trials_graph.id == "trials_graph"
    (pair_graph,) = [c for c in _walk_components(pair_view) if isinstance(c, dcc.Graph)]
    assert pair_graph.id == analysis.PAIR_VIEW_GRAPH_ID
    (view_modes,) = [c for c in _walk_components(pair_view) if isinstance(c, dbc.RadioItems)]
    assert view_modes.id == analysis.PAIR_VIEW_ID
    assert view_modes.value == "performance"
    assert view_modes.options == [
        {"label": "Best trial", "value": "performance"},
        {"label": "Elite", "value": "elite"},
        {"label": "Contour", "value": "median"},
        {"label": "Interaction", "value": "interaction"},
    ]
    assert not any(isinstance(c, dbc.Select) for c in _walk_components(grid))
    assert not any(isinstance(c, dbc.Select) for c in _walk_components(cost))
    (heatmap,) = [c for c in _walk_components(interactions) if isinstance(c, dcc.Graph)]
    assert heatmap.id == analysis.INTERACTION_GRAPH_ID
    assert heatmap.config["displayModeBar"] is False
    assert not heatmap.figure.data
    assert not any(isinstance(c, dbc.Button) for c in _walk_components(interactions))
    assert all(
        graph.style == {"width": "100%", "height": f"{analysis.COVERAGE_PANEL_HEIGHT}px"}
        for graph in (heatmap, trials_graph, pair_graph)
    )
    (color_modes,) = [c for c in _walk_components(scatter) if isinstance(c, dbc.RadioItems)]
    assert color_modes.id == "two_dimensional_analysis-trial_color_mode-input"
    assert color_modes.value == "continuous"
    assert color_modes.options == [
        {"label": "Cont.", "value": "continuous"},
        {"label": "Discr.", "value": "discrete"},
        {"label": "Rank", "value": "rank"},
    ]
    assert not any(isinstance(c, dcc.Slider) for c in _walk_components(grid))
    title, summary = coverage.children[0].children[0].children
    assert title == "Search space coverage"
    assert summary.id == f"{analysis.COVERAGE_PANEL_ID}-summary"
    assert "two-dimensional-coverage-card" in coverage.className
    assert not any(isinstance(c, dbc.Button) for c in _walk_components(coverage))
    assert any(
        getattr(c, "id", None) == analysis.COVERAGE_PANEL_ID for c in _walk_components(coverage)
    )
    heading, cost_grid = cost.children
    assert heading.children == "Cost Analyses"
    assert [graph.id for graph in _walk_components(cost_grid) if isinstance(graph, dcc.Graph)] == [
        "cost-two-dimensional-interaction-importance",
        analysis.COST_GRAPH_ID,
    ]
    assert len(cost_grid.children) == 2
    assert not any(isinstance(c, dbc.Button) for c in _walk_components(cost_grid.children[0]))
    cost_plot = cost_grid.children[1]
    (cost_modes,) = [c for c in _walk_components(cost_plot) if isinstance(c, dbc.RadioItems)]
    assert cost_modes.id == analysis.COST_VIEW_ID
    assert cost_modes.value == "continuous"
    assert cost_modes.options == [
        {"label": "Cont.", "value": "continuous"},
        {"label": "Discr.", "value": "discrete"},
        {"label": "Rank", "value": "rank"},
        {"label": "Best trial", "value": "performance"},
        {"label": "Elite", "value": "elite"},
        {"label": "Contour", "value": "median"},
    ]


def test_coverage_projection_follows_selected_pair_and_shared_bin_count(monkeypatch):
    import lighthouse

    callbacks = {}

    def callback(*args, **kwargs):
        def register(function):
            callbacks[function.__name__] = function
            return function

        return register

    configurations = [
        {"x": 0.25, "y": 0.75},
        {"x": 0.75, "y": 0.25},
        {"x": 0.5, "y": 0.5},
    ]
    run = SimpleNamespace(
        configspace=ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0)}),
        history=[
            SimpleNamespace(config_id=i, budget=1, seed=0, status=status, costs=[i, i * 2])
            for i, status in enumerate([Status.SUCCESS, Status.SUCCESS, Status.FAILED])
        ],
        get_config=lambda index: configurations[index],
        get_objective=lambda index: Objective(f"Objective{index}", optimize="upper"),
    )
    monkeypatch.setattr(
        lighthouse,
        "app",
        SimpleNamespace(callback=callback, clientside_callback=lambda *args, **kwargs: None),
        raising=False,
    )
    monkeypatch.setattr(
        lighthouse, "run_handler", SimpleNamespace(get_run=lambda _: run), raising=False
    )
    monkeypatch.setattr(analysis.DynamicPlugin, "register_callbacks", lambda self: None)
    plugin = object.__new__(analysis.TwoDimensionalAnalysis)
    plugin.register_callbacks.__wrapped__(plugin)
    render = callbacks["render_pair_coverage"]

    def performance(run_id, x, y, n_bins, objective_id):
        figure, title = callbacks["render_pair_view"](
            run_id, x, y, n_bins, objective_id, 0.1, "performance"
        )
        assert title == analysis.BEST_TRIAL_TITLE
        return figure

    for objective_id in (0, 1):
        figure = performance("run", "x", "y", 20, objective_id)
        assert all(trace.type == "heatmap" for trace in figure.data)
        values = np.asarray(figure.data[1].z)
        assert values.shape == (20, 20)
        assert values[15, 5] == 0
        assert values[5, 15] == (1 if objective_id == 0 else 2)
    background, trace = performance("run", "x", "y", 3, 0).data
    assert np.asarray(trace.z).shape == (3, 3)
    assert [color for _, color in trace.colorscale] == [
        color for _, color in get_colorscale("Viridis")
    ]
    assert background.colorscale[0][1] == "#e7d3b2"
    assert performance("run", "x", "y", 4, None) == {}

    for x, y in [("x", "y"), ("y", "x")]:
        for n_bins in (3, 7, 20):
            graph, summary = render("run", x, y, n_bins)
            (density,) = graph.figure.data
            assert density.type == "heatmap"
            assert density.colorbar.orientation == "v"
            assert density.colorbar.x == 1
            assert density.colorbar.title.text == "Trials per cell"
            assert density.colorbar.title.side == "right"
            assert density.colorbar.ticktext == ("0 · Empty", "1", "2–3", "4+")
            assert not graph.figure.layout.annotations
            assert np.asarray(density.z).shape == (n_bins, n_bins)
            counts = np.asarray(density.customdata, dtype=object)[:, :, 2].astype(int)
            assert counts.sum() == 2
            for configuration in configurations[:2]:
                assert (
                    counts[int(configuration[y] * n_bins), int(configuration[x] * n_bins)] >= 1
                )
            total = n_bins * n_bins
            empty = int(np.count_nonzero(counts == 0))
            assert summary == f" · Empty cells: {empty / total:.1%} ({empty} / {total})"
            assert graph.figure.layout.xaxis.title.text == x
            assert graph.figure.layout.yaxis.title.text == y
            if n_bins == 20:
                layout = graph.figure.layout
                assert layout.height - layout.margin.t - layout.margin.b >= 300
                assert graph.style["height"] == f"{layout.height}px"
                for axis in (layout.xaxis, layout.yaxis):
                    assert len(axis.tickvals) <= 5
                    assert axis.tickvals[0] == 0
                    assert axis.tickvals[-1] == 19
                    assert axis.tickangle == 0
                    assert axis.automargin is False
                assert density.customdata[19][19][0]
                assert density.customdata[19][19][1]

    for run_id, x, y in [
        (None, "x", "y"),
        ("run", None, "y"),
        ("run", "x", "x"),
        ("run", "x", "old"),
    ]:
        assert render(run_id, x, y, 4) == ([], "")
    for bins in (None, 0, 21):
        assert render("run", "x", "y", bins) == ([], "")


@pytest.mark.parametrize(
    ("optimize", "objective_id", "best"),
    [("lower", 0, 2), ("upper", 0, 5), ("lower", 1, 20), ("upper", 1, 50)],
)
def test_cell_performance_uses_best_finite_successful_trial(optimize, objective_id, best):
    configurations = [
        {"x": 0.1, "y": 0.1},
        {"x": 0.2, "y": 0.1},
        {"x": 0.1, "y": 0.1},
        {"x": 0.9, "y": 0.9},
        {"x": 0.9, "y": 0.1},
    ]
    costs = [[5, 50], [2, 20], [-100, 1000], [None, np.nan], [np.inf, -np.inf]]
    run = SimpleNamespace(
        configspace=ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0)}),
        history=[
            SimpleNamespace(
                config_id=i,
                budget=1,
                seed=0,
                status=Status.FAILED if i == 2 else Status.SUCCESS,
                costs=values,
            )
            for i, values in enumerate(costs)
        ],
        get_config=lambda index: configurations[index],
        get_objective=lambda index: Objective(f"Objective{index}", optimize=optimize),
    )

    figure, description = analysis._pair_coverage(run, "x", "y", 2, objective_id)
    background, trace = figure.data
    values = np.asarray(trace.z)

    assert values.shape == (2, 2)
    assert values[0, 0] == best
    assert np.isfinite(values).sum() == 1
    assert trace.customdata[0][0][2] == 2
    assert trace.reversescale == (optimize == "lower")
    assert trace.colorbar.orientation == "v"
    assert trace.colorbar.x == 1
    assert trace.colorbar.title.side == "right"
    assert trace.colorbar.title.text == f"Objective{objective_id} · Best trial"
    assert not figure.layout.annotations
    assert trace.hoverongaps is False
    assert background.showscale is False
    assert background.colorscale[0][1] == "#e7d3b2"
    assert description == ""


def test_cost_callbacks_show_duration_of_best_trial(monkeypatch, tmp_path):
    import lighthouse

    callbacks = {}

    def callback(*args, **kwargs):
        def register(function):
            callbacks[function.__name__] = function
            return function

        return register

    run = OptunaRun(
        "timed study",
        configspace=ConfigurationSpace(space={"x": ["a", "b"], "y": ["low", "high"]}),
        objectives=[Objective("Score", optimize="upper"), Objective("Time")],
    )
    for seed, (x, y, score, duration, status) in enumerate(
        [
            ("a", "low", 90, 3.125, Status.SUCCESS),
            ("a", "low", 100, 7.25, Status.SUCCESS),
            ("b", "high", 200, 10, Status.SUCCESS),
            ("b", "high", 300, None, Status.SUCCESS),
            ("b", "high", 400, -1, Status.SUCCESS),
            ("a", "low", None, 1, Status.FAILED),
        ]
    ):
        run.add(
            costs=[score, duration],
            config={"x": x, "y": y},
            seed=seed,
            budget=0,
            end_time=max(duration or 0, 0),
            status=status,
        )
    monkeypatch.setattr(
        lighthouse,
        "app",
        SimpleNamespace(callback=callback, clientside_callback=lambda *args, **kwargs: None),
        raising=False,
    )
    monkeypatch.setattr(
        lighthouse, "run_handler", SimpleNamespace(get_run=lambda _: run), raising=False
    )
    monkeypatch.setattr(analysis.DynamicPlugin, "register_callbacks", lambda self: None)
    plugin = object.__new__(analysis.TwoDimensionalAnalysis)
    plugin.register_callbacks.__wrapped__(plugin)

    render_duration = callbacks["render_duration_view"]
    scatter, title = render_duration("run", "x", "y", 4, 0, 0.25, "continuous")
    assert title == "Observed trials"
    assert scatter.data[0].type == "scattergl"
    marker = scatter.data[0].marker
    assert list(marker.color) == [10, 7.25, 3.125]
    assert marker.colorbar.title.text == "Trial duration [s]"
    assert marker.reversescale
    assert [color for _, color in marker.colorscale] == [
        color for _, color in get_colorscale("Viridis")
    ]
    discrete, title = render_duration("run", "x", "y", 4, 0, 0.25, "discrete")
    assert title == "Observed trials"
    assert discrete.data[0].marker.colorbar.ticktext[-1] == "Top 10%"
    rank, title = render_duration("run", "x", "y", 4, 0, 0.25, "rank")
    assert title == "Observed trials"
    assert rank.data[0].marker.colorbar.title.text == "Trial rank"
    elite, title = render_duration("run", "x", "y", 4, 0, 0.25, "elite")
    assert title == "Elite enrichment (1x = Baseline)"
    assert elite.data[0].z[0][0] == 2
    assert "Elite threshold: 5.1875 s" in elite.data[0].hovertemplate
    assert elite.data[0].colorbar.title.text == "Elite enrichment"
    assert elite.data[0].colorbar.ticksuffix == "×"
    assert all(annotation.text != "Elite enrichment" for annotation in elite.layout.annotations)
    median, title = render_duration("run", "x", "y", 4, 0, 0.25, "median")
    assert title == "Empirical duration median contour"
    assert median.data[0].z[0][0] == (3.125 + 7.25) / 2
    assert median.data[0].z[1][1] == 10
    assert median.data[0].colorbar.title.text == "Trial duration [s]"
    assert not median.layout.annotations
    for figure in (elite, median):
        colorbar = figure.data[0].colorbar
        assert colorbar.orientation == "v"
        assert colorbar.x == 1
        assert colorbar.title.side == "right"

    best, title = render_duration("run", "x", "y", 4, 0, 0.25, "performance")
    assert title == analysis.BEST_TRIAL_DURATION_TITLE
    best_duration = best.data[1]
    assert best_duration.z[0][0] == 7.25
    assert np.isnan(best_duration.z[1][1])
    assert best_duration.colorbar.title.text == "Trial duration [s] · Best trial"
    assert best_duration.reversescale
    assert best_duration.colorscale == marker.colorscale

    render_pair_view = callbacks["render_pair_view"]
    render_figure = Mock(wraps=plugin._pair_analysis_figure)
    monkeypatch.setattr(plugin, "_pair_analysis_figure", render_figure)
    for mode, heading in (
        ("elite", "Elite enrichment (1x = Baseline)"),
        ("median", "Empirical objective median contour"),
    ):
        figure, title = render_pair_view("run", "x", "y", 4, 0, 0.25, mode)
        assert title == heading
        assert figure.data[0].type == "heatmap"
        colorbar = figure.data[0].colorbar
        assert colorbar.orientation == "v"
        assert colorbar.x == 1
        assert colorbar.title.side == "right"
    assert [call.args[-1] for call in render_figure.call_args_list] == ["elite", "median"]

    surface = Mock(return_value=figure)
    monkeypatch.setattr(analysis, "_interaction_surface_figure", surface)
    interaction, title = render_pair_view("run", "x", "y", 4, 0, None, "interaction")
    assert interaction is figure
    assert title == analysis.INTERACTION_SURFACE_TITLE
    surface.assert_called_once_with(run, run.get_objective(0), "x", "y", 4)

    evaluator = SimpleNamespace(
        screen_interactions=lambda *args, **kwargs: [
            {"members": ["x", "y"], "score": 0.1, "status": "Stable"}
        ]
    )
    get_cached = Mock(return_value=(evaluator, tmp_path / "model.pkl"))
    monkeypatch.setattr(analysis, "get_cached_fanova", get_cached)
    monkeypatch.setattr(analysis, "save_cached_fanova", Mock())
    figure = callbacks["calculate_cost_interactions"](["run", "x", "y", 0], None)
    screened_run, objective, *_ = get_cached.call_args.args
    assert [trial.costs[1] for trial in screened_run.history] == [3.125, 7.25, 10]
    assert len(run.history) == 6
    assert objective.name == "Time"
    assert figure.layout.shapes[0].line.width == 2


def test_dense_empirical_axes_match_coverage_label_style():
    x = UniformFloatHyperparameter("x", lower=0.25, upper=25, log=True)
    y = UniformFloatHyperparameter("y", lower=0.01, upper=1, log=True)
    trials = pd.DataFrame(
        {
            "hyperparameter_1": np.geomspace(0.25, 25, 21),
            "hyperparameter_2": np.geomspace(0.01, 1, 21),
            "objective": np.linspace(0, 1, 21),
        }
    )
    _, x_groups, y_groups, threshold, _, rows = analysis._summarize_pair(
        trials, x, y, "lower", 0.1, 20
    )
    x_axes = [analysis._axis_descriptor(group, x) for group in x_groups]
    y_axes = [analysis._axis_descriptor(group, y) for group in y_groups]
    figures = [
        analysis._elite_enrichment_figure(
            pd.DataFrame(rows),
            [axis["label"] for axis in x_axes],
            [axis["label"] for axis in y_axes],
            "x",
            "y",
            threshold,
            0.1,
        ),
        analysis._objective_median_figure(
            pd.DataFrame(rows), x_axes, y_axes, x, y, "x", "y", "Loss", "lower"
        ),
    ]
    assert len(x_axes) == len(y_axes) == 20
    for figure in figures:
        assert figure.layout.margin.l == 100
        assert figure.layout.margin.r == 20
        assert figure.layout.margin.b == analysis.PANEL_BOTTOM_MARGIN
        for axis in (figure.layout.xaxis, figure.layout.yaxis):
            assert len(axis.tickvals) == 5
            assert all("<br>" in label for label in axis.ticktext)
            assert axis.tickangle == 0
            assert axis.tickfont.size == 10
            assert axis.title.standoff == 10
            assert axis.automargin is False
    assert figures[1].layout.xaxis.type == figures[1].layout.yaxis.type == "log"


def test_coverage_keeps_unobserved_categories_and_integer_values():
    configspace = ConfigurationSpace(space={"category": ["a", "b", "c"], "integer": (1, 4)})
    run = SimpleNamespace(
        configspace=configspace,
        history=[SimpleNamespace(config_id=0, budget=1, seed=0, status=Status.SUCCESS)],
        get_config=lambda _: {"category": "a", "integer": 1},
    )

    figure, description = analysis._pair_coverage(run, "category", "integer", 20)
    assert np.asarray(figure.data[0].z).shape == (4, 3)
    assert description == "Empty cells: 91.7% (11 / 12)"
    assert list(figure.layout.xaxis.ticktext) == ["a", "b", "c"]
    assert list(figure.layout.yaxis.ticktext) == ["1", "2", "3", "4"]


def test_coverage_logarithmic_bins_cover_full_configured_space():
    configspace = ConfigurationSpace()
    configspace.add(
        [
            UniformFloatHyperparameter("x", lower=1, upper=10000, log=True),
            UniformFloatHyperparameter("y", lower=0, upper=1),
        ]
    )
    run = SimpleNamespace(
        configspace=configspace,
        history=[SimpleNamespace(config_id=0, budget=1, seed=0, status=Status.SUCCESS)],
        get_config=lambda _: {"x": 100, "y": 1},
    )

    figure, description = analysis._pair_coverage(run, "x", "y", 4)
    assert list(figure.layout.xaxis.ticktext) == [
        "1 –<br>10",
        "10 –<br>100",
        "100 –<br>1000",
        "1000 –<br>1e+04",
    ]
    counts = np.asarray(figure.data[0].customdata, dtype=object)[:, :, 2].astype(int)
    assert counts.sum() == counts[3, 2] == 1
    assert description == "Empty cells: 93.8% (15 / 16)"


def test_interaction_heatmap_uses_shared_screening_and_shows_each_pair_once(monkeypatch, tmp_path):
    objective = Objective("Loss")
    configspace = ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0), "z": ["a", "b"]})
    run = SimpleNamespace(
        configspace=configspace,
        get_objective=lambda objective_id: objective,
        get_highest_budget=lambda: 42,
    )
    rows = [
        {"members": ["x", "y"], "score": 0.25, "status": "Stable"},
        {"members": ["x", "z"], "score": 0.0001, "status": "Coarse"},
        {"members": ["y", "z"], "score": 0.1, "status": "Refine recommended"},
    ]
    evaluator = SimpleNamespace(screen_interactions=Mock(return_value=rows))
    model_path = tmp_path / "model.pkl"
    get_cached = Mock(return_value=(evaluator, model_path))
    save_cached = Mock()
    monkeypatch.setattr(analysis, "get_cached_fanova", get_cached)
    monkeypatch.setattr(analysis, "save_cached_fanova", save_cached)

    figure = analysis._interaction_importance_figure(run, 0)

    get_cached.assert_called_once_with(
        run, objective, 42, 10, config.CACHE_DIR / "interaction_models"
    )
    evaluator.screen_interactions.assert_called_once_with(["x", "y", "z"], top_k=5)
    save_cached.assert_called_once_with(evaluator, model_path)
    heatmap = figure.data[0]
    assert list(heatmap.x) == list(heatmap.y) == ["x", "y", "z"]
    assert list(map(list, heatmap.z)) == [
        [None, 0.25, 0.0001],
        [None, None, 0.1],
        [None, None, None],
    ]
    assert heatmap.customdata[1][2] == "Refine recommended"
    assert heatmap.hoverongaps is False
    assert heatmap.showscale is False
    assert heatmap.opacity == 0
    assert figure.layout.xaxis.side == "top"
    assert figure.layout.yaxis.range == (2.5, -0.5)
    assert [annotation.text for annotation in figure.layout.annotations[:3]] == [
        "25.00%",
        "0.01%",
        "10.00%",
    ]
    assert all(annotation.font.size == 12 for annotation in figure.layout.annotations[:3])
    assert figure.layout.meta["interaction_pairs"] == [["x", "y"], ["x", "z"], ["y", "z"]]
    assert all(shape.type == "path" for shape in figure.layout.shapes[:3])
    assert figure.layout.shapes[0].fillcolor == "rgb(237, 218, 80)"
    assert figure.layout.shapes[1].fillcolor == "rgb(237, 240, 243)"
    assert all(annotation.text != "3 pairs" for annotation in figure.layout.annotations)
    scores = heatmap.z
    analysis._highlight_interaction_pair(figure, "y", "x")
    assert [shape.line.width for shape in figure.layout.shapes[:3]] == [2, 0, 0]
    analysis._highlight_interaction_pair(figure, "z", "y")
    assert [shape.line.width for shape in figure.layout.shapes[:3]] == [0, 0, 2]
    assert figure.data[0].z == scores


def test_interaction_screening_removes_constants_without_mutating_run(monkeypatch, tmp_path):
    configspace = ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0)})
    configspace.add(Constant("fixed", 1))
    configurations = {7: {"x": 0.25, "y": 0.75, "fixed": 1}}
    run = SimpleNamespace(
        configspace=configspace,
        configs=configurations,
        get_objective=lambda _: Objective("Loss"),
        get_highest_budget=lambda: 1,
    )
    evaluator = SimpleNamespace(
        screen_interactions=lambda *args, **kwargs: [
            {"members": ["x", "y"], "score": 0.1, "status": "Stable"}
        ]
    )
    get_cached = Mock(return_value=(evaluator, tmp_path / "model.pkl"))
    monkeypatch.setattr(analysis, "get_cached_fanova", get_cached)
    monkeypatch.setattr(analysis, "save_cached_fanova", Mock())

    figure = analysis._interaction_importance_figure(run, 0)

    screened_run = get_cached.call_args.args[0]
    assert list(screened_run.configspace) == ["x", "y"]
    assert screened_run.configs == {7: {"x": 0.25, "y": 0.75}}
    assert run.configspace is configspace
    assert run.configs is configurations
    assert "fixed" in run.configspace
    assert "fixed" not in figure.data[0].x


@pytest.mark.parametrize("optimize, effect", [("upper", 4), ("lower", -4), ("upper", 0)])
def test_interaction_surface_reuses_forest_and_removes_main_effects(
    monkeypatch, tmp_path, optimize, effect
):
    monkeypatch.setattr(analysis, "config", SimpleNamespace(CACHE_DIR=tmp_path))
    space = ConfigurationSpace(space={"x": ["a", "b"], "fixed": Constant("fixed", 1)})
    space.add(UniformFloatHyperparameter("y", lower=1, upper=1000, log=True))
    run = OptunaRun("study", configspace=space, objectives=[Objective("Score", optimize=optimize)])
    for seed in range(20):
        for i, x in enumerate(["a", "b"]):
            for j, y in enumerate([1.0, 1000.0]):
                score = 100 + 10 * i + 20 * j + abs(effect) * (2 * i - 1) * (2 * j - 1)
                run.add(
                    costs=[score], config={"x": x, "y": y, "fixed": 1}, seed=seed, budget=0
                )
    analysis._interaction_importance_figure(run, 0)
    calculate = Mock(side_effect=AssertionError("The cached forest should be reused."))
    monkeypatch.setattr(analysis.fANOVA, "calculate", calculate)

    figure = analysis._interaction_surface_figure(run, run.get_objective(0), "x", "y", 4)

    trace = figure.data[0]
    assert list(trace.x) == ["a", "b"]
    np.testing.assert_allclose(trace.y, [1, 10, 100, 1000])
    assert figure.layout.xaxis.type == "category"
    assert figure.layout.yaxis.type == "log"
    values = np.asarray(trace.z)
    np.testing.assert_allclose(values[:, 0], -values[:, 1], atol=1e-12)
    np.testing.assert_allclose(values[0] - values[-1], [2 * effect, -2 * effect], atol=1e-12)
    if effect:
        assert values[0, 0] * effect > 0 > values[-1, 0] * effect
    else:
        assert not values.any()
    assert trace.zmax == -trace.zmin
    assert 0 in trace.colorbar.tickvals
    calculate.assert_not_called()


@pytest.mark.parametrize("event", ["interaction_cell", "cost_interaction_cell"])
def test_heatmap_click_selects_both_axes_through_dependency_updates(event):
    plugin = object.__new__(analysis.TwoDimensionalAnalysis)
    run = SimpleNamespace(
        configspace=ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0)}),
        get_objectives=lambda: [Objective("Loss")],
        get_objective_id=lambda _: 0,
    )
    inputs = plugin.load_inputs()
    inputs.update(plugin.load_input_updates({event: {"points": [{"x": "y", "y": "x"}]}}))

    updated = plugin.load_dependency_inputs(run, {}, inputs)

    assert plugin.input_update_inputs == (
        ("interaction_cell", analysis.INTERACTION_GRAPH_ID, "clickData"),
        ("cost_interaction_cell", "cost-two-dimensional-interaction-importance", "clickData"),
    )
    assert updated["hyperparameter_name_1"]["value"] == "y"
    assert updated["hyperparameter_name_2"]["value"] == "x"
    for click in (None, {"points": []}, {"points": [{"x": "x", "y": "x"}]}):
        assert plugin.load_input_updates({event: click}) == {}


def test_interaction_callback_calculates_automatically_for_each_study_and_objective(monkeypatch):
    import lighthouse

    callbacks = {}
    dependencies = {}

    def callback(*args, **kwargs):
        def register(function):
            callbacks[function.__name__] = function
            dependencies[function.__name__] = args[1]
            return function

        return register

    run = object()
    clientside_callback = Mock()
    monkeypatch.setattr(
        lighthouse,
        "app",
        SimpleNamespace(callback=callback, clientside_callback=clientside_callback),
        raising=False,
    )
    monkeypatch.setattr(
        lighthouse, "run_handler", SimpleNamespace(get_run=lambda _: run), raising=False
    )
    monkeypatch.setattr(analysis.DynamicPlugin, "register_callbacks", lambda self: None)
    plugin = object.__new__(analysis.TwoDimensionalAnalysis)
    plugin.register_callbacks.__wrapped__(plugin)
    for callback_name in ("calculate_interactions", "calculate_cost_interactions"):
        assert dependencies[callback_name].component_id == analysis.INTERACTION_SELECTION_ID
    _, gate, empirical_inputs, _ = clientside_callback.call_args_list[0].args
    assert gate.component_id == analysis.INTERACTION_SELECTION_ID
    assert [(item.component_id, item.component_property) for item in empirical_inputs] == [
        (plugin.get_internal_output_id("trials_graph"), "figure"),
        (analysis.PAIR_VIEW_GRAPH_ID, "figure"),
        (analysis.COVERAGE_PANEL_ID, "children"),
        (analysis.COST_GRAPH_ID, "figure"),
    ]

    def calculate(run_id, x, y, objective_id, current):
        return callbacks["calculate_interactions"]([run_id, x, y, objective_id], current)

    figure = analysis.go.Figure(analysis.go.Heatmap(z=[[0.1]]))
    figure.add_shape(type="rect", x0=0, x1=1, y0=0, y1=1, line={"width": 0})
    figure.update_layout(meta={"interaction_pairs": [["x", "y"]]})
    screening = Mock(return_value=figure)
    monkeypatch.setattr(analysis, "_interaction_importance_figure", screening)

    assert not calculate(None, "x", "y", 0, None).data
    assert not calculate("run-id", "x", "y", None, None).data
    screening.assert_not_called()

    assert calculate("run-id", "x", "y", 0, None) is figure
    screening.assert_called_once_with(run, 0)
    assert figure.layout.shapes[0].line.width == 2
    updated = calculate("run-id", "z", "y", 0, figure.to_plotly_json())
    assert updated.layout.shapes[0].line.width == 0
    screening.assert_called_once()

    calculate("run-id", "x", "y", 1, figure.to_plotly_json())
    screening.assert_called_with(run, 1)
    calculate("another-run", "x", "y", 1, figure.to_plotly_json())
    assert screening.call_count == 3

    screening.side_effect = RuntimeError("No trees with finite positive variance")
    failed = calculate("run-id", "x", "y", 0, figure.to_plotly_json())
    assert not failed.data
    assert "No trees with finite positive variance" in failed.layout.annotations[0].text


def test_dependencies_exclude_time_and_enforce_distinct_hyperparameters():
    objectives = [Objective("Loss"), Objective("Accuracy", optimize="upper"), Objective("Time")]
    configspace = ConfigurationSpace(space={"x": (0.0, 1.0), "y": (1, 5), "kind": ["a", "b"]})

    class DependencyRun:
        def get_objectives(self):
            return objectives

        def get_objective_id(self, objective):
            return objectives.index(objective)

    run = DependencyRun()
    run.configspace = configspace
    inputs = {
        "objective_id": {"value": None},
        "hyperparameter_name_1": {"value": "x"},
        "hyperparameter_name_2": {"value": "x"},
        "elite_proportion": {"value": 0.2},
    }

    result = analysis.TwoDimensionalAnalysis.load_dependency_inputs(
        object.__new__(analysis.TwoDimensionalAnalysis),
        run,
        {},
        inputs,
    )

    assert [option["label"] for option in result["objective_id"]["options"]] == [
        "Loss",
        "Accuracy",
    ]
    assert result["hyperparameter_name_1"]["value"] == "x"
    assert result["hyperparameter_name_2"]["value"] != "x"
    assert "x" not in [option["value"] for option in result["hyperparameter_name_2"]["options"]]
    assert result[analysis.BIN_COUNT_INPUT]["value"] == analysis.N_BINS


def test_numeric_grouping_uses_four_linear_or_logarithmic_bins():
    linear = UniformFloatHyperparameter("linear", lower=1.0, upper=101.0)
    logarithmic = UniformFloatHyperparameter("logarithmic", lower=1.0, upper=10000.0, log=True)

    linear_groups = analysis_utils._group_parameter_values(
        pd.Series([1.0, 21.0, 41.0, 61.0, 101.0]),
        linear,
        n_bins=4,
        discrete_numeric=True,
    )
    logarithmic_groups = analysis_utils._group_parameter_values(
        pd.Series([1.0, 10.0, 100.0, 1000.0, 10000.0]),
        logarithmic,
        n_bins=4,
        discrete_numeric=True,
    )

    assert len(linear_groups.cat.categories) == 4
    assert len(logarithmic_groups.cat.categories) == 4
    assert 26.0 in linear_groups.cat.categories[0]
    assert 10.0 in logarithmic_groups.cat.categories[0]


def test_logarithmic_group_coordinate_stays_inside_positive_domain():
    hyperparameter = UniformFloatHyperparameter(
        "gamma",
        lower=0.0001,
        upper=20.0,
        log=True,
    )
    # pandas expands the first interval below zero for include_lowest=True.
    group = pd.Interval(-0.0009, 0.00211, closed="right")

    coordinate = analysis._group_coordinate(group, hyperparameter)

    assert coordinate == pytest.approx(np.sqrt(hyperparameter.lower * group.right))
    assert coordinate > 0

    # Previously cached analyses can still contain the invalid zero coordinate.
    assert analysis._contour_coordinates(
        [{"coordinate": 0.0}, {"coordinate": 0.01}],
        hyperparameter,
    ) == pytest.approx([hyperparameter.lower, 0.01])


def test_axis_groups_trim_empty_edges_but_keep_internal_gaps():
    groups = pd.Series(
        pd.Categorical(
            ["used-1", "used-2"],
            categories=["empty-edge", "used-1", "empty-middle", "used-2"],
            ordered=True,
        )
    )

    assert analysis._observed_categories(groups) == [
        "used-1",
        "empty-middle",
        "used-2",
    ]


@pytest.mark.parametrize(
    ("optimize", "objectives", "expected_threshold", "expected_quantiles"),
    [
        ("upper", [10.0, 9.0, 8.0, 7.0], 8.5, [1.0, 0.75, 0.5, 0.25]),
        ("lower", [1.0, 2.0, 3.0, 4.0], 2.5, [1.0, 0.75, 0.5, 0.25]),
    ],
)
def test_pair_summary_honors_objective_direction(
    optimize,
    objectives,
    expected_threshold,
    expected_quantiles,
):
    hp1 = CategoricalHyperparameter("x", choices=["a", "b"])
    hp2 = CategoricalHyperparameter("y", choices=["c", "d"])
    trials = pd.DataFrame(
        {
            "trial_number": range(4),
            "hyperparameter_1": ["a", "a", "b", "b"],
            "hyperparameter_2": ["c", "d", "c", "d"],
            "objective": objectives,
        }
    )

    summarized, x_groups, y_groups, threshold, elite_count, cells = analysis._summarize_pair(
        trials,
        hp1,
        hp2,
        optimize,
        0.5,
    )

    assert threshold == pytest.approx(expected_threshold)
    assert elite_count == 2
    assert summarized["objective_rank"].tolist() == pytest.approx([1, 2, 3, 4])
    assert summarized["rank_quantile"].tolist() == pytest.approx(expected_quantiles)
    assert x_groups == ["a", "b"]
    assert y_groups == ["c", "d"]
    assert sum(cell["elite"] for cell in cells) == 2
    assert [cell["elite_enrichment"] for cell in cells] == pytest.approx([2.0, 2.0, 0.0, 0.0])


def test_elite_threshold_ties_are_all_included_and_joint_gaps_remain_empty():
    hp1 = CategoricalHyperparameter("x", choices=["a", "b"])
    hp2 = CategoricalHyperparameter("y", choices=["c", "d"])
    trials = pd.DataFrame(
        {
            "trial_number": range(4),
            "hyperparameter_1": ["a", "a", "b", "b"],
            "hyperparameter_2": ["c", "d", "c", "c"],
            "objective": [10.0, 9.0, 9.0, 0.0],
        }
    )

    _, x_groups, y_groups, threshold, elite_count, cells = analysis._summarize_pair(
        trials,
        hp1,
        hp2,
        "upper",
        0.5,
    )
    matrix = analysis._cell_matrix(
        pd.DataFrame(cells),
        [str(group) for group in x_groups],
        [str(group) for group in y_groups],
        "elite_rate_pct",
    )

    assert threshold == pytest.approx(9.0)
    assert elite_count == 3
    assert matrix[1][1] is None


def test_process_keeps_repeated_configurations_and_original_trial_numbers():
    objective = Objective("Accuracy", optimize="upper")
    configspace = ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0)})
    history = [
        Trial(0, 0, -1, [0.8], 0.0, 0.0, 1.0, Status.SUCCESS, {"optuna_trial_number": 4}),
        Trial(0, 0, -1, [0.9], 0.0, 1.0, 2.0, Status.SUCCESS, {"optuna_trial_number": 9}),
    ]
    run = SimpleNamespace(
        history=history,
        configspace=configspace,
        get_config=lambda _config_id: {"x": 0.5, "y": 0.75},
        get_objective=lambda _objective_id: objective,
    )

    outputs = analysis.TwoDimensionalAnalysis.process(
        run,
        {
            "objective_id": 0,
            "hyperparameter_name_1": "x",
            "hyperparameter_name_2": "y",
            "elite_proportion": 0.5,
        },
    )

    assert [trial["trial_number"] for trial in outputs["trials"]] == [4, 9]


def test_feature_changes_reuse_the_objective_wide_trial_table():
    objective = Objective("Accuracy", optimize="upper")
    configspace = ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0), "z": (0.0, 1.0)})
    configurations = {
        0: {"x": 0.1, "y": 0.2, "z": 0.3},
        1: {"x": 0.4, "y": 0.5, "z": 0.6},
    }

    class CachedRun:
        id = "cached-run"
        latest_change = 1.0
        configs = configurations
        history = [
            Trial(0, 0, -1, [0.8], 0.0, 0.0, 1.0, Status.SUCCESS, {}),
            Trial(1, 0, -1, [0.9], 0.0, 1.0, 2.0, Status.SUCCESS, {}),
        ]

        def __init__(self):
            self.configspace = configspace

        def get_objective(self, _objective_id):
            return objective

        def get_config(self, _config_id):
            raise AssertionError("stored configurations should be read without reconstruction")

    run = CachedRun()
    analysis_utils._TRIAL_TABLE_CACHE.clear()
    first_table = analysis_utils._get_trial_table(run, 0)
    second_table = analysis_utils._get_trial_table(run, 0)

    assert first_table is second_table
    assert list(first_table.columns) == [
        "trial_number",
        "objective",
        "x",
        "y",
        "z",
        "objective_rank",
        "rank_quantile",
    ]
    assert analysis._collect_trials(run, 0, ["x", "y"])["x"].tolist() == [0.1, 0.4]
    assert analysis._collect_trials(run, 0, ["x", "z"])["z"].tolist() == [0.3, 0.6]

    run.latest_change = 2.0
    refreshed_table = analysis_utils._get_trial_table(run, 0)
    assert refreshed_table is not first_table
    assert all(":2.0:" in key[1] for key in analysis_utils._TRIAL_TABLE_CACHE)


def test_shared_bin_count_feeds_enrichment_and_contour(monkeypatch):
    monkeypatch.setattr(analysis, "save_image", lambda *_args: None)
    objective = Objective("Accuracy", optimize="upper")
    configspace = ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0)})
    configurations = [{"x": x / 5, "y": y / 5} for y in range(6) for x in range(6)]
    history = [
        Trial(
            index,
            0,
            -1,
            [float(index)],
            0.0,
            0.0,
            float(index),
            Status.SUCCESS,
            {"optuna_trial_number": index},
        )
        for index in range(len(configurations))
    ]
    run = SimpleNamespace(
        history=history,
        configspace=configspace,
        get_config=lambda config_id: configurations[config_id],
        get_objective=lambda _objective_id: objective,
    )
    inputs = {
        "objective_id": 0,
        "hyperparameter_name_1": "x",
        "hyperparameter_name_2": "y",
        "elite_proportion": 0.25,
        analysis.BIN_COUNT_INPUT: 5,
    }

    outputs = analysis.TwoDimensionalAnalysis.process(run, inputs)
    _, enrichment_figure, contour_figure = analysis.TwoDimensionalAnalysis.load_outputs(
        run,
        inputs,
        outputs,
    )

    assert len(outputs["axis_1"]) == 5
    assert len(outputs["axis_2"]) == 5
    assert all(axis["kind"] == "interval" for axis in outputs["axis_1"])
    assert all(axis["lower"] < axis["upper"] for axis in outputs["axis_1"])
    assert np.asarray(enrichment_figure.data[0].z).shape == (5, 5)
    assert np.asarray(contour_figure.data[0].z).shape == (7, 7)
    assert contour_figure.data[0].x[0] == pytest.approx(outputs["axis_1"][0]["lower"])
    assert contour_figure.data[0].x[-1] == pytest.approx(outputs["axis_1"][-1]["upper"])
    assert contour_figure.data[0].y[0] == pytest.approx(outputs["axis_2"][0]["lower"])
    assert contour_figure.data[0].y[-1] == pytest.approx(outputs["axis_2"][-1]["upper"])
    assert len(contour_figure.layout.xaxis.tickvals) == 5
    assert len(contour_figure.layout.yaxis.tickvals) == 5


def test_numeric_outputs_use_contour_and_preserve_missing_cells(monkeypatch):
    monkeypatch.setattr(analysis, "save_image", lambda *_args: None)
    objective = Objective("Accuracy", optimize="upper")
    run = SimpleNamespace(
        configspace={
            "x": UniformFloatHyperparameter("x", lower=1.0, upper=100.0, log=True),
            "y": UniformFloatHyperparameter("y", lower=0.0, upper=10.0),
        },
        get_objective=lambda _objective_id: objective,
    )
    inputs = {
        "objective_id": 0,
        "hyperparameter_name_1": "x",
        "hyperparameter_name_2": "y",
        "elite_proportion": 0.5,
    }
    outputs = {
        "trials": [
            {
                "trial_number": 1,
                "hyperparameter_1": 1.0,
                "hyperparameter_2": 0.0,
                "objective": 0.8,
                "objective_rank": 2.0,
                "rank_quantile": 0.5,
                "is_elite": False,
                "elite_rank": None,
            },
            {
                "trial_number": 2,
                "hyperparameter_1": 100.0,
                "hyperparameter_2": 10.0,
                "objective": 0.9,
                "objective_rank": 1.0,
                "rank_quantile": 1.0,
                "is_elite": True,
                "elite_rank": 1.0,
            },
        ],
        "cells": [
            {
                "group_1": "low-x",
                "group_2": "low-y",
                "n": 1,
                "elite": 0,
                "elite_rate_pct": 0.0,
                "elite_median_rank": None,
                "objective_median": 0.8,
            },
            {
                "group_1": "high-x",
                "group_2": "high-y",
                "n": 1,
                "elite": 1,
                "elite_rate_pct": 100.0,
                "elite_median_rank": 1.0,
                "objective_median": 0.9,
            },
        ],
        "axis_1": [
            {"label": "low-x", "coordinate": 1.0},
            {"label": "high-x", "coordinate": 100.0},
        ],
        "axis_2": [
            {"label": "low-y", "coordinate": 0.0},
            {"label": "high-y", "coordinate": 10.0},
        ],
        "elite_threshold": 0.85,
        "elite_count": 1,
    }

    trials_figure, elite_rate_figure, objective_figure = (
        analysis.TwoDimensionalAnalysis.load_outputs(
            run,
            inputs,
            outputs,
        )
    )

    assert trials_figure.data[0].type == "scattergl"
    assert trials_figure.layout.xaxis.type == "log"
    assert trials_figure.data[0].marker.reversescale is False
    assert list(trials_figure.data[0].marker.color) == pytest.approx([0.8, 0.9])
    assert elite_rate_figure.data[0].type == "heatmap"
    assert elite_rate_figure.data[0].z[0][1] is None
    assert elite_rate_figure.data[0].z[1][1] == pytest.approx(2.0)
    assert elite_rate_figure.data[0].zmax == pytest.approx(2.0)
    assert "Elite enrichment: %{z:.2f}×" in elite_rate_figure.data[0].hovertemplate
    assert "Elite rate: %{customdata[2]:.1f}%" in elite_rate_figure.data[0].hovertemplate
    assert elite_rate_figure.data[0].showscale is True
    assert elite_rate_figure.data[0].colorbar.title.text == "Elite enrichment"
    assert elite_rate_figure.data[0].colorbar.ticksuffix == "×"
    assert objective_figure.data[0].type == "contour"
    assert objective_figure.data[0].connectgaps is False
    assert objective_figure.data[0].z[0][1] is None
    assert objective_figure.layout.xaxis.type == "log"
    viridis_colors = [color for _, color in get_colorscale("Viridis")]
    assert [color for _, color in trials_figure.data[0].marker.colorscale] == viridis_colors
    assert elite_rate_figure.data[0].colorscale == objective_figure.data[0].colorscale
    trials_colorbar = trials_figure.data[0].marker.colorbar
    assert trials_colorbar.orientation == "v"
    assert trials_colorbar.x == 1
    assert trials_colorbar.lenmode == "fraction"
    assert trials_colorbar.len == 1
    assert trials_colorbar.ypad == 0
    assert trials_colorbar.title.side == "right"
    assert trials_figure.layout.height == analysis.TRIALS_PANEL_HEIGHT
    for figure in (elite_rate_figure, objective_figure):
        colorbar = figure.data[0].colorbar
        assert colorbar.orientation == "v"
        assert colorbar.x == 1
        assert colorbar.title.side == "right"
    assert trials_colorbar.title.text == "Accuracy"
    assert trials_figure.layout.annotations == ()
    assert objective_figure.data[0].colorbar.title.text == "Accuracy"
    assert objective_figure.layout.annotations == ()
    assert all(
        figure.layout.title.text is None
        for figure in (trials_figure, elite_rate_figure, objective_figure)
    )

    rank_inputs = {**inputs, "trial_color_mode": "rank"}
    rank_figure, _, _ = analysis.TwoDimensionalAnalysis.load_outputs(
        run,
        rank_inputs,
        outputs,
    )
    assert list(rank_figure.data[0].marker.color) == pytest.approx([2.0, 1.0])
    assert [color for _, color in rank_figure.data[0].marker.colorscale] == viridis_colors
    assert rank_figure.data[0].marker.reversescale is True
    assert rank_figure.data[0].marker.colorbar.title.text == "Trial rank"

    discrete_figure, _, _ = analysis.TwoDimensionalAnalysis.load_outputs(
        run, {**inputs, "trial_color_mode": "discrete"}, outputs
    )
    assert discrete_figure.layout.showlegend is False
    (discrete_trace,) = discrete_figure.data
    assert discrete_trace.marker.showscale is True
    assert discrete_trace.marker.colorbar.orientation == trials_colorbar.orientation
    assert discrete_trace.marker.colorbar.x == trials_colorbar.x
    assert discrete_trace.marker.colorbar.tickvals == (0, 1, 2, 3)
    assert discrete_trace.marker.colorbar.ticktext == (
        "Bottom 25%",
        "Middle 50%",
        "Next 15%",
        "Top 10%",
    )
    assert list(discrete_trace.x) == [1.0, 100.0]
    assert list(discrete_trace.marker.color) == [1, 3]
    assert [color for _, color in discrete_trace.marker.colorscale[::2]] == sample_colorscale(
        "Viridis", [0.0, 0.35, 0.66, 1.0]
    )
    for lower, upper in zip(
        discrete_trace.marker.colorscale[::2], discrete_trace.marker.colorscale[1::2]
    ):
        assert lower[1] == upper[1]
        assert upper[0] - lower[0] == pytest.approx(0.25)

    run.get_objective = lambda _: Objective("Accuracy", optimize="lower")
    figure, _, _ = analysis.TwoDimensionalAnalysis.load_outputs(
        run, {**inputs, "trial_color_scale": "Turbo"}, outputs
    )
    assert figure.data[0].marker.colorscale == trials_figure.data[0].marker.colorscale
    assert figure.data[0].marker.reversescale is True


@pytest.mark.parametrize("n_bins", [5, 6, 7])
@pytest.mark.parametrize("swap_axes", [False, True])
def test_enrichment_axes_stay_categorical_when_integer_bins_become_single_values(n_bins, swap_axes):
    hp1 = UniformFloatHyperparameter("learning_rate", 0.004, 0.08, log=True)
    hp2 = UniformIntegerHyperparameter("depth", 10, 15)
    trials = pd.DataFrame(
        {
            "trial_number": range(6),
            "hyperparameter_1": np.geomspace(0.004, 0.08, 6),
            "hyperparameter_2": range(10, 16),
            "objective": range(6),
        }
    )
    _, xs, ys, threshold, _, cells = analysis._summarize_pair(
        trials, hp1, hp2, "lower", 0.1, n_bins=n_bins
    )
    x_labels, y_labels = [str(x) for x in xs], [str(y) for y in ys]
    if n_bins >= 6:
        assert y_labels == [str(value) for value in range(10, 16)]
    else:
        assert all(isinstance(group, pd.Interval) for group in ys)
    cells = pd.DataFrame(cells)
    if swap_axes:
        x_labels, y_labels = y_labels, x_labels
        cells = cells.rename(columns={"group_1": "group_2", "group_2": "group_1"})
    figure = analysis._elite_enrichment_figure(cells, x_labels, y_labels, "x", "y", threshold, 0.1)
    assert figure.layout.xaxis.type == figure.layout.yaxis.type == "category"
    assert list(figure.data[0].x) == list(figure.layout.xaxis.categoryarray) == x_labels
    assert list(figure.data[0].y) == list(figure.layout.yaxis.categoryarray) == y_labels
    cell_labels = [a for a in figure.layout.annotations if a.yref != "paper"]
    assert all(0 <= a.x < len(x_labels) and 0 <= a.y < len(y_labels) for a in cell_labels)


def test_enrichment_distinguishes_observed_zero_from_an_empty_bin():
    cells = pd.DataFrame(
        [
            {
                "group_1": "observed-zero",
                "group_2": "row",
                "n": 10,
                "elite": 0,
                "elite_rate_pct": 0.0,
                "elite_median_rank": None,
            },
            {
                "group_1": "enriched",
                "group_2": "row",
                "n": 10,
                "elite": 2,
                "elite_rate_pct": 20.0,
                "elite_median_rank": 1.5,
            },
            {
                "group_1": "empty",
                "group_2": "row",
                "n": 0,
                "elite": 0,
                "elite_rate_pct": 0.0,
                "elite_median_rank": None,
            },
        ]
    )

    figure = analysis._elite_enrichment_figure(
        cells,
        ["observed-zero", "enriched", "empty"],
        ["row"],
        "learning_rate",
        "max_depth",
        elite_threshold=0.5,
        elite_proportion=0.1,
    )

    assert list(figure.data[0].z[0]) == [0.0, 2.0, None]
    annotation_text = [annotation.text for annotation in figure.layout.annotations]
    assert "0×" in annotation_text
    assert "2.00×" in annotation_text
    assert "No data" in annotation_text
    assert annotation_text.count("n = 0") == 1
    assert figure.data[0].colorscale[0][1] == "#440154"
    assert figure.data[0].colorscale[-1][1] == "#fde725"
    assert figure.data[0].showscale is True
    assert figure.layout.xaxis.domain == (0, 1)
    assert figure.layout.xaxis.scaleanchor is None
    assert all("<br>" not in label for label in figure.layout.xaxis.ticktext)
    assert figure.layout.xaxis.title.standoff == 10
    assert figure.layout.margin.b == analysis.PANEL_BOTTOM_MARGIN
    assert "Elite enrichment" not in annotation_text

    figure_with_twenty_percent_elite = analysis._elite_enrichment_figure(
        cells,
        ["observed-zero", "enriched", "empty"],
        ["row"],
        "learning_rate",
        "max_depth",
        elite_threshold=0.5,
        elite_proportion=0.2,
    )
    assert list(figure_with_twenty_percent_elite.data[0].z[0]) == [0.0, 1.0, None]


@pytest.mark.parametrize(
    ("x_bin_count", "y_bin_count", "shows_cell_text"),
    [
        (15, 6, True),
        (16, 6, False),
        (15, 7, False),
    ],
)
def test_enrichment_hides_cell_text_for_dense_grids(
    x_bin_count,
    y_bin_count,
    shows_cell_text,
):
    x_labels = [f"x-{index}" for index in range(x_bin_count)]
    y_labels = [f"y-{index}" for index in range(y_bin_count)]
    cells = pd.DataFrame(
        [
            {
                "group_1": x_labels[0],
                "group_2": y_labels[0],
                "n": 1,
                "elite": 1,
                "elite_rate_pct": 100.0,
                "elite_median_rank": 1.0,
            }
        ]
    )

    figure = analysis._elite_enrichment_figure(
        cells,
        x_labels,
        y_labels,
        "feature-1",
        "feature-2",
        elite_threshold=0.5,
        elite_proportion=0.1,
    )

    assert any(a.yref != "paper" for a in figure.layout.annotations) is shows_cell_text
    assert "Elite enrichment" in figure.data[0].hovertemplate


def test_categorical_axis_uses_objective_heatmap(monkeypatch):
    monkeypatch.setattr(analysis, "save_image", lambda *_args: None)
    objective = Objective("Loss", optimize="lower")
    run = SimpleNamespace(
        id="study",
        configspace={
            "kind": CategoricalHyperparameter("kind", choices=["a", "b"]),
            "x": UniformFloatHyperparameter("x", lower=0.0, upper=1.0),
        },
        get_objective=lambda _objective_id: objective,
    )
    inputs = {
        "objective_id": 0,
        "hyperparameter_name_1": "kind",
        "hyperparameter_name_2": "x",
        "elite_proportion": 0.5,
        "planned_search_space_state": {
            "version": 2,
            "revision": 1,
            "runs": {"study": {"objective:0": {"kind": {"choices": ["b"]}}}},
            "event_sequences": {},
            "last_change": None,
        },
    }
    outputs = {
        "trials": [
            {
                "trial_number": 0,
                "hyperparameter_1": "a",
                "hyperparameter_2": 0.5,
                "objective": 1.0,
                "objective_rank": 1.0,
                "rank_quantile": 1.0,
                "is_elite": True,
                "elite_rank": 1.0,
            }
        ],
        "cells": [
            {
                "group_1": "a",
                "group_2": "0.5",
                "n": 1,
                "elite": 1,
                "elite_rate_pct": 100.0,
                "elite_median_rank": 1.0,
                "objective_median": 1.0,
            }
        ],
        "axis_1": [{"label": "a", "coordinate": "a"}],
        "axis_2": [{"label": "0.5", "coordinate": 0.5}],
        "elite_threshold": 1.0,
        "elite_count": 1,
    }

    figures = analysis.TwoDimensionalAnalysis.load_outputs(run, inputs, outputs)
    objective_figure = figures[2]

    assert objective_figure.data[0].type == "heatmap"
    assert objective_figure.data[0].reversescale is True
    assert all(not figure.layout.shapes for figure in figures)


def test_only_suitable_optuna_studies_are_compatible():
    suitable = SimpleNamespace(prefix="Optuna", empty=lambda: False, configspace={"x": 1, "y": 2})
    one_parameter = SimpleNamespace(prefix="Optuna", empty=lambda: False, configspace={"x": 1})
    group = SimpleNamespace(
        prefix="group",
        runs=[suitable],
        empty=lambda: False,
        configspace={"x": 1, "y": 2},
    )

    assert analysis.TwoDimensionalAnalysis.check_run_compatibility(suitable)
    assert not analysis.TwoDimensionalAnalysis.check_run_compatibility(one_parameter)
    assert analysis.TwoDimensionalAnalysis.check_run_compatibility(group)
