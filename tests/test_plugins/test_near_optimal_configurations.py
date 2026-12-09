import math
from types import SimpleNamespace

import numpy as np
import pytest
from ConfigSpace import ConfigurationSpace, Float
from dash import Dash, dcc, html

from deepcave import config
from deepcave.plugins.hyperparameter import near_optimal_configurations as near_optimal
from deepcave.runs.converters.optuna import OptunaRun
from deepcave.runs.objective import Objective
from deepcave.runs.status import Status


def _payload():
    return {
        "run_id": "study",
        "objective_name": "Accuracy",
        "optimize": "upper",
        "criterion": "top_percent",
        "criterion_value": 5.0,
        "criterion_label": "Top 5%",
        "distance_metric": "normalized",
        "metric_warning": None,
        "importance_error": None,
        "importance": {"x": 1.0},
        "parameters": ["x"],
        "profile_parameters": ["x"],
        "sampler": "TPESampler",
        "sampler_note": "Observed trials only.",
        "summary": {
            "best": 0.9,
            "eligible": 2,
            "total_completed": 2,
            "selected": 2,
            "median_objective": 0.85,
            "objective_min": 0.8,
            "objective_max": 0.9,
            "median": 0.5,
            "q25": 0.5,
            "q75": 0.5,
        },
        "baseline": {"median": 0.5, "lower": 0.5, "upper": 0.5},
        "diversity_curve": [
            {"percent": percent, "count": 1, "median": None, "q25": None, "q75": None}
            for percent in (1, 2, 5, 10, 20, 50, 75, 100)
        ],
        "spreads": [
            {
                "parameter": "x",
                "near_optimal_spread": 0.5,
                "overall_spread": 0.5,
                "relative_spread": 1.0,
                "near_optimal_min": 0.18,
                "near_optimal_median": 0.33,
                "near_optimal_max": 0.49,
                "near_optimal_coverage": 0.31,
                "near_optimal_active": 1.0,
                "overall_active": 1.0,
                "kind": "numeric",
            }
        ],
        "clusters": {
            "count": 1,
            "profiles": [
                {
                    "cluster": 1,
                    "size": 2,
                    "objective_median": 0.85,
                    "objective_min": 0.8,
                    "objective_max": 0.9,
                    "parameters": [
                        {"parameter": "x", "summary": "0.5 [0.25 – 0.75]", "active": 1.0}
                    ],
                }
            ],
        },
        "heatmap": {
            "matrix": [[0, 0.5], [0.5, 0]],
            "trial_ids": [3, 8],
            "clusters": [1, 1],
            "silhouette": [0.0, 0.0],
            "linkage": [[0, 1, 0.5, 2]],
            "shown": 2,
            "total": 2,
        },
        "distributions": {
            "x": {"overall": [0.0, 1.0], "near": [0.0, 1.0], "clusters": {"1": [0.0, 1.0]}}
        },
        "trials": [
            {"id": 3, "trial_id": 3, "objective": 0.8, "cluster": 1, "hp::x": 0.0},
            {"id": 8, "trial_id": 8, "objective": 0.9, "cluster": 1, "hp::x": 1.0},
        ],
    }


def test_configuration_analysis_navigation_order():
    assert list(config.PLUGINS) == [
        "Summary",
        "Hyperparameter Analysis",
        "Configuration Analyses",
        "Objective Analysis",
    ]
    assert all(plugin.id != "pdp" for plugin in config.PLUGINS["Hyperparameter Analysis"])
    plugin_ids = [plugin.id for plugin in config.PLUGINS["Configuration Analyses"]]
    assert plugin_ids == [
        "search_space_coverage",
        "near_optimal_configurations",
        "parameter_dependencies",
        "sensitivity_analysis",
        "select_candidates",
    ]


def test_plugin_is_optuna_only():
    compatible = SimpleNamespace(prefix="Optuna", empty=lambda: False, configspace={"x": object()})
    incompatible = SimpleNamespace(
        prefix="SMAC3v2", empty=lambda: False, configspace={"x": object()}
    )
    assert near_optimal.NearOptimalConfigurations.check_run_compatibility(compatible)
    assert not near_optimal.NearOptimalConfigurations.check_run_compatibility(incompatible)


def test_defaults_match_primary_rashomon_workflow():
    defaults = near_optimal.NearOptimalConfigurations().load_inputs()
    assert defaults["objective_id"]["value"] is None
    assert defaults["top_percent"] == {"value": "5"}
    assert defaults["distance_metric"]["value"] == "importance_weighted"
    assert defaults["cluster_count"]["value"] == "auto"


def test_input_layout_places_all_controls_in_one_toolbar():
    [toolbar] = near_optimal.NearOptimalConfigurations.get_input_layout(
        lambda name, *_args, **_kwargs: f"test-{name}"
    )
    assert "analysis-toolbar" in toolbar.className.split()
    assert "flex-wrap" in toolbar.className.split()
    fields = [item.children[0].children for item in toolbar.children]
    assert [(label.children.children, control.id) for label, control in fields] == [
        ("Elite (%)", "test-top_percent"),
        ("Distance metric", "test-distance_metric"),
        ("Clusters", "test-cluster_count"),
    ]
    assert all(label.children.htmlFor == control.id for label, control in fields)
    assert fields[0][1].inputMode == "decimal"
    assert near_optimal.NearOptimalConfigurations.auto_process is True


def test_study_change_repopulates_every_dependent_control():
    run = SimpleNamespace(
        id="new-study",
        configspace={"depth": object(), "learning_rate": object()},
        history=[
            SimpleNamespace(status=Status.SUCCESS, end_time=10.0),
            SimpleNamespace(status=Status.SUCCESS, end_time=30.0),
        ],
    )
    empty_inputs = {
        "top_percent": {"value": None},
        "distance_metric": {"value": None},
        "cluster_count": {"value": None},
    }

    populated = near_optimal.NearOptimalConfigurations().load_dependency_inputs(
        run,
        {"run": {"value": "old-study"}},
        empty_inputs,
    )

    assert populated["top_percent"] == {"value": "5"}
    assert populated["distance_metric"]["value"] == "importance_weighted"
    assert populated["cluster_count"]["value"] == "auto"


@pytest.mark.parametrize(
    ("top_percent", "expected_percent"),
    [(None, 5.0), ("0,1", 0.1), ("2.5", 2.5), ("100", 100.0), ("101", 5.0)],
)
def test_process_uses_the_elite_percentage_and_all_parameters(
    monkeypatch, top_percent, expected_percent
):
    captured = {}

    def build(*args):
        captured["args"] = args
        return {"ok": True}

    monkeypatch.setattr(near_optimal, "build_near_optimal_analysis", build)
    run = SimpleNamespace(
        configspace={"depth": object(), "learning_rate": object()},
        history=[SimpleNamespace(status=Status.SUCCESS, end_time=4.0)],
    )

    result = near_optimal.NearOptimalConfigurations.process(
        run,
        {
            "objective_id": None,
            "top_percent": top_percent,
            "cluster_count": None,
            "distance_metric": None,
            "parameter_names": ["depth"],
        },
    )

    assert result == {"ok": True}
    assert captured["args"][1:] == (
        0,
        "top_percent",
        expected_percent,
        "importance_weighted",
        None,
        ["depth", "learning_rate"],
    )


def test_page_places_regime_stability_below_parallel_coordinates():
    Dash(__name__)
    payload = _payload()
    page = near_optimal._page_layout(payload)
    controls = {
        component.id: component
        for component in near_optimal._walk_components(page)
        if isinstance(getattr(component, "id", None), str)
    }
    assert {
        near_optimal.ANALYSIS_DATA_ID,
        near_optimal.DIVERSITY_ID,
        near_optimal.HEATMAP_ID,
        near_optimal.SILHOUETTE_ID,
        near_optimal.SILHOUETTE_INFO_ID,
        near_optimal.HEATMAP_ORDER_ID,
        near_optimal.CLUSTER_COORDINATES_ID,
        near_optimal.CLUSTER_COORDINATES_MODE_ID,
        near_optimal.CLUSTER_COORDINATES_METRICS_ID,
        near_optimal.CLUSTER_COORDINATES_RANGE_ID,
        near_optimal.REGIME_STABILITY_ID,
    } == controls.keys()
    silhouette_info = next(
        component
        for component in near_optimal._walk_components(page)
        if getattr(component, "target", None) == near_optimal.SILHOUETTE_INFO_ID
    )
    assert silhouette_info.trigger == "hover focus"
    assert silhouette_info.children.src.endswith("/assets/silhouette_plot.png")
    scale = controls[near_optimal.CLUSTER_COORDINATES_RANGE_ID]
    assert scale.value == "elite"
    assert [option["value"] for option in scale.options] == ["elite", "full"]
    heatmap_row = next(
        component
        for component in near_optimal._walk_components(page)
        if getattr(component, "className", None) == "near-optimal-heatmap-body"
    )
    assert [tile.children[-1].id for tile in heatmap_row.children[:2]] == [
        near_optimal.HEATMAP_ID,
        near_optimal.SILHOUETTE_ID,
    ]
    metrics = controls[near_optimal.CLUSTER_COORDINATES_METRICS_ID]
    assert metrics.value == []
    assert [option["value"] for option in metrics.options] == ["duration", "objective"]
    assert any(
        isinstance(component, dcc.Store) for component in near_optimal._walk_components(page)
    )
    analysis_store = next(
        component
        for component in near_optimal._walk_components(page)
        if getattr(component, "id", None) == near_optimal.ANALYSIS_DATA_ID
    )
    assert isinstance(analysis_store.data, str)
    assert near_optimal._get_analysis_data(analysis_store.data) is payload
    classes = [getattr(component, "className", None) for component in page.children]
    assert "near-optimal-overview-grid" in classes
    summary = next(
        component
        for component in near_optimal._walk_components(page)
        if getattr(component, "className", None) == "analysis-card near-optimal-summary"
    )
    assert len(summary.children) == 6
    assert "Random baseline" not in [card.children[0].children for card in summary.children]
    distance_card = next(
        component
        for component in page.children
        if getattr(component, "className", None)
        == "analysis-card near-optimal-primary-card near-optimal-distance-card"
    )
    distance_ids = {
        getattr(component, "id", None)
        for component in near_optimal._walk_components(distance_card)
    }
    assert near_optimal.CLUSTER_COORDINATES_ID in distance_ids
    assert near_optimal.CLUSTER_COORDINATES_MODE_ID in distance_ids
    assert page.children[-1] is distance_card
    assert distance_card.children[-2].children[-1].id == near_optimal.CLUSTER_COORDINATES_ID
    stability_panel = distance_card.children[-1]
    assert stability_panel.children[-2].id == near_optimal.REGIME_STABILITY_ID
    assert stability_panel.children[-1].children == "Neuzugänge"


def test_analysis_data_cache_uses_stable_tokens_and_can_be_cleared():
    payload = _payload()
    near_optimal.clear_near_optimal_analysis_cache()

    first = near_optimal._cache_analysis_data(payload)
    second = near_optimal._cache_analysis_data(_payload())

    assert first == second
    assert near_optimal._get_analysis_data(first) is not None
    near_optimal.clear_near_optimal_analysis_cache()
    assert near_optimal._get_analysis_data(first) is None


@pytest.mark.parametrize("clusters", [[1, 1, 1, 1], [1, 1, 2, 2], [1, 2, 3, 4]])
def test_legacy_heatmap_cache_recovers_missing_silhouettes(clusters):
    payload = _payload()
    matrix = [[0, 0.1, 0.8, 0.9], [0.1, 0, 0.9, 0.8], [0.8, 0.9, 0, 0.1], [0.9, 0.8, 0.1, 0]]
    payload["heatmap"].update(
        matrix=matrix, trial_ids=[3, 8, 9, 10], clusters=clusters, linkage=[], shown=4, total=4
    )
    expected = (
        near_optimal.silhouette_samples(np.asarray(matrix), clusters, metric="precomputed")
        if len(set(clusters)) == 2
        else np.zeros(4)
    )
    payload["heatmap"].pop("silhouette")

    run = SimpleNamespace(
        get_objective_names=lambda: ["Accuracy"],
        get_objective=lambda _: Objective("Accuracy", optimize="upper"),
        history=[],
        configspace=ConfigurationSpace(space={"x": (0.0, 1.0)}),
    )
    page = near_optimal.NearOptimalConfigurations.load_outputs(run, {}, payload)
    graph = next(
        component
        for component in near_optimal._walk_components(page)
        if getattr(component, "id", None) == near_optimal.SILHOUETTE_ID
    )
    strip = next(trace for trace in graph.figure.data if trace.type == "bar")
    np.testing.assert_allclose(strip.x, expected)
    assert "silhouette" not in payload["heatmap"]


def test_cluster_profiles_are_compared_in_columns_without_activity_or_graph():
    payload = _payload()
    payload["clusters"]["profiles"].append(
        {
            "cluster": 2,
            "size": 3,
            "objective_median": 0.82,
            "objective_min": 0.78,
            "objective_max": 0.86,
            "parameters": [
                {"parameter": "x", "summary": "0.2 [0.1 – 0.3]", "active": 0.5}
            ],
        }
    )

    detail = near_optimal._cluster_detail(payload)
    components = list(near_optimal._walk_components(detail))
    table = next(component for component in components if isinstance(component, html.Table))
    header = table.children[0].children.children
    rows = table.children[1].children

    assert [cell.children for cell in header] == [
        "Parameter / metric",
        "Cluster 1 (n = 2)",
        "Cluster 2 (n = 3)",
    ]
    assert [[cell.children for cell in row.children] for row in rows] == [
        ["Median objective", "0.85", "0.82"],
        ["Objective range", "0.8 – 0.9", "0.78 – 0.86"],
        ["x", "0.5 [0.25 – 0.75]", "0.2 [0.1 – 0.3]"],
    ]
    assert not any(isinstance(component, dcc.Graph) for component in components)


def test_profile_parameters_are_ordered_by_ascending_cluster_distinctness():
    records = [
        {"configuration": {"overlap": 0.0, "separated": 0.0}},
        {"configuration": {"overlap": 2.0, "separated": 2.0}},
        {"configuration": {"overlap": 0.0, "separated": 4.0}},
        {"configuration": {"overlap": 2.0, "separated": 6.0}},
    ]
    configspace = {"overlap": object(), "separated": object()}

    ordered, scores = near_optimal._profile_parameter_order(
        records,
        [1, 1, 2, 2],
        configspace,
        ["overlap", "separated"],
        {"overlap": 1.0, "separated": 0.1},
    )

    assert ordered == ["overlap", "separated"]
    assert scores == {"overlap": 0.0, "separated": 0.8}


def test_cluster_coordinates_switch_between_trials_and_median_iqr():
    payload = _payload()
    payload["clusters"]["profiles"].append(
        {
            "cluster": 2,
            "size": 2,
            "objective_median": 0.82,
            "objective_min": 0.78,
            "objective_max": 0.86,
            "parameters": [
                {"parameter": "x", "summary": "0.3 [0.2 – 0.4]", "active": 1.0}
            ],
        }
    )
    payload["distributions"]["x"]["clusters"]["2"] = [0.2, 0.4]
    payload["distributions"]["x"]["overall"].extend([-1.0, 3.0])

    summary = near_optimal.cluster_coordinates_figure(payload, "summary")
    trials = near_optimal.cluster_coordinates_figure(payload, "trials")

    assert len(summary.data) == 4
    np.testing.assert_allclose(summary.data[0].y, [0.75, 0.25])
    np.testing.assert_allclose(summary.data[1].y, [0.5])
    np.testing.assert_allclose(summary.data[2].y, [0.35, 0.25])
    np.testing.assert_allclose(summary.data[3].y, [0.3])
    assert [trace.name for trace in summary.data if trace.showlegend is not False] == [
        "Cluster 1",
        "Cluster 2",
    ]
    assert len(trials.data) == 2
    assert list(trials.data[0].y) == [0.0, None, 1.0, None]
    assert list(trials.data[1].y) == [0.2, None, 0.4, None]


def test_cluster_coordinates_formats_parameter_labels_on_the_axis():
    payload = _payload()
    names = ["reg_alpha", "min_child_weight", "gamma"]
    payload["profile_parameters"] = names
    payload["distributions"] = {name: payload["distributions"]["x"] for name in names}

    figure = near_optimal.cluster_coordinates_figure(payload, "trials")

    assert list(figure.layout.xaxis.ticktext) == ["Reg alpha", "Min child<br>weight", "gamma"]
    assert [row[0] for row in figure.data[0].customdata[: len(names)]] == names


def test_cluster_coordinates_append_trial_duration_and_objective():
    Dash(__name__)
    payload = _payload()
    run = OptunaRun(
        "study",
        configspace=ConfigurationSpace(space={"x": (-1.0, 3.0)}),
        objectives=[Objective("Accuracy", optimize="upper"), Objective("Time")],
    )
    run.add(
        [0.9, None],
        {"x": 1.0},
        seed=0,
        additional={"optuna_trial_number": 8},
    )
    run.add(
        [0.8, 1.234567],
        {"x": 0.0},
        seed=0,
        end_time=1.234567,
        additional={"optuna_trial_number": 3},
    )
    run.add(
        [0.4, 5.0],
        {"x": 0.5},
        seed=0,
        end_time=5.0,
        additional={"optuna_trial_number": 12},
    )
    page = near_optimal.NearOptimalConfigurations.load_outputs(run, {}, payload)
    store = next(
        component
        for component in near_optimal._walk_components(page)
        if getattr(component, "id", None) == near_optimal.ANALYSIS_DATA_ID
    )
    data = near_optimal._get_analysis_data(store.data)
    assert [row["duration"] for row in data["trials"]] == [1.234567, None]

    metrics = ["objective", "duration"]
    trials = near_optimal.cluster_coordinates_figure(data, "trials", metrics)
    assert list(trials.layout.xaxis.ticktext) == ["x", "Trial duration (s)", "Accuracy"]
    metrics_background = trials.layout.shapes[0]
    assert metrics_background.type == "rect"
    assert metrics_background.layer == "below"
    assert metrics_background.yref == "paper" and metrics_background.y1 > 1
    x_min, x_max = trials.layout.xaxis.range
    assert metrics_background.x0 == pytest.approx((0.5 - x_min) / (x_max - x_min))
    assert metrics_background.x1 == 1
    assert list(trials.data[0].y) == [0.0, 0.5, 0.0, None, 1.0, -0.1, 1.0, None]
    assert list(trials.data[0].customdata[5]) == ["Trial duration (s)", "unavailable"]
    full_trials = near_optimal.cluster_coordinates_figure(data, "trials", metrics, scale="full")
    assert full_trials.data[0].y[3::4] == trials.data[0].y[3::4]
    np.testing.assert_allclose(full_trials.data[0].y[:3], [0.25, 0.0, 0.8])
    np.testing.assert_allclose(full_trials.data[0].y[4:7], [0.5, -0.1, 1.0])
    assert [annotation.text for annotation in full_trials.layout.annotations if annotation.x == 0] == [
        "-1", "0", "1", "2", "3"
    ]

    summary = near_optimal.cluster_coordinates_figure(data, "summary", metrics)
    assert list(summary.layout.xaxis.ticktext) == ["x", "Trial duration (s)", "Accuracy"]
    assert summary.layout.shapes[0] == metrics_background
    np.testing.assert_allclose(summary.data[0].y, [0.75, 0.5, 0.75, 0.25, 0.5, 0.25])
    np.testing.assert_allclose(summary.data[1].y, [0.5, 0.5, 0.5])
    full_summary = near_optimal.cluster_coordinates_figure(data, "summary", metrics, scale="full")
    np.testing.assert_allclose(full_summary.data[1].y, [0.375, 0.0, 0.9])
    duration_only = near_optimal.cluster_coordinates_figure(data, metrics=["duration"])
    assert list(duration_only.layout.xaxis.ticktext) == ["x", "Trial duration (s)"]
    assert duration_only.layout.shapes[0].x0 > metrics_background.x0
    assert all(
        shape.type == "line"
        for shape in near_optimal.cluster_coordinates_figure(data).layout.shapes
    )


def test_cluster_coordinates_encode_categorical_values_and_inactivity():
    payload = _payload()
    payload["spreads"][0]["kind"] = "categorical"
    payload["distributions"]["x"]["clusters"]["1"] = ["red", "blue", None]
    payload["axis_ranges"] = {"hp::x": {"choices": ["blue", "green", "red"]}}

    summary = near_optimal.cluster_coordinates_figure(payload, "summary")
    trials = near_optimal.cluster_coordinates_figure(payload, "trials")

    assert [annotation.text for annotation in trials.layout.annotations] == [
        "red",
        "blue",
        "inactive",
    ]
    assert list(trials.data[0].y) == [0.0, None, 0.5, None, 1.0, None]
    assert list(summary.data[1].y) == [0.0]
    full_trials = near_optimal.cluster_coordinates_figure(payload, "trials", scale="full")
    assert [annotation.text for annotation in full_trials.layout.annotations] == [
        "blue", "green", "red", "inactive"
    ]
    assert list(full_trials.data[0].y) == [2 / 3, None, 0.0, None, 1.0, None]


def test_analysis_keeps_all_200_trials_and_limits_only_the_heatmap():
    configspace = ConfigurationSpace(seed=0)
    configspace.add([Float("x", (0.0, 1.0)), Float("y", (0.0, 1.0))])
    run = OptunaRun(
        "200 trials", configspace=configspace, objectives=Objective("loss", optimize="lower")
    )
    for trial_id, configuration in enumerate(configspace.sample_configuration(200)):
        run.add(
            float(configuration["x"]) ** 2 + float(configuration["y"]),
            configuration,
            seed=0,
            additional={"optuna_trial_number": trial_id},
        )

    payload = near_optimal.build_near_optimal_analysis(
        run, 0, "top_percent", 100, "importance_weighted", None, ["x", "y"]
    )

    assert payload["summary"]["eligible"] == payload["summary"]["selected"] == 200
    assert {row["trial_id"] for row in payload["trials"]} == set(range(200))
    assert sum(profile["size"] for profile in payload["clusters"]["profiles"]) == 200
    assert payload["importance_error"] is None
    assert payload["distance_metric"] == "importance_weighted"
    assert payload["heatmap"]["shown"] == near_optimal.HEATMAP_LIMIT
    assert payload["heatmap"]["total"] == 200
    assert len(payload["heatmap"]["silhouette"]) == near_optimal.HEATMAP_LIMIT
    assert all(-1 <= value <= 1 for value in payload["heatmap"]["silhouette"])
    stages = payload["regime_stability"]
    assert [(stage["percent"], stage["count"]) for stage in stages] == [(5, 10), (10, 20), (20, 40)]

    # Check every cluster block against a square distance matrix of all 200 trials.
    values = np.array([[row["hp::x"], row["hp::y"]] for row in payload["trials"]])
    weights = [payload["importance"][name] for name in ("x", "y")]
    distances = np.sqrt(np.average((values[:, None] - values) ** 2, axis=2, weights=weights))
    labels = np.array([row["cluster"] for row in payload["trials"]])
    cluster_ids = [profile["cluster"] for profile in payload["clusters"]["profiles"]]
    for cluster, means in zip(cluster_ids, payload["clusters"]["mean_distances"]):
        for other, mean in zip(cluster_ids, means):
            block = distances[np.ix_(labels == cluster, labels == other)]
            pairs = block[np.triu_indices(len(block), k=1)] if cluster == other else block
            if pairs.size:
                assert mean == pytest.approx(pairs.mean())
            else:
                assert mean is None

    figure, silhouette = near_optimal.heatmap_figures(payload)
    dendrograms = [trace for trace in figure.data if trace.type == "scatter"]
    assert len(figure.data) == 5
    assert len(silhouette.data[0].y) == near_optimal.HEATMAP_LIMIT
    assert len(dendrograms) == 2
    expected = near_optimal.dendrogram(np.asarray(payload["heatmap"]["linkage"]), no_plot=True)
    assert dendrograms[0].connectgaps is False
    top_x = np.asarray(dendrograms[0].x, dtype=float).reshape(-1, 5)
    top_y = np.asarray(dendrograms[0].y, dtype=float).reshape(-1, 5)
    np.testing.assert_allclose(top_x[:, :4], expected["icoord"])
    np.testing.assert_allclose(top_y[:, :4], expected["dcoord"])
    assert np.isnan(top_x[:, 4]).all() and np.isnan(top_y[:, 4]).all()
    np.testing.assert_allclose(
        np.asarray(dendrograms[1].x, dtype=float),
        np.asarray(dendrograms[0].y, dtype=float),
    )
    np.testing.assert_allclose(
        np.asarray(dendrograms[1].y, dtype=float),
        np.asarray(dendrograms[0].x, dtype=float),
    )


def test_regime_stability_matches_overlap_and_counts_added_trials():
    stages = near_optimal._regime_stability(
        {5: [1, 1, 2, 2, 2], 10: [2, 2, 1, 1, 3, 3], 20: [1, 1, 2, 2, 2, 2, 3]}
    )

    assert stages[1]["regimes"] == [(1, 2), (2, 2), (3, 2)]
    assert stages[1]["transitions"] == [(1, 1, 2), (2, 2, 2), (2, 3, 1), (0, 3, 1)]
    assert stages[2]["transitions"] == [(1, 1, 2), (2, 2, 2), (3, 2, 2), (0, 4, 1)]
    figure = near_optimal._regime_stability_figure({"regime_stability": stages})
    sankey = figure.data[0]
    assert list(sankey.link.value) == [2, 2, 1, 1, 2, 2, 2, 1]
    assert sankey.node.color[sankey.link.source[0]] == sankey.node.color[sankey.link.target[0]]
    for link in (3, 7):
        assert sankey.link.color[link] == "rgba(168, 178, 193, 0)"
        source = sankey.link.source[link]
        assert sankey.node.color[source] == "rgba(0,0,0,0)"
        assert sankey.node.line.width[source] == 0
        assert sankey.node.customdata[source] == ""
    assert [annotation.text for annotation in figure.layout.annotations] == [
        "<b>Top 5%</b><br>5 trials",
        "<b>Top 10%</b><br>6 trials",
        "<b>Top 20%</b><br>7 trials",
    ]


def test_cluster_distance_matrix_shows_distinct_pair_means_and_singletons():
    data = _payload()
    labels = [2, 1, 2, 3]
    distances = np.array([0.4, 0.2, 0.6, 0.8, 0.5, 0.9])
    data["clusters"]["profiles"] = [
        {"cluster": cluster, "size": labels.count(cluster)} for cluster in sorted(set(labels))
    ]
    data["clusters"]["mean_distances"] = near_optimal._mean_cluster_distances(distances, labels)

    sidebar = near_optimal._heatmap_sidebar(data)
    table = next(child for child in sidebar.children if isinstance(child, html.Table))
    rows = table.children[-1].children
    assert [row.children[0].style["--cluster-color"] for row in rows] == [
        near_optimal._cluster_color(cluster) for cluster in (1, 2, 3)
    ]
    assert all(not getattr(header, "style", None) for header in table.children[1].children.children)
    assert [[cell.children.children for cell in row.children[1:]] for row in rows] == [
        ["—", "0.60", "0.50"],
        ["0.60", "0.20", "0.75"],
        ["0.50", "0.75", "—"],
    ]


def test_heatmap_carries_trial_and_cluster_identity():
    figure, _ = near_optimal.heatmap_figures(_payload())
    heatmap, top_strip, _side_strip = [trace for trace in figure.data if trace.type == "heatmap"]
    assert list(heatmap.customdata[0][0]) == [3, 3]
    assert list(top_strip.customdata[0][0]) == [1, 3]


def test_diversity_curve_is_a_right_facing_needle_plot():
    payload = _payload()
    for row in payload["diversity_curve"]:
        row.update(count=5, median=0.5, q25=0.3, q75=0.7)

    figure = near_optimal.diversity_figure(payload)

    assert list(figure.data[0].x) == [0, 0.5, None] * 8
    assert list(figure.data[2].x) == [0.5] * 8
    assert list(figure.data[2].y) == [
        "Top 1%",
        "Top 2%",
        "Top 5%",
        "Top 10%",
        "Top 20%",
        "Top 50%",
        "Top 75%",
        "Top 100%",
    ]
    assert figure.data[2].mode == "markers"
    assert list(figure.layout.xaxis.range) == [0, 1.05]
    assert list(figure.layout.yaxis.categoryarray) == [
        "Top 100%",
        "Top 75%",
        "Top 50%",
        "Top 20%",
        "Top 10%",
        "Top 5%",
        "Top 2%",
        "Top 1%",
    ]
    assert figure.layout.showlegend
    assert {trace.name for trace in figure.data if trace.showlegend is not False} == {
        "Median pairwise distance",
        "Interquartile range (IQR)",
    }
    assert list(figure.data[1].x) == [0.3, 0.7, None] * 8
    assert figure.layout.height == near_optimal.DIVERSITY_GRAPH_HEIGHT


@pytest.mark.parametrize(
    "ordering, expected_order, expected_bands",
    [
        ("hierarchical", [2, 0, 1], [1, 2, 1]),
        ("cluster", [1, 2, 0], [1, 2]),
        ("trial", [1, 0, 2], [1, 2, 1]),
    ],
)
def test_heatmap_ordering_keeps_matrix_strips_and_hover_identity_aligned(
    ordering, expected_order, expected_bands
):
    payload = _payload()
    matrix = np.asarray([[0, 0.2, 0.8], [0.2, 0, 0.6], [0.8, 0.6, 0]])
    payload["heatmap"].update(
        matrix=matrix.tolist(),
        trial_ids=[8, 3, 12],
        clusters=[2, 1, 1],
        silhouette=[0.2, -0.4, 0.7],
        linkage=[[0, 1, 0.2, 2], [2, 3, 0.7, 3]],
        shown=3,
        total=3,
    )

    figure, silhouette_figure = near_optimal.heatmap_figures(payload, ordering)
    heatmap, top_strip, side_strip = [trace for trace in figure.data if trace.type == "heatmap"]
    np.testing.assert_allclose(heatmap.z, matrix[np.ix_(expected_order, expected_order)])
    expected_trials = [payload["heatmap"]["trial_ids"][index] for index in expected_order]
    expected_clusters = [payload["heatmap"]["clusters"][index] for index in expected_order]
    assert [cell[1] for cell in top_strip.customdata[0]] == expected_trials
    assert [row[0][0] for row in side_strip.customdata] == expected_clusters
    assert list(figure.layout.xaxis.ticktext) == [f"trial_{trial:03d}" for trial in expected_trials]
    assert list(figure.layout.yaxis.range) == [30, 0]
    assert heatmap.zmin == 0 and heatmap.zmax == 1
    assert heatmap.showscale is False
    silhouette = silhouette_figure.data[0]
    assert list(silhouette.x) == [
        payload["heatmap"]["silhouette"][index] for index in expected_order
    ]
    assert list(silhouette.y) == list(heatmap.y)
    assert [row[0] for row in silhouette.customdata] == expected_trials
    assert list(silhouette.marker.color) == [
        near_optimal._cluster_color(expected_clusters[index])
        for index in range(len(expected_clusters))
    ]
    assert [band.fillcolor for band in silhouette_figure.layout.shapes] == [
        near_optimal._cluster_color(cluster) for cluster in expected_bands
    ]
    assert len(figure.layout.shapes) == len(expected_bands)
    for matrix_band, silhouette_band in zip(figure.layout.shapes, silhouette_figure.layout.shapes):
        assert matrix_band.x0 == figure.layout.xaxis.domain[1]
        assert matrix_band.x1 == 1
        assert matrix_band.fillcolor == silhouette_band.fillcolor
        assert silhouette_band.path.startswith(f"M 0,{matrix_band.y0} ")
        assert f"0.975,{matrix_band.y1} H 0 Z" in silhouette_band.path
    assert silhouette_figure.layout.yaxis.range == figure.layout.yaxis.range
    assert silhouette_figure.layout.yaxis.domain == figure.layout.yaxis.domain
    assert silhouette_figure.layout.margin.t == figure.layout.margin.t
    assert silhouette_figure.layout.margin.b == figure.layout.margin.b
    assert figure.layout.margin.r == silhouette_figure.layout.margin.l == 0
    assert list(silhouette_figure.layout.xaxis.range) == [-1, 1]
    assert silhouette_figure.layout.xaxis.zeroline
    dendrograms = [trace for trace in figure.data if trace.type == "scatter"]
    assert len(dendrograms) == (2 if ordering == "hierarchical" else 0)


@pytest.mark.parametrize("count", [0, 1])
def test_heatmap_handles_sets_without_pairwise_distances(count):
    payload = _payload()
    payload["heatmap"].update(
        matrix=[[0]] if count else [],
        trial_ids=[3] if count else [],
        clusters=[1] if count else [],
        silhouette=[0.0] if count else [],
        linkage=[],
        shown=count,
        total=count,
    )
    figure, silhouette = near_optimal.heatmap_figures(payload)
    assert figure.layout.height == near_optimal.PRIMARY_GRAPH_HEIGHT
    if count:
        assert len([trace for trace in figure.data if trace.type == "heatmap"]) == 3
    else:
        assert figure.layout.annotations[0].text == "No pairwise distances available."
        assert not silhouette.data


def test_constraints_summary_shows_normalized_elite_interval_and_coverage():
    summary = near_optimal._constraints_table(_payload())
    components = list(near_optimal._walk_components(summary))
    classes = [getattr(component, "className", "") or "" for component in components]
    rows = [
        component
        for component in components
        if isinstance(getattr(component, "id", None), dict)
        and component.id.get("type") == "near-optimal-constraint-row"
    ]
    tracks = [
        component
        for component in components
        if getattr(component, "className", None) == "near-optimal-interval__track"
    ]

    assert summary.id == near_optimal.CONSTRAINTS_ID
    assert len(rows) == 1
    assert rows[0].id["parameter"] == "x"
    assert [track.style for track in tracks] == [
        {
            "--interval-start": "18.00%",
            "--interval-width": "31.00%",
            "--interval-median": "33.00%",
        }
    ]
    assert "near-optimal-interval__range" in classes
    assert "near-optimal-interval__median" in classes
    assert "near-optimal-constraints__coverage" in classes


def test_importance_plot_centers_coverage_quadrants_and_keeps_points_clear():
    payload = _payload()
    payload["parameters"].append("y")
    payload["importance"]["y"] = 0.2
    payload["spreads"].append(
        {
            "parameter": "y",
            "near_optimal_spread": 0.4,
            "overall_spread": 0.5,
            "relative_spread": 0.8,
            "near_optimal_coverage": 0.79,
            "near_optimal_active": 1.0,
            "overall_active": 1.0,
            "kind": "numeric",
        }
    )

    figure = near_optimal.importance_figure(payload)

    assert figure.layout.xaxis.type == "linear"
    assert list(figure.layout.xaxis.range) == [-0.03, 1.03]
    assert list(figure.layout.xaxis.ticktext) == ["0%", "25%", "50%", "75%", "100%"]
    assert list(figure.data[0].x) == [0.31, 0.79]
    assert figure.layout.yaxis.type == "log"
    assert figure.layout.yaxis.dtick == 1
    log_y_center = sum(figure.layout.yaxis.range) / 2
    assert abs(10**log_y_center - 0.6) < 1e-12
    log_y_radius = (figure.layout.yaxis.range[1] - figure.layout.yaxis.range[0]) / 2
    assert all(
        abs(math.log10(value) - log_y_center) / log_y_radius < 0.75 for value in figure.data[0].y
    )
    assert len(figure.layout.shapes) == 2
    annotation_texts = {annotation.text for annotation in figure.layout.annotations}
    assert any("critical setting" in text for text in annotation_texts)
    assert any("alternative regimes" in text for text in annotation_texts)
    assert any("Higher than median importance" in text for text in annotation_texts)
    assert any("Lower than median importance" in text for text in annotation_texts)
    assert any("flexible" in text for text in annotation_texts)
    assert figure.layout.yaxis.title.text == "Hyperparameter importance"
    assert list(figure.data[0].marker.color) == ["#636EFA", "#EF553B"]
    assert any(shape.x0 == shape.x1 == 0.5 for shape in figure.layout.shapes)
    assert any(shape.y0 == shape.y1 == 0.6 for shape in figure.layout.shapes)
    assert figure.data[0].mode == "markers"
    assert list(figure.data[0].text) == ["", ""]
    assert figure.layout.xaxis.title.text == "Search-space coverage"
    selected_figure = near_optimal.importance_figure(payload, "y")
    assert selected_figure.data[0].mode == "markers+text"
    assert list(selected_figure.data[0].text) == ["", "y"]
    assert list(figure.data[0].customdata[0][:5]) == ["x", 1.0, 0.5, 0.5, 1.0]


def test_importance_plot_keeps_relative_spread_in_hover_data():
    payload = _payload()
    payload["spreads"][0]["relative_spread"] = 1.11

    figure = near_optimal.importance_figure(payload)

    assert figure.data[0].x[0] == 0.31
    assert figure.data[0].customdata[0][4] == 1.11
    assert list(figure.layout.xaxis.range) == [-0.03, 1.03]
