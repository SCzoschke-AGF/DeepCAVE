"""Shared cost and importance figure tests."""


import pytest
from ConfigSpace import ConfigurationSpace, EqualsCondition

from lighthouse.plugins.cost_efficiency import (
    elite_figure,
    importance_figures,
    parameter_figure,
)
from lighthouse.plugins.objective.performance_cost import Configurations
from lighthouse.runs.converters.optuna import OptunaRun
from lighthouse.runs.objective import Objective
from lighthouse.utils.performance_cost import extract_trial_data


def _run(name="study"):
    cs = ConfigurationSpace(space={"x": (0.0, 1.0), "kind": ["slow", "fast"]})
    run = OptunaRun(
        name, configspace=cs, objectives=[Objective("score", optimize="upper"), Objective("loss")]
    )
    for index in range(20):
        run.add(
            config={"x": index / 20, "kind": "slow" if index % 2 else "fast"},
            costs=[index, 20 - index],
            start_time=0,
            end_time=index + 1,
            budget=1 if index < 10 else 2,
            seed=0,
        )
    return run


def _inputs(**changes):
    return {
        "objective_id": 0,
        "trials": "all",
        "parameter": "x",
        "elite_fraction": "0.05",
        "show_pareto": True,
        "show_trend": False,
        "mark_elite": False,
        "detail_view": 0,
        "importance_view": 0,
        **changes,
    }


@pytest.fixture(autouse=True)
def _native_links_and_no_image_export(monkeypatch):
    from lighthouse.plugins.objective import performance_cost

    monkeypatch.setattr(performance_cost, "save_image", lambda *_: None)
    monkeypatch.setattr(
        Configurations, "get_link", lambda run, config_id: f"/configs/{run.name}/{config_id}"
    )


@pytest.mark.parametrize(
    "maximize,objective_id,expected_durations",
    [(True, 0, [1, 3]), (False, 1, [1, 2, 4])],
)
def test_elite_pareto_front_respects_direction_and_visibility(
    maximize, objective_id, expected_durations
):
    run = _run()
    rows = extract_trial_data(run, 0)[:4]
    for row, duration, objective in zip(rows, [1, 2, 3, 4], [3, 2, 4, 1]):
        row.update(duration=duration, objective=objective)
    inputs = _inputs(objective_id=objective_id, elite_fraction="1")
    figure, _ = elite_figure(run, inputs, rows, maximize)
    assert list(figure.data[1].x) == expected_durations
    assert figure.data[1].name == "Pareto front"
    assert figure.data[1].mode == "lines+markers"
    assert [trace.name for trace in figure.data] == ["Elite trials", "Pareto front"]
    hidden, _ = elite_figure(run, {**inputs, "show_pareto": False}, rows, maximize)
    assert [trace.name for trace in hidden.data] == ["Elite trials"]


def test_singleton_elite_pareto_front_remains_visible_without_star():
    run = _run()
    rows = extract_trial_data(run, 0)[:4]
    for index, row in enumerate(rows):
        row.update(duration=index + 1, objective=4 - index)
    figure, _ = elite_figure(run, _inputs(elite_fraction="1"), rows, True)
    elite, front = figure.data
    assert list(front.x) == [1]
    assert list(front.y) == [4]
    assert front.mode == "lines+markers"
    assert front.marker.size > elite.marker.size
    assert "Pareto-efficient" in front.hovertext[0]
    assert all(trace.marker.symbol != "star" for trace in figure.data)


def test_importance_click_payload_colors_and_candidate_thresholds_match():
    run = _run()
    importances = {
        "cost": {"x": 0.9, "kind": 0.1},
        "objective": {"x": 0.1, "kind": 0.9},
        "errors": {},
    }
    from lighthouse.utils.cost_efficiency import importance_comparison

    outputs = {
        "importances": importances,
        "comparison": importance_comparison(importances["cost"], importances["objective"]),
    }
    cost, comparison = importance_figures(run, outputs)
    assert list(cost.data[0].customdata) == ["x", "kind"]
    assert list(comparison.data[0].customdata) == ["kind", "x"]
    color_by_name = dict(zip(cost.data[0].customdata, cost.data[0].marker.color))
    assert all(
        color_by_name[name] == color
        for name, color in zip(comparison.data[0].customdata, comparison.data[0].marker.color)
    )
    assert not comparison.layout.shapes
    assert not comparison.layout.annotations
    assert comparison.layout.xaxis.title.text == "Cost Importance"
    assert comparison.layout.yaxis.title.text == "Objective Importance"
    assert list(comparison.data[0].x) == [0.1, 0.9]
    assert list(comparison.data[0].y) == [0.9, 0.1]
    assert outputs["comparison"]["candidates"][0]["parameter"] == "x"


def test_zero_importance_parameter_has_clickable_label_in_bar_order():
    run = _run()
    cost, _ = importance_figures(
        run,
        {
            "importances": {"cost": {"kind": 0, "x": 0.9}, "objective": {}, "errors": {}},
            "comparison": {"parameters": []},
        },
    )
    assert cost.layout.yaxis.showticklabels is False
    assert list(cost.layout.yaxis.categoryarray) == ["x", "kind"]
    assert [label.name for label in cost.layout.annotations] == list(cost.data[0].customdata)
    for label in cost.layout.annotations:
        assert label.text == label.name == label.y
        assert label.captureevents is True
        assert label.xref == "paper" and label.x == 0 and label.xanchor == "right"
        assert label.yref == "y" and label.yanchor == "middle"
        assert label.font.size == cost.layout.yaxis.tickfont.size


def test_conditional_parameter_omits_inactive_trials_and_keeps_numeric_plot():
    cs = ConfigurationSpace(space={"x": (0.0, 1.0), "kind": ["on", "off"]})
    cs.add(EqualsCondition(cs["x"], cs["kind"], "on"))
    run = OptunaRun("conditional", configspace=cs)
    rows = [
        {"trial_id": 1, "configuration": {"kind": "on", "x": 0.3}, "duration": 1, "objective": 1},
        {"trial_id": 2, "configuration": {"kind": "off"}, "duration": 100, "objective": 1},
    ]
    figure = parameter_figure(run, rows, "x")
    assert list(figure.data[0].x) == [0.3]
    assert figure.layout.yaxis.type == "linear"
