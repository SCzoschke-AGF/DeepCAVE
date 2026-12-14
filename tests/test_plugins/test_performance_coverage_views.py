"""Real callback behavior for CHR candidate scoring, rankings and detail selection."""

from types import SimpleNamespace
from urllib.parse import unquote

import pytest
from dash.exceptions import PreventUpdate

from lighthouse.plugins.hyperparameter import performance_coverage_views as views
from lighthouse.plugins.hyperparameter import search_space_coverage as suite

from tests.test_evaluators.test_coverage_candidates import OPTIONS, make_run
from tests.test_plugins.test_coverage_planning_views import tomllib
from tests.test_plugins.test_search_space_coverage import FakeQueue, visible_text


@pytest.fixture
def callbacks(tmp_path, monkeypatch):
    functions = {}

    def callback(*args, **kwargs):
        def register(function):
            functions[function.__name__] = function
            function.callback_dependencies = args
            return function

        return register

    run = make_run()
    jobs = suite.CoverageJobs(tmp_path, FakeQueue())
    event = SimpleNamespace(triggered_prop_ids={})
    monkeypatch.setattr(views, "ctx", event)
    views.register_performance_callbacks(
        SimpleNamespace(callback=callback), jobs, SimpleNamespace(get_run=lambda _: run)
    )
    return functions, jobs, run, event


def job_call(
    callbacks, trigger="tick", objective="objective:0", previous=None, clicks=0, **settings
):
    functions, jobs, run, event = callbacks
    event.triggered_prop_ids = {"trigger": suite._id(trigger)}
    options = {**OPTIONS, **settings}
    return functions["performance_job"](
        clicks,
        {"run_id": run.id},
        0,
        {"value": objective},
        *[options[name] for name, *_ in views._SETTINGS],
        run.id,
        previous,
    )


def finish(callbacks):
    started = job_call(callbacks, "performance-run", clicks=1)
    jobs = callbacks[1]
    jobs.queue.finish(next(iter(jobs.queue.jobs)))
    complete = job_call(callbacks, previous=started[3])
    return complete


def render(functions, payload, tab, context, selection=None):
    return functions["performance_results"](payload, tab, 1, [], context, selection)


def check_rows(functions, payload, context, view, indices, selection=None):
    rendered = view[-2]
    return functions["performance_select"](
        indices,
        payload,
        context,
        rendered["tab"],
        rendered["page"],
        rendered["sort_by"],
        view[4],
        rendered,
        selection,
    )


def test_refresh_queues_once_tabs_and_details_never_queue(callbacks):
    functions, jobs, run, event = callbacks
    idle = job_call(callbacks)
    assert idle[0]["cache_key"] is None and not jobs.queue.calls
    started = job_call(callbacks, "performance-run", clicks=1)
    assert started[2] and "scoring" in started[1]
    queued = next(iter(jobs.queue.jobs.values()))
    assert queued.args[1] == 0 and queued.args[3] == OPTIONS
    job_call(callbacks, "performance-run", clicks=2)
    assert len(jobs.queue.calls) == 1
    jobs.queue.finish(queued.id)
    complete = job_call(callbacks, previous=started[3])
    assert not complete[2] and complete[1] == ""
    context = {"run_id": run.id}
    result = jobs.read(run.id, "candidate_scoring")["result"]
    overall = render(functions, complete[0], "overall", context)
    assert overall[:4] == (
        str(len(result["holes"])),
        str(len(result["candidates"])),
        f"Best observed trial #{result['reference_trial_number']}",
        f"{result['top_relative_score']:+.3f}",
    )
    chart = functions["performance_chart"]
    assert [d.component_id for d in chart.callback_dependencies if isinstance(d, views.Input)] == [
        suite._id("performance-data"),
        suite._id("performance-tab"),
    ]
    assert sum(chart(complete[0], "overall", context).data[0].y) == len(result["candidates"])
    scores = [r["relative_score"] for r in overall[4]]
    assert scores == sorted(scores, reverse=True)
    per_hole = render(functions, complete[0], "holes", context)
    assert len({r["hole_id"] for r in per_hole[4]}) == len(per_hole[4])
    labels = {f"Gap {i + 1}": hole["id"] for i, hole in enumerate(result["holes"])}
    for row in per_hole[4]:
        assert row["relative_score"] == max(
            c["relative_score"]
            for c in result["candidates"]
            if c["hole_id"] == labels[row["hole_id"]]
        )
    assert overall[7:9] == per_hole[7:9] == ([], [])
    assert overall[11] == per_hole[11] == []
    assert overall[10] == per_hole[10] == ""
    selected = functions["performance_detail"](None, complete[0], overall[4], context)
    assert "Coverage contribution" in visible_text(selected)
    other = overall[4][-1]
    changed = functions["performance_detail"](
        {"row_id": other["id"]}, complete[0], overall[4], context
    )
    assert changed != selected
    assert "Show full config" in visible_text(changed)
    assert len(jobs.queue.calls) == 1


def test_study_settings_and_objective_invalidation_preserve_explicit_refresh(callbacks):
    functions, jobs, run, event = callbacks
    complete = finish(callbacks)
    run.history[0].costs[0] += 5
    stale = job_call(callbacks, previous=complete[3])
    assert stale[0]["cache_key"] is None
    assert stale[1] == ""
    with pytest.raises(PreventUpdate):
        job_call(callbacks, previous=stale[3])
    settings = job_call(callbacks, previous=stale[3], pool_size=80)
    assert settings[1] == ""
    assert len(jobs.queue.calls) == 1
    changed = job_call(callbacks, objective="objective:1", previous=settings[3])
    assert changed[0]["objective_id"] == 1 and changed[0]["cache_key"] is None
    hidden = render(functions, changed[0], "overall", {"run_id": run.id})
    assert hidden[:4] == ("—",) * 4 and hidden[4] == []
    assert not functions["performance_chart"](changed[0], "overall", {"run_id": run.id}).data
    assert functions["performance_detail"](None, changed[0], [], {"run_id": run.id}) == ""
    assert len(jobs.queue.calls) == 1


def test_missing_objective_settings_worker_and_fit_failure_are_explained(callbacks):
    idle = job_call(callbacks, objective=None)
    assert "sidebar" in idle[1] and idle[2]
    invalid = job_call(callbacks, "performance-run", clicks=1, pool_size=None)
    assert "pool_size" in invalid[1] and invalid[2] and not callbacks[1].queue.calls
    callbacks[1].queue.available = False
    failed = job_call(callbacks, "performance-run", clicks=1)
    assert "No analysis worker" in failed[1]
    callbacks[1].queue.available = True
    started = job_call(callbacks, "performance-run", clicks=2)
    queued = next(iter(callbacks[1].queue.jobs.values()))
    queued.status = "failed"
    result = job_call(callbacks, previous=started[3])
    assert "failed" in result[1]
    payload = started[0] if result[0] is views.no_update else result[0]
    rendered = render(callbacks[0], payload, "overall", {"run_id": callbacks[2].id})
    assert rendered[4] == []


def test_error_results_and_run_switch_cannot_show_other_studies(callbacks):
    complete = finish(callbacks)
    functions, jobs, run, event = callbacks
    assert render(functions, complete[0], "overall", {"run_id": "other"})[:4] == ("—",) * 4
    assert (
        functions["performance_detail"]({"row_id": "x"}, complete[0], [], {"run_id": "other"}) == ""
    )
    with pytest.raises(PreventUpdate):
        functions["performance_job"](
            1, {"run_id": "other"}, 0, None, 60, 4, 128, 42, 80, 17, 20, run.id, None
        )


def test_worker_fit_error_reaches_ui_without_scores_and_allows_retry(callbacks):
    functions, jobs, run, event = callbacks
    run.history = run.history[:5]
    complete = finish(callbacks)
    assert "Insufficient completed finite trials" in complete[1]
    assert not complete[2]
    payload = complete[0]
    if payload is views.no_update:
        payload = {"run_id": run.id, "cache_key": None}
    assert render(functions, payload, "overall", {"run_id": run.id})[:4] == ("—",) * 4


def test_small_pool_explains_holes_without_generated_candidates(callbacks):
    functions, jobs, run, event = callbacks
    started = job_call(callbacks, "performance-run", clicks=1, pool_size=1)
    jobs.queue.finish(next(iter(jobs.queue.jobs)))
    complete = job_call(callbacks, previous=started[3], pool_size=1)
    context = {"run_id": run.id}
    view = render(functions, complete[0], "holes", context)
    result = jobs.read(run.id, "candidate_scoring")["result"]
    assert len(view[4]) == 1 and view[4][0]["kde_score"] is not None
    assert view[10] == f"Gaps without a generated candidate: {len(result['holes']) - 1}."


@pytest.mark.parametrize("values", [[-12, -5, -2], [1, 3, 8], [2, 2, 2], [-1e5, 2e5]])
def test_histogram_counts_all_relative_scores_with_reference_at_zero(values):
    figure = views.performance_figure({"candidates": [{"relative_score": v} for v in values]})
    assert sum(figure.data[0].y) == len(values)
    assert figure.layout.shapes[0].x0 == figure.layout.shapes[0].x1 == 0
    assert figure.layout.shapes[0].line.dash == "dash"
    assert figure.layout.xaxis.range[0] < min(0, *values)
    assert figure.layout.xaxis.range[1] > max(0, *values)
    assert figure.layout.annotations[0].text == "Best observed trial<br>(Reference)"
    assert figure.layout.xaxis.title.text == "KDE score relative to reference"


def test_panel_titles_settings_and_candidate_selection():
    panel = views.performance_panel()
    text = visible_text(panel)
    assert "Performance scoring of coverage candidates" in text
    assert "Compute" in text
    assert "Scores are neither predicted objective values nor success probabilities." in text

    def walk(component):
        if isinstance(component, (list, tuple)):
            for child in component:
                yield from walk(child)
        elif hasattr(component, "children"):
            yield component
            yield from walk(component.children)
        else:
            yield component

    components = list(walk(panel))
    table = next(
        c for c in components if getattr(c, "id", None) == suite._id("performance-ranking")
    )
    assert not getattr(table, "editable", False)
    assert table.row_selectable == "multi"
    assert table.selected_rows == table.selected_row_ids == []
    assert table.page_action == "none" and table.sort_action == "native" and table.sort_by == []
    assert table.columns[2]["id"] == "relative_score"
    score_column = next(c for c in table.columns if c["id"] == "kde_score")
    assert score_column["name"] == "KDE score"
    assert score_column["type"] == "numeric"
    assert score_column["format"].to_plotly_json()["specifier"] == ".2f"
    relative_column = next(c for c in table.columns if c["id"] == "relative_score")
    assert relative_column["format"].to_plotly_json()["specifier"] == "+.2f"
    probability_column = next(c for c in table.columns if c["id"] == "good_probability")
    assert probability_column["name"] == "Top-20% probability"
    assert probability_column["type"] == "numeric"
    assert probability_column["format"].to_plotly_json()["specifier"] == ".2%"
    assert "Uncalibrated" in table.tooltip_header["good_probability"]
    tabs = next(c for c in components if getattr(c, "id", None) == suite._id("performance-tab"))
    groups = next(
        c for c in components if getattr(c, "className", None) == "coverage-candidate-tab-groups"
    )
    assert [heading.children for heading in groups.children] == [
        "Coverage Gaps",
        "Full Search Space",
    ]
    assert tabs.value == "overall"
    assert [tab.label for tab in tabs.children] == [
        "Best Candidates",
        "Best per Gap",
        "Best Candidates",
        "Incumbent Distance",
    ]
    assert [tab.value for tab in tabs.children] == [
        "overall",
        "holes",
        "full_space",
        "incumbent_distance",
    ]
    tooltips = {c.target: c.children for c in components if c.__class__.__name__ == "Tooltip"}
    assert [tooltips[tab.id] for tab in tabs.children] == [
        "Highest-scoring candidates across all identified coverage gaps.",
        "Highest-scoring candidate from each coverage gap.",
        "Highest-scoring candidates across the entire search space.",
        "Highest-scoring candidates selected evenly across five distance strata relative to the incumbent.",
    ]
    assert not any(
        getattr(c, "id", None) == suite._id("performance-plan_size-setting") for c in components
    )
    assert not any(getattr(c, "id", None) == suite._id("performance-mode") for c in components)


@pytest.mark.parametrize("tab", ["overall", "holes", "full_space", "incumbent_distance"])
@pytest.mark.parametrize("study", [None, {"name": 'catboost_hpo "test"', "id": 7}])
def test_selected_trials_export_full_parameters(callbacks, tab, study):
    complete = finish(callbacks)
    functions, jobs, run, _ = callbacks
    if study:
        run.meta.update(optuna_study_name=study["name"], optuna_study_id=study["id"])
    context = {"run_id": run.id}
    result = jobs.read(run.id, "candidate_scoring")["result"]
    ranked = views.ranking_candidates(result, tab)
    chosen = [ranked[0], ranked[-1]]
    if tab == "overall":
        assert len(ranked) > 8  # Selection can span table pages.
    view = render(functions, complete[0], tab, context)
    table_id = suite._id("performance-ranking")
    callbacks[3].triggered_prop_ids = {f"{table_id}.selected_rows": table_id}
    first_checked = [0, len(view[4]) - 1] if view[-1] == 1 else [0]
    selection = check_rows(functions, complete[0], context, view, first_checked)
    if view[-1] > 1:
        last_page = view[-1]
        pager_id = suite._id("performance-pagination")
        callbacks[3].triggered_prop_ids = {f"{pager_id}.active_page": pager_id}
        page = functions["performance_results"](complete[0], tab, last_page, [], context, selection)
        assert page[4][-1]["id"] == chosen[-1]["id"]
        callbacks[3].triggered_prop_ids = {f"{table_id}.selected_rows": table_id}
        with pytest.raises(PreventUpdate):
            functions["performance_select"](
                [], complete[0], context, tab, last_page, [], view[4], view[-2], selection
            )
        selection = check_rows(functions, complete[0], context, page, [len(page[4]) - 1], selection)
    link = functions["performance_export"](selection, complete[0], context)
    assert link.download == "coverage-candidates.toml"
    prefix, content = link.href.split(",", 1)
    assert prefix == "data:application/toml;charset=utf-8"
    exported = tomllib.loads(unquote(content))
    expected = {
        "trial_user_attrs": {"sampling_method": "objective_guided"},
        "trials": [c["configuration"] for c in chosen],
    }
    if study:
        expected["study"] = study
    assert exported == expected
    assert type(exported["trials"][0]["x"]) is float
    assert type(exported["trials"][0]["n"]) is int
    assert len(jobs.queue.calls) == 1


def test_export_requires_valid_selection_and_current_results(callbacks):
    complete = finish(callbacks)
    functions, jobs, run, _ = callbacks
    context = {"run_id": run.id}
    entry = jobs.read(run.id, "candidate_scoring")
    candidate = entry["result"]["candidates"][0]
    export = functions["performance_export"]
    selection = {"scope": render(functions, complete[0], "overall", context)[-2]["scope"]}
    selected = {**selection, "keys": [views.configuration_key(candidate["configuration"])]}
    for selected, payload, current_context in (
        (None, complete[0], context),
        ({**selection, "keys": ["unknown"]}, complete[0], context),
        (selected, complete[0], {"run_id": "other"}),
        (selected, {"run_id": run.id, "cache_key": "stale"}, context),
    ):
        assert export(selected, payload, current_context).disabled
    candidate["configuration"]["unsupported"] = None
    jobs._write(run.id, "candidate_scoring", entry)
    disabled = export(
        {**selection, "keys": [views.configuration_key(candidate["configuration"])]},
        complete[0],
        context,
    )
    assert disabled.disabled
    assert "cannot represent parameter" in disabled.title


def test_export_selection_survives_tabs_and_deduplicates_across_pools(callbacks):
    payload = finish(callbacks)[0]
    functions, jobs, run, event = callbacks
    context = {"run_id": run.id}
    entry = jobs.read(run.id, "candidate_scoring")
    result = entry["result"]
    shared, other = result["distance_candidates"][:2]
    views.ranking_candidates(result, "overall")[0]["configuration"] = shared["configuration"]
    jobs._write(run.id, "candidate_scoring", entry)

    def select(tab, indices, view, selection):
        event.triggered_prop_ids = {f"{suite._id('performance-ranking')}.selected_rows": True}
        assert tab == view[-2]["tab"]
        updated = check_rows(functions, payload, context, view, indices, selection)
        event.triggered_prop_ids = {}
        return updated

    overall = render(functions, payload, "overall", context)
    selection = select("overall", [0], overall, None)
    assert render(functions, payload, "holes", context, selection)[7] == [0]
    distance = render(functions, payload, "incumbent_distance", context, selection)
    assert distance[7] == [0] and distance[8] == [shared["id"]]
    selected_both = select("incumbent_distance", [0, 1], distance, selection)
    link = functions["performance_export"](selected_both, payload, context)
    assert tomllib.loads(unquote(link.href.split(",", 1)[1]))["trials"] == [
        shared["configuration"],
        other["configuration"],
    ]
    overall = render(functions, payload, "overall", context, selected_both)
    deselected = select("overall", [], overall, selected_both)
    assert render(functions, payload, "incumbent_distance", context, deselected)[7] == [1]
    assert render(functions, payload, "full_space", {"run_id": "other"}, deselected)[-2] is None
    assert len(jobs.queue.calls) == 1


def test_full_space_tab_ranks_its_pool_and_shows_sampling_details(callbacks):
    complete = finish(callbacks)
    functions, jobs, run, _ = callbacks
    context = {"run_id": run.id}
    result = jobs.read(run.id, "candidate_scoring")["result"]
    rendered = render(functions, complete[0], "full_space", context)
    ranked = views.ranking_candidates(result, "full_space")
    assert len(rendered[4]) == 8 and len(ranked) == result["supply"]["final_count"]
    assert [r["id"] for r in rendered[4]] == [c["id"] for c in ranked[:8]]
    assert [c["kde_score"] for c in ranked] == sorted(
        [c["kde_score"] for c in ranked], reverse=True
    )
    assert rendered[1] == f"{len(ranked):,}"
    assert rendered[3] == f"{ranked[0]['relative_score']:+.3f}"
    assert rendered[7:9] == ([], [])
    assert [column["id"] for column in rendered[9]] == [
        "relative_score",
        "kde_score",
        "good_probability",
        "rank",
    ]
    assert [row["kde_score"] for row in rendered[4]] == [c["kde_score"] for c in ranked[:8]]
    probabilities = [r["good_probability"] for r in rendered[4]]
    assert probabilities == sorted(probabilities, reverse=True)
    assert rendered[11] == []
    assert "Initial: 80" in rendered[10]
    assert all(row["hole_id"] is None and row["hole_radius"] is None for row in rendered[4])
    chart = functions["performance_chart"](complete[0], "full_space", context)
    assert sum(chart.data[0].y) == result["supply"]["final_count"]
    details = visible_text(
        functions["performance_detail"](rendered[5], complete[0], rendered[4], context)
    )
    assert "Full-space search" in details and "Show full config" in details
    assert "Coverage contribution" not in details
    assert len(jobs.queue.calls) == 1
    changed = job_call(callbacks, previous=complete[3], global_pool_size=90)
    assert changed[1] == "" and len(jobs.queue.calls) == 1


def test_full_space_sort_applies_to_every_page_and_tab_switch_resets_it(callbacks):
    payload = finish(callbacks)[0]
    functions, jobs, run, event = callbacks
    context = {"run_id": run.id}
    result = jobs.read(run.id, "candidate_scoring")["result"]
    ranked = views.ranking_candidates(result, "full_space")
    expected = sorted(ranked, key=lambda candidate: candidate["kde_score"])
    table_id = suite._id("performance-ranking")
    sort_by = [{"column_id": "kde_score", "direction": "asc"}]
    render_page = functions["performance_results"]

    event.triggered_prop_ids = {f"{table_id}.sort_by": table_id}
    sorted_page = render_page(payload, "full_space", 4, sort_by, context, None)
    assert sorted_page[6] == 1
    assert [row["id"] for row in sorted_page[4]] == [c["id"] for c in expected[:8]]

    pager_id = suite._id("performance-pagination")
    event.triggered_prop_ids = {f"{pager_id}.active_page": pager_id}
    next_page = render_page(payload, "full_space", 2, sort_by, context, None)
    assert next_page[6] == 2 and next_page[11] == sort_by
    assert [row["id"] for row in next_page[4]] == [c["id"] for c in expected[8:16]]

    tab_id = suite._id("performance-tab")
    event.triggered_prop_ids = {f"{tab_id}.value": tab_id}
    switched = render_page(payload, "holes", 2, sort_by, context, None)
    assert switched[6] == 1 and switched[11] == []


def test_distance_view_keeps_round_robin_order_and_geometry(callbacks):
    complete = finish(callbacks)
    functions, jobs, run, _ = callbacks
    context = {"run_id": run.id}
    result = jobs.read(run.id, "candidate_scoring")["result"]
    rendered = render(functions, complete[0], "incumbent_distance", context)
    rows = rendered[4]
    assert len(rows) == 8 and rendered[-1] == 3
    assert [r["rank"] for r in rows] == list(range(1, 9))
    assert [r["bin"] for r in rows] == [1, 2, 3, 4, 5, 1, 2, 3]
    assert [column["id"] for column in rendered[9]][:2] == ["bin", "distance"]
    assert "Selected 20 of 20 · By stratum: 1: 4 · 2: 4 · 3: 4 · 4: 4 · 5: 4" in rendered[10]
    all_candidates = {c["id"]: c for c in views.ranking_candidates(result, "full_space")}
    for row in rows:
        candidate = all_candidates[row["id"]]
        assert row["kde_score"] == candidate["kde_score"]
        assert row["distance"] == candidate["distance"]
    detail = visible_text(
        functions["performance_detail"]({"row_id": rows[-1]["id"]}, complete[0], rows, context)
    )
    assert "Distance stratum" in detail and "Distance to incumbent (RMS)" in detail


def test_limited_supply_reuses_older_cached_pool_and_reports_shortages(callbacks):
    complete = finish(callbacks)
    functions, jobs, run, _ = callbacks
    context = {"run_id": run.id}
    entry = jobs.read(run.id, "candidate_scoring")
    result = entry["result"]
    result.pop("distance_candidates")
    farthest = [c for c in result["full_space_candidates"] if c["bin"] == 5]
    result["full_space_candidates"] = farthest[:3]
    jobs._write(run.id, "candidate_scoring", entry)
    distance = render(functions, complete[0], "incumbent_distance", context)
    assert [row["bin"] for row in distance[4]] == [5, 5, 5]
    assert "Selected 3 of 20" in distance[10]
    assert "Limited candidate supply in strata 1, 2, 3, 4, 5." in distance[10]
    assert render(functions, complete[0], "full_space", context)[4]
    assert render(functions, complete[0], "overall", context)[4]


@pytest.mark.parametrize("reason", ["finite_space_exhausted", "sampling_budget_reached"])
def test_empty_global_pool_keeps_hole_results_available_and_explains_limit(callbacks, reason):
    complete = finish(callbacks)
    functions, jobs, run, _ = callbacks
    entry = jobs.read(run.id, "candidate_scoring")
    entry["result"].update(full_space_candidates=[], distance_candidates=[])
    entry["result"]["global_sampling"].update(count=0, stop_reason=reason)
    jobs._write(run.id, "candidate_scoring", entry)
    context = {"run_id": run.id}
    rendered = render(functions, complete[0], "incumbent_distance", context)
    assert rendered[1] == "0" and rendered[3] == "—" and rendered[4] == []
    assert (
        "No unseen configurations remain"
        if reason == "finite_space_exhausted"
        else "sampling limit reached"
    ) in rendered[10]
    assert render(functions, complete[0], "overall", context)[4]


def test_global_only_results_and_older_cached_results_render_without_errors(callbacks):
    complete = finish(callbacks)
    functions, jobs, run, _ = callbacks
    entry = jobs.read(run.id, "candidate_scoring")
    entry["result"].update(candidates=[], holes=[])
    jobs._write(run.id, "candidate_scoring", entry)
    context = {"run_id": run.id}
    rendered = render(functions, complete[0], "incumbent_distance", context)
    assert len(rendered[4]) == 8 and "Selected 20 of 20" in rendered[10]
    assert functions["performance_chart"](complete[0], "full_space", context).data
    assert "Full-space search" in visible_text(
        functions["performance_detail"](rendered[5], complete[0], rendered[4], context)
    )
    entry["result"].pop("full_space_candidates")
    entry["result"].pop("global_sampling")
    entry["result"].pop("distance_candidates")
    jobs._write(run.id, "candidate_scoring", entry)
    rendered = render(functions, complete[0], "incumbent_distance", context)
    assert rendered[4] == [] and "Compute" in rendered[10]


@pytest.mark.parametrize(
    "score, good_count, bad_count, expected",
    [
        (0, 2, 5, 2 / 7),  # Rounding the split can change the prior from exactly 20%.
        (4.9415, 1, 4, 0.9722183757),
        (8.7992, 1, 4, 0.999397),
        (-10000, 1, 4, 0),
        (10000, 1, 4, 1),
    ],
)
def test_probability_uses_raw_score_and_actual_group_sizes(score, good_count, bad_count, expected):
    result = {
        "holes": [],
        "model": {"good_trials": list(range(good_count)), "bad_trials": list(range(bad_count))},
        "full_space_candidates": [
            {
                "id": "candidate",
                "kde_score": score,
                "relative_score": score - 8.7992,
                "configuration": {"x": 0.5},
            }
        ],
    }
    row = views.ranking_rows(result, result["full_space_candidates"], 0, [])[0]
    assert row["kde_score"] == score
    assert row["good_probability"] == pytest.approx(expected, abs=1e-6)
