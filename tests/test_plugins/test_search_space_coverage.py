"""The coverage page never starts expensive work without a module button."""

from types import SimpleNamespace

import numpy as np
import pytest
from ConfigSpace import (
    CategoricalHyperparameter,
    ConfigurationSpace,
    EqualsCondition,
    ForbiddenEqualsClause,
    ForbiddenLessThanRelation,
    NormalFloatHyperparameter,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)
from dash import Dash, dcc, html
from dash.exceptions import PreventUpdate

import deepcave
from deepcave.evaluators.coverage import (
    compute_pairwise_coverage,
    compute_univariate_coverage,
    normalize_configurations,
    prepare_coverage,
)
from deepcave.plugins.hyperparameter import coverage_views as views
from deepcave.plugins.hyperparameter import search_space_coverage as suite
from deepcave.runs.status import Status
from deepcave.utils.run_caches import RunCaches
from deepcave.utils.sampling import MISSING_METHOD, filtered_run, method_token

from tests.test_evaluators.test_sensitivity import make_run  # noqa: F401


def visible_text(component):
    if isinstance(component, str):
        return component
    if isinstance(component, (list, tuple)):
        return " ".join(visible_text(child) for child in component)
    return visible_text(getattr(component, "children", []))


class FakeQueue:
    def __init__(self):
        self.jobs = {}
        self.calls = []
        self.available = True

    def ready(self):
        return self.available

    def enqueue(self, function, args, job_id, meta):
        job = SimpleNamespace(id=job_id, status="queued", result=None, function=function, args=args)
        job.get_status = lambda refresh=True: job.status
        self.jobs[job_id] = job
        self.calls.append(meta)

    def get_job(self, job_id):
        return self.jobs[job_id]

    def delete_job(self, job_id):
        self.jobs.pop(job_id, None)

    def finish(self, job_id):
        job = self.jobs[job_id]
        job.result = job.function(*job.args)
        job.status = "finished"


@pytest.fixture
def run():
    configs = [{"x": 0.25, "y": 0.75}, {"x": 0.75, "y": 0.25}]
    return SimpleNamespace(
        id="run",
        name="Example run",
        latest_change=1,
        configspace=ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0)}),
        history=[
            SimpleNamespace(config_id=i, budget=1, seed=0, status=Status.SUCCESS) for i in range(2)
        ],
        get_config=lambda index: configs[index],
    )


def test_api_defaults_only_compute_cheap_analyses(monkeypatch, run):
    def unexpected(*args, **kwargs):
        pytest.fail("Opening coverage must not dispatch expensive analyses")

    monkeypatch.setattr(suite, "run_coverage_analysis", unexpected)
    result = suite.SearchSpaceCoverage.process(run, {})
    assert result["overview"]["trials"] == 2
    assert len(result["parameters"]) == 2


def test_combinatorial_settings_only_validate_consumed_controls():
    assert suite.analysis_options("combinatorial", None, None, None) == {}
    assert suite.analysis_options("combinatorial_baseline", 2, None, 7) == {"designs": 2, "seed": 7}
    with pytest.raises(ValueError, match="Reference designs"):
        suite.analysis_options("combinatorial_baseline", 0, None, 7)


@pytest.mark.parametrize(
    "field,label",
    [
        ("baseline_version", "Select Compute to use the updated strength calculation"),
        ("trial_estimate_version", ""),
    ],
)
def test_saved_baselines_request_refresh_without_starting_jobs(
    callbacks, tmp_path, run, field, label
):
    registered, queue, event = callbacks
    data = prepare_coverage(run)
    result = suite.SearchSpaceCoverage.process(
        run, {"analysis": "combinatorial_baseline", "designs": 2}
    )
    (result["observed"] if field == "trial_estimate_version" else result).pop(field)
    suite.CoverageJobs(tmp_path, queue)._write(
        run.id,
        "combinatorial_baseline",
        {
            "status": "completed",
            "result": result,
            "fingerprint": data.fingerprint,
            "version": suite.VERSION,
            "trial_count": data.count,
            "options": {"designs": 2, "seed": 0},
        },
    )
    updates = [callback for callback in registered if callback.__name__ == "update"]
    callback = dict(zip(suite.UI_ANALYSES, updates))["combinatorial_baseline"]
    event.triggered_id = suite._id("tick")
    output = callback(0, 0, 1, {"run_id": run.id}, 2, 32, 0, None, run.id)
    assert output[0]["status"] == "stale"
    assert output[1] == label
    assert output[2] == "Compute"
    assert not queue.calls


def test_combinatorial_profile_and_random_reference_are_view_only(callbacks, run):
    registered, queue, _ = callbacks
    callback = next(c for c in registered if c.__name__ == "combinatorial_results")
    data = prepare_coverage(run)
    context = {"run_id": run.id}
    observed = {
        "run_id": run.id,
        "fingerprint": data.fingerprint,
        "version": suite.VERSION,
        "trial_count": data.count,
        "result": suite.SearchSpaceCoverage.process(run, {"analysis": "combinatorial"}),
    }
    baseline = {
        **observed,
        "result": suite.SearchSpaceCoverage.process(
            run, {"analysis": "combinatorial_baseline", "designs": 2}
        ),
    }
    view = callback(context, baseline)
    text = visible_text(view)
    selector = view[0].children[0].children[1]
    assert "t = 1" in visible_text(selector.options[0]["label"])
    assert "Coverage at next strength" in text
    assert "Trial-count" not in text
    assert "Coverage by resolution and interaction strength" not in text
    assert "Measured trial data" not in text
    assert "Method & level definitions" not in text
    assert "Random comparison" not in text
    assert "Parameters ·" not in text
    assert "Random baseline ·" not in text
    strength = selector.options[0]["label"].children[1].children[0]
    assert "title" not in strength.to_plotly_json()["props"]
    assert "Random strength:" not in visible_text(selector.options[0]["label"])
    assert "Selected parameter group" not in text
    assert "Random strength distribution" not in text
    _, mismatch = suite._combinatorial_snapshot(
        context, observed, {**baseline, "fingerprint": "older"}
    )
    assert mismatch is None
    other = callback({"run_id": "other"}, baseline)
    assert "Run combinatorial coverage" in visible_text(other)
    detail = next(c for c in registered if c.__name__ == "combinatorial_detail")
    assert detail([], context, baseline)[0] is None
    assert detail([2], context, baseline)[:2] == (None, [2])
    assert not queue.calls


def test_strength_profile_explains_next_strength_and_ranks_missing_groups(callbacks, run):
    from deepcave.plugins.hyperparameter.combinatorial_views import (
        combinatorial_resolution_detail,
        combinatorial_view,
    )

    cell = {
        "strength": 2,
        "status": "computed",
        "coverage": 237 / 240,
        "covered": 237,
        "total": 240,
        "missing": 3,
        "complete_groups": 13,
        "groups": 15,
        "group_covered": [15 if i == 0 else 14 if i == 9 else 16 for i in range(15)],
        "deficits": [
            {
                "parameters": ["a", "b"],
                "missing": 1,
                "covered": 15,
                "total": 16,
                "coverage": 15 / 16,
            },
            {
                "parameters": ["c", "d"],
                "missing": 2,
                "covered": 14,
                "total": 16,
                "coverage": 14 / 16,
            },
        ],
    }
    result = {
        "parameters": list("abcdef"),
        "trials": 80,
        "max_strength": 2,
        "rows": [
            {
                "resolution": 4,
                "observed_strength": 1,
                "strength_is_lower_bound": False,
                "trial_bound": 3,
                "levels": dict.fromkeys("abcdef", 4),
                "cells": [cell],
                "discretization": {
                    "points": [[0] * 6, [1] * 6] * 40,
                    "definitions": {},
                },
            }
        ],
    }
    profile = combinatorial_view(result)
    selector = profile.children[0].children[1]
    assert isinstance(selector, dcc.Checklist)
    assert selector.value == []
    label = visible_text(selector.options[0]["label"])
    assert all(text in label for text in ["4 levels", "t = 1 /6", "98.8%"])
    assert "max. feasible strength" not in label
    value = selector.options[0]["label"].children[1].children[0]
    assert value.children[0].children == "t = 1"
    assert value.children[0].className == "coverage-strength-badge"
    assert value.children[1].children == "/6"
    assert value.children[1].className == "coverage-strength-total"
    assert len(selector.options[0]["label"].children[1].children) == 1
    assert "Random reference:" not in label
    columns = selector.options[0]["label"].children
    assert len(columns) == 6
    assert columns[3].children == "Not computed"
    assert columns[4].children == "2"
    assert columns[5].children == "4,096"
    assert "maximum strength t = 6" in columns[5].title
    assert visible_text(columns[2]).strip() == "98.8%"
    assert "repetitions count once" in columns[4].title
    headers = profile.children[0].children[0]
    assert [column.children for column in headers.children] == [
        "Parameter resolution",
        "Achieved strength",
        "Coverage at next strength",
        "Minimum trials to next strength",
        "Observed configurations",
        "Possible configurations",
    ]
    assert "coverage-benchmark-track" not in str(profile)
    assert "Random 5–95%" not in visible_text(profile)
    assert len(profile.children) == 1
    assert "Method & level definitions" not in visible_text(profile)
    assert "Advanced Details" not in visible_text(profile)
    registered, queue, _ = callbacks
    detail = next(c for c in registered if c.__name__ == "combinatorial_detail")
    entry = {"run_id": run.id, "result": {"observed": result}}
    assert detail([4], {"run_id": run.id}, entry)[:2] == (None, [4])
    diagnosis = combinatorial_resolution_detail(result, 4)
    text = visible_text(diagnosis)
    assert "Strength 2 · Coverage gaps" in text
    assert "2 of 15 parameter groups incomplete" in text
    assert "All combinations up to strength" not in text
    assert "Trial-count limit" not in text
    overview = diagnosis.children.children[-1].children
    rows = overview.children[2].children
    assert visible_text(rows[0].children[0].children[0]) == "c d"
    assert visible_text(rows[1].children[0].children[0]) == "a b"
    assert len(rows) == 2
    assert "2 / 16 87.5%" in " ".join(visible_text(rows[0]).split())
    assert all(isinstance(row, html.Details) and not row.open for row in rows)
    assert detail([8], {"run_id": run.id}, entry)[0] is None
    assert not queue.calls


@pytest.mark.parametrize("proven,label", [(False, "≈ 3"), (True, "3")])
def test_estimated_trials_distinguish_heuristic_plans_from_proven_minima(proven, label):
    from deepcave.plugins.hyperparameter.combinatorial_views import _estimated_trials_cell

    cell = _estimated_trials_cell(
        {
            "trial_estimate": {
                "trials": 3,
                "optimality_proven": proven,
                "status": "Completed",
            }
        }
    )
    assert cell.children == label
    assert ("smaller plan may exist" in cell.title) is not proven


def test_incomplete_estimates_do_not_display_partial_trial_counts_as_sufficient():
    from deepcave.plugins.hyperparameter.combinatorial_views import _estimated_trials_cell

    cell = _estimated_trials_cell(
        {
            "trial_estimate": {
                "trials": None,
                "status": "Incomplete",
                "proposed_trials": 10,
                "reason": "timeout",
            }
        }
    )
    assert cell.children == "Incomplete"
    assert "10 proposed trials do not close every gap" in cell.title


def test_profile_counts_unique_full_configurations_at_each_binning_resolution():
    from deepcave.evaluators.combinatorial import compute_combinatorial_coverage
    from deepcave.plugins.hyperparameter.combinatorial_views import combinatorial_view

    space = ConfigurationSpace(space={"a": (0.0, 1.0), "b": (0.0, 1.0)})
    data = normalize_configurations(
        space,
        [
            {"a": 0.1, "b": 0.1},
            {"a": 0.3, "b": 0.1},
            {"a": 0.1, "b": 0.1},
            {"a": 0.7, "b": 0.7},
        ],
    )
    profile = combinatorial_view(compute_combinatorial_coverage(data))
    options = profile.children[0].children[1].options
    assert [option["label"].children[4].children for option in options] == ["2", "2", "3", "3"]
    assert [option["label"].children[5].children for option in options] == ["4", "9", "16", "64"]
    assert all(int(option["label"].children[4].children) <= data.count for option in options)
    assert "Nr. possible configurations (next strength)" not in visible_text(profile)


def test_coverage_array_rows_toggle_close_and_switch_without_starting_jobs(callbacks, run):
    registered, queue, _ = callbacks
    callback = next(c for c in registered if c.__name__ == "combinatorial_detail")
    context = {"run_id": run.id}
    entry = {
        "run_id": run.id,
        "result": {
            "observed": suite.SearchSpaceCoverage.process(run, {"analysis": "combinatorial"})
        },
    }
    opened, values, previous = callback([2], context, entry)
    assert opened is None
    assert previous["resolution"] == 2
    assert values == [2]
    switched, values, previous = callback([2, 4], context, entry, previous)
    assert switched is None
    assert previous["resolution"] == 4
    assert values == [4]
    # Normalizing the selected row and refreshing results keep the same detail open.
    refreshed, values, previous = callback(values, context, entry, previous)
    assert refreshed is None
    assert previous["resolution"] == 4
    assert values == [4]
    closed, values, previous = callback([], context, entry, previous)
    assert closed is None
    assert values == []
    reopened, values, previous = callback([4], context, entry, previous)
    assert reopened is None
    assert previous["resolution"] == 4
    other_run, values, _ = callback(
        values, {"run_id": "other"}, {**entry, "run_id": "other"}, previous
    )
    assert other_run is None
    assert values == []
    assert not queue.calls


def test_combinatorial_group_interactions_only_use_saved_results(callbacks, run, monkeypatch):
    from deepcave.evaluators import combinatorial as ccm
    from deepcave.plugins.hyperparameter import combinatorial_groups as group_views

    space = ConfigurationSpace(space={name: (0.0, 1.0) for name in "abc"})
    data = normalize_configurations(space, [{"a": 0, "b": 0, "c": 0}, {"a": 1, "b": 1, "c": 1}] * 4)
    result = ccm.compute_combinatorial_coverage(data)
    entry = {"run_id": run.id, "result": {"observed": result}}
    context = {"run_id": run.id}
    resolution = {"run_id": run.id, "resolution": 2}
    identity = {"type": suite._id("group-open"), "resolution": 2, "group": 0}
    registered, queue, _ = callbacks
    filters = next(c for c in registered if c.__name__ == "combinatorial_groups")
    detail = next(c for c in registered if c.__name__ == "combinatorial_group_detail")
    paginate = next(c for c in registered if c.__name__ == "combinatorial_group_page")

    def unexpected(*args, **kwargs):
        pytest.fail("View-only interactions must reuse saved results")

    monkeypatch.setattr(ccm, "compute_combinatorial_coverage", unexpected)
    monkeypatch.setattr(ccm, "compute_combinatorial_baseline", unexpected)
    monkeypatch.setattr(suite, "_prepared", unexpected)
    missing_tuple_page = group_views.missing_tuple_page
    monkeypatch.setattr(group_views, "missing_tuple_page", unexpected)
    overview = filters(["a", "b"], "all", [], resolution, context, entry)
    assert "2 / 4 50.0%" in visible_text(overview)
    assert "Random" not in visible_text(overview)
    with pytest.raises(PreventUpdate):
        detail(0, False, identity, resolution, context, entry)

    monkeypatch.setattr(group_views, "missing_tuple_page", missing_tuple_page)
    opened, content = detail(1, False, identity, resolution, context, entry)
    assert opened
    assert "Missing bin combinations" in visible_text(content)
    assert content.children[1].columns == [{"id": "a", "name": "a"}, {"id": "b", "name": "b"}]
    assert detail(2, True, identity, resolution, context, entry) == (False, None)
    assert detail(1, False, identity, {"resolution": 4}, context, entry) == (False, None)
    page, tooltips = paginate(0, identity, resolution, context, entry)
    assert page == [{"a": "[0, 0.5)", "b": "[0.5, 1]"}, {"a": "[0.5, 1]", "b": "[0, 0.5)"}]
    assert tooltips[0]["b"]["value"] == "[0.5, 1]"
    with pytest.raises(PreventUpdate):
        paginate(0, identity, resolution, {"run_id": "other"}, entry)
    assert not queue.calls


def test_shared_coverage_refresh_updates_measurement_and_baseline_in_one_job(
    callbacks, tmp_path, run
):
    registered, queue, event = callbacks
    jobs = suite.CoverageJobs(tmp_path, queue)
    history = run.history
    run.history = history[:1]
    old_result = suite.SearchSpaceCoverage.process(run, {"analysis": "combinatorial"})
    run.history = history
    jobs._write(run.id, "combinatorial", {"result": old_result})
    context = {"run_id": run.id}
    render = next(c for c in registered if c.__name__ == "combinatorial_results")
    old_profile = render(context, None)[0].children[0].children[1]
    assert old_profile.options[0]["label"].children[5].children == "1"
    updates = [c for c in registered if c.__name__ == "update"]
    refresh = dict(zip(suite.UI_ANALYSES, updates))["combinatorial_baseline"]
    event.triggered_id = suite._id("combinatorial_baseline-run")
    started = refresh(1, 0, 1, context, 2, 32, 0, None, run.id)
    assert started[3] is True
    assert len(queue.calls) == 1
    assert queue.calls[0]["analysis"] == "combinatorial_baseline"
    running_profile = render(context, started[0])[0].children[0].children[1]
    assert running_profile.options[0]["label"].children[5].children == "1"
    queue.finish(started[4]["job"]["id"])
    event.triggered_id = suite._id("tick")
    completed = refresh(1, 0, 2, context, 2, 32, 0, started[4], run.id)
    assert completed[3] is False
    assert completed[2] == "Compute"
    assert completed[0]["result"]["observed"]["trials"] == 2
    assert completed[0]["result"]["designs"] == 2
    result, explanations = render(context, completed[0])
    assert completed[0]["result"]["forecast"]["observed"] == completed[0]["result"]["observed"]
    assert "Coverage by resolution and interaction strength" not in visible_text(result)
    assert "Method & level definitions" not in visible_text(result)
    assert explanations == []
    assert len(queue.calls) == 1


def test_strength_profile_distinguishes_complete_uncomputed_and_trial_limits(run):
    from deepcave.plugins.hyperparameter.combinatorial_views import (
        combinatorial_resolution_detail,
        combinatorial_view,
    )

    result = suite.SearchSpaceCoverage.process(run, {"analysis": "combinatorial"})
    result["rows"] = [result["rows"][0]]
    columns = combinatorial_view(result).children[0].children[1].options[0]["label"].children
    assert [column.children for column in columns[4:6]] == ["2", "4"]
    assert "at least" in columns[2].title
    text = visible_text(combinatorial_resolution_detail(result, 2))
    assert "1 of 1 parameter group incomplete" in text
    row = result["rows"][0]
    row["cells"][1]["status"] = "work_limit"
    row["strength_is_lower_bound"] = True
    view = combinatorial_view(result)
    label = visible_text(view.children[0].children[1].options[0]["label"])
    assert "t ≥ 1" in label and "…" in label
    assert "next strength is unknown" in visible_text(combinatorial_resolution_detail(result, 2))
    row["observed_strength"] = 2
    row["strength_is_lower_bound"] = False
    label = visible_text(combinatorial_view(result).children[0].children[1].options[0]["label"])
    assert "All strengths covered" not in label
    assert (
        "All strengths covered"
        in combinatorial_view(result).children[0].children[1].options[0]["label"].children[2].title
    )


def test_normalized_data_and_marginals_are_reused(monkeypatch, run):
    suite.clear_coverage_cache()
    original = suite.prepare_coverage
    calls = []

    def tracked(run):
        calls.append(run.id)
        return original(run)

    monkeypatch.setattr(suite, "prepare_coverage", tracked)
    assert suite._prepared(run) is suite._prepared(run)
    assert calls == ["run"]
    run.latest_change = 2
    suite._prepared(run)
    assert calls == ["run", "run"]


def test_jobs_have_independent_caches_and_survive_run_invalidation(tmp_path, run):
    queue = FakeQueue()
    jobs = suite.CoverageJobs(tmp_path / "run_cache", queue)
    data = prepare_coverage(run)
    assert jobs.poll(run.id, "pairwise") == {}
    assert not queue.calls
    started = jobs.start(run, "pairwise", data, {})
    assert suite.analysis_status(started, data, {}) == "running"
    # Repeated clicks and another page session do not duplicate an active job.
    jobs.start(run, "pairwise", data, {})
    assert len(queue.calls) == 1
    queue.finish(started["job"]["id"])
    finished = jobs.poll(run.id, "pairwise")
    assert suite.analysis_status(finished, data, {}) == "completed"
    assert jobs.poll(run.id, "radius") == {}
    assert not queue.jobs

    config = SimpleNamespace(CACHE_DIR=tmp_path, DEBUG=False)
    caches = RunCaches(config)
    (caches.cache_dir / run.id).mkdir()
    caches.clear_run(run)
    reopened = suite.CoverageJobs(caches.cache_dir, queue)
    assert reopened.read(run.id, "pairwise")["result"] == finished["result"]
    changed = prepare_coverage(run)
    changed.fingerprint = "new-trials"
    changed.values.append({"x": 0.5, "y": 0.5})
    assert suite.analysis_status(finished, changed, {}) == "stale"
    assert len(queue.calls) == 1
    caches.clear()
    assert reopened.read(run.id, "pairwise") == {}


def test_inflight_snapshot_becomes_stale_and_does_not_restart(tmp_path, run):
    queue = FakeQueue()
    jobs = suite.CoverageJobs(tmp_path, queue)
    data = prepare_coverage(run)
    started = jobs.start(run, "discrepancy", data, {})
    current = prepare_coverage(run)
    current.fingerprint = "updated"
    queue.finish(started["job"]["id"])
    result = jobs.poll(run.id, "discrepancy")
    assert result["fingerprint"] == data.fingerprint
    assert suite.analysis_status(result, current, {}) == "stale"
    assert len(queue.calls) == 1
    assert suite.CoverageJobs(tmp_path, queue).read(run.id, "discrepancy") == result


def test_failures_keep_prior_results_and_allow_explicit_retry(tmp_path, run):
    queue = FakeQueue()
    jobs = suite.CoverageJobs(tmp_path, queue)
    data = prepare_coverage(run)
    first = jobs.start(run, "discrepancy", data, {})
    queue.finish(first["job"]["id"])
    result = jobs.poll(run.id, "discrepancy")["result"]
    retry = jobs.start(run, "discrepancy", data, {})
    queue.jobs[retry["job"]["id"]].status = "failed"
    failed = jobs.poll(run.id, "discrepancy")
    assert failed["status"] == "failed" and failed["result"] == result
    assert suite.analysis_status(failed, data, {}) == "failed"
    retry = jobs.start(run, "discrepancy", data, {})
    assert retry["status"] == "running"
    assert len(queue.calls) == 3


def test_missing_worker_does_not_hide_existing_results(tmp_path, run):
    queue = FakeQueue()
    queue.available = False
    jobs = suite.CoverageJobs(tmp_path, queue)
    result = jobs.start(run, "radius", prepare_coverage(run), {"reference_samples": 32, "seed": 0})
    assert result["status"] == "failed"
    assert "worker" in result["error"]
    assert not queue.calls


def test_controls_invalidate_only_the_modules_that_use_them():
    assert suite.analysis_options("pairwise", None, None, None) == {}
    assert suite.analysis_options("discrepancy", None, 32, 7) == {
        "reference_samples": 32,
        "seed": 7,
    }
    assert suite.analysis_options("radius", None, 32, 7) == {"reference_samples": 32, "seed": 7}
    assert suite.analysis_options("growth", 500, 32, 7) == suite.analysis_options(
        "growth", 1000, 32, 7
    )
    for invalid in (None, 0, 2.5, True, 2001):
        with pytest.raises(ValueError):
            suite.analysis_options("baseline", invalid, 32, 0)


def test_cancel_stops_only_the_selected_job_and_preserves_previous_results(tmp_path, run):
    queue = FakeQueue()
    jobs = suite.CoverageJobs(tmp_path, queue)
    data = prepare_coverage(run)
    initial = jobs.start(run, "discrepancy", data, {})
    queue.finish(initial["job"]["id"])
    previous = jobs.poll(run.id, "discrepancy")
    repeated = jobs.start(run, "discrepancy", data, {})
    other = jobs.start(run, "pairwise", data, {})
    cancelled = jobs.cancel(run.id, "discrepancy")
    assert cancelled["result"] == previous["result"]
    assert cancelled["computed_at"] == previous["computed_at"]
    assert cancelled["cancelled"] is True
    assert suite.analysis_status(cancelled, data, {}) == "completed"
    assert repeated["job"]["id"] not in queue.jobs
    assert other["job"]["id"] in queue.jobs
    fresh = jobs.cancel(run.id, "pairwise")
    assert suite.analysis_status(fresh, data, {}) == "not_run"
    assert not queue.jobs


def test_region_table_keeps_parameters_inactive_in_the_first_region():
    table = views._table(
        [{"parent": "off", "distance": 1}, {"parent": "on", "child": 0.25, "distance": 0.5}]
    )
    assert "child" in [column["id"] for column in table.columns]


@pytest.fixture
def callbacks(monkeypatch, tmp_path, run):
    registered = []

    def register(*args, **kwargs):
        def decorate(function):
            registered.append(function)
            return function

        return decorate

    queue = FakeQueue()

    class CallbackContext(SimpleNamespace):
        @property
        def triggered_prop_ids(self):
            return {"trigger": self.triggered_id} if self.triggered_id else {}

    context = CallbackContext(triggered_id=None)
    monkeypatch.setattr(suite, "ctx", context)
    monkeypatch.setattr(deepcave, "app", SimpleNamespace(callback=register), raising=False)
    monkeypatch.setattr(deepcave, "queue", queue, raising=False)
    monkeypatch.setattr(deepcave, "rc", SimpleNamespace(cache_dir=tmp_path), raising=False)
    monkeypatch.setattr(
        deepcave, "run_handler", SimpleNamespace(get_run=lambda _: run), raising=False
    )
    suite.clear_coverage_cache()
    plugin = suite.SearchSpaceCoverage()
    suite.SearchSpaceCoverage.register_callbacks.__wrapped__(plugin)
    return registered, queue, context


def test_each_button_is_the_only_start_trigger(callbacks, run):
    registered, queue, event = callbacks
    context = {"run_id": run.id, "fingerprint": prepare_coverage(run).fingerprint, "revision": 0}
    analysis_callbacks = [callback for callback in registered if callback.__name__ == "update"]
    assert len(analysis_callbacks) == len(suite.UI_ANALYSES)
    for analysis, callback in zip(suite.UI_ANALYSES, analysis_callbacks):
        for trigger in (
            None,
            suite._id("tick"),
            suite._id("context"),
            suite._id("designs"),
            suite._id("references"),
            suite._id("tabs"),
            suite._id("growth-overlay"),
            suite._id("pair-metric"),
        ):
            event.triggered_id = trigger
            output = callback(12, 0, 1, context, 2, 32, 0, None, run.id)
            assert output[1] == (
                "" if analysis in ("pairwise", "combinatorial_baseline") else "Not computed"
            )
            assert not queue.calls
    for index, (analysis, callback) in enumerate(zip(suite.UI_ANALYSES, analysis_callbacks)):
        event.triggered_id = suite._id(f"{analysis}-run")
        output = callback(1, 0, 1, context, 2, 32, 0, None, run.id)
        assert output[3] is True
        assert queue.calls[-1]["analysis"] == analysis
        assert len(queue.calls) == index + 1


def _coverage_refresh_call(callback, run, **overrides):
    values = dict(
        n_clicks=0,
        cancel_clicks=0,
        _=0,
        context={"run_id": run.id, "fingerprint": prepare_coverage(run).fingerprint},
        designs=2,
        references=32,
        seed=0,
        previous=None,
        active_run=run.id,
        current=None,
        probability=0.8,
        simulations=32,
        max_trials=10000,
        timeout=30,
    )
    values.update(overrides)
    return callback(**values)


def _forecast_text(view):
    selector = view.children[0].children[1]
    return (
        visible_text(view)
        + " "
        + " ".join(visible_text(option["label"]) for option in selector.options)
    )


def test_refresh_computes_coverage_and_forecast_in_one_cached_job(
    callbacks, tmp_path, run, monkeypatch
):
    from deepcave.evaluators import coverage_forecast

    registered, queue, event = callbacks
    updates = [c for c in registered if c.__name__ == "update"]
    refresh = dict(zip(suite.UI_ANALYSES, updates))["combinatorial_baseline"]
    for trigger in ("context", "tick", "seed", "forecast-probability", "tabs"):
        event.triggered_id = suite._id(trigger)
        output = _coverage_refresh_call(refresh, run, n_clicks=9)
        assert output[0]["status"] == "not_run"
        assert queue.calls == []

    event.triggered_id = suite._id("combinatorial_baseline-run")
    started = _coverage_refresh_call(refresh, run, n_clicks=1)
    assert started[3] is True and len(queue.calls) == 1
    assert started[1] == ""
    assert queue.calls[0]["analysis"] == "combinatorial_baseline"
    job = next(iter(queue.jobs.values()))

    def unexpected(*args, **kwargs):
        pytest.fail("The combined forecast must reuse its measured coverage snapshot")

    monkeypatch.setattr(coverage_forecast, "compute_combinatorial_coverage", unexpected)
    queue.finish(job.id)
    event.triggered_id = suite._id("tick")
    finished = _coverage_refresh_call(refresh, run, n_clicks=1, previous=started[4])
    assert finished[0]["status"] == "completed" and finished[3] is False
    assert finished[2] == "Compute"
    saved = suite.CoverageJobs(tmp_path, queue).read(run.id, "combinatorial_baseline")
    result = saved["result"]
    assert result == finished[0]["result"]
    assert result["forecast"]["observed"] == result["observed"]
    assert result["forecast"]["source_fingerprint"] == saved["fingerprint"]
    assert result["forecast"]["probability_threshold"] == 0.8
    assert result["forecast"]["simulations"] == 32
    render = next(c for c in registered if c.__name__ == "combinatorial_results")
    view, explanations = render({"run_id": run.id}, finished[0])
    assert "Needed random trials for next strength" in _forecast_text(view)
    cell = view.children[0].children[1].options[0]["label"].children[3]
    assert isinstance(cell.children[0].children[0], html.Strong)
    assert "probability of reaching 100% coverage" in visible_text(explanations)

    changed = _coverage_refresh_call(refresh, run, probability=0.95, previous=finished[4])
    assert changed[0]["status"] == "stale" and len(queue.calls) == 1
    assert "80%" in visible_text(render({"run_id": run.id}, changed[0])[1])
    monkeypatch.setattr(suite, "FORECAST_VERSION", suite.FORECAST_VERSION + 1)
    assert _coverage_refresh_call(refresh, run)[0]["status"] == "stale"


def test_combined_refresh_validates_forecast_controls_and_cancels_one_job(callbacks, run):
    registered, queue, event = callbacks
    updates = [c for c in registered if c.__name__ == "update"]
    refresh = dict(zip(suite.UI_ANALYSES, updates))["combinatorial_baseline"]
    event.triggered_id = suite._id("combinatorial_baseline-run")
    invalid = _coverage_refresh_call(refresh, run, n_clicks=1, simulations=0)
    assert invalid[3] is True and not queue.calls
    started = _coverage_refresh_call(refresh, run, n_clicks=1)
    assert started[3] is True and len(queue.jobs) == 1
    event.triggered_id = suite._id("combinatorial_baseline-cancel")
    cancelled = _coverage_refresh_call(
        refresh, run, n_clicks=1, cancel_clicks=1, previous=started[4]
    )
    assert not queue.jobs and len(queue.calls) == 1
    assert cancelled[4]["cancelled"]
    assert cancelled[3] is False


def test_combined_forecast_does_not_mix_different_histories(callbacks, run):
    registered, _, _ = callbacks
    result = suite.SearchSpaceCoverage.process(
        run, {"analysis": "combinatorial_baseline", "designs": 2}
    )
    result["forecast"] = suite.SearchSpaceCoverage.process(
        run, {"analysis": "forecast", "simulations": 32}
    )
    result["forecast"]["source_fingerprint"] = "different-history"
    render = next(c for c in registered if c.__name__ == "combinatorial_results")
    entry = dict(run_id=run.id, fingerprint=prepare_coverage(run).fingerprint, result=result)
    assert "Not computed" in _forecast_text(render({"run_id": run.id}, entry)[0])


def test_forecast_api_uses_probability_and_simulation_settings(run):
    result = suite.SearchSpaceCoverage.process(
        run,
        {
            "analysis": "forecast",
            "probability": 0.95,
            "simulations": 32,
            "seed": 17,
        },
    )
    assert result["probability_threshold"] == 0.95
    assert result["simulations"] == 32 and result["seed"] == 17


def test_forecast_view_distinguishes_bounds_censoring_and_missing_targets():
    from deepcave.plugins.hyperparameter.coverage_forecast_views import forecast_cell

    row = dict(
        next_strength_target=2,
        full_strength_target=10,
        next=dict(status="Censored", method="MC", reason="Trial limit", trials_p80=None),
        full=dict(
            status="Approximate",
            method="Approximation",
            kind="upper_bound",
            trials_p80=None,
            upper_bound_trials=24_000_000_000,
            reason="Union bound",
        ),
    )
    text = visible_text(forecast_cell(row))
    assert "Censored" in text and "~24,000,000,000" in text
    assert "≈" not in text
    text = visible_text(forecast_cell(row, include_full=False))
    assert text == "Censored"
    assert "Full" not in text and "24,000,000,000" not in text
    bound_cell = forecast_cell(
        {**row, "next": {**row["full"], "upper_bound_trials": 4137}}, include_full=False
    )
    assert visible_text(bound_cell) == "~4,137"
    assert "Next · t=2" in bound_cell.children[0].title


def test_callback_rejects_stale_run_context(callbacks, run):
    registered, queue, event = callbacks
    event.triggered_id = suite._id("pairwise-run")
    with pytest.raises(PreventUpdate):
        next(c for c in registered if c.__name__ == "update")(
            1, 0, 1, {"run_id": run.id}, 2, 32, 0, None, "other-run"
        )
    assert not queue.calls


def test_coverage_age_updates_do_not_replace_results_or_collapse_details(
    callbacks, tmp_path, run, monkeypatch
):
    registered, queue, event = callbacks
    data = prepare_coverage(run)
    result = suite.SearchSpaceCoverage.process(
        run, {"analysis": "combinatorial_baseline", "designs": 2}
    )
    jobs = suite.CoverageJobs(tmp_path, queue)
    entry = {
        "result": result,
        "fingerprint": data.fingerprint,
        "version": suite.VERSION,
        "trial_count": data.count,
        "options": {"designs": 2, "seed": 0},
        "computed_at": 120,
    }
    jobs._write(run.id, "combinatorial_baseline", entry)
    update = dict(zip(suite.UI_ANALYSES, [c for c in registered if c.__name__ == "update"]))[
        "combinatorial_baseline"
    ]
    context = {"run_id": run.id}
    event.triggered_id = suite._id("tick")
    monkeypatch.setattr(suite, "time", lambda: 179)
    first = update(0, 0, 1, context, 2, 32, 0, None, run.id)
    assert first[0]["result"] == result
    assert first[1] == ""
    assert first[6] == ""
    monkeypatch.setattr(suite, "time", lambda: 181)
    aged = update(0, 0, 2, context, 2, 32, 0, first[4], run.id, first[0])
    assert aged[1] == ""
    assert aged[6] == ""
    assert aged[0] is suite.no_update
    # An unchanged tick emits nothing, and genuinely new results still propagate.
    with pytest.raises(PreventUpdate):
        update(0, 0, 3, context, 2, 32, 0, aged[4], run.id, first[0])
    jobs._write(run.id, "combinatorial_baseline", {**entry, "computed_at": 181})
    refreshed = update(0, 0, 4, context, 2, 32, 0, aged[4], run.id, first[0])
    assert refreshed[0]["computed_at"] == 181
    assert refreshed[0] is not suite.no_update
    assert not queue.calls


def test_matrix_selection_updates_pair_but_ignores_diagonal_and_missing_metrics(callbacks, run):
    registered, queue, event = callbacks
    event.triggered_id = suite._id("pair-matrix")
    selectors = next(c for c in registered if c.__name__ == "selectors")
    context = {"run_id": run.id}
    changed = selectors(context, {"points": [{"x": "y", "y": "x", "z": 0.5}]}, "x", "y")
    assert changed[1] == "y" and changed[3] == "x"
    assert changed[4] is None
    for point in ({"x": "x", "y": "x", "z": 1}, {"x": "y", "y": "x", "z": None}):
        same = selectors(context, {"points": [point]}, "x", "y")
        assert same[1] == "x" and same[3] == "y"
    assert not queue.calls


def test_region_drilldown_uses_sorted_row_identity_and_shows_inactive_values(callbacks, run):
    registered, queue, event = callbacks
    callback = next(c for c in registered if c.__name__ == "region_detail")
    event.triggered_id = suite._id("regions")
    entry = {
        "run_id": run.id,
        "result": {
            "regions": [
                {"x": 0.2, "distance": 0.8},
                {"x": 0.9, "y": 0.1, "distance": 0.7},
            ]
        },
    }
    detail, _ = callback({"run_id": run.id}, entry, {"row": 0, "row_id": 1})
    assert detail.children[0].children == "Region 2"
    first, _ = callback({"run_id": run.id}, entry, {"row": 1, "row_id": 0})
    definition = first.children[2]
    assert definition.children[1].children[1].children == "Inactive"
    assert not queue.calls


@pytest.mark.parametrize(
    "coordinates, max_distance",
    [
        ([0.5], 0.5),
        ([0.0], 1.0),
        ([0.25, 0.25, 0.25], 0.75),
        ([0.0, 0.25, 0.75, 1.0], 0.25),
        ([0.1, 0.5, 0.6], 0.4),
        ([0.125, 0.375, 0.625, 0.875], 0.125),
    ],
)
def test_univariate_nearest_trial_coverage_is_geometrically_consistent(coordinates, max_distance):
    radii, covered, _ = views._nearest_trial_coverage(np.asarray(coordinates))
    assert radii[0] == covered[0] == 0
    assert covered[-2] < covered[-1] == 1
    assert radii[-1] == pytest.approx(max_distance)
    slopes = np.diff(covered) / np.diff(radii)
    assert np.all(slopes >= 0)
    assert np.all(np.diff(slopes) <= 1e-10)

    ideal_radius = 0.5 / len(coordinates)
    comparison_radii = np.r_[radii, ideal_radius]
    empirical = np.interp(comparison_radii, radii, covered)
    ideal = np.minimum(comparison_radii / ideal_radius, 1)
    assert np.all(empirical <= ideal + 1e-12)


def test_univariate_shows_continuous_distributions_without_queuing(callbacks, run):
    registered, queue, _ = callbacks
    callback = next(c for c in registered if c.__name__ == "marginal")
    overview = callback({"run_id": run.id})
    plots, legend = overview.children
    assert "Empty / missing support" in visible_text(legend)
    assert "Occupied / stronger support (higher count)" in visible_text(legend)
    assert "Reference (ideal uniform equidistant distribution)" in visible_text(legend)
    (continuous,) = plots.children
    heading, graph = continuous.children
    assert heading.children[1] == "Continuous parameters"
    figure = graph.figure
    assert graph.style["height"] == figure.layout.height
    assert [trace.type for trace in figure.data] == [
        "heatmap", "scatter", "scatter", "scatter"
    ] * 2 + ["bar", "bar", "bar"]
    assert tuple(figure.data[1].x) == tuple(figure.data[2].x) == (0, 1)
    assert tuple(figure.data[1].y) == tuple(figure.data[2].y) == (0, 1)
    assert figure.data[2].line.dash == "dash"
    assert figure.layout.xaxis2.title.text == "Radius relative to Ref."
    assert 1 in figure.layout.xaxis2.tickvals
    assert tuple(figure.layout.xaxis2.ticktext) == ("0", "1.0×")
    assert figure.layout.xaxis.domain[1] < figure.layout.xaxis2.domain[0]
    assert figure.layout.yaxis2.domain[0] > figure.layout.yaxis3.domain[1]
    assert [tuple(trace.x) for trace in figure.data[-3:]] == [
        (0.25, 0.25),
        (0.125, 0.125),
        (0.25, 0.25),
    ]
    headers = [label.text for label in figure.layout.annotations if label.hovertext]
    assert [label.split("</b>")[0][3:] for label in headers[-3:]] == [
        "Max. Covering Radius",
        "Average Distance",
        "KS Distance",
    ]
    max_start, average_start, ks_start = (
        figure.layout[f"xaxis{i}"].domain[0] for i in (3, 4, 5)
    )
    assert average_start - max_start == pytest.approx(ks_start - average_start)
    references = [shape for shape in figure.layout.shapes if shape.xref in {"x3", "x4", "x5"}]
    assert [shape.x0 for shape in references] == [0.25, 0.125, 0.25]
    labels = [label for label in figure.layout.annotations if label.xref == "x2"]
    assert [(label.yref, label.text, label.xanchor) for label in labels] == [
        ("y2", "100.0%", "right"),
        ("y3", "100.0%", "right"),
    ]
    assert figure.layout.xaxis2.showticklabels
    assert all(not figure.layout[f"xaxis{i}"].showticklabels for i in (3, 4, 5))
    assert tuple(figure.data[-1].text) == tuple(figure.data[-1].customdata) == ("25%", "25%")
    assert all(shape.y1 == 1.5 and shape.y0 < -0.5 for shape in references)
    assert not figure.layout.showlegend
    assert not queue.calls


def test_univariate_shows_categorical_distributions_without_queuing(callbacks, run):
    registered, queue, _ = callbacks
    run.configspace = ConfigurationSpace()
    run.configspace.add(CategoricalHyperparameter("model", ["a", "b", "c"], weights=[2, 2, 1]))
    run.get_config = lambda index: {"model": "a" if index == 0 else "b"}
    callback = next(c for c in registered if c.__name__ == "marginal")
    overview = callback({"run_id": run.id})
    (discrete,) = overview.children[0].children
    heading, graph = discrete.children
    assert heading.children[1] == "Discrete parameters"
    heatmap, support, distance = graph.figure.data
    assert not graph.figure.layout.showlegend
    assert tuple(heatmap.text[0]) == ("a", "b", "c")
    assert tuple(heatmap.z[0]) == (1, 1, 0)
    assert tuple(heatmap.customdata[0]) == (1, 1, 0)
    assert tuple(support.x) == (0,)
    assert tuple(distance.x) == pytest.approx((1 / 3,))
    assert not graph.figure.layout.xaxis2.showticklabels
    assert not graph.figure.layout.xaxis3.showticklabels
    assert all(shape.xref != "x3" for shape in graph.figure.layout.shapes)
    assert "Reference" not in distance.hovertemplate
    assert any(
        label.xref == "x3" and label.text == "33.333%" for label in graph.figure.layout.annotations
    )
    assert not queue.calls


def test_univariate_overview_aligns_reference_bins_and_handles_missing_trials(callbacks, run):
    registered, queue, _ = callbacks
    model = CategoricalHyperparameter("model", ["a", "b", "c"])
    rate = UniformFloatHyperparameter("rate", 0.001, 1.0, log=True)
    single = NormalFloatHyperparameter("single", mu=2, sigma=1, lower=0, upper=10)
    unused = UniformFloatHyperparameter("unused", 0, 1)
    stepped = UniformFloatHyperparameter("stepped", 0, 1, meta={"step": 0.5})
    large = UniformIntegerHyperparameter("large", 1, 10_000)
    unused_level = UniformIntegerHyperparameter("unused_level", 1, 2)
    run.configspace = ConfigurationSpace()
    run.configspace.add(
        [
            model,
            rate,
            single,
            unused,
            stepped,
            large,
            unused_level,
            EqualsCondition(single, model, "b"),
            EqualsCondition(unused, model, "c"),
            EqualsCondition(unused_level, model, "c"),
        ]
    )
    configs = [
        {"model": "a", "rate": 0.001, "stepped": 0, "large": 1},
        {"model": "a", "rate": 0.001, "stepped": 0.5, "large": 1},
        {"model": "b", "rate": 1.0, "single": 2.0, "stepped": 1, "large": 10_000},
    ]
    run.history.append(SimpleNamespace(config_id=2, budget=1, seed=0, status=Status.SUCCESS))
    run.get_config = configs.__getitem__
    callback = next(c for c in registered if c.__name__ == "marginal")
    overview = callback({"run_id": run.id})
    continuous, discrete = overview.children[0].children
    figure = continuous.children[1].figure
    discrete_figure = discrete.children[1].figure
    assert any(
        label.text == "2 of 10,000 values visited" for label in discrete_figure.layout.annotations
    )
    support, distance = discrete_figure.data[-2:]
    assert tuple(support.x) == (0, 0, 1, None)
    assert tuple(distance.x[:3]) == pytest.approx((0.9998, 1 / 3, 0))
    assert distance.x[-1] is None
    heatmaps = [trace for trace in figure.data if trace.type == "heatmap"]
    assert [trace.meta for trace in heatmaps] == ["rate", "single"]
    assert heatmaps[0].customdata[0] == [
        ["[0.001, 0.01)", "[0, 0.333333)", 2],
        ["[0.01, 0.1)", "[0.333333, 0.666667)", 0],
        ["[0.1, 1]", "[0.666667, 1]", 1],
    ]
    assert 0 < heatmaps[0].z[0][2] < heatmaps[0].z[0][0]
    assert any(label.text == "No valid trials" for label in figure.layout.annotations)
    assert {
        label.text
        for label in figure.layout.annotations
        if label.xref == "paper" and label.yref != "paper"
    } == {"rate", "single", "unused"}
    bars = figure.data[-3:]
    assert tuple(bars[0].x) == (0.5, 0.8, None)
    assert tuple(bars[1].x[:2]) == pytest.approx((0.25, 0.34))
    assert bars[1].x[-1] is None
    assert tuple(bars[2].x) == (2 / 3, 0.8, None)
    references = [shape for shape in figure.layout.shapes if shape.xref in {"x3", "x4", "x5"}]
    assert [shape.x0 for shape in references] == [1 / 6, 0.5, 1 / 12, 0.25, 1 / 6, 0.5]
    assert tuple(figure.layout.xaxis2.range) == (0, 3)
    assert tuple(figure.layout.xaxis2.ticktext) == ("0", "1", "3.0×")
    observed, ideal, rate_marker, single_observed, single_ideal, single_marker = (
        trace for trace in figure.data if trace.type == "scatter"
    )
    assert all(trace.xaxis == "x2" for trace in (observed, ideal, single_observed, single_ideal))
    assert tuple(observed.x) == (0, 3)
    assert tuple(observed.y) == (0, 1)
    assert tuple(single_observed.x) == pytest.approx((0, 0.4, 1.6, 3))
    assert tuple(single_observed.y) == pytest.approx((0, 0.4, 1, 1))
    assert tuple(ideal.x) == tuple(single_ideal.x) == (0, 1, 3)
    assert tuple(ideal.y) == tuple(single_ideal.y) == (0, 1, 1)
    assert tuple(rate_marker.x) == tuple(single_marker.x) == (1,)
    assert (rate_marker.y[0], single_marker.y[0]) == pytest.approx((1 / 3, 0.7))
    assert [shape.yref for shape in figure.layout.shapes if shape.xref == "x2"] == ["y2", "y3"]
    assert all(shape.y1 - shape.y0 == pytest.approx(0.88) for shape in references)
    reference_labels = [label for label in figure.layout.annotations if label.xshift == 4]
    assert [(label.xref, label.x, label.y) for label in reference_labels] == [
        (shape.xref, shape.x0, shape.y0) for shape in references
    ]
    assert not queue.calls


def test_univariate_integer_ecdf_uses_discrete_probability_masses(run):
    run.configspace = ConfigurationSpace()
    run.configspace.add(UniformIntegerHyperparameter("depth", 13, 17))
    run.get_config = lambda index: {"depth": 13 if index == 0 else 17}
    (row,) = compute_univariate_coverage(prepare_coverage(run))
    figure = views.univariate_preview_figure(row, "ecdf")
    assert figure.layout.xaxis.type == "linear"
    observed, expected = figure.data
    assert observed.line.shape == expected.line.shape == "hv"
    assert list(expected.x) == [13, 13, 14, 15, 16, 17]
    assert list(expected.y) == pytest.approx([0, 0.2, 0.4, 0.6, 0.8, 1])
    assert list(observed.y) == pytest.approx([0, 0.5, 0.5, 0.5, 0.5, 1])
    assert row["ks"] == pytest.approx(0.3)


@pytest.mark.parametrize(
    "values",
    [
        [],
        [0.5, 0.5],
        [0, 0.26, 0.74, 1, 1],
        (np.arange(24) + 0.5) / 24,
    ],
)
def test_univariate_preview_keeps_twenty_histogram_bins(values):
    space = ConfigurationSpace(space={"x": (0.0, 1.0)})
    (row,) = compute_univariate_coverage(
        normalize_configurations(space, [{"x": value} for value in values])
    )
    assert len(views.univariate_preview_figure(row, "distribution").data[0].y) == 20


@pytest.mark.parametrize("mode", ["distribution", "ecdf"])
@pytest.mark.parametrize("detail", [False, True])
def test_gap_plot_marks_trials_and_preserves_empty_bins(mode, detail):
    space = ConfigurationSpace(space={"x": (0.0, 1.0)})
    values = [0.1, 0.2, 0.2, 0.8, 0.9]
    (row,) = compute_univariate_coverage(
        normalize_configurations(space, [{"x": value} for value in values]), bins=10
    )
    figure = (
        views._univariate(row, mode).children[0].children[1].children.figure
        if detail
        else views.univariate_preview_figure(row, mode)
    )
    rug = next(trace for trace in figure.data if trace.name == "Observed trials")
    assert list(rug.x) == values
    assert list(rug.marker.color) == ["#a39bc4", "#f4511e", "#f4511e", "#f4511e", "#a39bc4"]
    assert rug.cliponaxis is False
    assert set(rug.y) == {0.5}
    assert figure.layout.yaxis2.overlaying is None
    assert figure.layout.yaxis2.domain[1] < figure.layout.yaxis.domain[0]
    verticals = [s for s in figure.layout.shapes if s.type == "line" and s.x0 == s.x1]
    assert [s.x0 for s in verticals] == [0.2, 0.8]
    assert all(s.line.dash == "dash" for s in verticals)
    bracket = next(s for s in figure.layout.shapes if s.type == "line" and s.x0 != s.x1)
    assert [bracket.x0, bracket.x1] == [0.2, 0.8]
    assert bracket.y0 == bracket.y1 > 1
    assert figure.layout.annotations[0].text == "<b>Largest gap</b>"
    expected = figure.data[1]
    assert expected.mode == "lines" and expected.line.dash == "dash"
    assert expected.line.color == "#94a3b8"
    if mode == "distribution":
        assert list(figure.data[0].y) == row["frequencies"]
        assert sum(figure.data[0].y) == len(values)
        assert all(n == 0 for x, n in zip(figure.data[0].x, figure.data[0].y) if 0.3 < x < 0.8)
    hover = next(trace for trace in figure.data if trace.name == "Largest gap")
    assert "Lower boundary: 0.2 (observed trial)" in hover.text
    assert "60.00% of transformed search space" in hover.text


def test_gap_inside_occupied_bin_keeps_bar_and_highlights_exact_trials():
    space = ConfigurationSpace(space={"x": (0.0, 1.0)})
    values = [x for x in np.linspace(0, 1, 51) if not 0.4 < x < 0.46] + [0.411, 0.449]
    (row,) = compute_univariate_coverage(
        normalize_configurations(space, [{"x": value} for value in values]), bins=20
    )
    figure = views.univariate_preview_figure(row, "distribution")
    gap = row["largest_gap"]
    assert [gap["lower"], gap["upper"]] == pytest.approx([0.411, 0.449])
    assert int(gap["lower"] * 20) == int(gap["upper"] * 20) == 8
    assert figure.data[0].y[8] == 3
    rug = figure.data[2]
    assert [x for x, color in zip(rug.x, rug.marker.color) if color == "#f4511e"] == [0.411, 0.449]


@pytest.mark.parametrize("values, edge", [([0.7, 0.8], 0), ([0.2, 0.3], 1), ([0.5], 0)])
def test_edge_gap_identifies_search_space_boundary_without_fabricating_trial(values, edge):
    space = ConfigurationSpace(space={"x": (0.0, 1.0)})
    (row,) = compute_univariate_coverage(
        normalize_configurations(space, [{"x": value} for value in values])
    )
    figure = views.univariate_preview_figure(row, "distribution")
    rug = figure.data[2]
    assert edge not in rug.x
    assert list(rug.marker.color).count("#f4511e") == 1
    edge_marker = next(s for s in figure.layout.shapes if s.type == "line" and s.x0 == s.x1 == edge)
    assert edge_marker.line.dash == "dash"
    assert any(a.text == "Search-space boundary" and a.x == edge for a in figure.layout.annotations)
    assert "search-space boundary" in figure.data[3].text


def test_unobserved_parameter_has_no_gap_bracket_or_invented_rug_ticks():
    space = ConfigurationSpace(space={"x": (0.0, 1.0)})
    (row,) = compute_univariate_coverage(normalize_configurations(space, []))
    figure = views.univariate_preview_figure(row, "distribution")
    assert not figure.layout.shapes and not figure.layout.annotations
    assert list(figure.data[2].x) == []


def test_global_details_and_settings_are_view_only(callbacks, run):
    registered, queue, event = callbacks
    by_name = {c.__name__: c for c in registered}
    event.triggered_id = suite._id("radius-details")
    selected = by_name["global_detail"](1, {"run_id": run.id}, None)
    assert selected["analysis"] == "radius"
    assert by_name["show_detail"](selected) == {}
    assert by_name["settings"](1, False) is True
    assert by_name["settings"](2, True) is False
    assert not queue.calls


@pytest.mark.parametrize(
    "metric,percentile", [("mixed_mmd", 31), ("centered", 31), ("l2_star", 70), ("wrap_around", 4)]
)
def test_legacy_distribution_views_render_comparisons_and_bands(callbacks, run, metric, percentile):
    registered, queue, _ = callbacks
    data = prepare_coverage(run)
    context = {"run_id": run.id, "fingerprint": data.fingerprint}
    options = {"designs": 3, "reference_samples": 32, "seed": 7}
    snapshot = {
        "run_id": run.id,
        "fingerprint": data.fingerprint,
        "version": suite.VERSION,
        "trial_count": data.count,
    }
    discrepancy = {
        **snapshot,
        "options": {"reference_samples": 32, "seed": 7},
        "result": suite.run_coverage_analysis("discrepancy", data, run.configspace, options),
    }
    radius = {
        **snapshot,
        "options": {"reference_samples": 32, "seed": 7},
        "result": suite.run_coverage_analysis("radius", data, run.configspace, options),
    }
    baseline = {
        **snapshot,
        "options": options,
        "result": suite.run_coverage_analysis("baseline", data, run.configspace, options),
    }
    key = "centered_discrepancy" if metric == "centered" else metric
    baseline["result"]["metrics"][key]["percentile"] = percentile
    baseline["result"]["discrepancy_bands"][-1][metric]["percentile"] = percentile
    baseline["result"]["metrics"]["p95_radius"]["percentile"] = 20
    baseline["result"]["metrics"]["max_radius"]["percentile"] = 90
    callback = next(c for c in registered if c.__name__ == "global_results")
    detail = views._discrepancy_details(discrepancy["result"], baseline["result"], metric)
    summary = views._module_summary(
        "discrepancy", discrepancy["result"], baseline["result"], metric
    )
    radius_summary = views._module_summary("radius", radius["result"], baseline["result"])
    radius_detail, observed_radius_summary, regions = callback(context, radius)
    assert visible_text(radius_detail) == visible_text(views._radius_details(radius["result"]))
    assert "percentile vs random" not in visible_text(observed_radius_summary)
    assert summary.children[0].children[0].children[0] == (
        "2 parameters" if metric == "mixed_mmd" else "2 continuous parameters"
    )
    assert "x" in summary.children[0].children[1].children
    assert "y" in summary.children[0].children[1].children
    assert summary.children[1].children[1].children == (
        ("The observed distribution" if metric == "mixed_mmd" else "The observed uniformity")
        + " is within the usual range for 2 random trials."
        if 5 <= percentile <= 95
        else "More uniform than typical random designs of 2 trials."
    )
    text = visible_text(summary)
    assert "better" not in text.lower()
    assert views._number(discrepancy["result"][metric]) not in text
    assert "percentile" not in text.lower()
    assert "More uniform than about" not in text
    assert (
        "Closer to the reference distribution than about "
        if metric == "mixed_mmd"
        else "More uniform than about "
    ) + f"{100 - percentile}%" in visible_text(detail)
    assert summary.children[3].children == "2 trials · 3 random reference designs"
    assert radius_summary.children[0].children[1].children[0].children == (
        "80th percentile vs random"
    )
    assert radius_summary.children[1].children[1].children[0].children == (
        "10th percentile vs random"
    )
    relative = summary.children[2].figure
    assert relative.layout.height == 170
    assert list(relative.layout.yaxis.range) == [0, 100]
    assert relative.data[0].y[-1] == 100 - percentile
    assert list(relative.data[0].y) == [
        100 - row[metric]["percentile"] for row in baseline["result"]["discrepancy_bands"]
    ]
    assert any(shape.y0 == shape.y1 == 50 for shape in relative.layout.shapes)
    assert {shape.y0 for shape in relative.layout.shapes} == {5, 50, 95}
    assert all(shape.type == "line" for shape in relative.layout.shapes)
    assert not relative.layout.annotations
    assert list(relative.layout.yaxis.ticktext) == (
        ["Further from reference", "Random median", "Closer to reference"]
        if metric == "mixed_mmd"
        else ["Less uniform", "Random median", "More uniform"]
    )
    assert "better" not in relative.layout.title.text
    raw = detail.children[1].children
    assert raw[0].children[0].children == (
        "MMD distance"
        if metric == "mixed_mmd"
        else views.DISCREPANCY_METRICS[metric] + " discrepancy"
    )
    assert raw[0].children[1].children == views._number(discrepancy["result"][metric])
    assert raw[1].children[1].children == views._number(
        baseline["result"]["metrics"][key]["median"]
    )
    figure = next(child.figure for child in detail.children if isinstance(child, dcc.Graph))
    assert len(figure.data) == 4
    assert list(figure.data[2].y) == [
        row[metric]["median"] for row in baseline["result"]["discrepancy_bands"]
    ]
    assert figure.data[2].name == "Random median"
    assert figure.data[2].line.dash == "dash"
    assert figure.data[-1].y[-1] == discrepancy["result"][metric]
    assert figure.layout.yaxis.type == ("linear" if metric == "mixed_mmd" else "log")
    assert regions and not queue.calls
    other_run = callback({"run_id": "other"}, radius)
    assert other_run[-1] == []


@pytest.mark.parametrize(
    "percentile,status",
    [
        (0, "Outside the usual random range"),
        (4, "Outside the usual random range"),
        (5, "Consistent with random sampling"),
        (31, "Consistent with random sampling"),
        (50, "Consistent with random sampling"),
        (95, "Consistent with random sampling"),
        (96, "Outside the usual random range"),
        (100, "Outside the usual random range"),
    ],
)
def test_uniformity_comparison_leads_with_status_and_avoids_quality_judgements(percentile, status):
    comparison = views._global_comparison(
        {
            "designs": 500,
            "metrics": {
                "centered_discrepancy": {
                    "percentile": percentile,
                    "median": 0.0121,
                    "lower": 0.005,
                    "upper": 0.02,
                }
            },
        },
        "centered_discrepancy",
        uniformity=True,
        trials=80,
    )
    assert [child.children for child in comparison.children] == [
        status,
        (
            "The observed uniformity is within the usual range for 80 random trials."
            if 5 <= percentile <= 95
            else ("More" if percentile < 5 else "Less")
            + " uniform than typical random designs of 80 trials."
        ),
    ]
    assert "better" not in comparison.title
    assert "Ties count half" in comparison.title
    assert "Metric percentile" not in comparison.title


@pytest.mark.parametrize(
    "parameters,label",
    [
        (["learning_rate"], "1 continuous parameter"),
        ([], "No eligible continuous parameters"),
        (None, "Continuous parameters"),
    ],
)
def test_uniformity_scope_is_accessible_without_inventing_legacy_parameter_counts(
    parameters, label
):
    result = {"parameters": parameters} if parameters is not None else {}
    scope = views._uniformity_scope(result)
    assert isinstance(scope, html.Details)
    assert isinstance(scope.children[0], html.Summary)
    assert scope.children[0].children[0] == label
    if parameters:
        assert parameters[0] in scope.children[1].children
    details = views._discrepancy_details({**result, "centered": 0.01})
    assert "0.01" in visible_text(details)
    unavailable = views._module_summary(
        "discrepancy", {**result, "reason": "No continuous projection."}
    )
    assert unavailable.children[1].children == "No continuous projection."
    assert unavailable.children[2] is None


def test_relative_discrepancy_preserves_missing_ranks_and_rejects_mismatched_prefixes():
    result = {"checkpoints": [{"trials": 1}, {"trials": 2}]}
    baseline = {
        "discrepancy_bands": [
            {"trials": 1, "centered": {"percentile": None}},
            {"trials": 2, "centered": {"percentile": 31}},
        ]
    }
    figure = views._relative_discrepancy_figure(result, baseline, "centered")
    assert list(figure.data[0].y) == [None, 69]
    assert list(figure.data[0].customdata) == [
        "Reference unavailable",
        "Within the usual random range",
    ]
    baseline["discrepancy_bands"][1]["trials"] = 3
    mismatch = views._relative_discrepancy_figure(result, baseline, "centered")
    assert not mismatch.data
    assert "Recompute" in mismatch.layout.annotations[0].text


@pytest.mark.parametrize(
    "changed",
    [
        {"run_id": "other"},
        {"fingerprint": "new"},
        {"version": -1},
        {"trial_count": 9},
        {"options": {"reference_samples": 64, "seed": 7}},
        {"options": {"reference_samples": 32, "seed": 8}},
    ],
)
def test_global_comparisons_require_matching_snapshots_and_radius_references(changed):
    entry = {
        "run_id": "run",
        "fingerprint": "snapshot",
        "version": suite.VERSION,
        "trial_count": 2,
        "options": {"reference_samples": 32, "seed": 7},
        "result": {"p95": 0.2},
    }
    baseline = {**entry, "result": {"discrepancy_bands": []}, **changed}
    assert suite._matching_global_baseline(entry, baseline, radius=True) is None
    if "options" in changed:
        assert suite._matching_global_baseline(entry, baseline) == baseline["result"]
    else:
        assert suite._matching_global_baseline(entry, baseline) is None


def test_full_space_comparison_requires_identical_reference_settings_and_current_metric():
    entry = {
        "run_id": "run",
        "fingerprint": "same",
        "version": suite.VERSION,
        "trial_count": 80,
        "options": {"reference_samples": 32, "seed": 7},
        "result": {"mixed_mmd": 0.1, "mixed_version": suite.MIXED_MMD_VERSION},
    }
    baseline = {
        **entry,
        "result": {
            "discrepancy_bands": [],
            "mixed_version": suite.MIXED_MMD_VERSION,
        },
    }
    assert suite._matching_global_baseline(entry, baseline, mixed=True) == baseline["result"]
    for changed in (
        {"options": {"reference_samples": 64, "seed": 7}},
        {"options": {"reference_samples": 32, "seed": 8}},
        {"result": {"discrepancy_bands": []}},
    ):
        assert suite._matching_global_baseline(entry, {**baseline, **changed}, mixed=True) is None


def test_full_space_card_and_details_work_without_continuous_parameters():
    space = ConfigurationSpace(space={"choice": ["a", "b"], "integer": (0, 1)})
    data = normalize_configurations(space, [{"choice": "a", "integer": 0}] * 4)
    options = {"reference_samples": 32, "seed": 7, "designs": 3}
    result = suite.run_coverage_analysis("discrepancy", data, space, options)
    baseline = suite.run_coverage_analysis("baseline", data, space, options)
    baseline["metrics"]["mixed_mmd"]["percentile"] = 50
    summary = views._module_summary("discrepancy", result, baseline, "mixed_mmd")
    assert summary.children[0].children[0].children[0] == "2 parameters"
    assert "Consistent with random sampling" in visible_text(summary)
    assert "No unconditional continuous parameters" not in visible_text(summary)
    assert "categorical" in visible_text(summary.children[0])
    assert "integer" in visible_text(summary.children[0])
    detail = views._discrepancy_details(result, baseline, "mixed_mmd")
    assert "MMD distance" in visible_text(detail)
    assert "Included parameters: choice, integer" in visible_text(detail)


def test_global_discrepancy_without_references_shows_only_observed_trajectory():
    result = {"checkpoints": [{"trials": 1, "centered": 0.1}, {"trials": 2, "centered": 0.2}]}
    summary = views._module_summary("discrepancy", {**result, "centered": 0.2})
    assert summary.children[2] is None
    assert "Run or recompute random comparisons" in summary.children[1].children
    figure = views._discrepancy_figure(result, None, "centered")
    assert len(figure.data) == 1
    assert list(figure.data[0].y) == [
        0.1,
        0.2,
    ]  # Preserve increases rather than smoothing them away.
    legacy = views._discrepancy_figure({}, None, "centered")
    assert "Recompute" in legacy.layout.annotations[0].text


def test_cancel_still_works_when_settings_are_invalid(callbacks, run):
    registered, queue, event = callbacks
    updates = [c for c in registered if c.__name__ == "update"]
    callback = dict(zip(suite.UI_ANALYSES, updates))["radius"]
    context = {"run_id": run.id, "fingerprint": prepare_coverage(run).fingerprint}
    event.triggered_id = suite._id("radius-run")
    started = callback(1, 0, 1, context, 2, 32, 0, None, run.id)
    assert started[3] is True
    event.triggered_id = suite._id("radius-cancel")
    cancelled = callback(1, 1, 2, context, 2, None, 0, started[4], run.id)
    assert cancelled[0]["status"] == "not_run"
    assert cancelled[5] == {"display": "none"}
    assert not queue.jobs


def test_growth_overlay_requires_matching_trial_snapshot_and_reference_settings():
    rows = [{"trials": 1, "p95_radius": 0.5}, {"trials": 2, "p95_radius": 0.25}]
    realised = {
        "run_id": "run",
        "fingerprint": "a",
        "version": 2,
        "options": {"reference_samples": 32, "seed": 0},
        "result": {"checkpoints": rows},
    }
    random = {
        **realised,
        "options": {**realised["options"], "designs": 5},
        "result": {
            "checkpoints": rows,
            "bands": [
                {"trials": r["trials"], "p95_radius": {"lower": 0.1, "upper": 0.9, "mean": 0.4}}
                for r in rows
            ],
        },
    }
    assert views._compatible_growth(realised, random)
    assert len(views._growth_figure(realised, random, "p95_radius", True).data) == 4
    assert len(views._growth_figure(realised, random, "p95_radius", False).data) == 1
    for changed in (
        {"fingerprint": "b"},
        {"run_id": "other"},
        {"options": {"reference_samples": 64, "seed": 0}},
        {"version": 1},
    ):
        mismatched = {**random, **changed}
        assert not views._compatible_growth(realised, mismatched)
        assert len(views._growth_figure(realised, mismatched, "p95_radius", True).data) == 1
    assert views._compatible_growth(None, random)


def test_every_pairwise_metric_includes_continuous_integer_and_categorical_axes(callbacks, run):
    registered, queue, _ = callbacks
    run.configspace = ConfigurationSpace()
    run.configspace.add(
        [
            UniformFloatHyperparameter("rate", 0, 1),
            UniformIntegerHyperparameter("depth", 13, 17),
            CategoricalHyperparameter("kind", ["a", "b"]),
        ]
    )
    configs = [{"rate": 0.25, "depth": 13, "kind": "a"}, {"rate": 0.75, "depth": 17, "kind": "b"}]
    run.get_config = lambda index: configs[index]
    data = prepare_coverage(run)
    entry = {"run_id": run.id, "version": suite.VERSION, "result": compute_pairwise_coverage(data)}
    callback = next(callback for callback in registered if callback.__name__ == "matrix")
    for metric in views.PAIR_METRICS:
        figure, title = callback({"run_id": run.id}, entry, metric)
        assert ("percentage points" in title) == (metric in ("max_radius", "observed_dd"))
        assert set(figure.data[0].x) == {"rate", "depth", "kind"}
        assert all(
            value >= 0
            for i, row in enumerate(figure.data[0].z)
            for j, value in enumerate(row)
            if i != j
        )
        if metric == "max_radius":
            heatmap = figure.data[0]
            for pair in entry["result"]["pairs"]:
                i = list(heatmap.y).index(pair["y"])
                j = list(heatmap.x).index(pair["x"])
                assert heatmap.customdata[i][j] == pytest.approx(
                    (pair["max_radius"] - pair["reference_max_radius"]) * 100
                )
    assert not queue.calls


def test_old_pairwise_cache_preserves_only_current_metric_definitions(run):
    old = {"run_id": run.id, "version": suite.VERSION - 1, "result": {"pairs": []}}
    assert suite._pair_result(old, {"run_id": run.id}) is None
    current = {**old, "version": suite.VERSION}
    assert suite._pair_result(current, {"run_id": run.id}) == current["result"]
    assert suite._pair_result(current, {"run_id": "another-run"}) is None
    current["result"] = {
        "geometry_version": 2,
        "pairs": [
            {
                "x": "x",
                "y": "y",
                "max_radius": 0.1,
                "reference_max_radius": 0.05,
                "radius_detail": "Deterministic approximation",
                "occupancy": 0.25,
                "mmd": 0.2,
            }
        ],
    }
    assert suite._pair_result(current, {"run_id": run.id})["pairs"] == [
        {"x": "x", "y": "y", "occupancy": 0.25}
    ]
    current["result"]["geometry_version"] = suite.PAIR_GEOMETRY_VERSION
    assert suite._pair_result(current, {"run_id": run.id})["pairs"] == [
        {
            "x": "x",
            "y": "y",
            "occupancy": 0.25,
            "max_radius": 0.1,
            "reference_max_radius": 0.05,
            "radius_detail": "Deterministic approximation",
        }
    ]


def test_pairwise_stale_dd_cache_requests_recomputation(callbacks, run, tmp_path):
    registered, queue, event = callbacks
    jobs = suite.CoverageJobs(tmp_path, queue)
    data = prepare_coverage(run)
    result = compute_pairwise_coverage(data)
    result.pop("dd_version")
    jobs._write(
        run.id,
        "pairwise",
        dict(result=result, fingerprint=data.fingerprint, version=suite.VERSION, options={}),
    )
    updates = [callback for callback in registered if callback.__name__ == "update"]
    update = dict(zip(suite.UI_ANALYSES, updates))["pairwise"]
    event.triggered_id = suite._id("tick")
    state, label, *_ = _coverage_refresh_call(update, run)
    assert state["status"] == "stale"
    assert "Recompute to calculate Distribution Discrepancy" == label
    assert not queue.calls


def test_pairwise_summary_follows_selection(callbacks, run):
    registered, queue, _ = callbacks
    run.configspace = ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0), "z": ["a", "b"]})
    configs = [{"x": 0.25, "y": 0.75, "z": "b"}, {"x": 0.75, "y": 0.25, "z": "b"}]
    run.get_config = lambda index: configs[index]
    data = prepare_coverage(run)
    result = compute_pairwise_coverage(data, bins=2)
    entry = {
        "run_id": run.id,
        "version": suite.VERSION,
        "fingerprint": data.fingerprint,
        "result": result,
    }
    summarize = next(callback for callback in registered if callback.__name__ == "summarize_pair")
    context = {"run_id": run.id}

    summary = summarize(context, "x", "y", entry)
    assert isinstance(summary, suite.dcc.Graph)
    figure = summary.figure
    assert [a.text.split("</b>")[0] for a in figure.layout.annotations[:4]] == [
        "<b>Coverage Curve",
        "<b>Covering Radius",
        "<b>Average Distance",
        "<b>DD",
    ]
    assert not any(trace.type == "heatmap" for trace in figure.data)
    assert figure.layout.xaxis.domain == (0, 0.44)
    radius_bar, mean_bar, dd_bar = [trace for trace in figure.data if trace.type == "bar"]
    assert [trace.xaxis for trace in (radius_bar, mean_bar, dd_bar)] == ["x2", "x3", "x4"]
    marker = next(t for t in figure.data if "Coverage at Ref. Radius" in (t.hovertemplate or ""))
    pair = next(pair for pair in result["pairs"] if {pair["x"], pair["y"]} == {"x", "y"})
    assert radius_bar.x[0] == pair["max_radius"]
    assert radius_bar.text[0] == f"{pair['max_radius']:.2%}"
    assert radius_bar.customdata[0] == f"{marker.x[0]:.2%}"
    mean_reference = next(shape.x0 for shape in figure.layout.shapes if shape.xref == "x3")
    assert mean_bar.text[0] == f"{mean_bar.x[0]:.2%}"
    assert mean_bar.customdata[0] == f"{mean_reference:.2%}"
    assert figure.layout.xaxis.tickformat == ".2%"
    assert "Distribution Discrepancy (DD)" in figure.layout.annotations[3].hovertext
    assert dd_bar.x[0] == pair["observed_dd"]
    assert dd_bar.text[0] == f"{pair['observed_dd']:.2%}"
    assert dd_bar.customdata[0] == f"{pair['reference_dd']:.2%}"
    dd_reference = next(shape for shape in figure.layout.shapes if shape.xref == "x4")
    assert dd_reference.x0 == dd_reference.x1 == pair["reference_dd"]
    for bar, reference_value in (
        (radius_bar, marker.x[0]),
        (mean_bar, mean_reference),
        (dd_bar, dd_reference.x0),
    ):
        bar_axis = figure.layout[f"xaxis{bar.xaxis[1:]}"]
        assert bar_axis.range == pytest.approx((0, 3 * max(bar.x[0], reference_value)))
    assert "Star Discrepancy" not in figure.to_json()
    assert marker.y[0] == pair["coverage_at_reference_radius"]

    changed = summarize(context, "z", "x", entry)
    changed_pair = next(pair for pair in result["pairs"] if {pair["x"], pair["y"]} == {"z", "x"})
    assert changed.figure.data[-1].x[0] == changed_pair["observed_dd"]
    assert summarize(context, "x", "y", None).figure.to_json() == figure.to_json()
    assert summarize(context, "x", "x", entry) == []
    assert not queue.calls


def test_pairwise_dd_matrix_distinguishes_unavailable_and_unsupported_pairs():
    matrix = views._pair_matrix(
        {
            "pairs": [
                {"x": "x", "y": "y", "dd_detail": "No joint observations."},
                {"x": "x", "y": "z", "dd_detail": "Continuous relation.", "dd_unsupported": True},
                {"x": "y", "y": "z", "observed_dd": 0.1, "dd_detail": "No systematic reference."},
            ]
        },
        "observed_dd",
        ["x", "y", "z"],
    )
    heatmap, unsupported, unavailable = matrix.data
    assert np.isnan(heatmap.customdata).all()
    assert unsupported.marker.symbol == "x"
    assert unavailable.marker.symbol == "circle-open"
    assert list(unavailable.text) == ["No joint observations."] * 2 + ["No systematic reference."] * 2


@pytest.mark.parametrize("complete", [False, True])
def test_pairwise_summary_draws_discrete_reference_at_zero_radius(complete):
    space = ConfigurationSpace(space={"x": (0, 1), "y": ["a", "b"]})
    configs = [{"x": x, "y": y} for x in (0, 1) for y in ("a", "b")]
    data = normalize_configurations(space, configs if complete else configs[:1] * 4)
    figure = views._pair_summary(data, "x", "y", None).figure

    observed, reference, coverage = [trace for trace in figure.data if trace.xaxis == "x"]
    assert observed.line.shape == reference.line.shape == "hv"
    assert reference.x[0] == 0 and reference.y[0] == 1
    assert reference.x[-1] == figure.layout.xaxis.range[1] > 0
    assert coverage.x[0] == 0
    assert coverage.y[0] == (1 if complete else 0.25)
    assert {shape.xref for shape in figure.layout.shapes if shape.x0 == shape.x1 == 0} >= {
        "x",
        "x2",
        "x3",
        "x4",
    }


def test_pairwise_summary_explains_unavailable_reference_for_split_rectangle():
    space = ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0)})
    space.add(ForbiddenEqualsClause(space["x"], 0.25))
    data = normalize_configurations(space, [{"x": 0.5, "y": 0.5}])
    figure = views._pair_summary(data, "x", "y", None).figure

    assert len([trace for trace in figure.data if trace.xaxis == "x"]) == 1
    assert "requires a single legal rectangle" in figure.layout.annotations[0].hovertext
    assert "no systematic reference" in figure.layout.annotations[3].hovertext
    assert not any(shape.xref == "x4" for shape in figure.layout.shapes)


def test_pairwise_unsupported_geometry_has_tooltips_and_no_geometric_values(callbacks, run):
    registered, queue, _ = callbacks
    space = run.configspace
    space.add(ForbiddenLessThanRelation(space["x"], space["y"]))
    configs = [{"x": 0.75, "y": 0.25}, {"x": 0.75, "y": 0.75}]
    run.get_config = lambda index: configs[index]
    data = prepare_coverage(run)
    result = compute_pairwise_coverage(data, bins=2)
    entry = {"run_id": run.id, "version": suite.VERSION, "result": result}
    context = {"run_id": run.id}
    label = "Unsupported search space geometry"

    summarize = next(callback for callback in registered if callback.__name__ == "summarize_pair")
    figure = summarize(context, "x", "y", entry).figure
    status = next(annotation for annotation in figure.layout.annotations if annotation.text == label)
    assert "x &lt; y" in status.hovertext
    assert all("x &lt; y" in a.hovertext for a in figure.layout.annotations[:4])
    assert not any(trace.xaxis == "x" for trace in figure.data)
    assert [trace.x[0] for trace in figure.data if trace.type == "bar"] == [None, None, None]

    matrix = next(callback for callback in registered if callback.__name__ == "matrix")
    radius, _ = matrix(context, entry, "max_radius")
    heatmap, marker = radius.data
    assert np.isnan(heatmap.customdata[0][1])
    assert label in marker.hovertemplate
    assert all("x &lt; y" in reason for reason in marker.text)
    crr, _ = matrix(context, entry, "coverage_at_reference_radius")
    assert np.isnan(crr.data[0].customdata[0][1])
    dd, _ = matrix(context, entry, "observed_dd")
    assert np.isnan(dd.data[0].customdata[0][1])
    assert dd.data[1].marker.symbol == "x"
    assert label in dd.data[1].hovertemplate

    assert not queue.calls




@pytest.mark.parametrize("ideal_binning", [False, True])
def test_scatter_without_cell_coloring_has_white_background(run, ideal_binning):
    data = prepare_coverage(run)
    result = compute_pairwise_coverage(data, bins=2)
    figure = (
        views._scatter(data, "x", "y", result, cell_coloring="none", ideal_binning=ideal_binning)
        .children[1]
        .children[0]
        .figure
    )
    assert not figure.layout.shapes
    assert figure.layout.plot_bgcolor == "#ffffff"
    assert figure.layout.xaxis.range == figure.layout.yaxis.range == (0, 1)
    assert figure.layout.xaxis.showgrid is False
    assert figure.layout.yaxis.showgrid is False
    assert list(figure.data[0].x) == [0.25, 0.75]
    assert figure.data[0].hoverinfo == "none"
    assert figure.data[0].hovertemplate is None


@pytest.mark.parametrize("cell_coloring", ["none", "density", "performance"])
def test_scatter_cell_coloring_controls_empty_cell_highlighting(callbacks, run, cell_coloring):
    registered, queue, _ = callbacks
    run.get_objectives = lambda: [SimpleNamespace(name="Loss", optimize="lower")]
    run.get_objective_id = lambda _: 0
    for trial, cost in zip(run.history, (0.5, 0.2)):
        trial.costs = [cost]
    callback = next(callback for callback in registered if callback.__name__ == "scatter")
    panel, title = callback({"run_id": run.id}, "x", "y", None, cell_coloring=cell_coloring)
    figure = panel.children[0].children[0].figure
    assert title.children == "x × y"
    if cell_coloring == "none":
        assert not figure.layout.shapes
        assert figure.layout.plot_bgcolor == "#ffffff"
    else:
        assert any(
            shape.fillcolor == views.CELL_DENSITY_LEVELS[0][2] for shape in figure.layout.shapes
        )
    assert list(figure.data[-1].x) == [0.25, 0.75]
    assert not queue.calls


@pytest.mark.parametrize("optimize", ["lower", "upper"])
@pytest.mark.parametrize("proportion", [0.2, 0.1, 0.05, 0.02, 0.01])
def test_elite_trials_rank_successful_history_rows_by_objective(run, optimize, proportion):
    objective = SimpleNamespace(name="Score", optimize=optimize)
    run.get_objectives = lambda: [objective, SimpleNamespace(name="Time")]
    run.get_objective_id = lambda _: 0
    run.history = [
        SimpleNamespace(status=Status.SUCCESS, costs=[float(index)]) for index in range(100)
    ]
    run.history.extend(
        [
            SimpleNamespace(
                status=Status.FAILED, costs=[-1000.0 if optimize == "lower" else 1000.0]
            ),
            SimpleNamespace(status=Status.SUCCESS, costs=[None]),
            SimpleNamespace(status=Status.SUCCESS, costs=[np.nan]),
        ]
    )
    indices, label = suite._elite_trials(run, proportion)
    count = int(100 * proportion)
    expected = list(range(count)) if optimize == "lower" else list(range(100 - count, 100))
    assert indices == expected
    assert label == f"Elite: best {100 * proportion:g}% (Score)"


def test_elite_trial_quantile_includes_ties_and_handles_missing_objectives(run):
    objective = SimpleNamespace(name="Loss", optimize="lower")
    run.get_objectives = lambda: [objective]
    run.get_objective_id = lambda _: 0
    run.history = [SimpleNamespace(status=Status.SUCCESS, costs=[value]) for value in (1, 1, 2, 3)]
    assert suite._elite_trials(run, 0.1)[0] == [0, 1]
    run.history = [SimpleNamespace(status=Status.FAILED, costs=[0.0])]
    assert suite._elite_trials(run, 0.1)[0] == []
    run.get_objectives = lambda: [SimpleNamespace(name="Time")]
    assert suite._elite_trials(run, 0.1)[0] == []


@pytest.mark.parametrize("cell_coloring", ["none", "density", "performance"])
def test_elite_markers_show_only_elites_without_starting_jobs(callbacks, run, cell_coloring):
    registered, queue, _ = callbacks
    objective = SimpleNamespace(name="Loss", optimize="lower")
    run.get_objectives = lambda: [objective]
    run.get_objective_id = lambda _: 0
    for trial, cost in zip(run.history, (0.5, 0.2)):
        trial.costs = [cost]
    callback = next(callback for callback in registered if callback.__name__ == "scatter")
    disabled, _ = callback({"run_id": run.id}, "x", "y", None, cell_coloring=cell_coloring)
    enabled, title = callback(
        {"run_id": run.id},
        "x",
        "y",
        None,
        cell_coloring=cell_coloring,
        trial_markers="elites",
    )
    base = disabled.children[0].children[0].figure
    highlighted = enabled.children[0].children[0].figure
    assert len(base.data) == len(highlighted.data)
    assert list(highlighted.data[-1].x) == [0.75]
    assert list(highlighted.data[-1].y) == [0.25]
    assert highlighted.data[-1].marker.symbol == "diamond"
    assert highlighted.data[-1].hoverinfo == "none"
    assert list(base.data[-1].x) == [0.25, 0.75]
    assert [shape.to_plotly_json() for shape in highlighted.layout.shapes] == [
        shape.to_plotly_json() for shape in base.layout.shapes
    ]
    assert "best 10% (Loss)" in title.children
    assert not queue.calls


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("optimize", ["lower", "upper"])
def test_cell_performance_aggregates_trials_and_preserves_scatter(
    callbacks, run, reverse, optimize
):
    registered, queue, _ = callbacks
    objective = SimpleNamespace(name="Score", optimize=optimize)
    run.get_objectives = lambda: [objective, SimpleNamespace(name="Time")]
    run.get_objective_id = lambda _: 0
    configs = [{"x": x, "y": y} for x, y in [(0, 0), (1, 0), (0, 1), (0, 0)]]
    run.get_config = lambda index: configs[index]
    run.history = [
        SimpleNamespace(config_id=i, status=Status.SUCCESS, costs=[cost], budget=1, seed=0)
        for i, cost in enumerate([0.0, 2.0, 4.0, 2.0])
    ]
    # Failed trials and missing/nonfinite costs must not shift objective/point alignment.
    run.history.insert(
        1, SimpleNamespace(config_id=0, status=Status.FAILED, costs=[999], budget=1, seed=0)
    )
    for cost in (None, np.nan, np.inf):
        run.history.append(
            SimpleNamespace(config_id=0, status=Status.SUCCESS, costs=[cost], budget=1, seed=0)
        )
    callback = next(callback for callback in registered if callback.__name__ == "scatter")
    x, y = ("y", "x") if reverse else ("x", "y")
    base_panel, _ = callback({"run_id": run.id}, x, y, None, cell_coloring="none")
    performance_panel, _ = callback({"run_id": run.id}, x, y, None, cell_coloring="performance")
    base = base_panel.children[0].children[0].figure
    enabled = performance_panel.children[0].children[0].figure
    performance, scatter = enabled.data
    first = 0 if optimize == "lower" else 2
    expected = [first, 2, 4] if reverse else [first, 4, 2]
    assert performance.type == "scatter" and scatter.type == "scattergl"
    assert performance.name == "Score · Best Trial"
    assert not enabled.layout.annotations
    np.testing.assert_allclose(performance.customdata, expected)
    fills = [s for s in enabled.layout.shapes if s.fillcolor.startswith("rgb")]
    assert len(fills) == 3
    assert all(shape.type == "path" and shape.layer == "below" for shape in fills)
    colors = views.sample_colorscale(
        "Viridis_r" if optimize == "lower" else "Viridis",
        [(value - first) / (4 - first) for value in expected],
    )
    assert [shape.fillcolor for shape in fills] == colors
    assert scatter.to_plotly_json() == base.data[0].to_plotly_json()
    assert enabled.layout.xaxis == base.layout.xaxis
    assert enabled.layout.yaxis == base.layout.yaxis
    assert enabled.layout.height == base.layout.height
    assert enabled.layout.margin == base.layout.margin
    assert performance.marker.showscale is False
    elite_panel, _ = callback(
        {"run_id": run.id},
        x,
        y,
        None,
        cell_coloring="performance",
        trial_markers="elites",
    )
    elite = elite_panel.children[0].children[0].figure
    assert [trace.type for trace in elite.data] == ["scatter", "scattergl"]
    assert elite.data[1].marker.symbol == "diamond"
    assert not queue.calls


@pytest.mark.parametrize("computed", [False, True])
def test_pair_plot_reserves_the_same_space_in_every_view(run, computed):
    data = prepare_coverage(run)
    result = compute_pairwise_coverage(data, bins=2) if computed else None
    panels = [
        views._scatter(
            data,
            "x",
            "y",
            result,
            cell_coloring=coloring,
            trial_markers=markers,
            highlight_empty=highlight,
            elite_indices=[1],
            objective_values=[0.5, 0.2],
            objective_label="Loss",
        )
        for coloring in ("none", "density", "performance")
        for markers in ("none", "all", "elites")
        for highlight in (False, True)
        if (coloring, markers) != ("none", "none")
    ]
    base = panels[0].children[1].children[0]
    for panel in panels:
        graph = panel.children[1].children[0]
        assert graph.style == base.style
        assert graph.figure.layout.margin == base.figure.layout.margin
        assert graph.figure.layout.xaxis == base.figure.layout.xaxis
        assert graph.figure.layout.yaxis == base.figure.layout.yaxis
        assert graph.figure.layout.height == base.figure.layout.height
        assert graph.figure.layout.margin.b == 80
        assert graph.figure.layout.margin.r == 15
        assert panel.children[1].className == panels[0].children[1].className


@pytest.mark.parametrize("coloring", ["none", "density", "performance"])
@pytest.mark.parametrize("markers", ["none", "all", "elites"])
def test_scatter_layers_are_independent_and_cannot_both_be_disabled(run, coloring, markers):
    panel = views._scatter(
        prepare_coverage(run),
        "x",
        "y",
        {"bins": 2},
        cell_coloring=coloring,
        trial_markers=markers,
        elite_indices=[1],
        objective_values=[0.5, 0.2],
        objective_label="Loss",
    )
    figure = panel.children[1].children[0].figure
    trials = [trace for trace in figure.data if trace.type == "scattergl"]
    if markers == "all" or coloring == markers == "none":
        assert len(trials) == 1
        assert list(trials[0].x) == [0.25, 0.75]
    elif markers == "elites":
        assert len(trials) == 1
        assert list(trials[0].x) == [0.75]
        assert list(trials[0].customdata[0]) == ["0.75", "0.25", 2]
        assert trials[0].marker.symbol == "diamond"
    else:
        assert not trials
    graph, legend = panel.children[1].children
    assert graph.figure is figure
    assert legend.className == "coverage-cell-legend"
    assert all(label not in visible_text(legend) for label in views.PAIR_METRICS.values())
    if coloring == "none":
        assert visible_text(legend) == ""
        assert not figure.layout.shapes
    else:
        assert len(figure.layout.shapes) == 4
        assert all(shape.type == "path" for shape in figure.layout.shapes)
        expected = "Trials per cell" if coloring == "density" else "Cell performance"
        assert expected in visible_text(legend)


@pytest.mark.parametrize(
    "coloring,markers",
    [("density", "all"), ("none", "all"), ("density", "none"), ("coverage-radius", "none")],
)
def test_toolbar_disables_only_the_empty_combination(callbacks, coloring, markers):
    registered, queue, _ = callbacks
    callback = next(callback for callback in registered if callback.__name__ == "scatter_options")
    cells, trials = callback(coloring, markers)
    assert [option["disabled"] for option in cells] == [markers == "none", False, False, False]
    assert cells[-1]["label"] == "Performance: Coverage Radius"
    assert cells[-1]["value"] == "coverage-radius"
    assert [option["disabled"] for option in trials] == [coloring == "none", False, False]
    assert not queue.calls


@pytest.mark.parametrize("optimize", ["lower", "upper"])
@pytest.mark.parametrize("markers", ["none", "elites"])
def test_coverage_radius_colors_overlaps_by_best_trial(callbacks, run, monkeypatch, optimize, markers):
    registered, queue, _ = callbacks
    run.get_objectives = lambda: [SimpleNamespace(name="Score", optimize=optimize)]
    run.get_objective_id = lambda _: 0
    for trial, cost in zip(run.history, [1.0, 3.0]):
        trial.costs = [cost]

    def reject_grid(*args, **kwargs):
        pytest.fail("Radius mode drew a grid")

    monkeypatch.setattr(views, "_pair_grid", reject_grid)
    callback = next(callback for callback in registered if callback.__name__ == "scatter")
    panel, _ = callback(
        {"run_id": run.id}, "y", "x", None, cell_coloring="coverage-radius", trial_markers=markers
    )
    graph, legend = panel.children[0].children
    figure = graph.figure
    assert figure.layout.yaxis.scaleanchor == "x"
    assert not figure.layout.xaxis.showgrid
    assert "Reference coverage radius" in visible_text(legend)
    assert "Score" in visible_text(legend)
    assert "Trials per cell" not in visible_text(legend)
    (trace,) = figure.data
    expected_order = [3.0, 1.0] if optimize == "lower" else [1.0, 3.0]
    assert list(trace.marker.color) == expected_order
    assert list(trace.marker.opacity) == [0, 1 if markers == "elites" else 0]
    assert len(figure.layout.shapes) == 2
    for shape, cx, cy in zip(figure.layout.shapes, trace.x, trace.y):
        assert shape.type == "circle"
        # Two reference sites are at (0.25, 0.5) and (0.75, 0.5) in the unit square.
        radius = np.hypot(0.25, 0.5)
        assert (shape.x0, shape.x1, shape.y0, shape.y1) == pytest.approx(
            (cx - radius, cx + radius, cy - radius, cy + radius)
        )
    color_scale = "Viridis_r" if optimize == "lower" else "Viridis"
    positions = [1, 0] if optimize == "lower" else [0, 1]
    expected_colors = views.sample_colorscale(color_scale, positions)
    if markers == "elites":
        expected_colors[0] = "#b8b8b8"
    assert [shape.fillcolor for shape in figure.layout.shapes] == expected_colors
    assert not queue.calls


@pytest.mark.parametrize("markers", ["none", "elites"])
def test_coverage_radius_represents_zero_radius_as_points(markers):
    space = ConfigurationSpace(space={"x": ["a", "b"], "y": (0, 1)})
    data = normalize_configurations(
        space, [{"x": x, "y": y} for x in ("a", "b") for y in (0, 1)]
    )
    panel = views._scatter(
        data,
        "x",
        "y",
        objective_values=[1, None, 2, 3],
        cell_coloring="coverage-radius",
        trial_markers=markers,
        elite_indices=[0] if markers == "elites" else None,
    )
    graph, legend = panel.children[1].children
    assert "0.00%" in visible_text(legend)
    assert not graph.figure.layout.shapes
    (trace,) = graph.figure.data
    if markers == "elites":
        (elite_color,) = views.sample_colorscale("Viridis_r", [0])
        assert list(trace.marker.color) == ["#b8b8b8", "#b8b8b8", elite_color]
    else:
        assert list(trace.marker.color) == [3, 2, 1]
    assert list(trace.marker.opacity) == [1, 1, 1]
    assert tuple(graph.figure.layout.xaxis.ticktext) == ("a", "b")


@pytest.mark.parametrize("indices", [[], [99]])
def test_elites_without_matching_trials_do_not_fall_back_to_all(run, indices):
    figure = (
        views._scatter(
            prepare_coverage(run),
            "x",
            "y",
            cell_coloring="none",
            trial_markers="elites",
            elite_indices=indices,
        )
        .children[1]
        .children[0]
        .figure
    )
    assert len(figure.data) == 1
    assert list(figure.data[0].x) == []


def test_cell_performance_aligns_log_integer_and_conditional_coordinates():
    space = ConfigurationSpace()
    mode = CategoricalHyperparameter("mode", ["on", "off"])
    x = UniformFloatHyperparameter("x", 1, 100, log=True)
    y = UniformIntegerHyperparameter("y", 13, 17)
    space.add([mode, x, y, EqualsCondition(x, mode, "on")])
    data = normalize_configurations(
        space,
        [
            {"mode": "off", "y": 13},
            {"mode": "on", "x": 1, "y": 13},
            {"mode": "on", "x": 100, "y": 13},
            {"mode": "on", "x": 1, "y": 17},
        ],
    )
    figure = (
        views._scatter(
            data,
            "x",
            "y",
            objective_values=[999, 0, 1, 1],
            objective_label="Loss",
            cell_coloring="performance",
        )
        .children[1]
        .children[0]
        .figure
    )
    np.testing.assert_allclose(figure.data[0].customdata, [0, 1, 1])
    assert figure.layout.xaxis.range == (0, 1)
    assert figure.layout.yaxis.range == (12.5, 17.5)
    assert len([s for s in figure.layout.shapes if s.fillcolor.startswith("rgb")]) == 3
    assert list(figure.data[1].x) == [0, 1, 0]


def test_cell_performance_supports_grouped_categorical_and_integer_cells():
    space = ConfigurationSpace()
    space.add(
        [
            CategoricalHyperparameter("kind", ["a", "b", "c"], weights=[1, 2, 3]),
            UniformIntegerHyperparameter("depth", 13, 17, meta={"step": 2}),
        ]
    )
    data = normalize_configurations(
        space,
        [
            {"kind": "a", "depth": 13},
            {"kind": "a", "depth": 15},
            {"kind": "b", "depth": 13},
            {"kind": "c", "depth": 17},
        ],
    )
    figure = (
        views._scatter(
            data,
            "kind",
            "depth",
            {"bins": 2},
            objective_values=[1, 3, 5, 7],
            cell_coloring="performance",
        )
        .children[1]
        .children[0]
        .figure
    )
    np.testing.assert_allclose(figure.data[0].customdata, [1, 7])
    assert figure.layout.xaxis.range == (-0.5, 2.5)
    assert figure.layout.yaxis.range == (12.5, 18.5)
    assert list(figure.data[1].x) == ["a", "a", "b", "c"]
    assert figure.layout.xaxis.type == "category"


@pytest.mark.parametrize("costs", [[1, 1, 1], [1, None, np.nan], [None, np.nan, np.inf]])
def test_cell_performance_handles_constant_sparse_and_missing_values(costs):
    space = ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0)})
    data = normalize_configurations(space, [{"x": 0.25, "y": 0.75}] * 3)
    panel = views._scatter(data, "x", "y", objective_values=costs, cell_coloring="performance")
    figure = panel.children[1].children[0].figure
    if costs[0] is None:
        assert len(figure.data) == 1
        assert "No finite objective values" in figure.layout.annotations[0].text
    else:
        assert len(figure.data) == 2
        np.testing.assert_allclose(figure.data[0].customdata, [1])
        assert figure.data[0].marker.cmin < 1 < figure.data[0].marker.cmax


def test_density_layer_shows_legend_and_current_coverage(callbacks, run):
    registered, queue, _ = callbacks
    configs = [{"x": x, "y": y} for x, y in [(0.25, 0.25), (0.25, 0.75), (0.75, 0.75)]]
    run.get_config = lambda index: configs[index]
    run.history = [
        SimpleNamespace(config_id=index, status=Status.SUCCESS, budget=1, seed=seed)
        for index, count in enumerate([1, 2, 4])
        for seed in range(count)
    ]
    entry = {"run_id": run.id, "version": suite.VERSION, "result": {"bins": 2, "pairs": []}}
    callback = next(callback for callback in registered if callback.__name__ == "scatter")
    arguments = ({"run_id": run.id}, "x", "y", entry)
    original, _ = callback(*arguments, cell_coloring="none")
    cells, _ = callback(*arguments, trial_markers="none")
    figure = cells.children[0].children[0].figure
    assert [shape.fillcolor for shape in figure.layout.shapes] == [
        views.CELL_DENSITY_LEVELS[index][2] for index in [1, 2, 0, 3]
    ]
    assert all(shape.type == "path" and "Q" in shape.path for shape in figure.layout.shapes)
    assert all(shape.xref == "x" and shape.yref == "y" for shape in figure.layout.shapes)
    np.testing.assert_array_equal(figure.data[0].customdata, [1, 2, 0, 4])
    assert len(figure.data) == 1
    assert "Trials per cell" in figure.data[0].hovertemplate
    legend = visible_text(cells.children[0].children[1])
    for label in ["0 · Empty", "1 · Sparse", "2–3 · Moderate", "4+ · Dense"]:
        assert label in legend
    base = original.children[0].children[0].figure
    assert figure.layout.xaxis == base.layout.xaxis
    assert figure.layout.yaxis == base.layout.yaxis
    assert figure.layout.height == base.layout.height
    restored_panel, _ = callback(*arguments, cell_coloring="none")
    restored = restored_panel.children[0].children[0].figure
    assert restored.to_plotly_json() == base.to_plotly_json()
    assert not queue.calls


def test_ideal_binning_uses_joint_trials_for_continuous_pairs(run):
    run.configspace = ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0)})
    model = CategoricalHyperparameter("model", ["continuous", "inactive"])
    run.configspace.add(model)
    run.configspace.add(EqualsCondition(run.configspace["y"], model, "continuous"))
    configs = [{"x": 0.25, "y": 0.25, "model": "continuous"}, {"x": 0.25, "model": "inactive"}]
    run.get_config = configs.__getitem__
    run.history = [
        SimpleNamespace(config_id=0, status=Status.SUCCESS, budget=1, seed=i) for i in range(1000)
    ] + [SimpleNamespace(config_id=1, status=Status.SUCCESS, budget=1, seed=0)]
    data = prepare_coverage(run)
    pairs = [
        {
            "x": "x", "y": "y", "coverage_at_reference_radius": 0.4,
            "observed_dd": 0.1, "max_radius": 0.2,
        }
    ]
    result = {"bins": 2, "pairs": pairs}

    base = views._scatter(data, "x", "y", result)
    refined = views._scatter(data, "x", "y", result, ideal_binning=True)
    graph, legend = refined.children[1].children
    density, trials = graph.figure.data
    assert density.type == "scatter" and trials.type == "scattergl"
    np.testing.assert_array_equal(density.customdata, [1000])
    (cell,) = graph.figure.layout.shapes
    assert (cell.x0, cell.x1, cell.y0, cell.y1) == pytest.approx((0.25, 0.251, 0.25, 0.251))
    assert graph.figure.layout.plot_bgcolor == views.CELL_DENSITY_LEVELS[0][2]
    assert visible_text(legend) == visible_text(base.children[1].children[1])

    mixed = views._scatter(data, "x", "model", result, ideal_binning=True)
    mixed_default = views._scatter(data, "x", "model", result)
    assert (
        mixed.children[1].children[0].figure.to_plotly_json()
        == mixed_default.children[1].children[0].figure.to_plotly_json()
    )
    performance = views._scatter(
        data,
        "x",
        "y",
        objective_values=[0.6] * 999 + [0.2, 0.1],
        objective_label="Loss",
        cell_coloring="performance",
        ideal_binning=True,
    )
    graph, legend = performance.children[1].children
    cells, _ = graph.figure.data
    assert cells.type == "scatter"
    np.testing.assert_array_equal(cells.customdata, [0.2])
    assert len(graph.figure.layout.shapes) == 2
    assert "Loss · Best Trial" in visible_text(legend)


@pytest.mark.parametrize("statistic", ["median", "best"])
@pytest.mark.parametrize("optimize", ["lower", "upper"])
def test_performance_layer_supports_aggregation_and_missing_objectives(statistic, optimize):
    space = ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0)})
    configs = [
        {"x": 0.25, "y": 0.25},
        {"x": 0.25, "y": 0.75},
        {"x": 0.25, "y": 0.75},
        {"x": 0.75, "y": 0.25},
        {"x": 0.75, "y": 0.75},
    ]
    data = normalize_configurations(space, configs)
    options = dict(
        result={"bins": 2},
        objective_values=[None, 1, 4, 5, 10],
        objective_label="Score",
        performance_statistic=statistic,
        objective_optimize=optimize,
    )
    tiles = views._scatter(
        data, "x", "y", cell_coloring="performance", trial_markers="none", **options
    )
    figure = tiles.children[1].children[0].figure
    expected = 2.5 if statistic == "median" else 1 if optimize == "lower" else 4
    np.testing.assert_allclose(figure.data[0].customdata, [expected, 5, 10])
    assert len(figure.data) == 1
    assert len(figure.layout.shapes) == 4
    assert figure.layout.shapes[0].fillcolor == "#e7ecf0"
    colors = views.sample_colorscale(
        "Viridis_r" if optimize == "lower" else "Viridis", [0, (5 - expected) / (10 - expected), 1]
    )
    assert [shape.fillcolor for shape in figure.layout.shapes[1:]] == colors
    legend = visible_text(tiles.children[1].children[1])
    assert "Cell performance" in legend
    assert "No objective" not in legend
    assert "Score · " in legend
    assert "coverage-cell-performance-scale" in str(tiles)
    assert "Trials per cell" not in legend


def test_cell_layer_preserves_grouped_categorical_and_integer_axes():
    space = ConfigurationSpace()
    space.add(
        [
            CategoricalHyperparameter("kind", ["a", "b", "c"]),
            UniformIntegerHyperparameter("depth", 13, 17, meta={"step": 2}),
        ]
    )
    data = normalize_configurations(
        space,
        [
            {"kind": "a", "depth": 13},
            {"kind": "a", "depth": 15},
            {"kind": "b", "depth": 13},
            {"kind": "c", "depth": 17},
        ],
    )
    tiles = views._scatter(data, "kind", "depth", {"bins": 2}, trial_markers="none")
    figure = tiles.children[1].children[0].figure
    np.testing.assert_array_equal(figure.data[0].customdata, [3, 0, 0, 1])
    assert figure.layout.xaxis.type == "category"
    assert figure.layout.xaxis.categoryarray == ("a", "b", "c")
    assert figure.layout.xaxis.range == (-0.5, 2.5)
    assert figure.layout.yaxis.range == (12.5, 18.5)
    assert "Trials per cell" in visible_text(tiles.children[1].children[1])


def test_empty_cell_layer_displays_empty_tiles():
    data = normalize_configurations(
        ConfigurationSpace(space={"x": (0.0, 1.0), "y": (0.0, 1.0)}), []
    )
    tiles = views._scatter(data, "x", "y", trial_markers="none")
    figure = tiles.children[1].children[0].figure
    assert len(figure.layout.shapes) == 400
    assert all(shape.fillcolor == views.CELL_DENSITY_LEVELS[0][2] for shape in figure.layout.shapes)
    assert "0 · Empty" in visible_text(tiles.children[1].children[1])


def test_cell_performance_explains_missing_objective(callbacks, run):
    registered, queue, _ = callbacks
    run.get_objectives = lambda: [SimpleNamespace(name="Time")]
    callback = next(callback for callback in registered if callback.__name__ == "scatter")
    panel, _ = callback({"run_id": run.id}, "x", "y", None, cell_coloring="performance")
    figure = panel.children[0].children[0].figure
    assert "No optimization objective" in figure.layout.annotations[0].text
    assert not queue.calls


def test_elite_overlay_keeps_only_joint_active_trials(run):
    run.configspace = ConfigurationSpace()
    kind = CategoricalHyperparameter("kind", ["a", "b"])
    x = UniformFloatHyperparameter("x", 0, 1)
    y = UniformFloatHyperparameter("y", 0, 1)
    run.configspace.add([kind, x, y, EqualsCondition(x, kind, "a")])
    configs = [{"kind": "a", "x": 0.25, "y": 0.75}, {"kind": "b", "y": 0.25}]
    run.get_config = lambda index: configs[index]
    data = prepare_coverage(run)
    figure = (
        views._scatter(data, "x", "y", elite_indices=[0, 1], trial_markers="elites")
        .children[1]
        .children[0]
        .figure
    )
    assert list(figure.data[1].x) == [0.25]
    assert list(figure.data[1].y) == [0.75]


@pytest.mark.parametrize("categorical", [False, True])
def test_scatter_discrete_cell_boundaries_match_support_grouping(run, categorical):
    run.configspace = ConfigurationSpace()
    parameter = (
        CategoricalHyperparameter("kind", ["a", "b", "c"])
        if categorical
        else UniformIntegerHyperparameter("kind", 13, 17, meta={"step": 2})
    )
    run.configspace.add([parameter, UniformFloatHyperparameter("rate", 0, 1)])
    values = ["b", "c"] if categorical else [15, 17]
    configs = [{"kind": values[0], "rate": 0.25}, {"kind": values[1], "rate": 0.75}]
    run.get_config = lambda index: configs[index]
    data = prepare_coverage(run)
    result = compute_pairwise_coverage(data, bins=2)
    figure = views._scatter(data, "kind", "rate", result).children[1].children[0].figure
    edges = [-0.5, 1.5, 2.5] if categorical else [12.5, 15.5, 18.5]
    density, trials = figure.data
    np.testing.assert_array_equal(density.customdata, [1, 0, 0, 1])
    centers = ["a", "a", "c", "c"] if categorical else [14, 14, 17, 17]
    assert list(density.x) == centers
    assert list(density.y) == [0.25, 0.75, 0.25, 0.75]
    assert list(trials.x) == values
    assert figure.layout.xaxis.range == (edges[0], edges[-1])
    if categorical:
        assert figure.layout.xaxis.type == "category"
        assert figure.layout.xaxis.categoryarray == ("a", "b", "c")
    else:
        assert figure.layout.xaxis.tickvals == (13, 15, 17)
        assert edges[0] < trials.x[0] < edges[1] < trials.x[1] < edges[2]


@pytest.mark.parametrize("metric", list(views.PAIR_METRICS))
@pytest.mark.parametrize("computed", [False, True])
def test_pairwise_figures_have_identical_vertical_domains_and_fixed_padding(run, metric, computed):
    data = prepare_coverage(run)
    result = (
        {
            "pairs": [
                {
                    "x": "x",
                    "y": "y",
                    "occupancy": 0.75,
                    "coverage_at_reference_radius": 0.75,
                    "observed_dd": 0.01,
                    "max_radius": 0.1,
                }
            ],
        }
        if computed
        else None
    )
    matrix = views._pair_matrix(result, metric, ["x", "y"])
    scatter = views._scatter(data, "x", "y", result)
    assert scatter.className == "coverage-pair-scatter-panel"
    plot_row = scatter.children[1]
    graph, legend = plot_row.children
    assert isinstance(legend, html.Aside)
    assert legend.className == "coverage-cell-legend"
    assert graph.className == "coverage-pair-plot-row"
    assert graph.style["height"] == f"{matrix.layout.height}px"
    for layout in (matrix.layout, graph.figure.layout):
        assert layout.height == views.PAIR_PLOT_HEIGHT
        assert layout.margin.t == 10 and layout.margin.b == 80
        assert layout.margin.autoexpand is False
        assert layout.xaxis.automargin is False and layout.yaxis.automargin is False
        assert layout.yaxis.domain == (0, 1)
    assert matrix.layout.height - matrix.layout.margin.t - matrix.layout.margin.b == 420
    assert isinstance(scatter.children[2], html.Footer)


def test_matrix_is_symmetric_and_baseline_reverses_occupancy_direction():
    matrix = views._pair_matrix(
        {"pairs": [{"x": "x", "y": "y", "occupancy": 0.75}]}, "occupancy", ["x", "y"]
    )
    assert matrix.data[0].z[0][1] == matrix.data[0].z[1][0] == 0.25
    assert matrix.data[0].customdata[0][1] == matrix.data[0].customdata[1][0] == 0.75
    assert matrix.data[0].hoverongaps is False
    assert matrix.data[0].showscale is False
    assert matrix.layout.margin.r == 15
    result = {
        "designs": 2,
        "seed": 0,
        "discrepancy_parameters": [],
        "metrics": {
            "pairwise_occupancy": {
                "observed": 0.8,
                "mean": 0.6,
                "lower": 0.5,
                "upper": 0.7,
                "percentile": 99,
                "standardized_deviation": 2,
            },
        },
    }
    detail = views._baseline_details(result)
    card = detail.children[2].children[0]
    assert card.children[2].figure.layout.xaxis.autorange == "reversed"


@pytest.mark.parametrize(
    "metric,good,bad,expected,label",
    [
        ("occupancy", 0.95, 0.6, [0.05, 0.4], "95%"),
        ("coverage_at_reference_radius", 0.95, 0.6, [0.05, 0.4], "95%"),
    ],
)
def test_pairwise_concern_uses_metric_direction_and_fixed_domains(metric, good, bad, expected, label):
    first = {"x": "x", "y": "y", metric: good}
    matrix = views._pair_matrix(
        {"pairs": [first, {"x": "x", "y": "z", metric: bad}]}, metric, ["x", "y", "z"]
    )
    heatmap = matrix.data[0]
    np.testing.assert_allclose([heatmap.z[0][1], heatmap.z[0][2]], expected)
    assert heatmap.z[0][1] < heatmap.z[0][2]
    assert heatmap.zmin == 0 and heatmap.zmax == 1
    assert heatmap.colorscale == tuple(tuple(stop) for stop in views.PAIR_CONCERN_COLORS)
    assert heatmap.hoverinfo == "none"
    assert heatmap.hovertemplate is None
    assert heatmap.customdata[0][1] == good
    labels = {(a.x, a.y): a.text for a in matrix.layout.annotations}
    assert labels[("y", "x")] == label
    assert np.isnan(heatmap.z[0][0]) and np.isnan(heatmap.z[1][2])
    assert ("x", "x") not in labels and ("z", "y") not in labels

    # Different companion pairs and a different visible ordering cannot rescale a cell.
    other = views._pair_matrix(
        {"pairs": [first, {"x": "x", "y": "z", metric: 1.0}]}, metric, ["z", "y", "x"]
    ).data[0]
    assert other.z[2][1] == heatmap.z[0][1]


@pytest.mark.parametrize(
    "metric,reference,power",
    [("observed_dd", "reference_dd", 1.0), ("max_radius", "reference_max_radius", 0.5)],
)
def test_pairwise_matrix_shows_signed_differences_in_percentage_points(metric, reference, power):
    pairs = [
        {"x": "x", "y": "y", metric: 0.032, reference: 0.031},
        {"x": "x", "y": "z", metric: 0.030, reference: 0.032},
        {"x": "y", "y": "z", metric: 0.012, reference: 0.0},
        {"x": "x", "y": "w", metric: 0.012},
    ]
    matrix = views._pair_matrix({"pairs": pairs}, metric, ["x", "y", "z", "w"])
    heatmap, unavailable = matrix.data
    np.testing.assert_allclose(heatmap.customdata[0][1:3], [0.1, -0.2])
    assert heatmap.customdata[1][0] == heatmap.customdata[0][1]
    np.testing.assert_allclose(heatmap.z[0][1:3], [0.001**power, 0])
    assert heatmap.z[1][2] == pytest.approx(0.012**power)
    assert np.isnan(heatmap.customdata[0][3])
    assert unavailable.marker.symbol == "circle-open"
    assert heatmap.hoverinfo == "none"
    assert heatmap.hovertemplate is None
    labels = {(a.x, a.y): a.text for a in matrix.layout.annotations}
    assert labels[("y", "x")] == "+0.1"
    assert labels[("z", "x")] == "-0.2"
    assert labels[("z", "y")] == "+1.2"


def test_pairwise_concern_endpoints_contrast_and_unavailable_pairs():
    for metric, scale in views.PAIR_METRIC_SCALES.items():
        values = np.array([0.0, scale["upper"]])
        expected = [1.0, 0.0] if scale["higher_is_better"] else [0.0, 1.0]
        np.testing.assert_allclose(views._pair_severity(values, metric), expected)
    matrix = views._pair_matrix(
        {"pairs": [{"x": "x", "y": "y", "occupancy": None}]}, "occupancy", ["x", "y"]
    )
    assert np.isnan(matrix.data[0].z).all()
    assert not matrix.layout.annotations
    for occupancy, color in [(1.0, "#000000"), (0.0, "#ffffff")]:
        matrix = views._pair_matrix(
            {"pairs": [{"x": "x", "y": "y", "occupancy": occupancy}]},
            "occupancy",
            ["x", "y"],
        )
        assert all(a.font.color == color for a in matrix.layout.annotations)
    legend = views._pair_legend()
    assert [legend.children[i].children for i in (0, 1, 3)] == ["Coverage concern", "Low", "High"]


def test_overview_compares_defined_and_observed_ranges_with_compact_counts(run):
    run.configspace = ConfigurationSpace()
    run.configspace.add(
        [
            UniformFloatHyperparameter("learning_rate", 0.00001, 0.1, log=True),
            UniformIntegerHyperparameter("depth", 13, 17),
        ]
    )
    configs = [{"learning_rate": 0.00001, "depth": 13}, {"learning_rate": 0.01, "depth": 17}]
    run.get_config = lambda index: configs[index]
    data = prepare_coverage(run)
    overview = views._overview(data, compute_univariate_coverage(data), "Random")
    assert [metric.children[0].children for metric in overview.children[0].children] == [
        "Successful trials",
        "Parameters",
        "Sampler",
    ]
    details = overview.children[1]
    assert isinstance(details, html.Div)
    assert details.children[0].children == "No conditional parameters"
    table = details.children[1]
    assert [column["id"] for column in table.columns] == [
        "parameter",
        "type",
        "search_space",
        "observed_range",
        "distribution",
        "step",
    ]
    rows = {row["parameter"]: row for row in table.data}
    assert rows["depth"]["search_space"] == rows["depth"]["observed_range"] == "13 – 17"
    assert rows["learning_rate"]["search_space"] == "1e-05 – 0.1"
    assert rows["learning_rate"]["observed_range"] == "1e-05 – 0.01"
    assert "coverage-chip--log" in rows["learning_rate"]["distribution"]
    assert "Log-uniform" in rows["learning_rate"]["distribution"]
    assert "Uniform" in rows["depth"]["distribution"]


@pytest.mark.parametrize("conditional", [False, True])
@pytest.mark.parametrize("categorical", [False, True])
def test_overview_only_shows_needed_optional_columns(run, conditional, categorical):
    space = ConfigurationSpace()
    parent = (
        CategoricalHyperparameter("parent", ["off", "on"], weights=[1, 3])
        if categorical
        else UniformIntegerHyperparameter("parent", 0, 1)
    )
    child = UniformFloatHyperparameter("child", 0, 1)
    space.add([parent, child])
    if conditional:
        space.add(EqualsCondition(child, parent, "on" if categorical else 1))
    configs = [
        {"parent": "off" if categorical else 0, **({} if conditional else {"child": 0.25})},
        {"parent": "on" if categorical else 1, "child": 0.75},
    ]
    run.configspace = space
    run.get_config = lambda index: configs[index]
    data = prepare_coverage(run)
    details = views._overview(data, compute_univariate_coverage(data), "Random").children[1]
    table = details.children[1]
    columns = [column["id"] for column in table.columns]
    assert ("conditional" in columns) == conditional
    assert ("probabilities" in columns) == categorical
    assert (details.children[0] is None) == conditional
    rows = {row["parameter"]: row for row in table.data}
    if conditional:
        assert rows["child"]["conditional"] is True
        assert rows["parent"]["conditional"] is False
        assert rows["child"]["observed_range"] == "0.75 – 0.75"
    if categorical:
        assert rows["parent"]["probabilities"] == "0.25, 0.75"
        assert rows["child"]["probabilities"] == ""
        assert rows["parent"]["search_space"] == "off, on"
        assert rows["parent"]["observed_range"] == "—"


def test_overview_handles_parameters_without_observations(run):
    run.history = []
    data = prepare_coverage(run)
    table = views._definition_table(compute_univariate_coverage(data))
    assert all(row["observed_range"] == "—" for row in table.data)


def test_header_displays_mapped_samplers_from_the_filtered_run(callbacks, make_run):  # noqa: F811
    registered, _, _ = callbacks
    run = make_run(
        [
            {"attrs": {"strategy": "RandomSampler"}},
            {"attrs": {"strategy": "TPE"}},
            {},
        ],
        context={"strategy": "Study method"},
    )
    run.meta["optuna_sampler"] = "Default sampler"
    automatic = next(callback for callback in registered if callback.__name__ == "automatic")

    def summary(attribute, methods):
        deepcave.run_handler.get_run = lambda _: filtered_run(run, attribute, methods)
        state = {"attribute": attribute, "methods": methods}
        return automatic(run.id, 0, 0, state, None)[1]

    assert summary(None, []) == "3 trials · 3 parameters"
    assert summary("study:strategy", []) == "3 trials · 3 parameters · Sampler: Study method"
    assert summary("trial:strategy", []) == "3 trials · 3 parameters · Samplers: RandomSampler, TPE"
    assert (
        summary("trial:strategy", [method_token("TPE"), method_token("Other study method")])
        == "1 trials · 3 parameters · Sampler: TPE"
    )
    assert summary("trial:strategy", [MISSING_METHOD]) == "1 trials · 3 parameters"
    assert summary("trial:strategy", []) == "3 trials · 3 parameters · Samplers: RandomSampler, TPE"


def test_dash_registers_callbacks_and_layout_contains_no_global_process(monkeypatch, tmp_path, run):
    app = Dash(__name__, suppress_callback_exceptions=True)
    monkeypatch.setattr(deepcave, "app", app, raising=False)
    monkeypatch.setattr(deepcave, "queue", FakeQueue(), raising=False)
    monkeypatch.setattr(deepcave, "rc", SimpleNamespace(cache_dir=tmp_path), raising=False)
    monkeypatch.setattr(
        deepcave, "run_handler", SimpleNamespace(get_run=lambda _: run), raising=False
    )
    plugin = suite.SearchSpaceCoverage()
    suite.SearchSpaceCoverage.register_callbacks.__wrapped__(plugin)
    layout = suite.SearchSpaceCoverage.__call__.__wrapped__(plugin)
    ids = []
    labels = []
    components = []
    tab_ids = {}

    def visit(component, tab_id=None):
        if isinstance(component, (list, tuple)):
            for child in component:
                visit(child, tab_id)
        elif hasattr(component, "to_plotly_json"):
            tab_id = getattr(component, "tab_id", tab_id)
            components.append(component)
            if getattr(component, "id", None):
                ids.append(component.id)
                if tab_id:
                    tab_ids.setdefault(tab_id, set()).add(component.id)
            visit(getattr(component, "children", None), tab_id)
        elif isinstance(component, str):
            labels.append(component)

    visit(layout)
    assert len(ids) == len(set(ids))
    assert (
        "Distribution of observed trials across the search space for each parameter." not in labels
    )
    assert "Show detailed table" not in labels
    assert suite._id("pair-ranking") not in ids
    assert suite._id("pairwise-note") not in ids
    assert tab_ids["univariate"] == {suite._id("univariate-overview")}
    assert "Univariate Coverage" not in labels
    visible_analyses = set(suite.UI_ANALYSES) - {"radius", "growth", "growth_baseline"}
    assert sum(label == "Run analysis" for label in labels) == len(visible_analyses) - 1
    assert not any("update-button" in name for name in ids)
    tabs = next(c for c in components if getattr(c, "id", None) == suite._id("tabs"))
    assert [tab.label for tab in tabs.children] == [
        "Global",
        "Univariate",
        "Pairwise",
    ]
    assert tabs.active_tab == "univariate"
    assert suite._id("overview") not in ids
    assert suite._id("definition") not in ids
    assert suite._id("combinatorial-run") not in ids
    assert suite._id("combinatorial_baseline-run") in tab_ids["global"]
    refresh = next(
        c for c in components if getattr(c, "id", None) == suite._id("combinatorial_baseline-run")
    )
    assert refresh.title == "Compute coverage, random baseline and trial forecasts"
    assert refresh.children == "Compute"
    assert suite._id("forecast-run") not in ids
    assert suite._id("combinatorial-profile-counts") not in ids
    assert suite._id("combinatorial-baseline-label") not in ids
    assert ids.index(suite._id("combinatorial_baseline-run")) < ids.index(
        suite._id("combinatorial-result")
    )
    assert suite._id("combinatorial-baseline-result") not in ids
    assert ids.index(suite._id("planning-result")) < ids.index(
        suite._id("combinatorial-explanations")
    )
    assert "CCM random comparison" not in labels
    assert "Coverage Array" in labels
    global_layout = next(
        c for c in components if getattr(c, "className", None) == "coverage-global-layout"
    )
    left, right = global_layout.children
    assert left.className == "coverage-global-left"
    assert left.children[0].className == "coverage-global-introduction"
    assert left.children[1].className == "coverage-card coverage-profile-card"
    assert left.children[2].className == "coverage-planning"
    assert right.className == "coverage-global-right"
    assert right.children[0].className == "coverage-global-introduction"
    assert isinstance(right.children[0], html.Details)
    assert right.children[0].open is False
    assert isinstance(right.children[0].children, html.Summary)
    assert right.children[1].className == "coverage-card coverage-performance"
    assert suite._id("performance-run") in tab_ids["global"]
    assert "Strength Profile" not in labels
    for name in ("planning-resolution", "planning-strength-mode"):
        control = next(c for c in components if getattr(c, "id", None) == suite._id(name))
        assert isinstance(control, dcc.Dropdown)
        assert not control.clearable and not control.searchable
    strategy = next(
        c for c in components if getattr(c, "id", None) == suite._id("planning-strategy")
    )
    assert isinstance(strategy, dcc.RadioItems)
    assert strategy.value == "minimize_trials"
    assert not any("Currently achieved" in label for label in labels)
    assert "Selected parameter group" not in labels
    radius_ids = {
        suite._id(name)
        for name in ("radius-run", "radius-summary", "radius-section", "regions", "region-detail")
    }
    assert radius_ids.isdisjoint(tab_ids["global"])
    assert radius_ids.isdisjoint(ids)
    assert suite._id("growth-graph") not in ids
    removed_ids = {
        suite._id(name)
        for name in (
            "discrepancy-run",
            "baseline-run",
            "discrepancy-metric",
            "discrepancy-section",
            "discrepancy-result",
            "baseline-data",
            "discrepancy-data",
        )
    }
    assert removed_ids.isdisjoint(ids)
    assert "Sampling distribution" not in labels
    assert "Random comparisons" not in labels
    assert all(
        item["id"] not in removed_ids
        for callback in app.callback_map.values()
        for item in callback["inputs"]
    )
    pairwise = next(
        c for c in components if getattr(c, "className", None) == "coverage-pair-diagnostic"
    )
    matrix_column, scatter_column = pairwise.children
    assert matrix_column.children[0].className == "coverage-pair-controls"
    metric_control = next(
        c for c in components if getattr(c, "id", None) == suite._id("pair-metric")
    )
    assert isinstance(metric_control, suite.dbc.RadioItems)
    assert metric_control.value == "coverage_at_reference_radius"
    assert metric_control.options[:2] == [
        {"label": "Covering Radius\n(emp\u00a0-\u00a0ref)", "value": "max_radius"},
        {"label": "Coverage at Ref. Radius", "value": "coverage_at_reference_radius"},
    ]
    dd_option = metric_control.options[2]
    assert dd_option["value"] == "observed_dd"
    assert dd_option["label"] == "Distribution Discrepency\n(emp\u00a0-\u00a0ref)"
    selectors, scatter_slot = scatter_column.children
    assert selectors.className == "coverage-pair-selectors"
    assert [field.children[1].id for field in selectors.children] == [
        suite._id("x"),
        suite._id("y"),
    ]
    assert scatter_slot.className == "coverage-pair-panel coverage-pair-slot"
    title_slot, summary_slot, scatter_content, scatter_footer = scatter_slot.children
    assert title_slot.id == suite._id("pair-title")
    assert summary_slot.id == suite._id("pair-summary")
    assert scatter_content.id == suite._id("scatter")
    assert scatter_footer.className == "coverage-pair-scatter-footer"
    cell_group, marker_group = scatter_footer.children
    cell_control = cell_group.children[1]
    marker_control = marker_group.children[1]
    assert isinstance(cell_control, suite.dbc.RadioItems)
    assert isinstance(marker_control, suite.dbc.RadioItems)
    assert cell_control.id == suite._id("cell-coloring")
    assert cell_control.value == "density"
    assert cell_control.options == [
        {"label": "None", "value": "none"},
        {"label": "Density", "value": "density"},
        {"label": "Performance", "value": "performance"},
        {"label": "Performance: Coverage Radius", "value": "coverage-radius"},
    ]
    assert marker_control.id == suite._id("trial-markers")
    assert marker_control.value == "all"
    assert marker_control.options == [
        {"label": "None", "value": "none"},
        {"label": "All", "value": "all"},
        {"label": "Elites", "value": "elites"},
    ]
    old_controls = {
        suite._id(name)
        for name in (
            "pair-view",
            "highlight-empty-cells",
            "highlight-elite-trials",
            "show-cell-performance",
            "cell-performance-controls",
            "ideal-binning",
        )
    }
    assert old_controls.isdisjoint(ids)
    assert all(
        item["id"] not in old_controls
        for callback in app.callback_map.values()
        for item in callback["inputs"]
    )
    assert suite._id("cell-performance-statistic") not in ids
    assert all(
        item["id"] != suite._id("cell-performance-statistic")
        for callback in app.callback_map.values()
        for item in callback["inputs"]
    )
    elite_proportion = next(
        c for c in components if getattr(c, "id", None) == suite._id("elite-proportion")
    )
    tabs, pair_controls = next(
        c for c in components if getattr(c, "className", None) == "coverage-tabs"
    ).children
    job_controls, elite_controls = pair_controls.children
    actions = job_controls.children[-1]
    assert actions.children[0].id == suite._id("pairwise-run")
    assert elite_controls.children[1] is elite_proportion
    assert tabs.children[1].active_tab_class_name == "coverage-pair-tab-active"
    assert elite_proportion.value == 0.1
    assert [option["value"] for option in elite_proportion.options] == [0.2, 0.1, 0.05, 0.02, 0.01]
    settings = next(c for c in components if getattr(c, "id", None) == suite._id("settings"))
    assert settings.is_open is False
    assert all(suite._id(f"{analysis}-cancel") in ids for analysis in visible_analyses)
    assert "Coverage status" not in labels
    assert suite._id("coverage-status") not in ids
    assert len(app.callback_map) == 33
    assert {callback["callback"].__name__ for callback in app.callback_map.values()} == {
        "automatic",
        "planning_resolution",
        "planning_controls",
        "planning_job",
        "planning_detail",
        "performance_job",
        "performance_mode",
        "performance_chart",
        "performance_export",
        "performance_results",
        "performance_detail",
        "selectors",
        "marginal",
        "scatter",
        "summarize_pair",
        "scatter_options",
        "update",
        "settings",
        "matrix",
        "global_detail",
        "show_detail",
        "global_results",
        "combinatorial_results",
        "combinatorial_detail",
        "combinatorial_groups",
        "combinatorial_group_detail",
        "combinatorial_group_page",
        "region_detail",
        "growth",
    }


def test_dash_http_updates_render_automatic_content_and_one_queued_analysis(
    monkeypatch, tmp_path, run
):
    app = Dash(__name__, suppress_callback_exceptions=True)
    queue = FakeQueue()
    monkeypatch.setattr(deepcave, "app", app, raising=False)
    monkeypatch.setattr(deepcave, "queue", queue, raising=False)
    monkeypatch.setattr(deepcave, "rc", SimpleNamespace(cache_dir=tmp_path), raising=False)
    monkeypatch.setattr(
        deepcave, "run_handler", SimpleNamespace(get_run=lambda _: run), raising=False
    )
    plugin = suite.SearchSpaceCoverage()
    suite.SearchSpaceCoverage.register_callbacks.__wrapped__(plugin)
    app.layout = html.Div(
        [
            dcc.Dropdown(id="global-run-selector", value=run.id),
            dcc.Store(id="general-cache-cleared-trigger", data=0),
            dcc.Store(id="global-sampling-filter-state"),
            *suite.SearchSpaceCoverage.__call__.__wrapped__(plugin),
        ]
    )
    client = app.server.test_client()
    layout = client.get("/_dash-layout")
    assert layout.status_code == 200
    assert "Univariate Coverage" not in layout.get_data(as_text=True)
    tab_bar = app.layout.children[-1].children[-1]
    job_controls, elite_controls = tab_bar.children[1].children
    assert job_controls.children[-1].children[0].id == suite._id("pairwise-run")
    assert elite_controls.children[1].id == suite._id("elite-proportion")

    def post(first_output, values, changed):
        key, registered = next(
            (key, registered)
            for key, registered in app.callback_map.items()
            if (
                registered["output"][0]
                if isinstance(registered["output"], list)
                else registered["output"]
            ).component_id
            == first_output
        )
        output = registered["output"]
        if isinstance(output, list):
            outputs = [{"id": o.component_id, "property": o.component_property} for o in output]
        else:
            outputs = {"id": output.component_id, "property": output.component_property}
        inputs = [
            {**i, "value": values.get((i["id"], i["property"]))} for i in registered["inputs"]
        ]
        states = [{**i, "value": values.get((i["id"], i["property"]))} for i in registered["state"]]
        response = client.post(
            "/_dash-update-component",
            json={
                "output": key,
                "outputs": outputs,
                "inputs": inputs,
                "state": states,
                "changedPropIds": [changed] if isinstance(changed, str) else changed,
            },
        )
        assert response.status_code == 200, response.data.decode()
        return response.get_json()["response"]

    automatic = post(
        suite._id("context"),
        {
            ("global-run-selector", "value"): run.id,
            (suite._id("tick"), "n_intervals"): 0,
            ("general-cache-cleared-trigger", "data"): 0,
        },
        "global-run-selector.value",
    )
    context = automatic[suite._id("context")]["data"]
    assert context["trials"] == 2
    assert automatic[suite._id("header-summary")]["children"] == "2 trials · 2 parameters"
    assert not queue.calls
    controls = {
        (suite._id("context"), "data"): context,
        (suite._id("tick"), "n_intervals"): 0,
        (suite._id("designs"), "value"): 2,
        (suite._id("references"), "value"): 32,
        (suite._id("seed"), "value"): 0,
        ("global-run-selector", "value"): run.id,
    }
    overview_id = suite._id("univariate-overview")
    marginal = post(overview_id, controls, suite._id("context") + ".data")
    assert marginal[overview_id]["children"]["props"]["className"] == "coverage-overview-plot"
    assert set(marginal) == {overview_id}
    assert not queue.calls
    selectors = post(suite._id("x"), controls, suite._id("context") + ".data")
    assert selectors[suite._id("x")]["value"] == "x"
    summary_id = suite._id("pair-summary")
    title_id = suite._id("pair-title")
    layout_html = layout.get_data(as_text=True)
    assert '"active_tab_class_name":"coverage-pair-tab-active"' in layout_html
    assert '"children":"Pairwise Coverage"' not in layout_html
    metric_control = next(
        component
        for component in app.layout._traverse()
        if getattr(component, "id", None) == suite._id("pair-metric")
    )
    assert [option["label"] for option in metric_control.options] == [
        "Covering Radius\n(emp\u00a0-\u00a0ref)",
        "Coverage at Ref. Radius",
        "Distribution Discrepency\n(emp\u00a0-\u00a0ref)",
    ]
    assert layout_html.index(f'"id":"{title_id}"') < layout_html.index(f'"id":"{summary_id}"')
    for axis in ("x", "y"):
        controls[(suite._id(axis), "value")] = selectors[suite._id(axis)]["value"]
    scatter = post(suite._id("scatter"), controls, suite._id("y") + ".value")
    assert scatter[title_id]["children"]["props"]["children"] == "x × y"
    summary = post(summary_id, controls, suite._id("y") + ".value")
    graph = summary[summary_id]["children"]
    assert graph["type"] == "Graph"
    dd_bar = graph["props"]["figure"]["data"][-1]
    assert dd_bar["xaxis"] == "x4" and "Reference" in dd_bar["hovertemplate"]
    assert not queue.calls
    controls[(suite._id("pairwise-run"), "n_clicks")] = 1
    started = post(suite._id("pairwise-data"), controls, suite._id("pairwise-run") + ".n_clicks")
    assert started[suite._id("pairwise-run")]["disabled"] is True
    assert len(queue.calls) == 1
    assert next(iter(queue.jobs.values())).args[-1] == {}
    queue.finish(next(iter(queue.jobs)))
    controls[(suite._id("pairwise-view"), "data")] = started[suite._id("pairwise-view")]["data"]
    completed = post(suite._id("pairwise-data"), controls, suite._id("tick") + ".n_intervals")
    assert completed[suite._id("pairwise-status")]["children"] == ""
    assert completed[suite._id("pairwise-metadata")]["children"] == ""
    assert completed[suite._id("pairwise-run")]["disabled"] is False
    assert len(queue.calls) == 1
    controls[(suite._id("pairwise-data"), "data")] = completed[suite._id("pairwise-data")]["data"]
    controls[(suite._id("pair-metric"), "value")] = "observed_dd"
    matrix = post(suite._id("pair-matrix"), controls, suite._id("pairwise-data") + ".data")
    heatmap = matrix[suite._id("pair-matrix")]["figure"]["data"][0]
    assert heatmap["type"] == "heatmap" and heatmap["hoverinfo"] == "none"
    assert "hovertemplate" not in heatmap
    assert matrix[suite._id("pair-matrix-title")]["children"].endswith("(percentage points)")
    summary = post(summary_id, controls, suite._id("pairwise-data") + ".data")
    assert summary[summary_id]["children"]["props"]["figure"]["data"][-1] == dd_bar

    controls.update(
        {
            (suite._id("planning-strategy"), "value"): "maximize_coverage",
            (suite._id("planning-resolution"), "value"): 2,
            (suite._id("planning-strength-mode"), "value"): "next",
            (suite._id("planning-strength"), "value"): 2,
            (suite._id("planning-budget"), "value"): 10,
            (suite._id("planning-timeout"), "value"): 30,
            (suite._id("planning-seed"), "value"): 0,
        }
    )
    idle = post(suite._id("planning-data"), controls, suite._id("context") + ".data")
    assert idle[suite._id("planning-data")]["data"]["status"] == "not_run"
    assert len(queue.calls) == 1
    controls[(suite._id("planning-run"), "n_clicks")] = 1
    controls[(suite._id("planning-view"), "data")] = idle[suite._id("planning-view")]["data"]
    planned = post(suite._id("planning-data"), controls, suite._id("planning-run") + ".n_clicks")
    assert planned[suite._id("planning-run")]["disabled"] is True
    assert len(queue.calls) == 2
    queue.finish(next(iter(queue.jobs)))
    controls[(suite._id("planning-view"), "data")] = planned[suite._id("planning-view")]["data"]
    complete = post(suite._id("planning-data"), controls, suite._id("tick") + ".n_intervals")
    assert complete[suite._id("planning-data")]["data"]["result"]["projected_coverage"] == 1
    assert complete[suite._id("planning-run")]["disabled"] is False
    assert "Planned coverage" in str(complete[suite._id("planning-result")])

    controls.update(
        {
            (suite._id("forecast-probability"), "value"): 0.8,
            (suite._id("forecast-simulations"), "value"): 32,
            (suite._id("forecast-max-trials"), "value"): 10000,
            (suite._id("forecast-timeout"), "value"): 30,
        }
    )
    coverage_idle = post(
        suite._id("combinatorial_baseline-data"), controls, suite._id("context") + ".data"
    )
    assert coverage_idle[suite._id("combinatorial_baseline-data")]["data"]["status"] == "not_run"
    assert len(queue.calls) == 2
    controls[(suite._id("combinatorial_baseline-run"), "n_clicks")] = 1
    controls[(suite._id("combinatorial_baseline-view"), "data")] = coverage_idle[
        suite._id("combinatorial_baseline-view")
    ]["data"]
    coverage_started = post(
        suite._id("combinatorial_baseline-data"),
        controls,
        suite._id("combinatorial_baseline-run") + ".n_clicks",
    )
    assert len(queue.calls) == 3
    queue.finish(next(iter(queue.jobs)))
    controls[(suite._id("combinatorial_baseline-view"), "data")] = coverage_started[
        suite._id("combinatorial_baseline-view")
    ]["data"]
    coverage_finished = post(
        suite._id("combinatorial_baseline-data"), controls, suite._id("tick") + ".n_intervals"
    )
    payload = coverage_finished[suite._id("combinatorial_baseline-data")]["data"]
    assert payload["status"] == "completed"
    assert payload["result"]["forecast"]["observed"] == payload["result"]["observed"]
    controls[(suite._id("combinatorial_baseline-data"), "data")] = payload
    profile = post(
        suite._id("combinatorial-result"),
        controls,
        suite._id("combinatorial_baseline-data") + ".data",
    )
    assert "Random trials to next strength" not in str(profile)
    assert "Next · t=2" not in visible_text(profile)

    # Dash can batch a button click with a timer tick or a control update. Recompute
    # must handle the click even when it is not the first changed property.
    for concurrent in ("tick.n_intervals", "planning-budget.value", "context.data"):
        calls_before = len(queue.calls)
        controls[(suite._id("planning-run"), "n_clicks")] += 1
        controls[(suite._id("planning-view"), "data")] = complete[suite._id("planning-view")][
            "data"
        ]
        recomputed = post(
            suite._id("planning-data"),
            controls,
            [suite._id(concurrent), suite._id("planning-run") + ".n_clicks"],
        )
        assert recomputed[suite._id("planning-run")]["disabled"] is True
        assert len(queue.calls) == calls_before + 1
        queue.finish(next(iter(queue.jobs)))
        controls[(suite._id("planning-view"), "data")] = recomputed[suite._id("planning-view")][
            "data"
        ]
        complete = post(suite._id("planning-data"), controls, suite._id("tick") + ".n_intervals")
        assert complete[suite._id("planning-data")]["data"]["status"] == "completed"

    controls[(suite._id("planning-view"), "data")] = complete[suite._id("planning-view")]["data"]
    controls[(suite._id("planning-run"), "n_clicks")] += 1
    restarting = post(suite._id("planning-data"), controls, suite._id("planning-run") + ".n_clicks")
    controls[(suite._id("planning-view"), "data")] = restarting[suite._id("planning-view")]["data"]
    controls[(suite._id("planning-cancel"), "n_clicks")] = 1
    calls_before = len(queue.calls)
    cancelled = post(
        suite._id("planning-data"),
        controls,
        [
            suite._id("tick") + ".n_intervals",
            suite._id("planning-run") + ".n_clicks",
            suite._id("planning-cancel") + ".n_clicks",
        ],
    )
    assert not queue.jobs and len(queue.calls) == calls_before
    assert cancelled[suite._id("planning-cancel")]["style"] == {"display": "none"}
    assert (
        cancelled[suite._id("planning-data")]["data"]["result"]
        == complete[suite._id("planning-data")]["data"]["result"]
    )


def _planner_call(callback, run, **overrides):
    values = dict(
        clicks=0,
        cancel=0,
        tick=0,
        context={"run_id": run.id},
        strategy="maximize_coverage",
        resolution=2,
        mode="next",
        strength=2,
        budget=10,
        timeout=30,
        seed=0,
        active_run=run.id,
        previous=None,
    )
    values.update(overrides)
    return callback(**values)


@pytest.mark.parametrize("budget", [None, 1, 0])
def test_planning_minimize_ignores_hidden_budget(callbacks, run, budget):
    registered, queue, event = callbacks
    callback = next(c for c in registered if c.__name__ == "planning_job")
    event.triggered_id = suite._id("planning-run")
    output = _planner_call(callback, run, clicks=1, strategy="minimize_trials", budget=budget)
    assert output[0]["status"] == "running"
    assert output[6]["options"]["max_additional_trials"] is None
    queue.finish(output[6]["job"]["id"])
    completed = _planner_call(callback, run, strategy="minimize_trials", budget=budget)
    assert completed[0]["result"]["target_complete"]
    assert len(completed[0]["result"]["trials"]) > 1


def test_planning_controls_follow_strategy_goal_and_selected_resolution(callbacks, run):
    registered, queue, _ = callbacks
    callback = next(c for c in registered if c.__name__ == "planning_controls")
    result = {
        "parameters": ["a", "b", "c"],
        "trials": 1000,
        "rows": [
            {
                "resolution": 3,
                "observed_strength": 1,
                "strength_is_lower_bound": False,
                "cells": [{"strength": 2, "status": "computed", "coverage": 0.977}],
            },
            {
                "resolution": 2,
                "observed_strength": 3,
                "strength_is_lower_bound": False,
                "cells": [],
            },
        ],
    }
    context = {"run_id": run.id}
    entry = {"run_id": run.id, "result": {"observed": result}}
    budget_style, custom_style, disabled, options, maximum = callback(
        "maximize_coverage", "next", 3, context, entry, None
    )
    assert budget_style == {} and custom_style == {"display": "none"} and disabled
    assert maximum == 3
    assert options[0]["label"] == "Next · t = 2"
    assert options[2]["label"] == "Maximum · t = 3"
    hidden = callback("minimize_trials", "custom", 2, context, entry, None)
    assert hidden[:3] == ({"display": "none"}, {}, False)
    assert hidden[3][0]["label"] == "Next strength"
    assert hidden[3][2]["label"] == "Maximum · t = 3"
    # A different run's measurements must never appear in this run's controls.
    missing = callback("maximize_coverage", "maximum", 3, {"run_id": "other"}, entry, None)
    assert missing[3][0]["label"] == "Next strength"
    assert missing[4] is None
    result["rows"][0]["strength_is_lower_bound"] = True
    result["rows"][0]["cells"][0] = {"strength": 2, "status": "trial_limit"}
    censored = callback("maximize_coverage", "next", 3, context, entry, None)
    assert censored[3][0]["label"] == "Next · t = 2"
    assert not queue.calls


def test_planning_only_starts_on_explicit_button_and_persists_result(callbacks, run, tmp_path):
    registered, queue, event = callbacks
    callback = next(c for c in registered if c.__name__ == "planning_job")
    for trigger in (
        "context",
        "tick",
        "planning-budget",
        "planning-resolution",
        "planning-strategy",
        "planning-strength-mode",
        "planning-strength",
        "planning-timeout",
        "planning-seed",
    ):
        event.triggered_id = suite._id(trigger)
        output = _planner_call(callback, run, clicks=1)
        assert output[0]["status"] == "not_run"
        assert output[1] == ""
        assert output[2] == "Run analysis"
    assert queue.calls == []
    event.triggered_id = suite._id("planning-run")
    started = _planner_call(callback, run, clicks=1)
    assert len(queue.calls) == 1 and queue.calls[0]["analysis"] == "planning"
    assert started[3]
    # A second click while running must not queue a duplicate.
    _planner_call(callback, run, clicks=2)
    assert len(queue.calls) == 1
    queue.finish(started[6]["job"]["id"])
    event.triggered_id = suite._id("tick")
    completed = _planner_call(callback, run, previous=started[6])
    assert completed[0]["status"] == "completed"
    assert completed[0]["result"]["target_complete"]
    assert completed[1] == ""
    assert completed[2] == "Run analysis"
    restored = suite.CoverageJobs(tmp_path, queue).read(run.id, "planning")
    assert restored["result"] == completed[0]["result"]
    assert prepare_coverage(run).count == 2
    assert len(queue.calls) == 1


def test_planning_settings_and_new_trials_mark_saved_plan_stale(callbacks, run):
    registered, queue, event = callbacks
    callback = next(c for c in registered if c.__name__ == "planning_job")
    event.triggered_id = suite._id("planning-run")
    started = _planner_call(callback, run, clicks=1)
    queue.finish(started[6]["job"]["id"])
    event.triggered_id = suite._id("tick")
    completed = _planner_call(callback, run)
    event.triggered_id = suite._id("planning-budget")
    stale = _planner_call(callback, run, budget=5, previous=completed[6])
    assert stale[0]["status"] == "stale"
    assert stale[1] == ""
    assert stale[2] == "Update Plan"
    assert stale[0]["result"] == completed[0]["result"]
    assert stale[5] is suite.no_update
    current = _planner_call(callback, run, previous=stale[6])
    assert current[0]["status"] == "completed"
    assert current[1] == ""
    assert current[2] == "Run analysis"
    run.history.append(SimpleNamespace(config_id=0, status=Status.SUCCESS, seed=1, budget=1))
    run.latest_change = 2
    event.triggered_id = suite._id("context")
    updated = _planner_call(callback, run)
    assert updated[0]["status"] == "stale"
    assert updated[2] == "Update Plan"
    assert len(queue.calls) == 1


def test_planning_cancel_works_with_invalid_controls_and_retains_saved_plan(callbacks, run):
    registered, queue, event = callbacks
    callback = next(c for c in registered if c.__name__ == "planning_job")
    event.triggered_id = suite._id("planning-run")
    started = _planner_call(callback, run, clicks=1)
    queue.finish(started[6]["job"]["id"])
    event.triggered_id = suite._id("tick")
    previous = _planner_call(callback, run)[0]["result"]
    event.triggered_id = suite._id("planning-run")
    _planner_call(callback, run, clicks=2)
    event.triggered_id = suite._id("planning-cancel")
    cancelled = _planner_call(callback, run, cancel=1, budget=None)
    assert cancelled[0]["result"] == previous
    assert cancelled[4] == {"display": "none"}
    assert not queue.jobs


@pytest.mark.parametrize("sampler", [None, "Unknown sampler", "TPESampler", "RandomSampler"])
def test_planning_ignores_missing_or_incorrect_sampler_metadata(callbacks, run, sampler):
    registered, queue, event = callbacks
    callback = next(c for c in registered if c.__name__ == "planning_job")
    run.meta = {"optuna_sampler": sampler} if sampler else {}
    event.triggered_id = suite._id("planning-run")
    started = _planner_call(callback, run, clicks=1)
    assert started[0]["status"] == "running"
    assert len(queue.calls) == 1
    queue.finish(started[6]["job"]["id"])
    event.triggered_id = suite._id("tick")
    completed = _planner_call(callback, run)
    assert completed[0]["result"]["target_complete"]
    plan = suite.SearchSpaceCoverage.process(
        run, {"analysis": "planning", "max_additional_trials": 2}
    )
    assert plan["target_complete"]


def test_planning_can_start_without_successful_trials(callbacks, run):
    registered, queue, event = callbacks
    for trial in run.history:
        trial.status = Status.FAILED
    callback = next(c for c in registered if c.__name__ == "planning_job")
    event.triggered_id = suite._id("planning-run")
    started = _planner_call(callback, run, clicks=1)
    queue.finish(started[6]["job"]["id"])
    event.triggered_id = suite._id("tick")
    completed = _planner_call(callback, run)
    assert completed[0]["result"]["observed_trials"] == 0
    assert completed[0]["result"]["initial_coverage"] == 0
    assert completed[0]["result"]["projected_coverage"] == 1


def test_planning_details_follow_row_identity_and_resolution_selection(callbacks, run):
    registered, queue, _ = callbacks
    resolution = next(c for c in registered if c.__name__ == "planning_resolution")
    assert resolution({"resolution": 4}) == 4
    assert resolution(None) is suite.no_update
    plan = suite.SearchSpaceCoverage.process(
        run,
        {
            "analysis": "planning",
            "max_additional_trials": 10,
        },
    )
    detail = next(c for c in registered if c.__name__ == "planning_detail")
    text = visible_text(detail({"row": 0, "row_id": 2}, [{"id": 1}], {"result": plan}))
    assert "Proposed trial 2" in text and "validated" in text
    assert "newly covered combinations" in text
    assert not queue.calls


def test_elite_indices_match_successful_coverage_rows_after_failed_trials(run):
    run.history.insert(
        0, SimpleNamespace(config_id=99, status=Status.FAILED, costs=[-10], budget=1, seed=0)
    )
    objective = SimpleNamespace(name="Loss", optimize="lower")
    run.get_objectives = lambda: [objective]
    run.get_objective_id = lambda _: 0
    run.history[1].costs, run.history[2].costs = [0.2], [0.1]
    indices, _ = suite._elite_trials(run, 0.1)
    assert indices == [1]
    data = prepare_coverage(run)
    assert data.values[indices[0]] == {"x": 0.75, "y": 0.25}
