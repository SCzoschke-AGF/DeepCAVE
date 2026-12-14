"""Study Lineage persistence, DAG invariants and live Optuna summaries."""

from types import SimpleNamespace

import optuna
import pytest
from dash import html

from lighthouse.layouts.optuna_metadata import (
    optuna_metadata_page,
    optuna_trial_details,
    study_metadata_url,
)
from lighthouse.plugins.summary.all_runs_overview import _load_optuna_overviews, summarize_runs
from lighthouse.plugins.summary.study_lineage import _dialog_fields, _node_card, _source_runs, lineage_graph
from lighthouse.runs.converters.optuna import OptunaRun
from lighthouse.utils.optuna import create_optuna_snapshot
from lighthouse.utils.study_lineage import (
    edit_lineage,
    read_lineages,
    selected_studies,
    study_cards,
    study_catalog,
    study_reference,
    topological_rows,
    update_lineages,
)


def test_editor_persists_a_dag_and_applies_edits_atomically(tmp_path):
    file = tmp_path / "study_lineages.json"
    catalog = {
        key: {"ref": study_reference(str(tmp_path / "optuna.db"), key, index)}
        for index, key in enumerate(["root", "left", "right", "merged"])
    }

    def save(action, fields=None, **context):
        return update_lineages(
            file,
            lambda lineages: edit_lineage(
                lineages, {"action": action, **context}, fields or {}, catalog
            ),
        )

    lineage_id = save("create", {"name": "Experiment"}, selected=["root", "left"])
    assert read_lineages(file)[lineage_id]["edges"] == {}
    save("add", {"studies": ["right"]}, lineage=lineage_id)
    for parent, child in [
        ("root", "left"),
        ("root", "right"),
        ("left", "merged"),
        ("right", "merged"),
        ("root", "merged"),
    ]:
        save("successor", {"study": child}, lineage=lineage_id, node=parent)

    original = read_lineages(file)[lineage_id]
    assert topological_rows(original["nodes"], original["edges"]) == [
        ["root"],
        ["left", "right"],
        ["merged"],
    ]
    for parent, child, message in [
        ("left", "left", "own predecessor"),
        ("root", "left", "already exists"),
        ("merged", "root", "create a cycle"),
    ]:
        with pytest.raises(ValueError, match=message):
            save("successor", {"study": child}, lineage=lineage_id, node=parent)
    assert read_lineages(file)[lineage_id] == original

    first_edge = next(iter(original["edges"]))
    save(
        "edit-edge",
        {
            "parent": "root",
            "child": "left",
            "comment": "Focus the search",
            "objective": "AP",
            "selection": "Top five candidates",
        },
        lineage=lineage_id,
        edge=first_edge,
    )
    save("sampling", {"strategies": "TPE, Coverage-guided, TPE"}, lineage=lineage_id, node="left")
    save(
        "objective",
        {"objective": "Custom objective", "objective_label": " Short "},
        lineage=lineage_id,
        node="left",
    )
    save("rename", {"name": "Renamed"}, lineage=lineage_id)
    edited = read_lineages(file)[lineage_id]
    assert edited["name"] == "Renamed"
    assert edited["nodes"]["left"]["sampling"] == ["TPE", "Coverage-guided"]
    assert edited["nodes"]["left"]["objective"] == "Custom objective"
    assert edited["nodes"]["left"]["objective_label"] == "Short"
    objective_catalog = {"left": {**catalog["left"], "card": {"objectives": ["AP", "Loss"]}}}
    objective_field = _dialog_fields(
        {"action": "objective", "node": "left"}, edited, objective_catalog, {}
    )[0]
    objective_input, picker, clear_button = objective_field.children[1].children
    assert objective_input.id == {"type": "lineage-field", "name": "objective"}
    assert objective_input.value == "Custom objective"
    assert getattr(objective_input, "list", None) is None
    assert [option.value for option in picker.children if option.value] == ["AP", "Loss"]
    assert clear_button.type == "button"
    assert clear_button.title == "Clear objective"
    card = _node_card(
        "left", edited["nodes"]["left"], {"successful": 1, "best": [["Custom objective", 0.8]]}
    )
    metrics = next(item for item in card.children if item.className == "lineage-best")
    assert metrics.children[0].children == "Short 0.8"
    assert metrics.children[0].title == "Custom objective"
    assert edited["edges"][first_edge] == {
        "parent": "root",
        "child": "left",
        "comment": "Focus the search",
        "objective": "AP",
        "selection": "Top five candidates",
    }
    assert lineage_graph(edited, {}).className == "lineage-graph-scroll"
    save("objective", {"objective": ""}, lineage=lineage_id, node="left")
    cleared = read_lineages(file)[lineage_id]["nodes"]["left"]
    assert "objective" not in cleared
    assert "objective_label" not in cleared
    save("remove-node", lineage=lineage_id, node="left")
    assert all(
        "left" not in (edge["parent"], edge["child"])
        for edge in read_lineages(file)[lineage_id]["edges"].values()
    )
    remaining = next(iter(read_lineages(file)[lineage_id]["edges"]))
    save("remove-edge", lineage=lineage_id, edge=remaining)
    assert remaining not in read_lineages(file)[lineage_id]["edges"]
    other = save("create", {"name": "Second lineage"}, selected=["root", "right"])
    lineages = read_lineages(file)
    root, left, right, merged = _source_runs(catalog, lineages[other]["nodes"], lineages)
    memberships = root.children[1].children
    assert [(button.children, getattr(button, "data-lineage")) for button in memberships] == [
        ("Renamed", lineage_id),
        ("Second lineage", other),
    ]
    assert left.children[1].children == "—"
    assert [name.children for name in right.children[1].children] == ["Renamed", "Second lineage"]
    assert [name.children for name in merged.children[1].children] == ["Renamed"]
    assert root.children[0].children.disabled
    assert not merged.children[0].children.disabled
    save("delete", lineage=lineage_id)
    assert list(read_lineages(file)) == [other]


def test_append_studies_and_save_relationship_fields(tmp_path):
    file = tmp_path / "study_lineages.json"
    catalog = {
        key: {"ref": study_reference(str(tmp_path / "optuna.db"), key, index)}
        for index, key in enumerate(["first", "second", "third"])
    }

    def save(action, fields, **context):
        return update_lineages(
            file,
            lambda lineages: edit_lineage(lineages, {"action": action, **context}, fields, catalog),
        )

    lineage_id = save("append", {"study": "first"})
    assert read_lineages(file)[lineage_id]["edges"] == {}
    for key in ("second", "third"):
        save("append", {"study": key}, lineage=lineage_id)

    original = read_lineages(file)[lineage_id]
    assert topological_rows(original["nodes"], original["edges"]) == [
        ["first"],
        ["second"],
        ["third"],
    ]
    with pytest.raises(ValueError, match="already in this lineage"):
        save("append", {"study": "second"}, lineage=lineage_id)
    assert read_lineages(file)[lineage_id] == original

    edge_id = next(iter(original["edges"]))
    for field, value in (
        ("comment", "Focus the search"),
        ("objective", "Custom objective"),
        ("selection", "  Top five candidates  "),
    ):
        save("edge-detail", {field: value}, lineage=lineage_id, edge=edge_id, field=field)
    updated = read_lineages(file)[lineage_id]
    assert updated["edges"][edge_id] == {
        "parent": "first",
        "child": "second",
        "comment": "Focus the search",
        "objective": "Custom objective",
        "selection": "Top five candidates",
    }
    graph = lineage_graph(updated, {})
    assert all(getattr(item, "name", None) != "selection" for item in graph._traverse())


def test_cards_and_open_study_use_storage_identity_and_live_optuna_data(tmp_path):
    first, second = (tmp_path / f"{name}.db" for name in ("first", "second"))
    study = optuna.create_study(storage=f"sqlite:///{first}", study_name="shared")
    study.set_user_attr("optuna_sampler", "RandomSampler")
    study.set_user_attr("model_family", "Random Forest")
    with pytest.warns(optuna.exceptions.ExperimentalWarning):
        study.set_metric_names(["Loss"])
    study.set_user_attr("objective_metric", "cv_average_precision_mean")
    study.add_trial(
        optuna.trial.create_trial(
            value=0.32,
            user_attrs={"cv_roc_auc_mean": 0.82, "Loss": 0.32, "label": "test", "flag": True},
        )
    )
    study.add_trial(
        optuna.trial.create_trial(
            state=optuna.trial.TrialState.PRUNED, user_attrs={"pruned_only": 0.2}
        )
    )
    empty = optuna.create_study(storage=f"sqlite:///{second}", study_name="shared")
    empty.set_user_attr("sampler", "grid")
    rows = summarize_runs(
        [
            *_load_optuna_overviews(first, tmp_path),
            *_load_optuna_overviews(second, tmp_path),
        ],
        selected=[],
    )["rows"]
    selected = selected_studies(rows, [0, 1])
    catalog = study_catalog(rows)
    assert len(selected) == len(catalog) == 2
    live_run = _load_optuna_overviews(first, tmp_path)[0]
    assert live_run.get_objectives()[0].name == "Loss"

    file = tmp_path / "study_lineages.json"
    lineage_id = update_lineages(
        file,
        lambda lineages: edit_lineage(
            lineages,
            {"action": "create", "selected": selected},
            {"name": "Across databases"},
            catalog,
        ),
    )
    nodes = read_lineages(file)[lineage_id]["nodes"]
    first_key = next(key for key in nodes if nodes[key]["study"]["storage"] == str(first))
    second_key = next(key for key in nodes if key != first_key)
    original = nodes[first_key]["study"]

    def display_name_input(card):
        return next(
            item for item in card._traverse() if getattr(item, "name", None) == "display_name"
        )

    node_card = _node_card(first_key, nodes[first_key], None, lineage_id)
    title = display_name_input(node_card)
    assert title.value == "shared"
    edit = {
        "lineage": getattr(node_card, "data-lineage"),
        "node": getattr(node_card, "data-node"),
        "action": "display-name",
    }

    def save_display_name(value):
        update_lineages(
            file,
            lambda lineages: edit_lineage(lineages, edit, {title.name: value}, catalog),
        )
        return read_lineages(file)[lineage_id]

    renamed = save_display_name(" Short name ")
    nodes = renamed["nodes"]
    assert nodes[first_key]["study"] == original
    assert "display_name" not in nodes[second_key]
    study.add_trial(
        optuna.trial.create_trial(
            value=0.15, user_attrs={"cv_precision_mean": 0.7, "cv_roc_auc_mean": 0.9}
        )
    )
    cards = study_cards(nodes, {})
    node_card = _node_card(first_key, nodes[first_key], cards[first_key])
    assert display_name_input(node_card).value == "Short name"
    assert node_card.children[1].children[0].children[1].children == "· Random Forest"
    card_without_model = _node_card(second_key, nodes[second_key], cards[second_key])
    assert card_without_model.children[1].children[0].children[1] is None
    assert node_card.children[-1].children[0].href == study_metadata_url(first, "shared")
    objectives = ["Loss", "cv_precision_mean", "cv_roc_auc_mean"]
    assert cards[first_key] == {
        "successful": 2,
        "best": [["Loss", 0.15]],
        "objectives": objectives,
        "model_family": "Random Forest",
        "sampling": ["Random Search"],
    }
    assert cards[second_key] == {
        "successful": 0,
        "best": [],
        "objectives": ["Objective0"],
        "model_family": None,
        "sampling": ["Grid Search"],
    }
    edge = {"parent": second_key, "child": first_key, "comment": "", "objective": "Custom objective"}
    graph = lineage_graph({"nodes": nodes, "edges": {"edge": edge}}, cards)
    options = next(item.children for item in graph._traverse() if isinstance(item, html.Select))
    assert [item.value for item in options if item.value] == objectives
    snapshot = create_optuna_snapshot(first, "shared", tmp_path)
    rows = summarize_runs([OptunaRun.from_path(snapshot.run_path)], selected=[])["rows"]
    assert rows[0]["lineage_card"]["objectives"] == objectives
    assert rows[0]["lineage_card"]["model_family"] == "Random Forest"
    handler = SimpleNamespace(get_working_directory=lambda: tmp_path)
    assert optuna_metadata_page(first_key, handler, str(second), file)[1].children == "shared"
    assert "0.15" in str(optuna_trial_details(first_key, 2, handler, str(second), file))
    assert save_display_name("  ")["nodes"][first_key] == {"study": original}
    assert len(study.trials) == 3
    assert not empty.trials
