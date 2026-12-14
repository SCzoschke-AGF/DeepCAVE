"""Persistence, graph validation and Optuna study data for Study Lineage."""

from __future__ import annotations

import json
import math
import sqlite3
from collections import defaultdict, deque
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from typing import Any, Callable
from uuid import uuid4

from lighthouse.runs.converters.optuna import _is_finite_numeric_user_attr, optuna_objective_names
from lighthouse.utils.cache import Cache
from lighthouse.utils.global_objective import objective_display_name
from lighthouse.utils.hash import string_to_hash

LINEAGE_FILENAME = "study_lineages.json"
_LOCK = RLock()


def read_lineages(filename: Path) -> dict:
    """Read the lineages from Lighthouse's persistent cache."""
    return Cache(filename, defaults={"lineages": {}}, write_file=False).get("lineages")


def update_lineages(filename: Path, edit: Callable[[dict], str | None]) -> str | None:
    """Apply an edit to the latest state and publish the complete JSON file atomically."""
    with _LOCK:
        lineages = read_lineages(filename)
        active = edit(lineages)
        filename.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=filename.parent) as directory:
            pending = Path(directory) / filename.name
            Cache(pending, write_file=False).set("lineages", value=lineages)
            pending.replace(filename)
        return active


def study_key(study: dict) -> str:
    """Identify a study by storage and its storage-local name."""
    if "optimizer" in study:
        return string_to_hash(study["storage"])
    return string_to_hash(f"{study['storage']}\0{study['name']}")


def same_study(first: dict, second: dict) -> bool:
    """Check source IDs when both references know the original ID."""
    first_id, second_id = first.get("study_id"), second.get("study_id")
    return study_key(first) == study_key(second) and (
        first_id is None or second_id is None or first_id == second_id
    )


def study_reference(storage: str, name: str, study_id: int | None) -> dict:
    """Normalize local storage paths using the same convention as Optuna imports."""
    if "://" not in storage:
        storage = str(Path(storage).resolve())
    return {"storage": storage, "name": name, "study_id": study_id}


def imported_study_reference(run: Any) -> dict | None:
    """Identify the original Optuna study represented by an imported run."""
    if run.prefix != "Optuna":
        return None
    meta = run.get_meta()
    storage, name = meta.get("optuna_storage_identity"), meta.get("optuna_study_name")
    if storage and isinstance(name, str):
        return study_reference(storage, name, meta.get("optuna_study_id"))
    return None


def study_catalog(rows: list[dict]) -> dict[str, dict]:
    """List available Optuna studies, deduplicating their imported copies."""
    studies: dict[str, dict] = {}
    for row in rows:
        if ref := row.get("lineage_study"):
            key = study_key(ref)
            if key not in studies or row.get("database"):
                studies[key] = {"ref": ref, "card": row.get("lineage_card")}
    return studies


def selected_studies(rows: list[dict], selected: list[int]) -> list[str]:
    """Translate the existing table's checkbox indices to distinct Optuna studies."""
    refs = (rows[index].get("lineage_study") for index in selected if 0 <= index < len(rows))
    return list(dict.fromkeys(study_key(ref) for ref in refs if ref))


def topological_rows(nodes: dict, edges: dict) -> list[list[str]]:
    """Place every study below all its predecessors and reject invalid relationships."""
    children: dict[str, list[str]] = defaultdict(list)
    indegree = dict.fromkeys(nodes, 0)
    seen = set()
    for edge in edges.values():
        parent, child = edge["parent"], edge["child"]
        if parent not in nodes or child not in nodes:
            raise ValueError("Choose a parent and a child study in this lineage.")
        if parent == child:
            raise ValueError("A study cannot be its own predecessor.")
        if (parent, child) in seen:
            raise ValueError("This relationship already exists.")
        seen.add((parent, child))
        children[parent].append(child)
        indegree[child] += 1

    queue = deque(node for node, count in indegree.items() if count == 0)
    ranks = dict.fromkeys(nodes, 0)
    while queue:
        parent = queue.popleft()
        for child in children[parent]:
            ranks[child] = max(ranks[child], ranks[parent] + 1)
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    if any(indegree.values()):
        raise ValueError("This relationship would create a cycle.")

    rows: list[list[str]] = [[] for _ in range(max(ranks.values(), default=-1) + 1)]
    for node, rank in ranks.items():
        rows[rank].append(node)
    return rows


def edit_lineage(lineages: dict, edit: dict, fields: dict, catalog: dict) -> str | None:
    """Validate and apply a single editor action."""
    action = edit["action"]
    lineage_id = edit.get("lineage")
    if action in ("new", "create", "rename"):
        name = (fields.get("name") or "").strip()
        if not name:
            raise ValueError("Enter a lineage name.")
    if action in ("new", "create"):
        keys = edit.get("selected", [])
        if action == "create" and (len(keys) < 2 or any(key not in catalog for key in keys)):
            raise ValueError("Select at least two available Optuna studies.")
        lineage_id = uuid4().hex
        lineages[lineage_id] = {
            "name": name,
            "nodes": {key: {"study": catalog[key]["ref"]} for key in keys},
            "edges": {},
        }
        return lineage_id

    if action == "append" and lineage_id is None:
        key = fields.get("study")
        if key not in catalog:
            raise ValueError("Choose an available study.")
        lineage_id = uuid4().hex
        lineages[lineage_id] = {"name": "New Lineage", "nodes": {}, "edges": {}}

    lineage = lineages.get(lineage_id)
    if lineage is None:
        raise ValueError("This lineage has been deleted.")
    nodes, edges = lineage["nodes"], lineage["edges"]
    node_key, edge_key = edit.get("node"), edit.get("edge")
    if node_key is not None and node_key not in nodes:
        raise ValueError("This study has been removed from the lineage.")
    if edge_key is not None and edge_key not in edges:
        raise ValueError("This relationship has been removed.")

    if action == "rename":
        lineage["name"] = name
    elif action == "delete":
        del lineages[lineage_id]
        return None
    elif action == "display-name":
        name = (fields.get("display_name") or "").strip()
        if name:
            nodes[node_key]["display_name"] = name
        else:
            nodes[node_key].pop("display_name", None)
    elif action == "sampling":
        values = (value.strip() for value in (fields.get("strategies") or "").split(","))
        strategies = list(dict.fromkeys(value for value in values if value))
        if strategies:
            nodes[node_key]["sampling"] = strategies
        else:
            nodes[node_key].pop("sampling", None)
    elif action == "objective":
        objective = (fields.get("objective") or "").strip()
        label = (fields.get("objective_label") or "").strip()
        if objective:
            nodes[node_key]["objective"] = objective
        else:
            nodes[node_key].pop("objective", None)
        if objective and label:
            nodes[node_key]["objective_label"] = label
        else:
            nodes[node_key].pop("objective_label", None)
    elif action == "remove-node":
        del nodes[node_key]
        lineage["edges"] = {
            key: edge
            for key, edge in edges.items()
            if node_key not in (edge["parent"], edge["child"])
        }
    elif action == "remove-edge":
        del edges[edge_key]
    elif action == "append":
        key = fields.get("study")
        if key not in catalog or key in nodes:
            raise ValueError("Choose an available study that is not already in this lineage.")
        if nodes:
            parent = topological_rows(nodes, edges)[-1][-1]
            edges[uuid4().hex] = {"parent": parent, "child": key, "comment": "", "objective": None}
        nodes[key] = {"study": catalog[key]["ref"]}
    elif action == "edge-detail":
        name = edit["field"]
        if name not in ("comment", "objective", "selection"):
            raise ValueError("Choose a relationship field.")
        value = fields[name].strip()
        edges[edge_key][name] = value or (None if name == "objective" else "")
    elif action == "add":
        keys = fields.get("studies") or []
        if not keys or any(key not in catalog for key in keys):
            raise ValueError("Choose at least one available study.")
        for key in keys:
            nodes.setdefault(key, {"study": catalog[key]["ref"]})
    elif action in ("predecessor", "successor", "edit-edge"):
        if action == "edit-edge":
            parent, child = fields.get("parent"), fields.get("child")
        else:
            other = fields.get("study")
            if other not in nodes:
                if other not in catalog:
                    raise ValueError("Choose an available study.")
                nodes[other] = {"study": catalog[other]["ref"]}
            parent, child = (other, node_key) if action == "predecessor" else (node_key, other)
        edges[edge_key or uuid4().hex] = {
            "parent": parent,
            "child": child,
            "comment": (fields.get("comment") or "").strip(),
            "objective": fields.get("objective"),
            "selection": (fields.get("selection") or "").strip(),
        }
        topological_rows(nodes, edges)
    return lineage_id


def sampling_strategies(value: Any) -> list[str]:
    """Use known sampler labels when an original sampler is available."""
    labels = {"random": "Random Search", "tpe": "TPE", "grid": "Grid Search"}
    values = value if isinstance(value, (tuple, list)) else [value]
    return list(
        dict.fromkeys(
            labels.get(item.strip().casefold().removesuffix("sampler"), item.strip())
            for item in values
            if isinstance(item, str)
            and item.strip()
            and item.strip().casefold() not in ("unknown", "unknown sampler")
        )
    )


def objective_label(name: str) -> str:
    """Use compact display names for common objectives."""
    if name == "average_precision":
        return objective_display_name(name, "AP")
    if name == "roc_auc":
        return objective_display_name(name, "ROC-AUC")
    recall = name.removeprefix("precision_at_recall")
    if recall != name and recall.isdecimal():
        return objective_display_name(name, f"P@R{int(recall):02d}")
    return objective_display_name(name)


def study_model_family(attributes: dict) -> str | None:
    """Read the first available model label from study metadata."""
    for key in ("model_family", "model_type", "model"):
        value = attributes.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def snapshot_study_card(run: Any, successful: list) -> dict:
    """Use the original Optuna trial records retained by the existing importer."""
    meta = run.get_meta()
    records = meta.get("optuna_candidates")
    costs = (
        [trial["values"] for trial in records if trial["state"] == "COMPLETE"]
        if records is not None
        else [trial.costs for trial in successful]
    )
    objectives = run.get_objectives()
    native_count = len(objectives) - len(meta.get("user_attr_objectives", {})) - 1
    attrs = meta.get("optuna_user_attrs", {})
    best = []
    native_objectives = objectives[:native_count]
    names = optuna_objective_names(
        native_count, [objective.name for objective in native_objectives], attrs.get("objective_metric")
    )
    for index, (name, objective) in enumerate(zip(names, native_objectives)):
        values = [
            vector[index]
            for vector in costs
            if index < len(vector) and vector[index] is not None and math.isfinite(vector[index])
        ]
        if values:
            aggregate = min if objective.optimize == "lower" else max
            best.append([name, aggregate(values)])
    attributes = {
        name
        for trial in successful
        for name, value in trial.additional.get("user_attrs", {}).items()
        if _is_finite_numeric_user_attr(value)
    }
    names.extend(sorted(attributes.difference(names)))
    return {
        "successful": len(costs),
        "best": best,
        "objectives": names,
        "model_family": study_model_family(attrs) or study_model_family(meta),
        "sampling": sampling_strategies(meta.get("optuna_sampler"))
        or sampling_strategies(attrs.get("sampler")),
    }


def _sqlite_study_card(connection: sqlite3.Connection, study: dict) -> dict | None:
    record = connection.execute(
        """SELECT s.study_id, m.value_json,
                  (SELECT COUNT(*) FROM study_directions WHERE study_id = s.study_id)
           FROM studies s
           LEFT JOIN study_system_attributes m
             ON m.study_id = s.study_id AND m.key = 'study:metric_names'
           WHERE s.study_name = ?""",
        (study["name"],),
    ).fetchone()
    if record is None or study["study_id"] not in (None, record[0]):
        return None
    study_id, metrics, native_count = record
    names = json.loads(metrics) if metrics else None
    attrs = {
        key: json.loads(value)
        for key, value in connection.execute(
            "SELECT key, value_json FROM study_user_attributes WHERE study_id = ? "
            "AND key IN ('optuna_sampler', 'sampler', 'objective_metric', "
            "'model_family', 'model_type', 'model')",
            (study_id,),
        )
    }
    names = optuna_objective_names(native_count, names, attrs.get("objective_metric"))
    (successful,) = connection.execute(
        "SELECT COUNT(*) FROM trials WHERE study_id = ? AND state = 'COMPLETE'", (study_id,)
    ).fetchone()
    best = connection.execute(
        """SELECT d.objective,
                  CASE d.direction WHEN 'MINIMIZE' THEN MIN(v.value) ELSE MAX(v.value) END
           FROM study_directions d
           JOIN trials t ON t.study_id = d.study_id AND t.state = 'COMPLETE'
           JOIN trial_values v ON v.trial_id = t.trial_id AND v.objective = d.objective
           WHERE d.study_id = ? AND v.value_type = 'FINITE'
           GROUP BY d.objective, d.direction ORDER BY d.objective""",
        (study_id,),
    )
    attributes = connection.execute(
        """SELECT DISTINCT a.key
           FROM trials t JOIN trial_user_attributes a ON a.trial_id = t.trial_id
           WHERE t.study_id = ? AND t.state = 'COMPLETE'
             AND CASE WHEN json_valid(a.value_json)
                      THEN json_type(a.value_json) IN ('integer', 'real') END
             AND CAST(a.value_json AS REAL) BETWEEN -1.7976931348623157e308 AND 1.7976931348623157e308
           ORDER BY a.key""",
        (study_id,),
    )
    return {
        "successful": successful,
        "best": [[names[index], value] for index, value in best],
        "objectives": names + [name for (name,) in attributes if name not in names],
        "model_family": study_model_family(attrs),
        "sampling": sampling_strategies(attrs.get("optuna_sampler"))
        or sampling_strategies(attrs.get("sampler")),
    }


def study_cards(nodes: dict, catalog: dict) -> dict:
    """Read live values for the current lineage, including studies in other SQLite files."""
    cards = {}
    databases: dict[Path, list[tuple[str, dict]]] = defaultdict(list)
    for key, node in nodes.items():
        study = node["study"]
        entry = catalog.get(key)
        if entry and entry["card"] and same_study(study, entry["ref"]):
            cards[key] = entry["card"]
        storage = Path(study["storage"])
        if "optimizer" not in study and storage.is_absolute() and storage.is_file():
            databases[storage].append((key, study))

    for database, studies in databases.items():
        try:
            with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as connection:
                for key, study in studies:
                    card = _sqlite_study_card(connection, study)
                    if card is not None:
                        if key in cards:
                            card["sampling"] = cards[key]["sampling"] or card["sampling"]
                            card["model_family"] = card["model_family"] or cards[key].get(
                                "model_family"
                            )
                        cards[key] = card
                    else:
                        cards.pop(key, None)
        except sqlite3.Error:
            continue
    return cards
