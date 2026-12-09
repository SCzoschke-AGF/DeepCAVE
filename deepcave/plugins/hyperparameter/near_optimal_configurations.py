# Copyright 2021-2024 The DeepCAVE Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Observed near-optimal configuration and Rashomon-set analysis for Optuna studies."""

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import copy
import json
from collections import Counter, OrderedDict
from itertools import groupby
from threading import RLock

import dash_bootstrap_components as dbc
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from ConfigSpace.hyperparameters import CategoricalHyperparameter, Constant, NumericalHyperparameter
from dash import Input, Output, State, dash_table, dcc, get_asset_url, html
from dash.development.base_component import Component
from dash.exceptions import PreventUpdate
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import silhouette_samples

from deepcave import config, interactive
from deepcave.evaluators.fanova import fANOVA
from deepcave.evaluators.rashomon import (
    TOP_PERCENT_PRESETS,
    cached_pairwise_configuration_distances,
    cluster_configurations,
    diversity_summary,
    parameter_spreads,
    random_subset_baseline,
    select_near_optimal_indices,
    subset_condensed_distances,
    subset_distance_matrix,
)
from deepcave.plugins.hyperparameter.analysis_utils import (
    _get_trial_table,
    get_normalized_trials,
)
from deepcave.plugins.hyperparameter.search_space_state import categorical_choices
from deepcave.plugins.static import StaticPlugin
from deepcave.runs import AbstractRun
from deepcave.runs.status import Status
from deepcave.utils.global_objective import objective_display_name
from deepcave.utils.analysis_layout import analysis_graph, analysis_toolbar_item, style_analysis_panel
from deepcave.utils.configspace import normalized_configuration_matrix
from deepcave.utils.hash import string_to_hash
from deepcave.utils.layout import get_select_options
from deepcave.utils.performance_cost import extract_trial_duration

ANALYSIS_DATA_ID = "near-optimal-analysis-data"
HEATMAP_ID = "near-optimal-heatmap"
SILHOUETTE_ID = "near-optimal-silhouette"
SILHOUETTE_INFO_ID = "near-optimal-silhouette-info"
DIVERSITY_ID = "near-optimal-diversity"
HEATMAP_ORDER_ID = "near-optimal-heatmap-order"
CONSTRAINTS_ID = "near-optimal-constraints"
CLUSTER_DETAIL_ID = "near-optimal-cluster-detail"
CLUSTER_COORDINATES_ID = "near-optimal-cluster-coordinates"
CLUSTER_COORDINATES_MODE_ID = "near-optimal-cluster-coordinates-mode"
CLUSTER_COORDINATES_METRICS_ID = "near-optimal-cluster-coordinates-metrics"
CLUSTER_COORDINATES_RANGE_ID = "near-optimal-cluster-coordinates-range"
REGIME_STABILITY_ID = "near-optimal-regime-stability"
TRIAL_TABLE_ID = "near-optimal-trials"
DIVERSITY_PERCENT_PRESETS = (*TOP_PERCENT_PRESETS, 50, 75, 100)
REGIME_STABILITY_FRACTIONS = (5, 10, 20)
REGIME_STABILITY_HEIGHT = 260
DEFAULT_TOP_PERCENT = "5"

HEATMAP_LIMIT = 100
PRIMARY_GRAPH_HEIGHT = 340
DIVERSITY_GRAPH_HEIGHT = 280
CLUSTER_COLORS = ("#4169FF", "#439653", "#F2AA16", "#CC3450")
FANOVA_CACHE_SIZE = 8
ANALYSIS_CACHE_SIZE = 32
HEATMAP_DISPLAY_DECIMALS = 6
DISTANCE_COLORSCALE = [[0, "#292759"], [0.25, "#526E99"], [0.65, "#869FBD"], [1, "#D7E2EE"]]

_FANOVA_CACHE: "OrderedDict[Tuple[str, str, int], Dict[str, Any]]" = OrderedDict()
_FANOVA_CACHE_LOCK = RLock()
_ANALYSIS_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_ANALYSIS_CACHE_LOCK = RLock()


def _run_version(run: AbstractRun) -> str:
    """Return a content-aware run version suitable for bounded in-process caches."""
    try:
        latest_change = run.latest_change
    except (AttributeError, RuntimeError):
        latest_change = 0
    return f"{id(run)}:{latest_change}:{len(run.history)}"


def clear_near_optimal_importance_cache() -> None:
    """Clear cached fANOVA main effects."""
    with _FANOVA_CACHE_LOCK:
        _FANOVA_CACHE.clear()


def clear_near_optimal_analysis_cache() -> None:
    """Clear browser-token-addressable analysis results."""
    with _ANALYSIS_CACHE_LOCK:
        _ANALYSIS_CACHE.clear()


def _cache_analysis_data(data: Dict[str, Any]) -> str:
    """Cache analysis data server-side and return a compact stable browser token."""
    serialized = json.dumps(data, sort_keys=True, separators=(",", ":"))
    token = string_to_hash(serialized)
    with _ANALYSIS_CACHE_LOCK:
        _ANALYSIS_CACHE[token] = data
        _ANALYSIS_CACHE.move_to_end(token)
        while len(_ANALYSIS_CACHE) > ANALYSIS_CACHE_SIZE:
            _ANALYSIS_CACHE.popitem(last=False)
    return token


def _get_analysis_data(token: Optional[str]) -> Optional[Dict[str, Any]]:
    """Resolve a browser token to its server-side analysis data."""
    if not token:
        return None
    with _ANALYSIS_CACHE_LOCK:
        data = _ANALYSIS_CACHE.get(token)
        if data is not None:
            _ANALYSIS_CACHE.move_to_end(token)
        return data


def _fanova_importances(run: AbstractRun, objective_id: int) -> Dict[str, Any]:
    """Calculate or retrieve global fANOVA main effects without failing the core analysis."""
    key = (run.id, _run_version(run), objective_id)
    with _FANOVA_CACHE_LOCK:
        cached = _FANOVA_CACHE.get(key)
        if cached is not None:
            _FANOVA_CACHE.move_to_end(key)
            return copy.deepcopy(cached)

    objective = run.get_objective(objective_id)
    names = [name for name, hp in run.configspace.items() if not isinstance(hp, Constant)]
    result: Dict[str, Any]
    try:
        evaluator = fANOVA(run)
        evaluator.calculate(
            objective,
            run.get_highest_budget(),
            n_trees=16,
            seed=0,
            statuses=Status.SUCCESS,
        )
        raw = evaluator.get_importances(names)
        importances = {
            name: max(0.0, float(raw[name][0]))
            for name in names
            if name in raw and np.isfinite(raw[name][0])
        }
        if not importances or sum(importances.values()) <= 0:
            raise RuntimeError("fANOVA returned no positive finite main effects.")
        result = {"values": importances, "error": None}
    except Exception as error:
        result = {"values": {}, "error": str(error)}

    with _FANOVA_CACHE_LOCK:
        _FANOVA_CACHE[key] = result
        while len(_FANOVA_CACHE) > FANOVA_CACHE_SIZE:
            _FANOVA_CACHE.popitem(last=False)
    return copy.deepcopy(result)


def _objective_records(run: AbstractRun, objective_id: int) -> Dict[str, Any]:
    """Join successful finite objective values to the shared normalized trial cache."""
    normalized = get_normalized_trials(run, normalized_configuration_matrix)
    table = _get_trial_table(run, objective_id)
    objective_rows = {int(row["trial_number"]): row for _, row in table.iterrows()}
    records = []
    matrix = []
    for record, vector in zip(normalized["records"], normalized["matrix"]):
        objective_row = objective_rows.get(int(record["trial_id"]))
        if objective_row is None:
            continue
        joined = copy.deepcopy(record)
        joined["objective"] = float(objective_row["objective"])
        joined["objective_rank"] = float(objective_row["objective_rank"])
        records.append(joined)
        matrix.append(vector)
    order = np.argsort([record["trial_id"] for record in records])
    return {
        "records": [records[index] for index in order],
        "matrix": np.asarray([matrix[index] for index in order], dtype=float),
        "hyperparameters": normalized["hyperparameters"],
    }


def _criterion_label(criterion: str, value: float) -> str:
    if criterion == "top_percent":
        return f"Top {value:g}%"
    if criterion == "absolute":
        return f"Within absolute Δ {value:g}"
    return f"Within relative Δ {value:g}%"


def _parse_top_percent(value: Any) -> Optional[float]:
    try:
        percent = float(str(value).replace(",", "."))
    except ValueError:
        return None
    return percent if 0 < percent <= 100 else None


def _profile_value(values: Sequence[Any], categorical: bool) -> str:
    finite = [value for value in values if value is not None]
    if not finite:
        return "inactive"
    if categorical:
        mode, count = Counter(finite).most_common(1)[0]
        return f"{mode} ({count / len(finite):.0%})"
    numbers = np.asarray(finite, dtype=float)
    q25, median, q75 = np.quantile(numbers, [0.25, 0.5, 0.75])
    return f"{median:.4g} [{q25:.4g} – {q75:.4g}]"


def _cluster_profiles(
    records: List[Dict[str, Any]],
    labels: Sequence[int],
    configspace: Any,
    parameters: Sequence[str],
) -> List[Dict[str, Any]]:
    profiles = []
    label_values = np.asarray(labels, dtype=int)
    for cluster_id in sorted(set(label_values.tolist())):
        indices = np.flatnonzero(label_values == cluster_id)
        cluster_records = [records[index] for index in indices]
        objectives = np.asarray([record["objective"] for record in cluster_records])
        parameter_rows = []
        for name in parameters:
            values = [record["configuration"].get(name) for record in cluster_records]
            active = [value for value in values if value is not None]
            hp = configspace[name]
            parameter_rows.append(
                {
                    "parameter": name,
                    "summary": _profile_value(
                        values,
                        isinstance(hp, CategoricalHyperparameter),
                    ),
                    "active": len(active) / len(values) if values else 0.0,
                }
            )
        profiles.append(
            {
                "cluster": int(cluster_id),
                "size": len(cluster_records),
                "objective_median": float(np.median(objectives)),
                "objective_min": float(np.min(objectives)),
                "objective_max": float(np.max(objectives)),
                "parameters": parameter_rows,
            }
        )
    return profiles


def _profile_parameter_order(
    records: List[Dict[str, Any]],
    labels: Sequence[int],
    configspace: Any,
    parameters: Sequence[str],
    importance: Mapping[str, float],
) -> Tuple[List[str], Dict[str, float]]:
    """Order parameters by robust separation between their cluster profiles."""
    label_values = np.asarray(labels, dtype=int)
    cluster_ids = sorted(set(label_values.tolist()))
    scores = {}
    for parameter in parameters:
        categorical = isinstance(configspace[parameter], CategoricalHyperparameter)
        summaries = []
        for cluster_id in cluster_ids:
            indices = np.flatnonzero(label_values == cluster_id)
            values = [
                records[index]["configuration"].get(parameter) for index in indices
            ]
            active = [value for value in values if value is not None]
            if not active:
                summaries.append(None)
            elif categorical:
                summaries.append(Counter(active).most_common(1)[0][0])
            else:
                q25, median, q75 = np.quantile(
                    np.asarray(active, dtype=float), [0.25, 0.5, 0.75]
                )
                summaries.append((float(median), float(q75 - q25)))

        pair_scores = []
        for first_index, first in enumerate(summaries[:-1]):
            for second in summaries[first_index + 1 :]:
                if first is None or second is None:
                    pair_scores.append(float(first is not second))
                elif categorical:
                    pair_scores.append(float(first != second))
                else:
                    median_gap = abs(first[0] - second[0])
                    mean_iqr = (first[1] + second[1]) / 2
                    denominator = median_gap + mean_iqr
                    pair_scores.append(0.0 if denominator == 0 else median_gap / denominator)
        scores[parameter] = float(np.mean(pair_scores)) if pair_scores else 0.0

    ordered = sorted(
        parameters,
        key=lambda name: (scores[name], float(importance.get(name, 0.0)), name),
    )
    return ordered, scores


def _distribution_payload(
    eligible: List[Dict[str, Any]],
    selected: List[Dict[str, Any]],
    labels: Sequence[int],
    parameters: Sequence[str],
) -> Dict[str, Any]:
    payload = {}
    for name in parameters:
        payload[name] = {
            "overall": [record["configuration"].get(name) for record in eligible],
            "near": [record["configuration"].get(name) for record in selected],
            "clusters": {
                str(cluster): [
                    record["configuration"].get(name)
                    for record, label in zip(selected, labels)
                    if label == cluster
                ]
                for cluster in sorted(set(labels))
            },
        }
    return payload


def _mean_cluster_distances(
    distances: np.ndarray, labels: Sequence[int]
) -> List[List[Optional[float]]]:
    """Average distinct trial pairs in each block, in sorted cluster order."""
    _, cluster_indices, sizes = np.unique(labels, return_inverse=True, return_counts=True)
    sums = np.zeros((len(sizes), len(sizes)))
    start = 0
    for index, cluster in enumerate(cluster_indices[:-1]):
        end = start + len(labels) - index - 1
        sums[cluster] += np.bincount(
            cluster_indices[index + 1 :], weights=distances[start:end], minlength=len(sizes)
        )
        start = end
    # Each condensed pair contributes to both cluster orders, including on the diagonal.
    counts = np.outer(sizes, sizes) - np.diag(sizes)
    return [
        [float(total / count) if count else None for total, count in zip(row, pair_counts)]
        for row, pair_counts in zip(sums + sums.T, counts)
    ]


def _regime_stability(labels_by_fraction: Mapping[int, Sequence[int]]) -> List[Dict[str, Any]]:
    """Match reclustered regimes by maximum overlap of the nested, best-first trial lists."""
    stages = []
    previous: List[int] = []
    next_id = 1
    for percent, labels in labels_by_fraction.items():
        cluster_ids = sorted(set(labels))
        previous_ids = sorted(set(previous))
        overlap = Counter(zip(previous, labels))
        regime_ids = {}
        if previous_ids:
            counts = np.asarray(
                [[overlap[old, new] for new in cluster_ids] for old in previous_ids]
            )
            rows, columns = linear_sum_assignment(counts, maximize=True)
            regime_ids = {
                cluster_ids[column]: previous_ids[row]
                for row, column in zip(rows, columns)
                if counts[row, column] > 0
            }
        for cluster in cluster_ids:
            if cluster not in regime_ids:
                regime_ids[cluster] = next_id
                next_id += 1
        current = [regime_ids[label] for label in labels]
        transitions = Counter(zip(previous, current))
        if stages:
            transitions.update((0, regime) for regime in current[len(previous) :])
        stages.append(
            {
                "percent": percent,
                "count": len(current),
                "regimes": sorted(Counter(current).items()),
                "transitions": [
                    (source, target, count) for (source, target), count in transitions.items()
                ],
            }
        )
        previous = current
    return stages


def build_near_optimal_analysis(
    run: AbstractRun,
    objective_id: int,
    criterion: str,
    criterion_value: float,
    distance_metric: str,
    cluster_count: Optional[int],
    parameter_names: Sequence[str],
) -> Dict[str, Any]:
    """Build the complete serializable analysis payload for one Optuna study."""
    objective = run.get_objective(objective_id)
    if objective is None:
        raise ValueError("The selected objective is not available.")
    trial_data = _objective_records(run, objective_id)
    all_records = trial_data["records"]
    all_matrix = trial_data["matrix"]
    if not all_records:
        raise ValueError("No successful finite trials are available for this objective.")

    records = all_records
    matrix = all_matrix
    objectives = [record["objective"] for record in records]
    trial_ids = [record["trial_id"] for record in records]

    selected_indices = select_near_optimal_indices(
        objectives, trial_ids, objective.optimize, criterion, criterion_value
    )
    selected_records = [records[index] for index in selected_indices]
    importance = _fanova_importances(run, objective_id)
    selected_parameters = [name for name in parameter_names if name in run.configspace]
    if not selected_parameters:
        selected_parameters = list(run.configspace.keys())
    weights: Optional[Mapping[str, float]] = None
    metric_used = distance_metric
    metric_warning = None
    if distance_metric == "importance_weighted":
        selected_weight = sum(
            float(importance["values"].get(name, 0.0)) for name in selected_parameters
        )
        if importance["values"] and selected_weight > 0:
            weights = importance["values"]
        else:
            metric_used = "normalized"
            metric_warning = (
                "Importance-weighted distance was unavailable; normalized distance was used. "
                + str(importance["error"] or "Selected parameters have zero total importance.")
            )

    weight_signature = tuple(
        sorted((name, round(float(value), 12)) for name, value in (weights or {}).items())
    )
    cache_key = (
        run.id,
        _run_version(run),
        tuple(trial_ids),
        metric_used,
        tuple(selected_parameters),
        weight_signature,
    )
    all_distances = cached_pairwise_configuration_distances(
        cache_key,
        matrix,
        run.configspace,
        selected_parameters,
        weights,
    )
    selected_distances = subset_condensed_distances(all_distances, len(records), selected_indices)
    diversity = diversity_summary(selected_distances)
    baseline = random_subset_baseline(
        all_distances,
        len(records),
        len(selected_indices),
        repeats=200,
        max_pairs=100_000,
        seed=0,
    )

    clusters = cluster_configurations(
        selected_distances,
        len(selected_indices),
        requested_clusters=cluster_count,
    )
    labels = clusters["labels"]
    labels_by_size = {len(selected_indices): labels} if criterion == "top_percent" else {}
    stability_labels = {}
    diversity_curve = []
    for percent in DIVERSITY_PERCENT_PRESETS:
        indices = select_near_optimal_indices(
            objectives, trial_ids, objective.optimize, "top_percent", percent
        )
        distances = subset_condensed_distances(all_distances, len(records), indices)
        curve_summary = diversity_summary(distances)
        diversity_curve.append({"percent": percent, "count": len(indices), **curve_summary})
        if percent in REGIME_STABILITY_FRACTIONS:
            count = len(indices)
            if count not in labels_by_size:
                labels_by_size[count] = cluster_configurations(
                    distances, count, requested_clusters=cluster_count
                )["labels"]
            stability_labels[percent] = labels_by_size[count]
        del distances  # Release the condensed array before allocating the next fraction.

    for record, label in zip(selected_records, labels):
        record["cluster"] = int(label)

    order = np.asarray(clusters["order"], dtype=int)
    if order.size > HEATMAP_LIMIT:
        positions = np.linspace(0, order.size - 1, HEATMAP_LIMIT, dtype=int)
        heatmap_indices = order[positions]
    else:
        heatmap_indices = order
    heatmap_matrix = subset_distance_matrix(
        selected_distances, len(selected_indices), heatmap_indices
    )
    heatmap_trials = [selected_records[index]["trial_id"] for index in heatmap_indices]
    heatmap_clusters = [int(labels[index]) for index in heatmap_indices]
    if len(heatmap_indices) > 1 and 1 < len(set(heatmap_clusters)) < len(heatmap_clusters):
        heatmap_silhouette = silhouette_samples(
            heatmap_matrix, heatmap_clusters, metric="precomputed"
        )
    else:
        heatmap_silhouette = np.zeros(len(heatmap_indices), dtype=float)
    heatmap_linkage: List[List[float]] = []
    if len(heatmap_indices) > 1:
        heatmap_condensed = subset_condensed_distances(
            selected_distances, len(selected_indices), heatmap_indices
        )
        heatmap_linkage = np.round(
            linkage(heatmap_condensed, method="average"), HEATMAP_DISPLAY_DECIMALS
        ).tolist()

    spreads = parameter_spreads(matrix, selected_indices, run.configspace, selected_parameters)
    profile_parameters, parameter_distinctness = _profile_parameter_order(
        selected_records,
        labels,
        run.configspace,
        selected_parameters,
        importance["values"],
    )
    profiles = _cluster_profiles(selected_records, labels, run.configspace, profile_parameters)
    distributions = _distribution_payload(records, selected_records, labels, selected_parameters)

    selected_objectives = np.asarray([record["objective"] for record in selected_records])
    best = min(objectives) if objective.optimize == "lower" else max(objectives)
    sampler = str(getattr(run, "meta", {}).get("optuna_sampler", "Unknown sampler"))
    if sampler == "TPESampler":
        sampler_note = (
            "TPESampler adaptively concentrates sampling. The observed near-optimal diversity "
            "therefore reflects both the objective landscape and the explored region."
        )
    elif sampler == "RandomSampler":
        sampler_note = (
            "RandomSampler provides broader direct coverage, but this analysis still describes "
            "only observed trials."
        )
    else:
        sampler_note = (
            f"Sampler: {sampler}. Results describe observed trials only and may reflect the "
            "optimizer's sampling strategy."
        )

    table_rows = []
    for record in selected_records:
        row = {
            "id": int(record["trial_id"]),
            "trial_id": int(record["trial_id"]),
            "objective": float(record["objective"]),
            "cluster": int(record["cluster"]),
        }
        row.update(
            {f"hp::{name}": record["configuration"].get(name) for name in selected_parameters}
        )
        table_rows.append(row)

    return {
        "run_id": run.id,
        "objective_name": objective.name,
        "optimize": objective.optimize,
        "criterion": criterion,
        "criterion_value": float(criterion_value),
        "criterion_label": _criterion_label(criterion, criterion_value),
        "distance_metric": metric_used,
        "metric_warning": metric_warning,
        "importance_error": importance["error"],
        "importance": importance["values"],
        "parameters": selected_parameters,
        "profile_parameters": profile_parameters,
        "sampler": sampler,
        "sampler_note": sampler_note,
        "summary": {
            "best": float(best),
            "eligible": len(records),
            "total_completed": len(all_records),
            "selected": len(selected_records),
            "median_objective": float(np.median(selected_objectives)),
            "objective_min": float(np.min(selected_objectives)),
            "objective_max": float(np.max(selected_objectives)),
            **diversity,
        },
        "baseline": baseline,
        "diversity_curve": diversity_curve,
        "regime_stability": _regime_stability(stability_labels),
        "spreads": spreads,
        "clusters": {
            "count": clusters["n_clusters"],
            "profiles": profiles,
            "parameter_distinctness": parameter_distinctness,
            "mean_distances": _mean_cluster_distances(selected_distances, labels),
        },
        "heatmap": {
            "matrix": np.round(heatmap_matrix, HEATMAP_DISPLAY_DECIMALS).tolist(),
            "trial_ids": heatmap_trials,
            "clusters": heatmap_clusters,
            "silhouette": np.round(heatmap_silhouette, HEATMAP_DISPLAY_DECIMALS).tolist(),
            "linkage": heatmap_linkage,
            "shown": len(heatmap_trials),
            "total": len(selected_records),
        },
        "distributions": distributions,
        "trials": table_rows,
    }


def _format_number(value: Optional[float]) -> str:
    return "N/A" if value is None else f"{value:.4g}"


def _summary_card(label: str, value: str, detail: Optional[str] = None) -> Component:
    children: List[Component] = [html.Div(label, className="near-optimal-stat__label")]
    children.append(html.Div(value, className="near-optimal-stat__value"))
    if detail:
        children.append(html.Div(detail, className="near-optimal-stat__detail"))
    return html.Div(children, className="near-optimal-stat")


def diversity_figure(data: Dict[str, Any]) -> go.Figure:
    """Build the right-facing tolerance-versus-diversity needle plot."""
    curve = data["diversity_curve"]
    labels = [f"Top {row['percent']:g}%" for row in curve]
    median = [row["median"] for row in curve]
    q25 = [row["q25"] for row in curve]
    q75 = [row["q75"] for row in curve]
    custom = [[row["count"], row["q25"], row["q75"]] for row in curve]
    stem_x = [value for median_value in median for value in (0, median_value, None)]
    stem_y = [value for label in labels for value in (label, label, None)]
    iqr_x = [value for low, high in zip(q25, q75) for value in (low, high, None)]
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=stem_x,
            y=stem_y,
            mode="lines",
            line={"color": "#9AA4B6", "width": 2},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scatter(
            x=iqr_x,
            y=stem_y,
            mode="lines",
            line={"color": "rgba(65, 105, 255, 0.3)", "width": 8},
            hoverinfo="skip",
            name="Interquartile range (IQR)",
            legendrank=2,
        )
    )
    figure.add_trace(
        go.Scatter(
            x=median,
            y=labels,
            customdata=custom,
            text=labels,
            mode="markers",
            name="Median pairwise distance",
            legendrank=1,
            marker={"color": "#4169FF", "size": 10},
            hovertemplate=(
                "%{text}<br>Trials: %{customdata[0]}<br>Median: %{x:.4g}"
                "<br>IQR: %{customdata[1]:.4g} – %{customdata[2]:.4g}<extra></extra>"
            ),
        )
    )
    style_analysis_panel(
        figure,
        height=DIVERSITY_GRAPH_HEIGHT,
        bottom=112,
        top=16,
        left=60,
        right=18,
        show_legend=True,
    )
    figure.update_xaxes(
        title_text="Median pairwise distance",
        range=[0, 1.05],
        dtick=0.2,
        tickformat=".1f",
        showline=True,
        linecolor="#9AA4B6",
        tickfont_size=11,
    )
    figure.update_yaxes(
        title_text="Performance tolerance (Top X% of trials)",
        categoryorder="array",
        categoryarray=labels[::-1],
        showgrid=False,
        showline=True,
        linecolor="#9AA4B6",
        tickfont_size=11,
    )
    figure.update_layout(
        font_color="#303A64",
        legend={
            "x": 0.5,
            "xanchor": "center",
            "y": -0.30,
            "yanchor": "top",
            "font": {"size": 10},
            "traceorder": "normal",
        },
    )
    return figure


def _cluster_color(cluster: int) -> str:
    """Use the same cluster color in the matrix strips and legend."""
    palette = CLUSTER_COLORS + tuple(px.colors.qualitative.Alphabet)
    return palette[(cluster - 1) % len(palette)]


def heatmap_figures(
    data: Dict[str, Any], ordering: str = "hierarchical"
) -> Tuple[go.Figure, go.Figure]:
    """Build separate distance and silhouette plots with the same trial order."""
    heatmap = data["heatmap"]
    matrix = np.asarray(heatmap["matrix"], dtype=float)
    trial_ids = heatmap["trial_ids"]
    clusters = heatmap["clusters"]
    silhouettes = heatmap.get("silhouette")
    if silhouettes is None:
        # Earlier cached analyses predate the silhouette strip. Recover it from the stored
        # distances and cluster assignments instead of failing to render the entire analysis.
        if len(trial_ids) > 1 and 1 < len(set(clusters)) < len(trial_ids):
            silhouettes = silhouette_samples(matrix, clusters, metric="precomputed").tolist()
        else:
            silhouettes = [0.0] * len(trial_ids)
    figure = go.Figure()
    silhouette_figure = go.Figure()
    for panel, left, right in ((figure, 16, 0), (silhouette_figure, 0, 16)):
        style_analysis_panel(
            panel, height=PRIMARY_GRAPH_HEIGHT, bottom=48, top=4, left=left, right=right
        )
        panel.update_layout(font_color="#303A64")
    if matrix.size == 0:
        figure.add_annotation(text="No pairwise distances available.", showarrow=False)
        silhouette_figure.update_xaxes(visible=False)
        silhouette_figure.update_yaxes(visible=False)
        return figure, silhouette_figure

    order = list(range(len(trial_ids)))
    dendro = None
    if ordering == "trial":
        order.sort(key=lambda index: trial_ids[index])
    elif ordering == "cluster":
        order.sort(key=lambda index: (clusters[index], trial_ids[index]))
    elif heatmap["linkage"]:
        dendro = dendrogram(np.asarray(heatmap["linkage"]), no_plot=True)
        order = list(map(int, dendro["leaves"]))
    matrix = matrix[np.ix_(order, order)]
    trial_ids = [trial_ids[index] for index in order]
    clusters = [clusters[index] for index in order]
    silhouettes = [silhouettes[index] for index in order]
    positions = [5 + 10 * index for index in range(len(trial_ids))]
    if dendro is not None:
        dendrogram_x: List[Optional[float]] = []
        dendrogram_y: List[Optional[float]] = []
        for x, y in zip(dendro["icoord"], dendro["dcoord"]):
            dendrogram_x.extend([*x, None])
            dendrogram_y.extend([*y, None])
        figure.add_trace(
            go.Scatter(
                x=dendrogram_x,
                y=dendrogram_y,
                mode="lines",
                line={"color": "#777D8F", "width": 1},
                xaxis="x",
                yaxis="y2",
                connectgaps=False,
                hoverinfo="skip",
                showlegend=False,
            ),
        )
        figure.add_trace(
            go.Scatter(
                x=dendrogram_y,
                y=dendrogram_x,
                mode="lines",
                line={"color": "#777D8F", "width": 1},
                xaxis="x2",
                yaxis="y",
                connectgaps=False,
                hoverinfo="skip",
                showlegend=False,
            ),
        )
    customdata = [
        [
            [trial_ids[row], trial_ids[column]]
            for column in range(len(trial_ids))
        ]
        for row in range(len(trial_ids))
    ]
    figure.add_trace(
        go.Heatmap(
            z=matrix,
            x=positions,
            y=positions,
            customdata=customdata,
            zmin=0,
            zmax=1,
            colorscale=DISTANCE_COLORSCALE,
            showscale=False,
            xgap=0.4,
            ygap=0.4,
            hovertemplate=(
                "Trial %{customdata[0]} ↔ %{customdata[1]}"
                "<br>Distance: %{z:.4g}<extra></extra>"
            ),
        ),
    )
    cluster_ids = sorted(set(clusters))
    color_indices = {cluster: index for index, cluster in enumerate(cluster_ids)}
    colorscale = [
        (bound, _cluster_color(cluster))
        for index, cluster in enumerate(cluster_ids)
        for bound in (index / len(cluster_ids), (index + 1) / len(cluster_ids))
    ]
    strip_values = [color_indices[cluster] for cluster in clusters]
    strip_custom = [[cluster, trial] for cluster, trial in zip(clusters, trial_ids)]
    for vertical in (False, True):
        figure.add_trace(
            go.Heatmap(
                z=[[value] for value in strip_values] if vertical else [strip_values],
                x=[0] if vertical else positions,
                y=positions if vertical else [0],
                xaxis="x3" if vertical else "x",
                yaxis="y" if vertical else "y3",
                customdata=[[value] for value in strip_custom] if vertical else [strip_custom],
                zmin=-0.5,
                zmax=len(cluster_ids) - 0.5,
                colorscale=colorscale,
                showscale=False,
                xgap=1,
                ygap=1,
                hovertemplate="Trial %{customdata[1]}<br>Cluster %{customdata[0]}<extra></extra>",
            )
        )
    # Continue each silhouette band to the facing edge of the heatmap tile.
    matrix_right = 0.975
    row_start = 0
    for cluster, rows in groupby(clusters):
        row_end = row_start + sum(1 for _ in rows)
        top, bottom = 10 * row_start + 0.5, 10 * row_end - 0.5
        radius = min(len(trial_ids) / 5, (bottom - top) / 2)
        band_style = {
            "xref": "paper",
            "yref": "y",
            "fillcolor": _cluster_color(cluster),
            "opacity": 0.11,
            "line_width": 0,
            "layer": "below",
        }
        figure.add_shape(
            type="rect", x0=matrix_right, x1=1, y0=top, y1=bottom, **band_style
        )
        silhouette_figure.add_shape(
            type="path",
            path=(
                f"M 0,{top} H 0.975 Q 1,{top} 1,{top + radius} "
                f"V {bottom - radius} Q 1,{bottom} 0.975,{bottom} H 0 Z"
            ),
            **band_style,
        )
        row_start = row_end

    silhouette_figure.add_trace(
        go.Bar(
            x=silhouettes,
            y=positions,
            width=7,
            orientation="h",
            marker={"color": [_cluster_color(cluster) for cluster in clusters]},
            customdata=[[trial, cluster] for trial, cluster in zip(trial_ids, clusters)],
            hovertemplate=(
                "Trial %{customdata[0]}<br>Cluster %{customdata[1]}"
                "<br>Silhouette: %{x:.4g}<extra></extra>"
            ),
            showlegend=False,
        )
    )
    tick_step = max(1, int(np.ceil(len(trial_ids) / 24)))
    tick_indices = list(range(0, len(trial_ids), tick_step))
    ticks = {
        "tickmode": "array",
        "tickvals": [positions[index] for index in tick_indices],
        "ticktext": [f"trial_{trial_ids[index]:03d}" for index in tick_indices],
        "tickfont": {"size": 9},
        "showgrid": False,
        "zeroline": False,
        "showline": False,
        "ticks": "",
        "fixedrange": True,
    }
    extent = 10 * len(trial_ids)
    row_axis = {
        "domain": [0, 0.81],
        "range": [extent, 0],
        "visible": False,
        "fixedrange": True,
    }
    figure.update_layout(
        xaxis={
            **ticks,
            "domain": [0.10, matrix_right],
            "range": [0, extent],
            "anchor": "y",
            "tickangle": -55,
        },
        yaxis=row_axis,
        yaxis2={
            "domain": [0.855, 1],
            "anchor": "x",
            "visible": False,
            "rangemode": "tozero",
            "fixedrange": True,
        },
        xaxis2={
            "domain": [0, 0.071],
            "anchor": "y",
            "visible": False,
            "autorange": "reversed",
            "fixedrange": True,
        },
        xaxis3={
            "domain": [0.078, 0.094],
            "anchor": "y",
            "visible": False,
            "range": [-0.5, 0.5],
            "fixedrange": True,
        },
        yaxis3={
            "domain": [0.821, 0.85],
            "anchor": "x",
            "visible": False,
            "range": [-0.5, 0.5],
            "fixedrange": True,
        },
    )
    silhouette_figure.update_layout(
        yaxis=row_axis,
        xaxis={
            "anchor": "y",
            "domain": [0.07, 1],
            "range": [-1, 1],
            "tickmode": "array",
            "tickvals": [-1, 0, 1],
            "ticktext": ["−1", "0", "+1"],
            "tickfont": {"size": 9},
            "title": {"text": "Silhouette coefficient", "font": {"size": 10}, "standoff": 4},
            "showgrid": False,
            "showline": True,
            "linecolor": "#b9c9f0",
            "ticks": "outside",
            "ticklen": 3,
            "tickcolor": "#b9c9f0",
            "zeroline": True,
            "zerolinecolor": "#cbd5e1",
            "zerolinewidth": 1,
            "fixedrange": True,
        },
    )
    return figure, silhouette_figure


def importance_figure(data: Dict[str, Any], selected_parameter: Optional[str] = None) -> go.Figure:
    """Plot global parameter importance against near-optimal search-space coverage."""
    spread_by_name = {row["parameter"]: row for row in data["spreads"]}
    names = [
        name
        for name in data["parameters"]
        if name in data["importance"]
        and spread_by_name.get(name, {}).get("near_optimal_coverage") is not None
    ]
    figure = go.Figure()
    if names:
        coverages = [float(spread_by_name[name]["near_optimal_coverage"]) for name in names]
        importances = [float(data["importance"][name]) for name in names]
        positive_importances = [value for value in importances if value > 0]
        importance_floor = min(positive_importances) / 3 if positive_importances else 1e-4
        plot_importances = [max(value, importance_floor) for value in importances]
        importance_threshold = max(float(np.median(importances)), importance_floor)
        coverage_threshold = 0.5

        color_sequence = px.colors.qualitative.Plotly + px.colors.qualitative.Alphabet
        colors_by_parameter = {
            name: color_sequence[index % len(color_sequence)]
            for index, name in enumerate(data["parameters"])
        }
        hover_data = []
        for name in names:
            row = spread_by_name[name]
            hover_data.append(
                [
                    name,
                    float(data["importance"][name]),
                    row.get("near_optimal_spread"),
                    row.get("overall_spread"),
                    row.get("relative_spread"),
                    row.get("near_optimal_active"),
                    row.get("kind", "unknown"),
                    row.get("near_optimal_coverage"),
                ]
            )
        figure.add_trace(
            go.Scatter(
                x=coverages,
                y=plot_importances,
                text=[name if name == selected_parameter else "" for name in names],
                customdata=hover_data,
                mode="markers+text" if selected_parameter in names else "markers",
                textposition=[
                    "top left" if coverage >= 0.5 else "top right" for coverage in coverages
                ],
                textfont={"size": 11, "color": "#334155"},
                marker={
                    "size": [14 if name == selected_parameter else 12 for name in names],
                    "color": [colors_by_parameter[name] for name in names],
                    "line": {"color": "white", "width": 0.8},
                },
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br><br>"
                    "Hyperparameter importance: %{customdata[1]:.4g}<br>"
                    "Near-optimal coverage: %{customdata[7]:.2f}<br>"
                    "Near-optimal spread: %{customdata[2]:.2f}<br>"
                    "Overall spread: %{customdata[3]:.2f}<br>"
                    "Relative spread: %{customdata[4]:.2f}<br>"
                    "Active: %{customdata[5]:.1%}<br>"
                    "Parameter type: %{customdata[6]}<extra></extra>"
                ),
            )
        )
        log_importances = [np.log10(value) for value in plot_importances]
        log_importance_center = np.log10(importance_threshold)
        log_importance_radius = (
            max(
                0.35,
                max(abs(value - log_importance_center) for value in log_importances),
            )
            * 1.35
        )
        figure.update_xaxes(
            title={"text": "Search-space coverage", "standoff": 8},
            type="linear",
            range=[-0.03, 1.03],
            tickmode="array",
            tickvals=[0, 0.25, 0.5, 0.75, 1],
            ticktext=["0%", "25%", "50%", "75%", "100%"],
            showgrid=True,
            gridcolor="#E2E8F0",
        )
        figure.update_yaxes(
            title={"text": "Hyperparameter importance", "standoff": 8},
            type="log",
            dtick=1,
            range=[
                log_importance_center - log_importance_radius,
                log_importance_center + log_importance_radius,
            ],
            showgrid=True,
            gridcolor="#E2E8F0",
        )
        style_analysis_panel(
            figure,
            height=_constraints_panel_height(data),
            bottom=54,
            top=44,
            left=58,
            right=16,
        )
        figure.add_vline(
            x=coverage_threshold, line_dash="dash", line_color="#64748B", line_width=1.5
        )
        figure.add_hline(
            y=importance_threshold, line_dash="dash", line_color="#64748B", line_width=1.5
        )
        quadrant_labels = [
            (
                0.015,
                0.985,
                "left",
                "top",
                "Higher than median importance<br>Lower coverage (< 50%)<br>(critical setting)",
            ),
            (
                0.985,
                0.985,
                "right",
                "top",
                "Higher than median importance<br>Higher coverage (≥ 50%)"
                "<br>(alternative regimes?)",
            ),
            (
                0.015,
                0.015,
                "left",
                "bottom",
                "Lower than median importance<br>Lower coverage (< 50%)",
            ),
            (
                0.985,
                0.015,
                "right",
                "bottom",
                "Lower than median importance<br>Higher coverage (≥ 50%)<br>(flexible)",
            ),
        ]
        for x, y, xanchor, yanchor, label in quadrant_labels:
            figure.add_annotation(
                x=x,
                y=y,
                xref="paper",
                yref="paper",
                xanchor=xanchor,
                yanchor=yanchor,
                align=xanchor,
                text=label,
                showarrow=False,
                font={"size": 9, "color": "#475569"},
            )
    else:
        figure.add_annotation(
            text="Global fANOVA importance is unavailable for this study.",
            showarrow=False,
            x=0.5,
            y=0.5,
        )
        figure.update_xaxes(title_text="Search-space coverage", range=[0.0, 1.0])
        figure.update_yaxes(title_text="Hyperparameter importance")
        style_analysis_panel(figure, height=_constraints_panel_height(data), bottom=65)
    return figure


def distribution_figure(data: Dict[str, Any], parameter: str, cluster: int) -> go.Figure:
    """Compare one parameter over all, near-optimal, and active-cluster trials."""
    payload = data["distributions"].get(parameter, {})
    overall = [value for value in payload.get("overall", []) if value is not None]
    near = [value for value in payload.get("near", []) if value is not None]
    cluster_values = [
        value for value in payload.get("clusters", {}).get(str(cluster), []) if value is not None
    ]
    figure = go.Figure()
    spread = next(
        (row for row in data["spreads"] if row["parameter"] == parameter),
        {},
    )
    categorical = spread.get("kind") in ("categorical", "ordinal", "constant")
    traces = [
        ("All observed", overall, "#CBD5E1"),
        ("Near-optimal", near, "#60A5FA"),
        (f"Cluster {cluster}", cluster_values, "#2563EB"),
    ]
    for name, values, color in traces:
        if categorical:
            counts = Counter(values)
            figure.add_trace(
                go.Bar(name=name, x=list(counts), y=list(counts.values()), marker_color=color)
            )
        else:
            figure.add_trace(
                go.Histogram(
                    name=name, x=values, histnorm="probability", opacity=0.55, marker_color=color
                )
            )
    figure.update_layout(barmode="overlay" if not categorical else "group")
    figure.update_xaxes(title_text=parameter)
    figure.update_yaxes(title_text="Share" if not categorical else "Trials")
    style_analysis_panel(figure, height=280, bottom=55, show_legend=True)
    return figure


def _cluster_coordinate_axes(
    data: Dict[str, Any],
    values_by_axis: Mapping[str, Mapping[str, Sequence[Any]]],
    scale: str,
) -> Dict[str, Dict[str, Any]]:
    """Build independent normalized axes for the cluster profile plot."""
    kind_by_axis = {f"hp::{row['parameter']}": row["kind"] for row in data["spreads"]}
    full_ranges = data.get("axis_ranges", {}) if scale == "full" else {}
    axes = {}
    for axis, clusters in values_by_axis.items():
        values = [value for cluster in clusters.values() for value in cluster]
        active = [value for value in values if value is not None]
        is_parameter = axis.startswith("hp::")
        axis_range = full_ranges.get(axis, {})
        missing = "inactive" if is_parameter else "unavailable"
        choices = axis_range.get("choices")
        categorical = choices is not None or kind_by_axis.get(axis) == "categorical"
        if not categorical:
            try:
                [float(value) for value in active]
            except (TypeError, ValueError):
                categorical = True

        if categorical:
            categories = list(choices) if choices is not None else list(dict.fromkeys(active))
            if len(active) < len(values) and None not in categories:
                categories.append(None)
            denominator = max(1, len(categories) - 1)
            encoding = {value: index / denominator for index, value in enumerate(categories)}
            axes[axis] = {
                "categorical": True,
                "encoding": encoding,
                "missing": missing,
                "ticks": [
                    (position, missing if value is None else str(value))
                    for value, position in encoding.items()
                ],
            }
        else:
            if "bounds" in axis_range:
                minimum, maximum = axis_range["bounds"]
            else:
                numbers = np.asarray(active, dtype=float)
                minimum = float(np.min(numbers)) if numbers.size else 0.0
                maximum = float(np.max(numbers)) if numbers.size else 1.0
            if not active and not is_parameter and "bounds" not in axis_range:
                ticks = []
            elif minimum == maximum:
                ticks = [(0.5, _format_number(minimum))]
            else:
                raw_ticks = np.linspace(minimum, maximum, 5)
                ticks = [
                    (
                        float((value - minimum) / (maximum - minimum)),
                        _format_number(float(value)),
                    )
                    for value in raw_ticks
                ]
            if not ticks or len(active) < len(values):
                ticks.insert(0, (-0.1, missing))
            axes[axis] = {
                "categorical": False,
                "minimum": minimum,
                "maximum": maximum,
                "missing": missing,
                "ticks": ticks,
            }
    return axes


def _encode_cluster_coordinate(axis: Dict[str, Any], value: Any) -> float:
    """Map one raw value onto its parameter's normalized visual axis."""
    if axis["categorical"]:
        return float(axis["encoding"].get(value, -0.1))
    if value is None:
        return -0.1
    minimum = axis["minimum"]
    maximum = axis["maximum"]
    if minimum == maximum:
        return 0.5
    return float((float(value) - minimum) / (maximum - minimum))


def _cluster_fill_color(color: str, opacity: float) -> str:
    """Convert a hexadecimal cluster color to an rgba fill color."""
    return (
        f"rgba({int(color[1:3], 16)}, {int(color[3:5], 16)}, "
        f"{int(color[5:7], 16)}, {opacity})"
    )


def _regime_stability_figure(data: Dict[str, Any]) -> go.Figure:
    """Show actual trial overlap and additions between successive elite fractions."""
    stages = data.get("regime_stability", [])
    figure = go.Figure()
    style_analysis_panel(figure, height=REGIME_STABILITY_HEIGHT, top=50, bottom=8, left=12, right=12)
    if not stages:
        figure.update_xaxes(visible=False)
        figure.update_yaxes(visible=False)
        figure.add_annotation(text="No regime stability data available.", showarrow=False)
        return figure

    node_indices = {}
    node_text = []
    node_colors = []
    transparent = "rgba(0,0,0,0)"
    newcomer_link = "rgba(168, 178, 193, 0)"
    sources, targets, values, link_colors = [], [], [], []
    previous_percent = stages[0]["percent"]
    for index, stage in enumerate(stages):
        percent = stage["percent"]
        # Invisible incoming links keep each regime bar sized to its full trial count.
        if any(source == 0 for source, _, _ in stage["transitions"]):
            node_indices[previous_percent, 0] = len(node_text)
            node_text.append("")
            node_colors.append(transparent)
        for regime, count in stage["regimes"]:
            node_indices[percent, regime] = len(node_text)
            node_text.append(f"Top {percent}% · Regime {regime}<br>{count} trials")
            node_colors.append(_cluster_color(regime))
        for source, target, count in stage["transitions"]:
            sources.append(node_indices[previous_percent, source])
            targets.append(node_indices[percent, target])
            values.append(count)
            link_colors.append(
                _cluster_fill_color(_cluster_color(source), 0.24) if source else newcomer_link
            )
        figure.add_annotation(
            x=0.1 + 0.8 * index / (len(stages) - 1),
            y=1,
            xref="paper",
            yref="paper",
            text=f"<b>Top {percent}%</b><br>{stage['count']} trials",
            xanchor="center",
            yanchor="bottom",
            yshift=10,
            showarrow=False,
            align="center",
            font={"size": 13, "color": "#283452"},
        )
        previous_percent = percent

    figure.add_trace(
        go.Sankey(
            domain={"x": [0.1, 0.9]},
            arrangement="fixed",
            node={
                "align": "right",
                "pad": 8,
                "thickness": 20,
                "label": [""] * len(node_text),
                "customdata": node_text,
                "color": node_colors,
                "line": {"width": [0 if color == transparent else 0.5 for color in node_colors]},
                "hovertemplate": "%{customdata}<extra></extra>",
            },
            link={
                "source": sources,
                "target": targets,
                "value": values,
                "color": link_colors,
                "hovertemplate": "%{value} trials<extra></extra>",
            },
        )
    )
    return figure


def _cluster_parameter_label(parameter: str) -> str:
    """Format underscored axis labels and wrap long labels at a word boundary."""
    if "_" not in parameter:
        return parameter
    label = " ".join(parameter.replace("_", " ").split())
    if not label:
        return parameter
    label = label[:1].upper() + label[1:]
    if len(label) <= 14 or " " not in label:
        return label
    midpoint = len(label) / 2
    split = min(
        (index for index, char in enumerate(label) if char == " "),
        key=lambda index: abs(index - midpoint),
    )
    return f"{label[:split]}<br>{label[split + 1:]}"


def cluster_coordinates_figure(
    data: Dict[str, Any], mode: str = "summary", metrics: Sequence[str] = (), scale: str = "elite"
) -> go.Figure:
    """Compare cluster trials or cluster medians and interquartile ranges."""
    cluster_ids = [profile["cluster"] for profile in data["clusters"]["profiles"]]
    distributions = data["distributions"]
    axis_labels = {f"hp::{name}": name for name in data["profile_parameters"]}
    first_metric_index = len(axis_labels)
    values_by_axis = {
        axis: distributions[parameter]["clusters"] for axis, parameter in axis_labels.items()
    }
    for metric, label in (
        ("duration", "Trial duration (s)"),
        ("objective", objective_display_name(data["objective_name"])),
    ):
        if metric in metrics:
            axis_labels[metric] = label
            metric_values: Dict[str, List[Any]] = {str(cluster): [] for cluster in cluster_ids}
            for row in data["trials"]:
                metric_values[str(row["cluster"])].append(row.get(metric))
            values_by_axis[metric] = metric_values
    axes = _cluster_coordinate_axes(data, values_by_axis, scale)
    x_values = list(range(len(axes)))
    figure = go.Figure()

    if mode == "trials":
        for cluster in cluster_ids:
            cluster_values = {
                axis: values.get(str(cluster), []) for axis, values in values_by_axis.items()
            }
            trial_count = max((len(values) for values in cluster_values.values()), default=0)
            trace_x: List[Optional[int]] = []
            trace_y: List[Optional[float]] = []
            hover_values: List[Optional[List[str]]] = []
            for trial_index in range(trial_count):
                for x, axis_key in zip(x_values, axes):
                    axis = axes[axis_key]
                    values = cluster_values[axis_key]
                    value = values[trial_index] if trial_index < len(values) else None
                    trace_x.append(x)
                    trace_y.append(_encode_cluster_coordinate(axis, value))
                    hover_values.append(
                        [
                            axis_labels[axis_key],
                            (
                                axis["missing"]
                                if value is None
                                else str(value)
                                if axis["categorical"]
                                else _format_number(float(value))
                            ),
                        ]
                    )
                trace_x.append(None)
                trace_y.append(None)
                hover_values.append(None)
            figure.add_trace(
                go.Scatter(
                    x=trace_x,
                    y=trace_y,
                    customdata=hover_values,
                    mode="lines",
                    name=f"Cluster {cluster}",
                    line={"color": _cluster_color(cluster), "width": 1},
                    opacity=0.28,
                    hovertemplate=(
                        "%{customdata[0]}<br>Value: %{customdata[1]}"
                        f"<extra>Cluster {cluster}</extra>"
                    ),
                )
            )
    else:
        for cluster in cluster_ids:
            lower_values = []
            median_values = []
            upper_values = []
            hover_values = []
            for axis_key, axis in axes.items():
                values = values_by_axis[axis_key].get(str(cluster), [])
                active = [value for value in values if value is not None]
                if axis["categorical"]:
                    center = Counter(active).most_common(1)[0][0] if active else None
                    lower = upper = center
                elif active:
                    lower, center, upper = np.quantile(
                        np.asarray(active, dtype=float), [0.25, 0.5, 0.75]
                    )
                else:
                    lower = center = upper = None
                lower_values.append(_encode_cluster_coordinate(axis, lower))
                median_values.append(_encode_cluster_coordinate(axis, center))
                upper_values.append(_encode_cluster_coordinate(axis, upper))
                if axis["categorical"]:
                    summary = axis["missing"] if center is None else str(center)
                else:
                    summary = (
                        axis["missing"]
                        if center is None
                        else f"{_format_number(center)} "
                        f"[{_format_number(lower)} – {_format_number(upper)}]"
                    )
                hover_values.append([axis_labels[axis_key], summary])

            color = _cluster_color(cluster)
            figure.add_trace(
                go.Scatter(
                    x=x_values + x_values[::-1],
                    y=upper_values + lower_values[::-1],
                    mode="lines",
                    line={"color": "rgba(0, 0, 0, 0)", "width": 0},
                    fill="toself",
                    fillcolor=_cluster_fill_color(color, 0.13),
                    hoverinfo="skip",
                    showlegend=False,
                    legendgroup=str(cluster),
                )
            )
            figure.add_trace(
                go.Scatter(
                    x=x_values,
                    y=median_values,
                    customdata=hover_values,
                    mode="lines+markers",
                    name=f"Cluster {cluster}",
                    legendgroup=str(cluster),
                    line={"color": color, "width": 3},
                    marker={
                        "color": color,
                        "size": 7,
                        "line": {"color": "white", "width": 1},
                    },
                    hovertemplate=(
                        "%{customdata[0]}<br>Median / IQR: %{customdata[1]}"
                        f"<extra>Cluster {cluster}</extra>"
                    ),
                )
            )

    x_min, x_max = -0.08, max(0, len(axes) - 1) + 0.08
    shapes = []
    if first_metric_index < len(axes):
        x_min = -0.5 if first_metric_index == 0 else x_min
        x_max = len(axes) - 0.5
        shapes.append(
            {
                "type": "rect",
                "xref": "paper",
                "yref": "paper",
                "x0": (first_metric_index - 0.5 - x_min) / (x_max - x_min),
                "x1": 1,
                "y0": 0.035,
                "y1": 1.19,
                "fillcolor": "#f1f3f6",
                "line": {"width": 0},
                "layer": "below",
            }
        )
    annotations = []
    for x, axis in zip(x_values, axes.values()):
        ticks = axis["ticks"]
        shapes.append(
            {
                "type": "line",
                "x0": x,
                "x1": x,
                "y0": min(position for position, _label in ticks),
                "y1": max(position for position, _label in ticks),
                "line": {"color": "#cbd5e1", "width": 1},
                "layer": "below",
            }
        )
        for position, label in ticks:
            annotations.append(
                {
                    "x": x,
                    "y": position,
                    "text": label,
                    "showarrow": False,
                    "xshift": -8,
                    "xanchor": "right",
                    "font": {"size": 10, "color": "#64748b"},
                }
            )

    figure.update_layout(
        shapes=shapes,
        annotations=annotations,
        height=390,
        margin={"t": 70, "b": 65, "l": 70, "r": 30},
        font={"size": config.FIGURE_FONT_SIZE},
        hovermode="closest",
        legend={
            "orientation": "h",
            "x": 0.5,
            "xanchor": "center",
            "y": -0.12,
            "yanchor": "top",
        },
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    figure.update_xaxes(
        range=[x_min, x_max],
        tickmode="array",
        tickvals=x_values,
        ticktext=[_cluster_parameter_label(label) for label in axis_labels.values()],
        tickfont={"size": 14},
        side="top",
        ticks="",
        showgrid=False,
        showline=False,
        zeroline=False,
        fixedrange=True,
    )
    figure.update_yaxes(range=[-0.15, 1.05], visible=False, fixedrange=True)
    return figure


def _constraints_panel_height(data: Dict[str, Any]) -> int:
    """Keep the constraints summary and importance plot at comparable heights."""
    visible_rows = min(len(data["spreads"]), 15)
    return max(380, 96 + visible_rows * 41)


def _constraint_interval(row: Dict[str, Any]) -> Component:
    """Render the selected trials' min/max interval in normalized search-space coordinates."""
    lower = row.get("near_optimal_min")
    median = row.get("near_optimal_median")
    upper = row.get("near_optimal_max")
    if lower is None or median is None or upper is None:
        return html.Div("N/A", className="near-optimal-interval near-optimal-interval--empty")

    lower = min(1.0, max(0.0, float(lower)))
    median = min(1.0, max(0.0, float(median)))
    upper = min(1.0, max(0.0, float(upper)))
    range_class = "near-optimal-interval__range"
    if abs(upper - lower) < 1e-12:
        range_class += " near-optimal-interval__range--point"
    return html.Div(
        [
            html.Div(
                [
                    html.Div(className=range_class),
                    html.Div(className="near-optimal-interval__median"),
                ],
                className="near-optimal-interval__track",
                style={
                    "--interval-start": f"{lower * 100.0:.2f}%",
                    "--interval-width": f"{(upper - lower) * 100.0:.2f}%",
                    "--interval-median": f"{median * 100.0:.2f}%",
                },
            ),
            html.Div(
                [html.Span(f"{lower:.2f}"), html.Span(f"{upper:.2f}")],
                className="near-optimal-interval__labels",
            ),
        ],
        className="near-optimal-interval",
    )


def _constraints_table(data: Dict[str, Any]) -> Component:
    """Render selected-trial intervals within each parameter's normalized search space."""
    spreads = data["spreads"]
    header_cells = [
        html.Div("Parameter", className="near-optimal-constraints__heading"),
        html.Div(
            [
                html.Span("Near-optimal region (min – max)"),
                html.Div(
                    [html.Span("0"), html.Span("1")],
                    className="near-optimal-constraints__axis",
                ),
            ],
            className="near-optimal-constraints__heading",
        ),
        html.Div("Coverage", className="near-optimal-constraints__heading text-end"),
    ]

    rows = []
    for row in spreads:
        lower = row.get("near_optimal_min")
        median = row.get("near_optimal_median")
        upper = row.get("near_optimal_max")
        coverage = row.get("near_optimal_coverage")
        tooltip = (
            f"{row['parameter']}\n"
            f"Minimum: {_format_number(lower)}\n"
            f"Median: {_format_number(median)}\n"
            f"Maximum: {_format_number(upper)}\n"
            f"Coverage: {_format_number(coverage)}\n"
            f"Selected trials: {data['summary']['selected']}\n"
            f"Parameter type: {row.get('kind', 'unknown')}"
        )
        cells = [
            html.Span(row["parameter"], className="near-optimal-constraints__parameter"),
            _constraint_interval(row),
            html.Span(
                "N/A" if coverage is None else f"{float(coverage):.2f}",
                className="near-optimal-constraints__coverage",
            ),
        ]
        rows.append(
            html.Button(
                cells,
                id={"type": "near-optimal-constraint-row", "parameter": row["parameter"]},
                n_clicks=0,
                type="button",
                title=tooltip,
                className="near-optimal-constraints__row",
            )
        )

    scroll_modifier = " near-optimal-constraints__body--scrollable" if len(rows) > 15 else ""
    return html.Div(
        [
            html.Div(
                header_cells,
                className="near-optimal-constraints__header",
            ),
            html.Div(rows, className=f"near-optimal-constraints__body{scroll_modifier}"),
        ],
        id=CONSTRAINTS_ID,
        className="near-optimal-constraints",
    )


def _trial_table(data: Dict[str, Any]) -> Component:
    columns = [
        {"name": "Trial", "id": "trial_id", "type": "numeric"},
        {
            "name": objective_display_name(data["objective_name"]),
            "id": "objective",
            "type": "numeric",
        },
        {"name": "Cluster", "id": "cluster", "type": "numeric"},
    ]
    columns.extend({"name": name, "id": f"hp::{name}"} for name in data["parameters"])
    return dash_table.DataTable(
        id=TRIAL_TABLE_ID,
        data=data["trials"],
        columns=columns,
        page_action="native",
        page_size=10,
        sort_action="native",
        sort_mode="multi",
        style_table={"overflowX": "auto"},
        style_header={"fontWeight": "600", "backgroundColor": "#F8FAFC"},
        style_cell={
            "padding": "0.4rem",
            "fontSize": 12,
            "minWidth": "85px",
            "maxWidth": "190px",
            "overflow": "hidden",
            "textOverflow": "ellipsis",
        },
    )


def _cluster_detail(data: Dict[str, Any]) -> Component:
    """Compare all cluster profiles side by side in one table."""
    profiles = data["clusters"]["profiles"]
    summaries = {
        profile["cluster"]: {
            row["parameter"]: row["summary"] for row in profile["parameters"]
        }
        for profile in profiles
    }
    rows = [
        html.Tr(
            [html.Th("Median objective", scope="row")]
            + [html.Td(_format_number(profile["objective_median"])) for profile in profiles]
        ),
        html.Tr(
            [html.Th("Objective range", scope="row")]
            + [
                html.Td(f"{profile['objective_min']:.4g} – {profile['objective_max']:.4g}")
                for profile in profiles
            ]
        ),
    ]
    rows.extend(
        html.Tr(
            [html.Th(parameter, scope="row")]
            + [html.Td(summaries[profile["cluster"]][parameter]) for profile in profiles]
        )
        for parameter in data["profile_parameters"]
    )
    return html.Div(
        html.Table(
            [
                html.Thead(
                    html.Tr(
                        [html.Th("Parameter / metric")]
                        + [
                            html.Th(f"Cluster {profile['cluster']} (n = {profile['size']})")
                            for profile in profiles
                        ]
                    )
                ),
                html.Tbody(rows),
            ],
            className="near-optimal-profile-table",
        ),
        id=CLUSTER_DETAIL_ID,
        className="near-optimal-profile-table-wrap",
    )


def _cluster_distance_table(
    profiles: List[Dict[str, Any]], distances: List[List[Optional[float]]]
) -> Component:
    """Render a compact distance matrix with dark text on a light blue scale."""
    cluster_ids = [profile["cluster"] for profile in profiles]
    return html.Table(
        [
            html.Caption("Intra- & Inter-Cluster Distance"),
            html.Thead(
                html.Tr(
                    [html.Td()]
                    + [
                        html.Th(
                            cluster,
                            scope="col",
                            **{"aria-label": f"Cluster {cluster}"},
                        )
                        for cluster in cluster_ids
                    ]
                )
            ),
            html.Tbody(
                [
                    html.Tr(
                        [
                            html.Th(
                                cluster,
                                scope="row",
                                className="near-optimal-distance-row",
                                style={"--cluster-color": _cluster_color(cluster)},
                                **{"aria-label": f"Cluster {cluster}"},
                            )
                        ]
                        + [
                            html.Td(
                                html.Span(
                                    "—" if value is None else f"{value:.2f}",
                                    title=(
                                        "No trial pairs" if value is None else _format_number(value)
                                    ),
                                    style=(
                                        {}
                                        if value is None
                                        else {
                                            "backgroundColor": px.colors.sample_colorscale(
                                                ["#EDF3FC", "#819BC7"], [value]
                                            )[0],
                                        }
                                    ),
                                )
                            )
                            for value in row
                        ]
                    )
                    for cluster, row in zip(cluster_ids, distances)
                ]
            ),
        ],
        className="near-optimal-cluster-distances",
        style={"width": f"min(100%, {1.25 + 2.65 * len(cluster_ids):g}rem)"},
    )


def _heatmap_sidebar(data: Dict[str, Any]) -> Component:
    """Show cluster counts, matrix ordering, and average cluster distances."""
    profiles = data["clusters"]["profiles"]
    children = [
        html.Div("Cluster assignment", className="near-optimal-heatmap-panel__title"),
        html.Div(
            [
                html.Div(
                    [
                        html.Span(
                            className="near-optimal-cluster-dot",
                            style={"backgroundColor": _cluster_color(profile["cluster"])},
                        ),
                        html.Span(f"Cluster {profile['cluster']}"),
                        html.Span(
                            f"{profile['size']} trials",
                            className="near-optimal-cluster-count",
                        ),
                    ],
                    className="near-optimal-cluster-legend-row",
                )
                for profile in profiles
            ],
            className="near-optimal-cluster-legend",
        ),
        html.Div(
            [
                html.Label("Reorder by", htmlFor=HEATMAP_ORDER_ID),
                dbc.Select(
                    id=HEATMAP_ORDER_ID,
                    value="hierarchical",
                    options=[
                        {"label": "Dendogr. sorted", "value": "hierarchical"},
                        {"label": "Cluster assignment", "value": "cluster"},
                        {"label": "Trial number", "value": "trial"},
                    ],
                    size="sm",
                ),
            ],
            className="near-optimal-heatmap-order",
        ),
    ]
    if data["clusters"].get("mean_distances"):
        children.append(_cluster_distance_table(profiles, data["clusters"]["mean_distances"]))
    if data["heatmap"]["shown"] < data["heatmap"]["total"]:
        children.append(
            html.P(
                f"Showing {data['heatmap']['shown']} of {data['heatmap']['total']} selected "
                "trials. Summaries and clusters use the complete set.",
                className="near-optimal-heatmap-note",
            )
        )
    return html.Aside(children, className="near-optimal-heatmap-panel near-optimal-heatmap-sidebar")


def _page_layout(data: Dict[str, Any]) -> Component:
    summary = data["summary"]
    selected_detail = (
        f"{summary['selected'] / summary['eligible']:.1%} of eligible completed trials"
    )
    warnings = []
    if data["metric_warning"]:
        warnings.append(dbc.Alert(data["metric_warning"], color="warning", className="py-2"))
    analysis_token = _cache_analysis_data(data)
    heatmap = analysis_graph(HEATMAP_ID, PRIMARY_GRAPH_HEIGHT, config.FIGURE_DOWNLOAD_SCALE)
    heatmap.config["displayModeBar"] = False
    silhouette = analysis_graph(SILHOUETTE_ID, PRIMARY_GRAPH_HEIGHT, config.FIGURE_DOWNLOAD_SCALE)
    silhouette.config["displayModeBar"] = False
    return html.Div(
        [
            dcc.Store(id=ANALYSIS_DATA_ID, data=analysis_token),
            html.Div(
                [
                    html.Span("Rashomon Set Analysis", className="near-optimal-subtitle__name"),
                    html.Span(
                        "Explore different hyperparameter configuration families that achieve "
                        "similar objective performances"
                    ),
                ],
                className="near-optimal-subtitle",
            ),
            html.Div(warnings),
            html.Div(
                [
                    html.Div(
                        [
                            _summary_card("Best objective", _format_number(summary["best"])),
                            _summary_card("Selection criterion", data["criterion_label"]),
                            _summary_card(
                                "Selected trials",
                                f"{summary['selected']} / {summary['eligible']}",
                                selected_detail,
                            ),
                            _summary_card(
                                "Objective range",
                                f"{summary['objective_min']:.4g} – {summary['objective_max']:.4g}",
                            ),
                            _summary_card(
                                "Median objective", _format_number(summary["median_objective"])
                            ),
                            _summary_card(
                                "Median pairwise distance",
                                _format_number(summary["median"]),
                                (
                                    None
                                    if summary["q25"] is None
                                    else f"IQR: {summary['q25']:.4g} – {summary['q75']:.4g}"
                                ),
                            ),
                        ],
                        className="analysis-card near-optimal-summary",
                    ),
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.I(
                                        className="fas fa-chart-line",
                                        **{"aria-hidden": "true"},
                                    ),
                                    html.Span(
                                        "Configuration Dissimilarity (median pairwise distance)"
                                    ),
                                ],
                                className="analysis-card__header",
                            ),
                            analysis_graph(
                                DIVERSITY_ID,
                                DIVERSITY_GRAPH_HEIGHT,
                                config.FIGURE_DOWNLOAD_SCALE,
                            ),
                        ],
                        className="analysis-card near-optimal-primary-card",
                    ),
                ],
                className="near-optimal-overview-grid",
            ),
            html.Div(
                [
                    html.Div(
                        "Pairwise Configuration Distance (Elite Trials) with Silhouette Plot",
                        className="analysis-card__header",
                    ),
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Div(
                                        "Configuration distance",
                                        className="near-optimal-heatmap-panel__title",
                                    ),
                                    heatmap,
                                ],
                                className="near-optimal-heatmap-panel near-optimal-heatmap-matrix",
                            ),
                            html.Div(
                                [
                                    html.Div(
                                        [
                                            html.Span("Silhouette plot"),
                                            html.Button(
                                                html.I(
                                                    className="fas fa-info-circle",
                                                    **{"aria-hidden": "true"},
                                                ),
                                                id=SILHOUETTE_INFO_ID,
                                                type="button",
                                                className="p-0 border-0 bg-transparent text-reset",
                                                **{"aria-label": "About the silhouette plot"},
                                            ),
                                            dbc.Popover(
                                                html.Img(
                                                    src=get_asset_url("silhouette_plot.png"),
                                                    alt=(
                                                        "Silhouette examples comparing average "
                                                        "distance to the own cluster (a) and the "
                                                        "nearest other cluster (b). Well assigned: "
                                                        "+0.77. Ambiguous: 0.00. Poorly assigned: "
                                                        "−0.77."
                                                    ),
                                                    className="d-block w-100",
                                                ),
                                                target=SILHOUETTE_INFO_ID,
                                                trigger="hover focus",
                                                placement="bottom",
                                                class_name="near-optimal-silhouette-popover p-1",
                                            ),
                                        ],
                                        className=(
                                            "near-optimal-heatmap-panel__title d-flex "
                                            "align-items-center gap-2"
                                        ),
                                    ),
                                    silhouette,
                                ],
                                className="near-optimal-heatmap-panel near-optimal-silhouette-panel",
                            ),
                            _heatmap_sidebar(data),
                        ],
                        className="near-optimal-heatmap-body",
                    ),
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Span("Parallel coordinates", className="fw-semibold"),
                                    html.Div(
                                        [
                                            dbc.RadioItems(
                                                id=CLUSTER_COORDINATES_RANGE_ID,
                                                options=[
                                                    {"label": "Elite range", "value": "elite"},
                                                    {"label": "Full range", "value": "full"},
                                                ],
                                                value="elite",
                                                inline=True,
                                                className="near-optimal-cluster-plot-mode",
                                            ),
                                            dbc.Checklist(
                                                id=CLUSTER_COORDINATES_METRICS_ID,
                                                options=[
                                                    {
                                                        "label": "Trial duration (s)",
                                                        "value": "duration",
                                                    },
                                                    {"label": "Objective", "value": "objective"},
                                                ],
                                                value=[],
                                                inline=True,
                                            ),
                                            dbc.RadioItems(
                                                id=CLUSTER_COORDINATES_MODE_ID,
                                                options=[
                                                    {"label": "Median + IQR", "value": "summary"},
                                                    {"label": "All trials", "value": "trials"},
                                                ],
                                                value="summary",
                                                inline=True,
                                                className="near-optimal-cluster-plot-mode",
                                            ),
                                        ],
                                        className="d-flex flex-wrap gap-2",
                                    ),
                                ],
                                className="near-optimal-cluster-plot-toolbar",
                            ),
                            analysis_graph(
                                CLUSTER_COORDINATES_ID,
                                360,
                                config.FIGURE_DOWNLOAD_SCALE,
                            ),
                        ],
                        className="near-optimal-cluster-plot",
                    ),
                    html.Div(
                        [
                            html.Div(
                                "Configuration Family Stability across Elite Fractions",
                                className="fw-semibold",
                            ),
                            analysis_graph(
                                REGIME_STABILITY_ID,
                                REGIME_STABILITY_HEIGHT,
                                config.FIGURE_DOWNLOAD_SCALE,
                            ),
                            html.Div("Neuzugänge", className="near-optimal-regime-legend"),
                        ],
                        className="near-optimal-cluster-plot near-optimal-regime-panel",
                    ),
                ],
                className="analysis-card near-optimal-primary-card near-optimal-distance-card",
            ),
        ]
    )


class NearOptimalConfigurations(StaticPlugin):
    """Analyze diversity and regimes among observed near-optimal Optuna trials."""

    id = "near_optimal_configurations"
    name = "Rashomon Set Analysis"
    description = "Rashomon Set Analysis"
    icon = "fas fa-layer-group"
    auto_process = True
    processing_version = 2
    activate_run_selection = True
    main_objective_input = "objective_id"

    @staticmethod
    def check_run_compatibility(run: AbstractRun) -> bool:
        return run.prefix == "Optuna" and not run.empty() and len(run.configspace) > 0

    @staticmethod
    def get_input_layout(register: Callable) -> List[Component]:
        elite_input_id = register("top_percent", "value", type=str)
        distance_metric_id = register("distance_metric", ["value", "options"])
        clusters_id = register("cluster_count", ["value", "options"])
        return [
            html.Div(
                [
                    analysis_toolbar_item(
                        html.Label("Elite (%)", htmlFor=elite_input_id, className="mb-0"),
                        dbc.Input(id=elite_input_id, type="text", inputMode="decimal", debounce=True),
                        width="8rem",
                    ),
                    analysis_toolbar_item(
                        html.Label("Distance metric", htmlFor=distance_metric_id, className="mb-0"),
                        dbc.Select(id=distance_metric_id),
                        width="20rem",
                        help_text="Importance weighting uses cached global fANOVA main effects.",
                    ),
                    analysis_toolbar_item(
                        html.Label("Clusters", htmlFor=clusters_id, className="mb-0"),
                        dbc.Select(id=clusters_id),
                        width="16rem",
                        help_text="Choose automatic hierarchical clustering or 1–8 clusters.",
                    ),
                ],
                className="analysis-toolbar d-flex flex-wrap align-items-center gap-2",
            ),
        ]

    @staticmethod
    def get_filter_layout(_register: Callable) -> List[Component]:
        return []

    def load_inputs(self) -> Dict[str, Dict[str, Any]]:
        return {
            "objective_id": {"options": [], "value": None},
            "top_percent": {"value": DEFAULT_TOP_PERCENT},
            "distance_metric": {
                "options": get_select_options(
                    ["Normalized configuration distance", "Importance-weighted distance"],
                    ["normalized", "importance_weighted"],
                ),
                "value": "importance_weighted",
            },
            "cluster_count": {
                "options": get_select_options(
                    ["Automatic (hierarchical)", *range(1, 9)], ["auto", *range(1, 9)]
                ),
                "value": "auto",
            },
        }

    def load_dependency_inputs(
        self,
        run: AbstractRun,
        previous_inputs: Dict[str, Any],
        inputs: Dict[str, Any],
    ) -> Dict[str, Any]:
        top_percent = inputs.get("top_percent", {}).get("value")
        if _parse_top_percent(top_percent) is None:
            top_percent = DEFAULT_TOP_PERCENT

        distance_metric = inputs.get("distance_metric", {}).get("value")
        if distance_metric not in ("normalized", "importance_weighted"):
            distance_metric = "importance_weighted"
        cluster_count = inputs.get("cluster_count", {}).get("value")
        valid_cluster_counts = {"auto", *range(1, 9), *(str(value) for value in range(1, 9))}
        if cluster_count not in valid_cluster_counts:
            cluster_count = "auto"

        return {
            "top_percent": {"value": top_percent},
            "distance_metric": {
                "options": get_select_options(
                    ["Normalized configuration distance", "Importance-weighted distance"],
                    ["normalized", "importance_weighted"],
                ),
                "value": distance_metric,
            },
            "cluster_count": {
                "options": get_select_options(
                    ["Automatic (hierarchical)", *range(1, 9)], ["auto", *range(1, 9)]
                ),
                "value": cluster_count,
            },
        }

    @staticmethod
    def process(run: AbstractRun, inputs: Dict[str, Any]) -> Dict[str, Any]:
        top_percent = _parse_top_percent(inputs.get("top_percent"))
        cluster_value = inputs.get("cluster_count") or "auto"
        cluster_count = None if cluster_value == "auto" else int(cluster_value)
        objective_id = inputs.get("objective_id")
        if objective_id is None:
            objective_id = 0
        return build_near_optimal_analysis(
            run,
            int(objective_id),
            "top_percent",
            top_percent if top_percent is not None else float(DEFAULT_TOP_PERCENT),
            inputs.get("distance_metric") or "importance_weighted",
            cluster_count,
            list(run.configspace.keys()),
        )

    @staticmethod
    def get_output_layout(register: Callable) -> Component:
        return html.Div(id=register("content", "children"))

    @staticmethod
    def load_outputs(
        run: AbstractRun, inputs: Dict[str, Any], outputs: Dict[str, Any]
    ) -> Component:
        objectives = run.get_objective_names()
        objective_id = inputs.get("objective_id")
        if objective_id is None:
            objective_id = objectives.index(outputs["objective_name"])
        time_id = len(objectives) - 1 if objectives and objectives[-1] == "Time" else None
        objective_values = _get_trial_table(run, int(objective_id))["objective"]
        rows = {row["trial_id"]: dict(row) for row in outputs["trials"]}
        durations = []
        for index, trial in enumerate(run.history):
            trial_id = int(trial.additional.get("optuna_trial_number", index))
            duration = extract_trial_duration(trial, time_id)
            if duration is not None:
                durations.append(duration)
            if trial_id in rows:
                rows[trial_id]["duration"] = duration
        axis_ranges = {}
        for axis, values in (("objective", objective_values), ("duration", durations)):
            if len(values):
                axis_ranges[axis] = {"bounds": [float(min(values)), float(max(values))]}
        for name in outputs["profile_parameters"]:
            parameter = run.configspace[name]
            if isinstance(parameter, NumericalHyperparameter):
                axis_ranges[f"hp::{name}"] = {
                    "bounds": [float(parameter.lower), float(parameter.upper)]
                }
            else:
                axis_ranges[f"hp::{name}"] = {"choices": categorical_choices(parameter)}
        outputs = {**outputs, "trials": list(rows.values()), "axis_ranges": axis_ranges}
        page = _page_layout(outputs)
        heatmap, silhouette = heatmap_figures(outputs)
        for component in _walk_components(page):
            component_id = getattr(component, "id", None)
            if component_id == DIVERSITY_ID:
                component.figure = diversity_figure(outputs)
            elif component_id == HEATMAP_ID:
                component.figure = heatmap
            elif component_id == SILHOUETTE_ID:
                component.figure = silhouette
            elif component_id == CLUSTER_COORDINATES_ID:
                component.figure = cluster_coordinates_figure(outputs)
            elif component_id == REGIME_STABILITY_ID:
                component.figure = _regime_stability_figure(outputs)
        return page

    @interactive
    def register_callbacks(self) -> None:
        super().register_callbacks()
        from deepcave import app

        @app.callback(
            Output(HEATMAP_ID, "figure"),
            Output(SILHOUETTE_ID, "figure"),
            Input(HEATMAP_ORDER_ID, "value"),
            State(ANALYSIS_DATA_ID, "data"),
            prevent_initial_call=True,
        )
        def reorder_heatmap(ordering: str, analysis_token: str) -> Any:
            data = _get_analysis_data(analysis_token)
            if not data:
                raise PreventUpdate
            return heatmap_figures(data, ordering or "hierarchical")

        @app.callback(
            Output(CLUSTER_COORDINATES_ID, "figure"),
            Input(CLUSTER_COORDINATES_MODE_ID, "value"),
            Input(CLUSTER_COORDINATES_METRICS_ID, "value"),
            Input(CLUSTER_COORDINATES_RANGE_ID, "value"),
            State(ANALYSIS_DATA_ID, "data"),
            prevent_initial_call=True,
        )
        def update_cluster_coordinates(
            mode: str, metrics: Optional[List[str]], scale: str, analysis_token: str
        ) -> Any:
            data = _get_analysis_data(analysis_token)
            if not data:
                raise PreventUpdate
            return cluster_coordinates_figure(data, mode or "summary", metrics or (), scale)



def _walk_components(component: Component) -> Any:
    """Yield one Dash component and all descendants."""
    yield component
    children = getattr(component, "children", None)
    if children is None:
        return
    if not isinstance(children, (list, tuple)):
        children = [children]
    for child in children:
        if hasattr(child, "to_plotly_json"):
            yield from _walk_components(child)
