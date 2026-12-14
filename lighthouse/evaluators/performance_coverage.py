"""Prepare eligible trials and identify their source for candidate analyses."""

from typing import Any, Dict

import hashlib
import json

import numpy as np
from ConfigSpace import Configuration

from lighthouse.runs.status import Status
from lighthouse.utils.configspace import normalized_configuration_matrix

PERFORMANCE_VERSION = 1


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def performance_source_key(run: Any, objective_id: int) -> str:
    """Fingerprint the study, configurations, eligibility and selected objective values."""
    configs = {}
    rows = []
    for index, trial in enumerate(run.history):
        if trial.config_id not in configs:
            try:
                configs[trial.config_id] = dict(run.get_config(trial.config_id))
            except (KeyError, ValueError, TypeError):
                configs[trial.config_id] = None
        costs = getattr(trial, "costs", [])
        value = costs[objective_id] if objective_id < len(costs) else None
        rows.append(
            [
                index,
                str(trial.status),
                trial.config_id,
                getattr(trial, "additional", {}),
                getattr(trial, "budget", None),
                getattr(trial, "seed", None),
                value,
            ]
        )
    objective = run.get_objective(objective_id)
    return _digest(
        [
            PERFORMANCE_VERSION,
            run.id,
            objective_id,
            vars(objective) if objective is not None else None,
            run.configspace.to_serialized_dict(),
            configs,
            rows,
        ]
    )


def prepare_performance_trials(run: Any, objective_id: int) -> Dict[str, Any]:
    """Keep every successful finite compatible trial, including duplicate configurations."""
    records = []
    encoded = {}
    for index, trial in enumerate(run.history):
        costs = getattr(trial, "costs", [])
        if trial.status != Status.SUCCESS or objective_id >= len(costs):
            continue
        value = costs[objective_id]
        if value is None or not np.isfinite(value):
            continue
        if trial.config_id not in encoded:
            try:
                config = Configuration(
                    run.configspace, values=dict(run.get_config(trial.config_id))
                )
                config.check_valid_configuration()
                encoded[trial.config_id] = normalized_configuration_matrix(
                    [config], run.configspace
                )[0]
            except (ValueError, TypeError, KeyError):
                encoded[trial.config_id] = None
        vector = encoded[trial.config_id]
        if vector is None:
            continue
        trial_id = int(getattr(trial, "additional", {}).get("optuna_trial_number", index))
        records.append((trial_id, index, float(value), vector))
    records.sort(key=lambda record: (record[0], record[1]))
    return {
        "trial_ids": [row[0] for row in records],
        "history_indices": [row[1] for row in records],
        "objectives": np.asarray([row[2] for row in records], dtype=float),
        "matrix": np.asarray([row[3] for row in records], dtype=float).reshape(
            len(records), len(run.configspace)
        ),
        "excluded": len(run.history) - len(records),
    }
