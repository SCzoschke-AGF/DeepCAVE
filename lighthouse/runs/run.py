# Copyright 2021-2024 The DeepCAVE Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

#  noqa: D400
"""
# Run

This module provides utilities to create a new run and get its attributes.

## Classes
    - Run: Create a new run.
"""

from typing import Any, Dict, List, Optional, Union

import numpy as np
from ConfigSpace.configuration_space import Configuration, ConfigurationSpace
from ConfigSpace.hyperparameters.hp_components import ROUND_PLACES

from lighthouse.runs import AbstractRun, Status, Trial
from lighthouse.runs.objective import Objective
from lighthouse.utils.hash import string_to_hash
from lighthouse.utils.util import config_to_tuple


class Run(AbstractRun):
    """Store trial data and configurations used by the analysis plugins."""

    prefix = "run"

    def __init__(
        self,
        name: str,
        configspace: ConfigurationSpace,
        objectives: Optional[Union[Objective, List[Objective]]] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(name)
        self.configspace = configspace
        if objectives is None:
            objectives = []
        if meta is None:
            meta = {}

        # Objectives
        if not isinstance(objectives, List):
            objectives = [objectives]

        serialized_objectives = []
        for objective in objectives:
            assert isinstance(objective, Objective)
            serialized_objectives += [objective.to_json()]

        # Meta
        self.meta = {"objectives": serialized_objectives, "budgets": [], "seeds": []}
        self.meta.update(meta)

    @property
    def id(self) -> str:
        """
        Get a hash as id.

        Returns
        -------
        str
            The hashed id.
        """
        return string_to_hash(f"{self.prefix}:{self.path}")

    def add(
        self,
        costs: Union[List[float], float],
        config: Union[Dict, Configuration],
        seed: int,
        budget: float = np.inf,
        cpu_time: float = 0.0,
        start_time: float = 0.0,
        end_time: float = 0.0,
        status: Status = Status.SUCCESS,
        origin: Optional[str] = None,
        additional: Optional[Dict] = None,
        allow_duplicate_trials: bool = False,
    ) -> None:
        """
        Add a trial to the run.

        If combination of config, seed, and budget already exists, it will be overwritten.
        Not successful runs are added with `None` costs.

        Parameters
        ----------
        costs : Union[List[float], float]
            Costs of the run. In case of multi-objective, a list of costs is expected.
        config : Union[Dict, Configuration]
            The corresponding configuration.
        seed : int
            Seed of the run.
        budget : float, optional
            Budget of the run. By default np.inf
        cpu_time : float, optional
            The cpu time of the run. By default 0.0.
        start_time : float, optional
            Start time. By default, 0.0
        end_time : float, optional
            End time. By default, 0.0
        status : Status, optional
            Status of the trial. By default, Status.SUCCESS
        origin : str, optional
            Origin of the trial. By default, None
        additional : Optional[Dict], optional
            Additional information of the trial. By default, None.
            Following information is used by Lighthouse:
            * traceback
        allow_duplicate_trials : bool, optional
            Append trials with an existing configuration, budget, and seed key instead of
            replacing the previous trial. The lookup for that key points to the latest trial.
            By default False.

        Raises
        ------
        RuntimeError
            If number of costs does not match number of objectives.
        ValueError
            If config id is None.
        """
        if additional is None:
            additional = {}

        if not isinstance(costs, list):
            costs = [costs]

        if len(costs) != len(self.get_objectives()):
            raise RuntimeError("Number of costs does not match number of objectives.")

        updated_objectives = []
        for i in range(len(costs)):
            cost = costs[i]
            objective = self.get_objectives()[i]

            # Update time objective here
            if objective.name == "time" and cost is None:
                costs[i] = end_time - start_time
                cost = costs[i]

            # If cost is none, replace it later with the highest cost
            if cost is not None:
                # Update bounds here
                if not objective.lock_lower and objective.lower is not None:
                    if cost < objective.lower:
                        objective.lower = cost

                if not objective.lock_upper and objective.upper is not None:
                    if cost > objective.upper:
                        objective.upper = cost

            updated_objectives += [objective.to_json()]

        self.meta["objectives"] = updated_objectives

        if isinstance(config, Configuration):
            config = dict(config)

        if config not in self.configs.values():
            config_id_len = len(self.configs)
            self.configs[config_id_len] = config
            self.origins[config_id_len] = origin
            # Use same rounding as ConfigSpace does
            self.config_id_mapping[config_to_tuple(config, ROUND_PLACES)] = config_id_len

        config_id = self.get_config_id(config)
        if config_id is None:
            raise ValueError("Config id is None.")

        trial = Trial(
            config_id=config_id,
            budget=budget,
            seed=seed,
            costs=costs,
            cpu_time=cpu_time,
            start_time=np.round(start_time, 2),
            end_time=np.round(end_time, 2),
            status=status,
            additional=additional,
        )

        trial_key = trial.get_key()
        if trial_key not in self.trial_keys or allow_duplicate_trials:
            self.trial_keys[trial_key] = len(self.history)
            self.history += [trial]
        else:
            # Overwrite
            self.history[self.trial_keys[trial_key]] = trial

        # Update budgets
        if budget not in self.meta["budgets"]:
            self.meta["budgets"].append(budget)
            self.meta["budgets"].sort()

        self._update_highest_budget(config_id, budget, status)

        # Update seeds
        if seed not in self.meta["seeds"]:
            self.meta["seeds"].append(seed)
            self.meta["seeds"].sort()
