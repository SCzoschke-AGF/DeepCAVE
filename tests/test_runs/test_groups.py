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

import unittest

import ConfigSpace
import pytest

from lighthouse.runs import check_equality
from lighthouse.runs.converters.optuna import OptunaRun
from lighthouse.runs.exceptions import NotMergeableError
from lighthouse.runs.group import Group
from lighthouse.runs.objective import Objective


def _make_run(name, hyperparameter, value, model_family="xgboost"):
    configspace = ConfigSpace.ConfigurationSpace()
    configspace.add(hyperparameter)
    run = OptunaRun(
        name,
        configspace=configspace,
        objectives=Objective("score", lower=0.0, upper=1.0, optimize="upper"),
        meta={"model_family": model_family},
    )
    run.add(costs=0.5, config={hyperparameter.name: value}, seed=0, budget=0.0)
    return run


def test_strict_group_merges_congruent_runs() -> None:
    parameter = ConfigSpace.Float("learning_rate", bounds=(0.005, 0.3), log=True)
    runs = [_make_run(f"run{index}", parameter, rate) for index, rate in enumerate([0.01, 0.05, 0.2])]

    group = Group("strict", runs)
    check_equality([*runs, group])
    assert len(group.history) == 3


def test_relaxed_group_combines_numeric_search_space_ranges() -> None:
    run1 = _make_run(
        "run1",
        ConfigSpace.Float("learning_rate", bounds=(0.005, 0.3), log=True),
        0.2,
    )
    run2 = _make_run(
        "run2",
        ConfigSpace.Float("learning_rate", bounds=(0.003, 0.05), log=True),
        0.01,
    )

    with pytest.raises(NotMergeableError, match="Configspace of runs are not equal"):
        Group("strict", [run1, run2])

    group = Group("relaxed", [run1, run2], require_configspace_congruence=False)

    hyperparameter = group.configspace["learning_rate"]
    assert hyperparameter.lower == pytest.approx(0.003)
    assert hyperparameter.upper == pytest.approx(0.3)
    assert hyperparameter.log is True
    assert group.meta["require_configspace_congruence"] is False
    assert len(group.history) == 2
    values = sorted(group.get_config(index)["learning_rate"] for index in group.configs)
    assert values == pytest.approx([0.01, 0.2])


def test_relaxed_group_still_requires_matching_parameter_types() -> None:
    run1 = _make_run("run1", ConfigSpace.Float("depth", bounds=(1.0, 10.0)), 4.0)
    run2 = _make_run("run2", ConfigSpace.Integer("depth", bounds=(1, 10)), 4)

    with pytest.raises(NotMergeableError, match="same type"):
        Group("relaxed", [run1, run2], require_configspace_congruence=False)


def test_relaxed_group_uses_optuna_model_family_when_available() -> None:
    run1 = _make_run(
        "run1",
        ConfigSpace.Float("rate", bounds=(0.1, 1.0)),
        0.5,
        model_family="xgboost",
    )
    run2 = _make_run(
        "run2",
        ConfigSpace.Float("rate", bounds=(0.2, 1.0)),
        0.5,
        model_family="catboost",
    )

    with pytest.raises(NotMergeableError, match="Model families of runs are not equal"):
        Group("relaxed", [run1, run2], require_configspace_congruence=False)


if __name__ == "__main__":
    unittest.main()
