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

from lighthouse.constants import COMBINED_COST_NAME
from lighthouse.evaluators.epm.fanova_forest import FanovaForest
from lighthouse.evaluators.epm.random_forest import RandomForest
from lighthouse.runs import AbstractRun
from lighthouse.runs.status import Status
from tests.run_fixtures import make_analysis_run


class TestEPM(unittest.TestCase):
    def setUp(self):
        # Initiate run here
        self.run: AbstractRun = make_analysis_run()
        self.cs = self.run.configspace
        self.hp_names = list(self.cs.keys())

        # Get the data
        df = self.run.get_encoded_data(
            specific=True, include_combined_cost=True, statuses=Status.SUCCESS
        )
        self.X = df[self.hp_names].to_numpy()
        self.Y = df[COMBINED_COST_NAME].to_numpy()

    def test_random_forest(self):
        # Create random forest
        rf = RandomForest(self.cs, seed=0)
        rf.train(self.X, self.Y)

        mean, var = rf.predict(self.X)
        mean, var = rf.predict_marginalized(self.X)

    def test_fanova_forest(self):
        # Create random forest
        rf = FanovaForest(self.cs, seed=0)
        rf.train(self.X, self.Y)

        mean, var = rf.predict(self.X)
        mean, var = rf.predict_marginalized(self.X)


if __name__ == "__main__":
    unittest.main()
