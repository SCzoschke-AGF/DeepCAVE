"""Synthetic Optuna runs for analysis tests."""

from ConfigSpace import ConfigurationSpace, Float, Integer

from lighthouse.runs.converters.optuna import OptunaRun
from lighthouse.runs.objective import Objective


def make_analysis_run() -> OptunaRun:
    """Provide reproducible, nonconstant costs over two hyperparameters."""
    space = ConfigurationSpace(seed=7)
    space.add([Float("alpha", (0.0, 1.0)), Integer("batch_size", (8, 64))])
    run = OptunaRun("analysis", space, objectives=[Objective("loss"), Objective("duration")])
    for config in space.sample_configuration(100):
        alpha, batch_size = config["alpha"], config["batch_size"]
        batch_fraction = batch_size / 64
        loss = (alpha - 0.3) ** 2 + (batch_fraction - 0.5) ** 2 + alpha * batch_fraction
        run.add(costs=[loss, batch_fraction], config=config, budget=0, seed=0)
    return run
