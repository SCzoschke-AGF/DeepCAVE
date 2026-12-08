"""Measure exact pairwise DD and a complete Lighthouse matrix on Linux."""

import argparse
import json
import resource
import statistics
import tracemalloc
from collections import Counter
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from ConfigSpace import ConfigurationSpace

from deepcave.evaluators.coverage import (
    CoverageAxis,
    compute_pairwise_coverage,
    normalize_configurations,
    prepare_coverage,
)
from deepcave.evaluators.distribution_discrepancy import PairDiscrepancy


def microbenchmarks():
    """Measure an arrangement against a product target before integrating geometry."""
    rng = np.random.default_rng(42)
    workloads = [(count, 64) for count in (128, 512, 2048)]
    workloads.extend((512, levels) for levels in (8, 512))
    for trials, levels in workloads:
        space = ConfigurationSpace(
            space={
                "continuous": (0.0, 1.0),
                "ordered": (0, levels - 1),
                "category": list(range(levels)),
                "second_category": list(range(levels)),
            }
        )
        for x, y in (
            ("continuous", "continuous"),
            ("continuous", "ordered"),
            ("category", "continuous"),
            ("category", "ordered"),
            ("category", "second_category"),
        ):
            axes = [CoverageAxis(space[name], False) for name in (x, y)]
            points = np.column_stack(
                [
                    (
                        rng.random(trials)
                        if axis.size is None
                        else rng.integers(levels, size=trials)
                        / (1 if axis.kind == "categorical" else levels - 1)
                    )
                    for axis in axes
                ]
            )
            evaluator = PairDiscrepancy(axes)
            durations = []
            for _ in range(5):
                start = perf_counter()
                evaluator.evaluate(points)
                durations.append(perf_counter() - start)
            tracemalloc.start()
            evaluator.evaluate(points)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            print(
                json.dumps(
                    dict(
                        method=evaluator.method,
                        axes=[x, y],
                        trials=trials,
                        levels=None if x == y == "continuous" else levels,
                        median_ms=round(1000 * statistics.median(durations), 3),
                        peak_kib=round(peak / 1024, 1),
                    )
                ),
                flush=True,
            )


def synthetic_study():
    """Create 256 trials across 80 parameters, for 3,160 distinct pairs."""
    rng = np.random.default_rng(42)
    space = ConfigurationSpace(
        space={
            **{f"float_{i:02d}": (0.0, 1.0) for i in range(28)},
            **{f"int_{i:02d}": (0, 15) for i in range(26)},
            **{f"cat_{i:02d}": list(range(8)) for i in range(26)},
        }
    )
    columns = {
        name: (
            rng.random(256)
            if name.startswith("float")
            else rng.integers(16 if name.startswith("int") else 8, size=256)
        )
        for name in space
    }
    return normalize_configurations(
        space, [dict(zip(columns, row)) for row in zip(*columns.values())]
    )


def summary(data):
    """Measure the normal summary evaluator and DD heatmap separately."""
    from deepcave.plugins.hyperparameter.coverage_views import _pair_matrix

    dd_seconds = Counter()
    score = PairDiscrepancy.evaluate

    def timed_evaluate(evaluator, points):
        start = perf_counter()
        value = score(evaluator, points)
        dd_seconds[evaluator.method] += perf_counter() - start
        return value

    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with patch.object(PairDiscrepancy, "evaluate", timed_evaluate):
        start = perf_counter()
        result = compute_pairwise_coverage(data)
        evaluator_seconds = perf_counter() - start
    start = perf_counter()
    _pair_matrix(
        result, "observed_dd", [axis.name for axis in data.axes if axis.kind != "constant"]
    )
    print(
        json.dumps(
            dict(
                trials=data.count,
                pairs=len(result["pairs"]),
                methods=dict(Counter(row["dd_method"] for row in result["pairs"])),
                numeric=sum(row["observed_dd"] is not None for row in result["pairs"]),
                dd_seconds={method: round(seconds, 3) for method, seconds in dd_seconds.items()},
                evaluator_seconds=round(evaluator_seconds, 3),
                heatmap_seconds=round(perf_counter() - start, 3),
                rss_before_mib=round(rss_before / 1024, 1),
                peak_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            )
        ),
        flush=True,
    )


def main():
    """Run each workload in a separate process to isolate its peak RSS."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--micro", action="store_true")
    group.add_argument("--synthetic", action="store_true")
    group.add_argument("--run", type=Path)
    args = parser.parse_args()
    if args.micro:
        microbenchmarks()
    elif args.synthetic:
        summary(synthetic_study())
    else:
        from deepcave.runs.converters.deepcave import DeepCAVERun

        summary(prepare_coverage(DeepCAVERun.from_path(args.run)))


if __name__ == "__main__":
    main()
