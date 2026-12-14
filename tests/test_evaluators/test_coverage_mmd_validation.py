"""Check the mixed-space kernel against synthetic configurations."""

from collections import Counter
from itertools import product

import numpy as np
import pytest
from ConfigSpace import (
    CategoricalHyperparameter,
    ConfigurationSpace,
    EqualsCondition,
    OrdinalHyperparameter,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)

from lighthouse.evaluators import coverage


@pytest.mark.parametrize("width", [0.05, 0.2, 0.5])
def test_mixed_and_conditional_kernel_is_positive_semidefinite(
    monkeypatch, width
):
    monkeypatch.setattr(coverage, "MIXED_MMD_KERNEL_SCALE", width)
    space = ConfigurationSpace()
    space.add(
        [
            CategoricalHyperparameter("family", ["linear", "tree"]),
            UniformIntegerHyperparameter("depth", 1, 3),
            UniformFloatHyperparameter("rate", 0.0001, 1, log=True),
            UniformFloatHyperparameter("x", 0, 1),
            OrdinalHyperparameter("level", ["low", "mid", "high"]),
        ]
    )
    space.add(EqualsCondition(space["depth"], space["family"], "tree"))
    data = coverage.sample_reference_design(space, 24, 7)
    points, axes = coverage._mixed_coordinates(data)
    assert np.isnan(points).any()
    matrix = coverage._mixed_kernel(points, points, axes)
    assert np.isfinite(matrix).all()
    assert np.allclose(matrix, matrix.T)
    assert np.allclose(np.diag(matrix), 1)
    assert matrix.min() >= -1e-12 and matrix.max() <= 1 + 1e-12
    assert np.linalg.eigvalsh(matrix).min() >= -1e-10


def test_mixed_kernel_uses_sampling_coordinates_for_log_parameters():
    coordinates = np.array([0.1, 0.3, 0.7, 0.9])
    spaces = [ConfigurationSpace(), ConfigurationSpace()]
    spaces[0].add(UniformFloatHyperparameter("x", 0, 1))
    spaces[1].add(UniformFloatHyperparameter("x", 0.0001, 1, log=True))
    values = [coordinates, np.exp(np.log(0.0001) * (1 - coordinates))]
    matrices = []
    for space, native in zip(spaces, values):
        data = coverage.normalize_configurations(space, [{"x": float(x)} for x in native])
        points, axes = coverage._mixed_coordinates(data)
        matrices.append(coverage._mixed_kernel(points, points, axes))
    assert np.allclose(matrices[0], matrices[1], atol=1e-12)


@pytest.mark.parametrize("dimensions", [2, 3])
def test_mixed_mmd_detects_missing_combinations_with_identical_marginals(dimensions):
    space = ConfigurationSpace(space={f"c{i}": ["a", "b"] for i in range(dimensions)})
    complete = [
        dict(zip(space.keys(), values)) for values in product(["a", "b"], repeat=dimensions)
    ]
    incomplete = [config for config in complete if sum(v == "b" for v in config.values()) % 2 == 0]
    # Preserve every marginal exactly while removing half the combinations.
    for name in space:
        assert Counter(c[name] for c in complete) == Counter(c[name] for c in incomplete * 2)
    reference = coverage.normalize_configurations(space, complete)
    observed = coverage.normalize_configurations(space, incomplete * 2)
    result = coverage.compute_sampling_uniformity(observed, reference)
    assert result["mixed_mmd"] > 0.2
