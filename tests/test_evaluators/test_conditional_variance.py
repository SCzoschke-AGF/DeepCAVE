from types import SimpleNamespace

import numpy as np
import pytest
from ConfigSpace import Categorical, Float, Integer
from scipy.stats import qmc

from lighthouse.evaluators.conditional_variance import (
    BASE_POWER,
    _sample,
    _support,
    _variance_components,
)
from lighthouse.evaluators.coverage import CoverageAxis


def test_sobol_components_separate_main_effects_and_interaction():
    unit = qmc.Sobol(d=6, scramble=True, seed=0).random_base2(BASE_POWER) - 0.5
    a, b = unit[:, :3], unit[:, 3:]
    model = SimpleNamespace(predict=lambda x: x[:, 0] + 2 * x[:, 1] + 6 * x[:, 0] * x[:, 1])

    total, parts, adjusted = _variance_components(model, a, b, [slice(i, i + 1) for i in range(3)])

    assert total == pytest.approx(8 / 12, abs=0.005)
    assert parts == pytest.approx([1 / 12, 4 / 12, 0, 3 / 12], abs=0.005)
    assert sum(parts) == pytest.approx(total)
    assert not adjusted


def test_large_sobol_error_keeps_total_and_omits_decomposition():
    a = np.array([[-1.0, -1.0], [1.0, 1.0]])
    b = -a
    model = SimpleNamespace(predict=lambda x: x.sum(axis=1))

    assert _variance_components(model, a, b, [slice(0, 1), slice(1, 2)]) == (4.0, None, False)


def test_support_and_sobol_marginals_respect_search_distributions():
    unit = np.array([0.0, 0.5, 0.99])
    log_axis = CoverageAxis(Float("lr", (1e-4, 1e-2), log=True))
    support = _support(log_axis, True)
    assert len(support) == 30
    assert np.diff(np.log10(support)) == pytest.approx([2 / 29] * 29)
    assert _sample(log_axis, unit, True) == pytest.approx([1e-4, 1e-3, 10**-2.02])

    stepped = CoverageAxis(Integer("depth", (2, 8), meta={"step": 3}))
    assert _support(stepped, True) == [2, 5, 8]
    assert _sample(stepped, unit, True).tolist() == [2, 5, 8]
    log_integer = CoverageAxis(Integer("width", (1, 100), log=True))
    assert _sample(log_integer, unit, True).tolist() == [1, 7, 95]

    weighted = CoverageAxis(Categorical("kind", ["x", "y"], weights=[9, 1]))
    assert _support(weighted, False) == ["x", "y"]
    assert _sample(weighted, unit, False) == ["x", "x", "y"]
