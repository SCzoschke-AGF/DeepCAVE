"""Coverage labels for each available and unavailable resolution."""

from lighthouse.plugins.hyperparameter.combinatorial_views import combinatorial_view


def test_next_strength_coverage_for_each_resolution():
    rows = []
    for resolution, strength, coverage in [
        (2, 4, 0.938),
        (3, 2, 0.963),
        (4, 1, 0.992),
        (8, 1, 0.750),
    ]:
        cell = {
            "strength": strength + 1,
            "status": "computed",
            "coverage": coverage,
            "covered": round(coverage * 1000),
            "total": 1000,
            "missing": 1000 - round(coverage * 1000),
            "complete_groups": 0,
            "groups": 1,
        }
        rows.append(
            {
                "resolution": resolution,
                "observed_strength": strength,
                "strength_is_lower_bound": False,
                "trial_bound": {2: 6, 3: 3, 4: 3, 8: 2}[resolution],
                "levels": {},
                "cells": [cell],
            }
        )
    result = {"trials": 80, "parameters": list("abcdef"), "max_strength": 6, "rows": rows}
    result["rows"].append(
        {
            "resolution": 16,
            "observed_strength": 0,
            "strength_is_lower_bound": True,
            "trial_bound": 1,
            "levels": {},
            "cells": [{"strength": 1, "status": "work_limit"}],
        }
    )
    view = combinatorial_view(result)
    options = view.children[0].children[1].options
    labels = [option["label"].children[2].children.children for option in options]
    assert labels == ["93.8%", "96.3%", "99.2%", "75.0%", "…"]
