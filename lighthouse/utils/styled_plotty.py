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

# noqa: D400
"""
# Styled Plotty

This module provides utilities for styling and customizing different plots with plotly.
For this, it uses plotly as well as dash.
"""

from typing import Any, Callable, List, Optional, Tuple, Union

import re

import numpy as np
import plotly.express as px
import plotly.graph_objs as go
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    Constant,
    Hyperparameter,
    IntegerHyperparameter,
)
from dash import html
from dash.development.base_component import Component

from lighthouse import interactive
from lighthouse.constants import CONSTANT_VALUE, NAN_LABEL, NAN_VALUE
from lighthouse.runs import AbstractRun
from lighthouse.utils.logs import get_logger

logger = get_logger(__name__)


@interactive
def save_image(figure: go.Figure, name: str) -> None:
    """
    Save a plotly figure as an image.

    Parameters
    ----------
    figure : go.Figure
        Plotly figure.
    name : str
        Name of the image with extension.
        Will be automatically saved to the cache.
    """
    from lighthouse import config

    if not config.SAVE_IMAGES:
        return

    ratio = 16 / 9
    width = 1200
    height = figure.layout.height or int(width / ratio)
    path = config.CACHE_DIR / "figures" / name
    path.parent.mkdir(parents=True, exist_ok=True)

    figure.write_image(path, width=width, height=height)
    logger.info(f"Saved figure {name} to {path}.")


def hex_to_rgb(hex_string: str) -> Tuple[int, int, int]:
    """
    Convert a hex_string to a tuple of rgb values.

    Requires format including #, e.g.:
    #000000
    #ff00ff

    Parameters
    ----------
    hex_string : str
        The hex string to be converted.

    Returns
    -------
    Tuple[int, int, int]
        A Tuple of the converted RGB values

    Raises
    ------
    ValueError
        If the hex string is longer than 7.
        If there are invalid characters in the hex string.
    """
    if len(hex_string) != 7:
        raise ValueError(f"Invalid length for #{hex_string}")

    if any(c not in "0123456789ABCDEF" for c in hex_string.lstrip("#").upper()):
        raise ValueError(f"Invalid character in #{hex_string}")

    r_hex = hex_string[1:3]
    g_hex = hex_string[3:5]
    b_hex = hex_string[5:7]
    return int(r_hex, 16), int(g_hex, 16), int(b_hex, 16)


def get_color(id_: int, alpha: float = 1) -> Union[str, Tuple[float, float, float, float]]:
    """
    Get an RGBA Color, currently (Plotly version 5.3.1) there are 10 possible colors.

    Parameters
    ----------
    id_ : int
        ID for retrieving a specific color.
    alpha : float, optional
        Alpha value for the color, by default 1.

    Returns
    -------
    Union[str, Tuple[float, float, float, float]]
        The color from the color palette.
    """
    if id_ < 10:
        color = px.colors.qualitative.Plotly[id_]
    else:
        color = px.colors.qualitative.Alphabet[id_ - 10]

    r, g, b = hex_to_rgb(color)
    return f"rgba({r}, {g}, {b}, {alpha})"


def prettify_label(label: Union[str, float, int]) -> str:
    """
    Take a label and prettifies it.

    E.g. floats are shortened.

    Parameters
    ----------
    label : Union[str, float, int]
        Label, which should be prettified.

    Returns
    -------
    str
        Prettified label.
    """
    if type(label) == float:
        if str(label).startswith("0.00") or "e-" in str(label):
            label = np.format_float_scientific(label, precision=2)

            # Replace 1.00e-03 to 1e-03
            if ".00" in label:
                label = label.replace(".00", "")

            # Replace 1e-03 to 1e-3
            if "e-0" in label:
                label = label.replace("e-0", "e-")
        else:
            # Round to 2 decimals
            label = np.round(label, 2)

    return str(label)


def get_hyperparameter_ticks(
    hp: Hyperparameter,
    additional_values: Optional[List] = None,
    ticks: int = 4,
    include_nan: bool = True,
) -> Tuple[List, List]:
    """
    Generate tick data for both tickvals and ticktext.

    The background is that
    you might have encoded data, but you don't want to show all of them.
    With this function, only 6 (default) values are shown. This behavior is
    ignored if `hp` is categorical.

    Parameters
    ----------
    hp : Hyperparameter
        Hyperparameter to generate ticks from.
    additional_values : Optional[List], optional
        Additional values, which are forced in addition. By default, None.
    ticks : int, optional
        Number of ticks, by default 4
    include_nan : bool, optional
        Whether "nan" as tick should be included. By default True.

    Returns
    -------
    Tuple[List, List]
        tickvals and ticktext.
    """
    # This is basically the inverse of `encode_config`.
    tickvals: List[Any]
    if isinstance(hp, CategoricalHyperparameter):
        ticktext = hp.choices
        if len(ticktext) == 1:
            tickvals = [0]
        else:
            tickvals = [hp.to_vector(choice) / (len(hp.choices) - 1) for choice in hp.choices]

    elif isinstance(hp, Constant):
        tickvals = [CONSTANT_VALUE]
        ticktext = [hp.value]
    else:
        min_v = 0
        max_v = 1

        values: List[Union[float, int]] = [min_v]

        # Get values for each tick
        factors = [i / (ticks - 1) for i in range(1, ticks - 1)]

        for factor in factors:
            new_v = (factor * (max_v - min_v)) + min_v
            values += [new_v]

        values += [max_v]

        tickvals = []
        ticktext = []

        inverse_values = []
        for value in values:
            inverse_values += [hp.to_value(value)]

        # Integers are rounded, they are mapped
        if isinstance(hp, IntegerHyperparameter):
            for label in inverse_values:
                value = hp.to_vector(label)

                if value not in tickvals:
                    tickvals += [value]
                    ticktext += [label]

            if additional_values is not None:
                # Now add additional values are added
                for value in additional_values:
                    if not (value is None or np.isnan(value) or value == NAN_VALUE):
                        label = hp.to_value(value)
                        value = hp.to_vector(label)

                        if value not in tickvals:
                            tickvals += [value]
                            ticktext += [label]
        else:
            for value, label in zip(values, inverse_values):
                tickvals += [value]
                ticktext += [label]

            if additional_values is not None:
                # Now additional values are added
                for value in additional_values:
                    if (
                        not (value is None or np.isnan(value) or value == NAN_VALUE)
                        and value not in tickvals
                    ):
                        tickvals += [value]
                        ticktext += [hp.to_value(value)]

    ticktext = [prettify_label(label) for label in ticktext]

    if include_nan:
        tickvals += [NAN_VALUE]
        ticktext += [NAN_LABEL]

    return tickvals, ticktext


def get_hovertext_from_config(
    run: AbstractRun, config_id: int, budget: Optional[Union[int, float]] = None
) -> str:
    """
    Generate hover text with metrics for a configuration.

    The method gets information about a given configuration, including a link, its objectives,
    budget, costs and hyperparameters.

    Parameters
    ----------
    run : AbstractRun
        The run instance
    config_id : int
        The id of the configuration
    budget : Optional[Union[int, float]]
            Budget to get the hovertext for. If no budget is given, the highest budget is chosen.
            By default None.

    Returns
    -------
    str
        The hover text string containing the configuration information.
    """
    if config_id < 0:
        return ""

    string = f"<b>Configuration ID: {int(config_id)}</b><br><br>"

    # It's also nice to see the metrics
    objectives = run.get_objectives()
    if budget is None or budget == -1:
        highest_budget = run.get_highest_budget(config_id)
        assert highest_budget is not None
        string += f"<b>Objectives</b> (on highest found budget {round(highest_budget, 2)})<br>"
    else:
        string += f"<b>Objectives</b> (on budget {round(budget, 2)})<br>"

    try:
        avg_c, std_c = run.get_avg_costs(config_id, budget=budget)
        avg_costs: List[Optional[float]] = list(avg_c)
        std_costs: List[Optional[float]] = list(std_c)
    except ValueError:
        avg_costs = [None for _ in range(len(objectives))]
        std_costs = [None for _ in range(len(objectives))]

    for objective, cost, std_cost in zip(objectives, avg_costs, std_costs):
        if std_cost == 0.0:
            string += f"{objective.name}: {cost}<br>"
        else:
            string += f"{objective.name}: {cost} ± {std_cost}<br>"

    string += "<br><b>Hyperparameters</b>:<br>"

    config = run.get_config(config_id)
    for k, v in config.items():
        string += f"{k}: {v}<br>"

    return string


def generate_config_code(register: Callable, variables: List[str]) -> List[Component]:
    """
    Generate HTML components to display code.

    Parameters
    ----------
    register : Callable
        A Callable for registering Dash components.
        The register_input function is located in the Plugin class.
    variables : List[str]
        A List of variable names.

    Returns
    -------
    List[Component]
        A List of Dash components.
    """
    code = """
    from ConfigSpace.configuration_space import ConfigurationSpace, Configuration

    # Create configspace
    cs = ConfigurationSpace.from_json({{path}})


    # Create config
    values = {{config_dict}}
    config = Configuration(cs, values=values)
    """

    components = []
    for line in code.splitlines():
        if len(line) == 0:
            components += [html.Br()]
            continue

        count_trailing_spaces = 0
        for char in line:
            if char == " ":
                count_trailing_spaces += 1
            else:
                break

        count_trailing_tabs = (count_trailing_spaces - 4) / 4
        trailing_style = {"margin-left": f"{count_trailing_tabs*2}em"}
        skip = False

        # Check if variable inside
        for variable in variables:
            match = re.search("{{(.+?)}}", line)
            if match:
                link = match.group(1)
                if link == variable:
                    components += [
                        # Add beginning
                        html.Code(line[: match.start()], style=trailing_style),
                        # Add variable
                        html.Code(id=register(variable, "children")),
                        # Add ending
                        html.Code(line[match.end() :]),
                        html.Br(),
                    ]

                    skip = True
                    break

        if skip:
            continue

        components += [
            html.Code(line, style=trailing_style),
            html.Br(),
        ]

    components = components[1 : len(components) - 1]
    return components
