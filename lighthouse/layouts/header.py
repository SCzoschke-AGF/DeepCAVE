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
# Header

This module defines the layout for visualizing the header.

## Classes
    - HeaderLayout: This class provides the header and its layout.
"""

from typing import Optional

from dash import dcc, html
from dash.development.base_component import Component

from lighthouse import app
from lighthouse.layouts import Layout


class HeaderLayout(Layout):
    """Provide the header layout."""

    def __call__(self, controls: Optional[Component] = None) -> html.Header:  # noqa: D102
        return html.Header(
            className=(
                "lighthouse-header navbar navbar-light sticky-top justify-content-start p-0 shadow"
            ),
            style={
                "backgroundColor": "#FFFFFF",
                "borderBottom": "4px solid var(--lighthouse-accent)",
            },
            children=[
                html.A(
                    html.Img(
                        src=app.get_asset_url("lighthouse-logo.svg"),
                        alt="Lighthouse",
                        className="d-block h-100 mw-100",
                        style={"objectFit": "contain"},
                    ),
                    className="navbar-brand me-0 px-2 px-sm-3 py-0",
                    href="#",
                    style={"minWidth": 0},
                ),
                controls,
                dcc.Location(id="matplotlib-mode-refresh", refresh=True),
            ],
        )
