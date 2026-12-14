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
# Lighthouse

This module is used to initialize and set up the configuration for the Lighthouse framework.

The Dash application gets created.
"""

from typing import Any, Callable, TypeVar, cast

import os
import sys
import warnings
from functools import wraps
from pathlib import Path

version = "1.4.1"

_exec_file = sys.argv[0]
_exec_files = ["server.py", "worker.py"]

ROOT_DIR = Path(__file__).parent


def get_app(title: str) -> Any:
    """
    Get the Dash Proxy.

    Parameters
    ----------
    title : str
        The title of the application.

    Returns
    -------
    DashProxy
        The dash proxy.
    """
    from dash_extensions.enrich import (
        DashProxy,
        DashTransform,
        NoOutputTransform,
        TriggerTransform,
    )

    class NativeDuplicateOutputs(DashTransform):
        """Keep circular callbacks intact when several callbacks share an output."""

        def apply(self, callbacks: Any, clientside_callbacks: Any) -> Any:
            outputs: dict = {}
            for callback in callbacks + clientside_callbacks:
                for output in callback.outputs:
                    outputs.setdefault(str(output), []).append(output)
            for shared in outputs.values():
                if len(shared) > 1:
                    for output in shared:
                        output.allow_duplicate = True
            return callbacks, clientside_callbacks

    app = DashProxy(
        __name__,
        title=title,
        update_title="",
        compress=True,
        suppress_callback_exceptions=True,
        prevent_initial_callbacks="initial_duplicate",
        transforms=[
            # enable use of Trigger objects
            TriggerTransform(),
            # makes it possible to target an output multiple times in callbacks
            NativeDuplicateOutputs(),
            # enable use of ServersideOutput objects
            # ServersideOutputTransform(),
            # enable callbacks without output
            NoOutputTransform(),
            # makes it possible to skip callback invocations while a callback is running
            # BlockingCallbackTransform(),
            # makes it possible to write log messages to a Dash component
            # LogTransform(),
        ],
    )
    # Load the sidebar dropdowns with the page's versioned scripts.
    app.scripts.append_script(
        {"namespace": "dash", "relative_package_path": "dcc/async-dropdown.js"}
    )
    return app


if any(file in _exec_file for file in _exec_files):
    from lighthouse.custom_queue import Queue
    from lighthouse.runs.handler import RunHandler
    from lighthouse.runs.objective import Objective
    from lighthouse.utils.cache import Cache
    from lighthouse.utils.configs import parse_config
    from lighthouse.utils.notification import Notification
    from lighthouse.utils.run_caches import RunCaches

    # Get config
    config_name = None
    if "--config" in sys.argv:
        config_name = sys.argv[sys.argv.index("--config") + 1]
    config = parse_config(config_name)

    # Create app
    app = get_app(config.TITLE)
    queue = Queue(config.REDIS_ADDRESS, config.REDIS_PORT)

    if "server.py" in _exec_file:
        # Meta cache
        c = Cache(
            filename=config.CACHE_DIR / "meta.json",
            defaults=config.META_DEFAULT,
            debug=config.DEBUG,
        )

        # Set working directory to current directory
        if c.get("working_dir") is None:
            c.set("working_dir", value=os.getcwd())

        # Run caches
        rc = RunCaches(config)

        # Supress warnings during initializing run handler to avoid showing warnings with respect
        # to previously loaded runs
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            # Run Handler
            run_handler = RunHandler(c, rc)

        # Notifications
        notification = Notification()

    __all__ = [
        "version",
        "app",
        "queue",
        "c",
        "rc",
        "run_handler",
        "notification",
        "config",
        "Objective",
    ]
else:
    try:
        from lighthouse.runs.objective import Objective  # noqa
        from lighthouse.utils.configs import parse_config
        from lighthouse.utils.notification import Notification

        config_name = None
        if "--config" in sys.argv:
            config_name = sys.argv[sys.argv.index("--config") + 1]
        config = parse_config(config_name)

        # Notifications
        notification = Notification()

        __all__ = ["version", "Objective", "notification", "config"]
    except ModuleNotFoundError:
        __all__ = ["version"]


_api_mode = False if "app" in globals() else True

# This TypeVar is necessary to ensure that the decorator works with arbitrary signatures.
F = TypeVar("F", bound=Callable[..., Any])


def interactive(func: F) -> F:
    """
    Define the interactive decorator.

    Parameters
    ----------
    func : F
        The function to be decorated.

    Returns
    -------
    F
        The decorated function.
    """

    @wraps(func)
    def inner(*args: Any, **kwargs: Any) -> Any:
        """
        Inner function of the decorator.

        Parameters
        ----------
        *args : Any
            Arguments to be passed to the wrap function.
        **kwargs : Any
            Keyword arguments to be passed to the wrap function.

        Returns
        -------
        Any
            The result of the function.
        """
        if _api_mode:
            return

        return func(*args, **kwargs)

    return cast(F, inner)
