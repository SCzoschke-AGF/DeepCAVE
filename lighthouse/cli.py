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
# CLI

This module defines command-line options using flags.

This includes the entry point for the programs execution.
"""

from typing import Any

import multiprocessing
import subprocess
import sys
from pathlib import Path

from absl import app, flags

from lighthouse.utils.configs import parse_config
from lighthouse.utils.redis import is_redis_available

FLAGS = flags.FLAGS
flags.DEFINE_boolean("open", False, "Opens Lighthouse directly in the browser.")
flags.DEFINE_integer(
    "n_workers",
    1,
    "How many workers should be specified. In your case, the maximum number of workers should be "
    f"{multiprocessing.cpu_count() - 1}.",
)
flags.DEFINE_string("config", None, "Filename to a user-specific config.")
flags.DEFINE_string(
    "get_config_value", None, "Prints the value of a given config key. Useful for bash scripts."
)
flags.DEFINE_boolean(
    "check_redis",
    False,
    "Checks whether the configured Redis server is reachable.",
)


def execute(_: Any) -> None:
    """Entry point for the programs execution."""
    config_name = FLAGS.config
    if config_name is not None:
        config_name = str(config_name)

    if (config_key := FLAGS.get_config_value) is not None:
        config = parse_config(config_name)
        print(getattr(config, config_key))
        return

    if FLAGS.check_redis:
        config = parse_config(config_name)
        if is_redis_available(config.REDIS_ADDRESS, config.REDIS_PORT):
            print("Redis connection successful.")
            return

        print(
            "Error: Redis is not reachable using the configured REDIS_ADDRESS and REDIS_PORT.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    HERE = Path(__file__).parent

    start = HERE / "start.sh"
    open = "true" if FLAGS.open else "false"
    n_workers = str(FLAGS.n_workers)

    if FLAGS.config is not None:
        return_code = subprocess.call([start, open, n_workers, str(FLAGS.config)])
    else:
        return_code = subprocess.call([start, open, n_workers])

    raise SystemExit(return_code)


def main() -> None:
    """Call the execute function."""
    try:
        app.run(execute)
    except KeyboardInterrupt:
        exit("KeyboardInterrupt.")
