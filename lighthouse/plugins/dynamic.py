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
# Dynamic

This module provides a plugin class for a dynamic plugin.

Register and handle callbacks.

## Classes
    - DynamicPlugin: This class provides a dynamic plugin object.
"""

from abc import ABC
from typing import Any, Callable, Dict, List, Optional, Tuple

from dash.dependencies import Input, Output, State
from dash.development.base_component import Component

from lighthouse import interactive
from lighthouse.plugins import Plugin
from lighthouse.runs import AbstractRun


class DynamicPlugin(Plugin, ABC):
    """
    Provide a dynamic plugin object.

    Register and handle callbacks.

    Properties
    ----------
    outputs : List[Tuple[str, str]]
        The registered outputs.
    inputs : List[Tuple[str, str, bool, Any]]
        The registered inputs.
    id : str
        The identifier of the Plugin.
    logger : Logger
        The logger for debugging information.
    use_cache : bool
        Defines whether to use the cache.
    raw_outputs : Dict[str, Any]
        A dictionary of the raw outputs.
    output_view_inputs : Tuple[Tuple[str, str, str], ...]
        External inputs passed only to ``load_outputs`` and excluded from processing caches.
    output_view_states : Tuple[Tuple[str, str, str], ...]
        External state read on regular updates and passed only to ``load_outputs``.
    """

    use_cache = True
    # Read-only inputs which redraw ``load_outputs`` without invalidating processed data.
    # Entries are ``(cleaned_input_name, component_id, component_property)``.
    output_view_inputs: Tuple[Tuple[str, str, str], ...] = ()
    output_view_states: Tuple[Tuple[str, str, str], ...] = ()

    def __init__(self) -> None:
        super().__init__()

    @interactive
    def register_callbacks(self) -> None:
        """
        Register basic callbacks for the plugin.

        Following callbacks are registered:
        - If inputs changes, the changes are pasted back.
          This is in particular interest if input dependencies are used.
        - Callback to be redirected to the config if clicked on it.
        """
        super().register_callbacks()
        self._register_output_callbacks()

    def _register_output_callbacks(self) -> None:
        """Register the default callback for all outputs."""
        self._register_cached_output_callback()

    def _apply_global_main_objectives(
        self, inputs: Dict[str, Any], runs: List[AbstractRun], state: Any
    ) -> Dict[str, Dict[str, Any]]:
        """Apply the sidebar objective and return any run-specific input overrides."""
        for index, run in enumerate(runs):
            self.apply_global_main_objective(inputs, run, state, include_cache_signature=index == 0)
        return {}

    def _register_cached_output_callback(
        self,
        output_ids: Optional[Tuple[str, ...]] = None,
        process: Optional[Callable[[AbstractRun, Dict[str, Any]], Dict[str, Any]]] = None,
        render: Optional[Callable[..., Any]] = None,
    ) -> None:
        """Register a cached output callback, optionally for a subset of the plugin's outputs."""
        from lighthouse import app, c, rc

        outputs = []
        for id, attribute in self.outputs:
            if output_ids is None or id in output_ids:
                outputs.append(Output(self.get_internal_output_id(id), attribute))
        process_run = process if process is not None else self.process
        render_outputs = render if render is not None else self._process_raw_outputs

        inputs = [
            Input(self.get_internal_id("update-button"), "n_clicks"),
            Input("global-run-selector", "value"),
        ]
        for id, attribute, _, _ in self.inputs:
            inputs.append(Input(self.get_internal_input_id(id), attribute))
        if self.main_objective_input is not None:
            inputs.append(Input("global-main-objective-state", "data"))
        for _, component_id, component_property in self.output_view_inputs:
            inputs.append(Input(component_id, component_property))
        states = [
            State(component_id, component_property)
            for _, component_id, component_property in self.output_view_states
        ]

        # Register updates from inputs
        @app.callback(outputs, inputs, states)  # type: ignore
        def plugin_output_update(_: Any, global_run_id: str, *inputs_list: str) -> Any:
            """
            Update the outputs.

            Parameters
            ----------
            *inputs_list
                Input values from user.

            Returns
            -------
            Any
                The raw outputs.
            """
            # Map the list `inputs_list` to a dict s.t.
            # it's easier to access them.
            view_inputs: Dict[str, Any] = {}
            if self.output_view_states:
                state_values = inputs_list[-len(self.output_view_states) :]
                inputs_list = inputs_list[: -len(self.output_view_states)]
                view_inputs.update(
                    {
                        name: value
                        for (name, _, _), value in zip(self.output_view_states, state_values)
                    }
                )
            if self.output_view_inputs:
                view_values = inputs_list[-len(self.output_view_inputs) :]
                inputs_list = inputs_list[: -len(self.output_view_inputs)]
                view_inputs.update(
                    {
                        name: value
                        for (name, _, _), value in zip(self.output_view_inputs, view_values)
                    }
                )

            global_objective_state = None
            if self.main_objective_input is not None:
                global_objective_state = inputs_list[-1]
                inputs_list = inputs_list[:-1]
            inputs = self._list_to_dict(list(inputs_list), input=True)
            if any(
                cast_type is not None and inputs.get(input_id, {}).get(attribute) is None
                for input_id, attribute, _filter, cast_type in self.inputs
            ):
                # Dynamic layouts are inserted before their dependency callback has populated all
                # controls. Never calculate an intermediate Run/Objective/parameter combination.
                from dash.exceptions import PreventUpdate

                raise PreventUpdate
            inputs["run"] = {"value": global_run_id}
            runs = self.get_selected_runs(inputs, global_objective_state)
            run_input_overrides = self._apply_global_main_objectives(
                inputs, runs, global_objective_state
            )
            self.check_runs_compatibility(runs)

            raw_outputs = {}
            inputs_key = self._dict_as_key(inputs, remove_filters=True)
            cleaned_inputs = self._clean_inputs(inputs)
            for run in runs:
                overrides = run_input_overrides.get(run.id)
                run_inputs = {**inputs, **overrides} if overrides else inputs
                run_key = (
                    self._dict_as_key(run_inputs, remove_filters=True) if overrides else inputs_key
                )
                run_outputs = rc.get(run, self.id, run_key) if self.use_cache else None
                if run_outputs is None:
                    self.logger.debug(f"Process {run.name}.")
                    run_outputs = process_run(
                        run, self._clean_inputs(run_inputs) if overrides else cleaned_inputs
                    )

                    # Cache it
                    if self.use_cache:
                        rc.set(run, self.id, run_key, value=run_outputs)
                else:
                    self.logger.debug(f"Found outputs from {run.name} in cache.")

                raw_outputs[run.id] = run_outputs

            # Save for modal
            self.raw_outputs = raw_outputs

            # Cache last inputs
            c.set("last_inputs", self.id, value=inputs)

            return render_outputs(inputs, raw_outputs, runs, view_inputs)

    @interactive
    def __call__(self) -> List[Component]:  # type: ignore
        """
        Return the components for the plugin.

        Basically, all blocks and elements of the plugin are stacked-up here.

        Returns
        -------
        List[Component]
            Layout as list of components.
        """
        return super().__call__(False)
