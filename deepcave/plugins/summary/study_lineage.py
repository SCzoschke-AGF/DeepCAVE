"""The Study Lineage tab in Load Runs."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

import dash_bootstrap_components as dbc
from dash import ALL, Input, Output, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

from deepcave.layouts.optuna_metadata import study_metadata_url
from deepcave.utils.styled_plotty import get_color
from deepcave.utils.global_objective import OBJECTIVE_LABELS_STORE_ID
from deepcave.utils.study_lineage import (
    edit_lineage,
    objective_label,
    read_lineages,
    same_study,
    study_cards,
    study_catalog,
    topological_rows,
    update_lineages,
)

EDITOR_ACTIONS = {
    "new": ("New Lineage", "Create"),
    "create": ("Create Lineage", "Create"),
    "rename": ("Rename Lineage", "Save"),
    "delete": ("Delete Lineage", "Delete"),
    "predecessor": ("Add Predecessor", "Add"),
    "successor": ("Add Successor", "Add"),
    "sampling": ("Edit Sampling Strategy", "Save"),
    "objective": ("Edit Objective", "Save"),
    "remove-node": ("Remove from Lineage", "Remove"),
    "edit-edge": ("Edit Relationship", "Save"),
}
HIDDEN = {"display": "none"}


def lineage_layout() -> html.Div:
    """Render the persistent controls shared by all lineages."""
    return html.Div(
        [
            dcc.Store(id="lineage-change"),
            dcc.Store(id="lineage-edit"),
            dcc.Store(id="lineage-drop"),
            dcc.Store(id="lineage-inline-edit"),
            html.Div(
                [
                    dbc.Label("Lineage", html_for="lineage-select", className="visually-hidden"),
                    dbc.Select(id="lineage-select", placeholder="Choose a lineage", size="sm"),
                    dbc.Button("New Lineage", id="lineage-new", outline=True, size="sm"),
                    html.Fieldset(
                        [
                            dbc.Button(
                                "Rename",
                                id="lineage-rename",
                                color="secondary",
                                size="sm",
                                outline=True,
                            ),
                            dbc.Button(
                                "Delete",
                                id="lineage-delete",
                                color="danger",
                                size="sm",
                                outline=True,
                            ),
                        ],
                        id="lineage-actions",
                        disabled=True,
                        className="lineage-toolbar",
                    ),
                ],
                className="lineage-toolbar mb-3",
            ),
            html.Div(id="lineage-inline-error", className="text-danger mb-2", role="alert"),
            html.Div(
                [
                    html.Div(id="lineage-graph"),
                    html.Aside(
                        html.Table(
                            [
                                html.Thead(
                                    html.Tr(
                                        [
                                            html.Th("Run Name", scope="col"),
                                            html.Th("part of lineage", scope="col"),
                                        ]
                                    )
                                ),
                                html.Tbody(id="lineage-sources"),
                            ],
                            className="lineage-source-table",
                        ),
                        className="lineage-sources",
                    ),
                ],
                className="lineage-workspace",
            ),
            dbc.Modal(
                [
                    dbc.ModalHeader(dbc.ModalTitle(id="lineage-dialog-title"), close_button=False),
                    dbc.ModalBody(
                        [
                            html.Div(id="lineage-dialog-fields"),
                            html.Div(
                                id="lineage-dialog-error",
                                className="text-danger mt-2",
                                role="alert",
                            ),
                        ]
                    ),
                    dbc.ModalFooter(
                        [
                            dbc.Button(
                                "Remove Relationship",
                                id="lineage-remove-edge",
                                color="danger",
                                outline=True,
                                style=HIDDEN,
                                className="me-auto",
                            ),
                            dbc.Button(
                                "Cancel", id="lineage-cancel", color="secondary", outline=True
                            ),
                            dbc.Button(id="lineage-save"),
                        ]
                    ),
                ],
                id="lineage-dialog",
                className="lineage-dialog",
                scrollable=True,
            ),
        ],
        id="all-runs-study-lineage",
        className="study-lineage",
        style={"display": "none"},
    )


def _node_card(key: str, node: dict, card: dict | None, active: str | None = None) -> html.Div:
    study = node["study"]
    name = study["name"]
    display_name = node.get("display_name", name)
    model_family = (card or {}).get("model_family")
    sampling = node.get("sampling", (card or {}).get("sampling", []))
    count = card["successful"] if card else None
    count_label = (
        f"{count} successful {'trial' if count == 1 else 'trials'}"
        if count is not None
        else "Study unavailable"
    )
    subtitle = " · ".join([*(sampling or ["Unknown sampler"]), count_label])
    best = dict((card or {}).get("best", []))
    objective = node.get("objective")
    objectives = [objective] if objective else list(best)
    metrics = []
    for metric in objectives:
        label = node.get("objective_label") if metric == objective else None
        label = label or objective_label(metric)
        value = f"{label} {best[metric]:.4g}" if metric in best else label
        metrics.append(html.Span(value, title=metric))
    links = []
    if "optimizer" not in study:
        links.append(
            dbc.DropdownMenuItem(
                "Open Study",
                href=study_metadata_url(study["storage"], name),
                external_link=False,
                disabled=card is None,
            )
        )
    menu = dbc.DropdownMenu(
        [
            *links,
            *(
                dbc.DropdownMenuItem(
                    label, id={"type": "lineage-node", "key": key, "action": action}
                )
                for action, label in (
                    ("predecessor", "Add Predecessor"),
                    ("successor", "Add Successor"),
                    ("sampling", "Edit Sampling Strategy"),
                    ("objective", "Edit Objective"),
                    ("remove-node", "Remove from Lineage"),
                )
            ),
        ],
        align_end=True,
        caret=False,
        label=f"Actions for {display_name}",
        size="sm",
        color="link",
        toggle_class_name="lineage-node-menu-toggle",
    )
    return html.Div(
        [
            html.Span(className="lineage-study-icon", **{"aria-hidden": "true"}),
            html.Div(
                [
                    html.Div(
                        [
                            html.Label(
                                [
                                    html.Span(
                                        f"Display name for {name}", className="visually-hidden"
                                    ),
                                    dcc.Input(
                                        name="display_name",
                                        value=display_name,
                                        placeholder=name,
                                        className="lineage-study-name",
                                    ),
                                ],
                                title=f"{name} · {study['storage']}",
                            ),
                            html.Span(f"· {model_family}", className="lineage-muted")
                            if model_family
                            else None,
                        ],
                        className="lineage-study-title",
                    ),
                    html.Div(subtitle, className="lineage-muted lineage-study-details"),
                ],
                className="lineage-study-label",
            ),
            html.Div(
                metrics,
                className="lineage-best",
            ),
            menu,
        ],
        className="lineage-node",
        **{"data-node": key, "data-lineage": active or ""},
    )


def _objective_list(identifier: str, objectives: list[str]) -> html.Datalist:
    return html.Datalist(
        [html.Option(value=name, **{"data-display": objective_label(name)}) for name in objectives],
        id=identifier,
    )


def _annotation(
    key: str,
    edge: dict,
    names: dict,
    show_endpoints: bool,
    active: str | None,
    objectives: list[str],
) -> html.Div:
    parent, child = names[edge["parent"]], names[edge["child"]]
    identifier = f"lineage-objectives-{key}"
    objective = edge["objective"] or ""
    return html.Div(
        [
            (
                html.Span(f"{parent} → {child}", className="lineage-muted lineage-endpoints")
                if show_endpoints
                else None
            ),
            html.Div(
                [
                    html.Label(
                        [
                            html.Span("Description", className="visually-hidden"),
                            dcc.Textarea(
                                name="comment",
                                value=edge["comment"],
                                placeholder="descr",
                                rows=1,
                                spellCheck=False,
                                className="lineage-edge-input lineage-edge-description",
                            ),
                        ]
                    ),
                    html.Div(
                        [
                            html.Label(
                                [
                                    html.I(className="fas fa-bullseye", **{"aria-hidden": "true"}),
                                    html.Span("Guiding objective:"),
                                    html.Span(
                                        [
                                            html.Strong(
                                                objective_label(objective) if objective else "",
                                                className="lineage-edge-value",
                                                **{"aria-hidden": "true"},
                                            ),
                                            dcc.Input(
                                                name="objective",
                                                value=objective,
                                                placeholder="objective",
                                                list=identifier,
                                                autoComplete="off",
                                                className="lineage-edge-input",
                                            ),
                                        ],
                                        className="lineage-edge-choice",
                                    ),
                                ],
                                className="lineage-edge-objective",
                            ),
                            html.Label(
                                [
                                    html.Span("Selection by:"),
                                    dcc.Input(
                                        name="selection",
                                        value=edge.get("selection", ""),
                                        placeholder="Add details",
                                        autoComplete="off",
                                        spellCheck=False,
                                        className="lineage-edge-input",
                                    ),
                                ],
                                className="lineage-edge-selection",
                            ),
                        ],
                        className="lineage-edge-meta",
                    ),
                ],
                className="lineage-edge-fields",
            ),
            _objective_list(identifier, objectives),
        ],
        **{"data-edge": key, "data-lineage": active or ""},
    )


def _drop_zone(active: str | None) -> html.Div:
    return html.Div(
        html.Span("+", **{"aria-hidden": "true"}),
        className="lineage-drop-zone",
        role="region",
        title="Drop a run here",
        **{"aria-label": "Drop a run here", "data-lineage": active or ""},
    )


def lineage_graph(lineage: dict, cards: dict, active: str | None = None) -> Any:
    """Lay out topological rows with compact arrow bands between the cards."""
    nodes, edges = lineage["nodes"], lineage["edges"]
    if not nodes:
        return _drop_zone(active)

    levels = topological_rows(nodes, edges)
    positions = {
        node: (rank, lane) for rank, level in enumerate(levels) for lane, node in enumerate(level)
    }
    lanes = max(map(len, levels))
    names = {key: node.get("display_name", node["study"]["name"]) for key, node in nodes.items()}
    incoming = Counter(edge["child"] for edge in edges.values())
    outgoing = Counter(edge["parent"] for edge in edges.values())
    annotations: dict[tuple, list] = defaultdict(list)
    connectors = []
    top_bends: dict[int, int] = defaultdict(int)
    bottom_bends: dict[int, int] = defaultdict(int)
    source_ports: dict[str, int] = defaultdict(int)
    target_ports: dict[str, int] = defaultdict(int)
    rails = 0

    for key, edge in edges.items():
        parent, child = edge["parent"], edge["child"]
        start, start_lane = positions[parent]
        end, end_lane = positions[child]
        source_offset = source_ports[parent] * min(8, 16 / max(1, outgoing[parent] - 1))
        target_offset = target_ports[child] * min(8, 16 / max(1, incoming[child] - 1))
        source_ports[parent] += 1
        target_ports[child] += 1
        source = (
            f"calc(var(--lineage-gutter) + var(--lineage-lane) * {start_lane} "
            f"+ var(--lineage-port) + {source_offset}px)"
        )
        target = (
            f"calc(var(--lineage-gutter) + var(--lineage-lane) * {end_lane} "
            f"+ var(--lineage-port) + {target_offset}px)"
        )
        distant = end - start > 1
        bent = distant or start_lane != end_lane or source_offset != target_offset
        style = {
            "gridRow": f"{2 * start + 2} / {2 * end + 1}",
            "--source": source,
            "--target": target,
        }
        segments = [html.Span(className="lineage-connector-start")]
        if bent:
            top_bends[start] += 1
            style["--top-bend"] = f"{4 * top_bends[start]}px"
            style["--middle"] = target
            segments.append(html.Span(className="lineage-connector-top"))
        if distant:
            rails += 1
            bottom_bends[end - 1] += 1
            style["--middle"] = f"{5 * rails}px"
            style["--bottom-bend"] = f"{6 + 4 * bottom_bends[end - 1]}px"
            segments.extend(
                [
                    html.Span(className="lineage-connector-rail"),
                    html.Span(className="lineage-connector-bottom"),
                ]
            )
        if bent:
            segments.append(html.Span(className="lineage-connector-end"))
        connectors.append(
            html.Button(
                segments,
                id={"type": "lineage-edge", "key": key, "part": "connector"},
                n_clicks=0,
                type="button",
                tabIndex=-1,
                **{"aria-label": f"Edit relationship from {names[parent]} to {names[child]}"},
                style=style,
                className="lineage-connector" + (" lineage-connector--bent" if bent else ""),
            )
        )
        annotations[end - 1, end_lane].append(
            _annotation(
                key,
                edge,
                names,
                distant or outgoing[parent] > 1 or incoming[child] > 1,
                active,
                cards.get(child, {}).get("objectives", []),
            )
        )

    gutter = 5 * rails + 5 if rails else 0
    cells = [
        html.Div(
            _node_card(key, nodes[key], cards.get(key), active),
            style={"gridRow": 2 * rank + 1, "gridColumn": lane + 2},
            className="lineage-node-slot",
        )
        for key, (rank, lane) in positions.items()
    ]
    cells.extend(
        html.Div(
            annotations[rank, lane],
            style={
                "gridRow": 2 * rank + 2,
                "gridColumn": lane + 2,
                "--lineage-note-top": f"{4 * top_bends[rank]}px",
                "--lineage-note-bottom": f"{6 + 4 * bottom_bends[rank] if bottom_bends[rank] else 0}px",
            },
            className="lineage-notes",
        )
        for rank in range(len(levels) - 1)
        for lane in range(lanes)
        if annotations[rank, lane]
    )
    grid = html.Div(
        [
            *cells,
            *connectors,
            html.Div(
                _drop_zone(active),
                style={"gridRow": 2 * len(levels), "gridColumn": "1 / -1"},
                className="mt-2",
            ),
        ],
        className="lineage-graph-grid" + (" lineage-graph-grid--branched" if lanes > 1 else ""),
        style={
            "--lineage-gutter": f"{gutter}px",
            "--lineage-lane": f"calc((100% - var(--lineage-gutter)) / {lanes})",
            "gridTemplateColumns": f"var(--lineage-gutter) repeat({lanes}, minmax(0, 1fr))",
            "minWidth": f"{gutter + 255 * lanes}px" if lanes > 1 else None,
        },
    )
    return html.Div(grid, className="lineage-graph-scroll") if lanes > 1 else grid


def _field(name: str, label: str, component: Any, **props: Any) -> html.Fieldset:
    identifier = {"type": "lineage-field", "name": name}
    # Dropdowns don't support a label target, so give each fieldset an accessible legend.
    return html.Fieldset(
        [
            html.Legend(label, className="form-label"),
            component(id=identifier, **props),
        ],
        className="mb-2",
    )


def _study_options(studies: dict) -> list[dict]:
    counts = Counter(study["name"] for study in studies.values())
    options = []
    for key, study in sorted(studies.items(), key=lambda item: item[1]["name"].casefold()):
        name = study["name"]
        label = name if counts[name] == 1 else f"{name} · {study['storage']}"
        options.append(
            {
                "label": html.Span(label, className="lineage-study-option-label", title=label),
                "value": key,
                "search": label,
            }
        )
    return options


def _study_field(name: str, label: str, options: list[dict], **props: Any) -> html.Fieldset:
    return _field(
        name,
        label,
        dcc.Dropdown,
        options=options,
        className="lineage-study-picker",
        optionHeight=54,
        maxHeight=216,
        placeholder="Search for a study…" if options else "No studies available",
        **props,
    )


def _dialog_fields(edit: dict, lineage: dict, catalog: dict, data: dict) -> list:
    action = edit["action"]
    nodes = lineage.get("nodes", {})
    node_key = edit.get("node")
    members = {key: node["study"] for key, node in nodes.items()}
    available = {key: entry["ref"] for key, entry in catalog.items()}
    if action in ("new", "rename"):
        return [
            _field(
                "name",
                "Name",
                dbc.Input,
                value=lineage.get("name") if action == "rename" else "",
                autoFocus=True,
            )
        ]
    if action == "delete":
        return [html.P(f'Delete the lineage “{lineage["name"]}”?', className="mb-0")]
    if action == "remove-node":
        return [
            html.P(f'Remove “{members[node_key]["name"]}” and its relationships?', className="mb-0")
        ]
    if action == "objective":
        card = study_cards({node_key: nodes[node_key]}, catalog).get(node_key, {})
        return [
            html.Fieldset(
                [
                    html.Legend("Objective", className="form-label"),
                    html.Div(
                        [
                            dcc.Input(
                                id={"type": "lineage-field", "name": "objective"},
                                list="lineage-dialog-objectives",
                                className="form-control",
                                autoComplete="off",
                                value=nodes[node_key].get("objective", ""),
                                placeholder="All objectives",
                            ),
                            html.Button(
                                "×",
                                type="button",
                                className="btn btn-outline-secondary lineage-objective-clear",
                                title="Clear objective",
                                **{"aria-label": "Clear objective"},
                            ),
                        ],
                        className="d-flex gap-2",
                    ),
                ],
                className="mb-2",
            ),
            _field(
                "objective_label",
                "Label (optional)",
                dbc.Input,
                value=nodes[node_key].get("objective_label", ""),
            ),
            _objective_list("lineage-dialog-objectives", card.get("objectives", [])),
        ]
    if action == "sampling":
        card = study_cards({node_key: nodes[node_key]}, catalog).get(node_key, {})
        values = nodes[node_key].get("sampling", card.get("sampling", []))
        return [
            _field(
                "strategies",
                "Sampling strategies (comma-separated)",
                dbc.Input,
                autoFocus=True,
                value=", ".join(values),
                placeholder="Random Search, TPE, Coverage-guided",
            )
        ]

    edge = lineage["edges"].get(edit.get("edge"), {})
    if action == "edit-edge":
        options = _study_options(members)
        fields = [
            _study_field("parent", "Parent Study", options, value=edge["parent"]),
            _study_field("child", "Child Study", options, value=edge["child"]),
        ]
    else:
        options = _study_options(
            {key: ref for key, ref in {**available, **members}.items() if key != node_key}
        )
        label = "Parent Study" if action == "predecessor" else "Child Study"
        fields = [_study_field("study", label, options)]
    metrics = {json.loads(metric["value"])[1] for metric in data.get("metrics", [])}
    if edge.get("objective"):
        metrics.add(edge["objective"])
    for card in study_cards(nodes, catalog).values():
        metrics.update(card.get("objectives", []))
    fields.extend(
        [
            _field("comment", "Comment", dbc.Textarea, value=edge.get("comment", ""), rows=2),
            _field(
                "objective",
                "Guiding Objective",
                dcc.Input,
                list="lineage-dialog-objectives",
                className="form-control",
                autoComplete="off",
                value=edge.get("objective") or "",
            ),
            _field(
                "selection",
                "Selection by",
                dcc.Input,
                className="form-control",
                spellCheck=False,
                value=edge.get("selection", ""),
            ),
            _objective_list("lineage-dialog-objectives", sorted(metrics, key=str.casefold)),
        ]
    )
    return fields


def _selected_catalog(data: dict | None, paths: list[str] | None) -> dict:
    selected = set(paths or [])
    return study_catalog([row for row in (data or {}).get("rows", []) if row["id"] in selected])


def _source_runs(catalog: dict, nodes: dict, lineages: dict) -> list:
    if not catalog:
        return [
            html.Tr(
                html.Td("Select runs in All Studies.", colSpan=2, className="lineage-source-empty")
            )
        ]
    rows = []
    for index, (key, entry) in enumerate(catalog.items()):
        ref = entry["ref"]
        in_active_lineage = key in nodes
        memberships = [
            html.Div(lineage["name"])
            for lineage in lineages.values()
            if key in lineage["nodes"] and same_study(ref, lineage["nodes"][key]["study"])
        ]
        button = html.Button(
            [
                html.Span(
                    className="lineage-source-dot",
                    style={"backgroundColor": get_color(index % 10)},
                    **{"aria-hidden": "true"},
                ),
                html.Span(ref["name"]),
            ],
            className="lineage-source-run",
            type="button",
            disable_n_clicks=True,
            title=(
                "Already in this lineage"
                if in_active_lineage
                else "Drag into the lineage or click to add"
            ),
            disabled=in_active_lineage,
            draggable="false" if in_active_lineage else "true",
            **{"data-study": key},
        )
        rows.append(
            html.Tr(
                [html.Td(button), html.Td(memberships or "—", className="lineage-source-memberships")]
            )
        )
    return rows


def register_lineage_callbacks(app: Any, cache_filename: Callable[[], Path]) -> None:
    """Wire the graph and its single editor dialog into the Load Runs callbacks."""

    @app.callback(
        Output("lineage-create", "style"),
        Input("general-selected-runs", "data"),
    )
    def show_create_lineage(paths: list | None) -> dict:
        return {} if paths else HIDDEN

    @app.callback(
        Output("all-runs-tabs", "active_tab"),
        Input("lineage-create", "n_clicks"),
        prevent_initial_call=True,
    )
    def show_lineage_tab(clicks: int | None) -> str:
        if not clicks:
            raise PreventUpdate
        return "study-lineage"

    @app.callback(
        Output("lineage-select", "options"),
        Output("lineage-select", "value"),
        Output("lineage-graph", "children"),
        Output("lineage-sources", "children"),
        Output("lineage-actions", "disabled"),
        Input("all-runs-tabs", "active_tab"),
        Input("lineage-select", "value"),
        Input("all-runs-data", "data"),
        Input("general-selected-runs", "data"),
        Input("lineage-change", "data"),
        Input(OBJECTIVE_LABELS_STORE_ID, "data"),
    )
    def render_lineage(
        tab: str,
        selected: str | None,
        data: dict | None,
        paths: list | None,
        change: dict | None,
        _labels: dict | None = None,
    ) -> tuple:
        if tab != "study-lineage":
            raise PreventUpdate
        lineages = read_lineages(cache_filename())
        if change and "lineage-change.data" in ctx.triggered_prop_ids:
            selected = change.get("active")
        active = selected if selected in lineages else next(iter(lineages), None)
        options = [{"label": item["name"], "value": key} for key, item in lineages.items()]
        lineage = lineages.get(active, {"nodes": {}, "edges": {}})
        nodes = lineage["nodes"]
        catalog = study_catalog((data or {}).get("rows", []))
        graph = lineage_graph(lineage, study_cards(nodes, catalog), active)
        return (
            options,
            active,
            graph,
            _source_runs(_selected_catalog(data, paths), nodes, lineages),
            active is None,
        )

    @app.callback(
        Output("lineage-change", "data", allow_duplicate=True),
        Output("lineage-inline-error", "children"),
        Input("lineage-drop", "data"),
        Input("lineage-inline-edit", "data"),
        State("all-runs-data", "data"),
        State("general-selected-runs", "data"),
        prevent_initial_call=True,
    )
    def save_lineage_inline(
        drop: dict | None, detail: dict | None, data: dict | None, paths: list[str] | None
    ) -> tuple:
        is_drop = ctx.triggered_id == "lineage-drop"
        event = drop if is_drop else detail
        if not event:
            raise PreventUpdate
        edit = {"lineage": event["lineage"] or None}
        if is_drop:
            edit["action"] = "append"
            fields = {"study": event["study"]}
            catalog = _selected_catalog(data, paths)
        else:
            if "node" in event:
                edit.update(action="display-name", node=event["node"])
            else:
                edit.update(action="edge-detail", edge=event["edge"], field=event["field"])
            fields = {event["field"]: event["value"]}
            catalog = {}
        try:
            active = update_lineages(
                cache_filename(), lambda lineages: edit_lineage(lineages, edit, fields, catalog)
            )
        except (ValueError, OSError) as error:
            return no_update, str(error)
        if is_drop or edit["action"] == "display-name":
            return {"active": active, "revision": uuid4().hex}, ""
        return no_update, ""

    @app.callback(
        Output("lineage-dialog", "is_open"),
        Output("lineage-dialog-title", "children"),
        Output("lineage-dialog-fields", "children"),
        Output("lineage-save", "children"),
        Output("lineage-save", "color"),
        Output("lineage-remove-edge", "style"),
        Output("lineage-edit", "data"),
        Output("lineage-change", "data"),
        Output("lineage-dialog-error", "children"),
        Input("lineage-create", "n_clicks"),
        Input("lineage-new", "n_clicks"),
        Input("lineage-rename", "n_clicks"),
        Input("lineage-delete", "n_clicks"),
        Input({"type": "lineage-node", "key": ALL, "action": ALL}, "n_clicks"),
        Input({"type": "lineage-edge", "key": ALL, "part": ALL}, "n_clicks"),
        Input("lineage-save", "n_clicks"),
        Input("lineage-remove-edge", "n_clicks"),
        Input("lineage-cancel", "n_clicks"),
        State("lineage-select", "value"),
        State("all-runs-data", "data"),
        State("lineage-edit", "data"),
        State({"type": "lineage-field", "name": ALL}, "id"),
        State({"type": "lineage-field", "name": ALL}, "value"),
        prevent_initial_call=True,
    )
    def lineage_dialog(
        _create: int,
        _new: int,
        _rename: int,
        _delete: int,
        _nodes: list,
        _edges: list,
        _save: int,
        _remove: int,
        _cancel: int,
        active: str | None,
        data: dict | None,
        edit: dict | None,
        field_ids: list,
        values: list,
    ) -> tuple:
        trigger = ctx.triggered_id
        if not ctx.triggered or not ctx.triggered[0]["value"]:
            raise PreventUpdate
        close = (False, no_update, no_update, no_update, no_update, HIDDEN, None)
        if trigger == "lineage-cancel":
            return (*close, no_update, "")

        data = data or {}
        catalog = study_catalog(data.get("rows", []))
        if trigger in ("lineage-save", "lineage-remove-edge"):
            if not edit:
                raise PreventUpdate
            if trigger == "lineage-remove-edge":
                edit = {**edit, "action": "remove-edge"}
            fields = {field["name"]: value for field, value in zip(field_ids, values)}
            try:
                updated = update_lineages(
                    cache_filename(),
                    lambda lineages: edit_lineage(lineages, edit, fields, catalog),
                )
            except (ValueError, OSError) as error:
                return (*([no_update] * 8), str(error))
            return (*close, {"active": updated, "revision": uuid4().hex}, "")

        lineages = read_lineages(cache_filename())
        lineage = lineages.get(active, {})
        edit = {"lineage": active}
        if isinstance(trigger, dict):
            if trigger["type"] == "lineage-node":
                action = trigger["action"]
                edit["node"] = trigger["key"]
                if edit["node"] not in lineage.get("nodes", {}):
                    raise PreventUpdate
            else:
                action = "edit-edge"
                edit["edge"] = trigger["key"]
                if edit["edge"] not in lineage.get("edges", {}):
                    raise PreventUpdate
        else:
            action = trigger.removeprefix("lineage-")
        if not lineage and action not in ("new", "create"):
            raise PreventUpdate
        edit["action"] = "new" if action == "create" else action
        title, label = EDITOR_ACTIONS[action]
        fields = _dialog_fields(edit, lineage, catalog, data)
        color = "danger" if action in ("delete", "remove-node") else "primary"
        return (
            True,
            title,
            fields,
            label,
            color,
            {} if action == "edit-edge" else HIDDEN,
            edit,
            no_update,
            "",
        )
