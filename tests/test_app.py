"""Application callback registration preserves Dash's circular synchronization."""

from dash import Input, Output, dcc, html

from deepcave import get_app


def test_duplicate_outputs_preserve_circular_callbacks_without_proxy_stores():
    app = get_app("Callback regression")
    app.layout = html.Div([dcc.Store(id="selection"), dcc.Store(id="source")])

    @app.callback(Output("selection", "data"), Input("selection", "data"))
    def normalize(value):
        return value

    @app.callback(Output("selection", "data"), Input("source", "data"))
    def initialize(value):
        return value

    client = app.server.test_client()
    response = client.get("/_dash-dependencies")
    assert response.status_code == 200
    callbacks = response.get_json()
    assert len(callbacks) == 2
    assert all(callback["output"].startswith("selection.data@") for callback in callbacks)
    assert all(not callback["prevent_initial_call"] for callback in callbacks)
    assert callbacks[0]["inputs"] == [{"id": "selection", "property": "data"}]
    assert callbacks[1]["inputs"] == [{"id": "source", "property": "data"}]

    for callback, component_id in zip(callbacks, ("selection", "source")):
        response = client.post(
            "/_dash-update-component",
            json={
                "output": callback["output"],
                "outputs": {"id": "selection", "property": "data"},
                "inputs": [{"id": component_id, "property": "data", "value": "chosen"}],
                "state": [],
                "changedPropIds": [f"{component_id}.data"],
            },
        )
        assert response.status_code == 200
        assert response.get_json()["response"]["selection"]["data"] == "chosen"
