import json
import logging

import httpx

from conftest import ANTHROPIC, GEMINI, LOCAL, MISTRAL, OPENAI, make_client


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["providers"] == ["anthropic", "gemini", "local", "mistral", "openai"]


def test_unknown_provider_is_404_in_openai_shape(client):
    resp = client.post("/v1/chat/completions", json={"model": "nope/x", "messages": []})
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "model_not_found"


def test_missing_model_is_400(client):
    resp = client.post("/v1/chat/completions", json={"messages": []})
    assert resp.status_code == 400
    assert resp.json()["error"]["param"] == "model"


def test_invalid_json_is_400(client):
    resp = client.post("/v1/chat/completions", content=b"{nope", headers={"content-type": "application/json"})
    assert resp.status_code == 400


def test_alias_routes_to_target(client, mock):
    route = mock.post(f"{GEMINI}/chat/completions").respond(json={"id": "x", "choices": []})
    resp = client.post("/v1/chat/completions", json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]})
    assert resp.status_code == 200
    assert json.loads(route.calls[0].request.content)["model"] == "gemini-flash"


def test_model_with_slashes_keeps_rest(client, mock):
    route = mock.post(f"{LOCAL}/chat/completions").respond(json={"choices": []})
    client.post("/v1/chat/completions", json={"model": "local/org/model-7b", "messages": []})
    assert json.loads(route.calls[0].request.content)["model"] == "org/model-7b"
    # openai_compatible without api_key_env sends no Authorization header
    assert "authorization" not in route.calls[0].request.headers


def test_default_provider(env, tmp_path, mock):
    config = """
    [server]
    default_provider = "mistral"
    [providers.mistral]
    kind = "mistral"
    """
    route = mock.post(f"{MISTRAL}/chat/completions").respond(json={"choices": []})
    with make_client(tmp_path, config) as c:
        resp = c.post("/v1/chat/completions", json={"model": "mistral-small-latest", "messages": []})
    assert resp.status_code == 200
    assert json.loads(route.calls[0].request.content)["model"] == "mistral-small-latest"


def test_router_api_key(env, tmp_path, monkeypatch, mock):
    monkeypatch.setenv("ROUTER_API_KEY", "secret")
    mock.post(f"{OPENAI}/chat/completions").respond(json={"choices": []})
    with make_client(tmp_path) as c:
        body = {"model": "openai/gpt-5-nano", "messages": []}
        assert c.post("/v1/chat/completions", json=body).status_code == 401
        assert c.post("/v1/chat/completions", json=body, headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert c.post("/v1/chat/completions", json=body, headers={"Authorization": "Bearer secret"}).status_code == 200
        assert c.get("/health").status_code == 200  # health stays open


def test_models_aggregates_and_tolerates_failures(client, mock):
    mock.get(f"{MISTRAL}/models").respond(json={"data": [{"id": "mistral-small-latest"}]})
    mock.get(f"{GEMINI}/models").respond(json={"data": [{"id": "models/gemini-flash"}]})
    mock.get(f"{OPENAI}/models").respond(500, json={"error": {"message": "boom"}})
    mock.get(f"{ANTHROPIC}/models").respond(
        json={
            "data": [{"type": "model", "id": "claude-haiku-5-5", "display_name": "Claude Haiku 5.5"}],
            "has_more": False,
        }
    )
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    ids = [m["id"] for m in resp.json()["data"]]
    assert ids == [
        "fast",
        "claude",
        "mistral/mistral-small-latest",
        "gemini/gemini-flash",
        "anthropic/claude-haiku-5-5",
        "local/qwen3-8b",
    ]
    assert resp.json()["object"] == "list"


def test_anthropic_models_pagination(client, mock):
    mock.get(f"{MISTRAL}/models").respond(json={"data": []})
    mock.get(f"{GEMINI}/models").respond(json={"data": []})
    mock.get(f"{OPENAI}/models").respond(json={"data": []})
    route = mock.get(f"{ANTHROPIC}/models")
    route.side_effect = [
        httpx.Response(200, json={"data": [{"id": "a"}], "has_more": True, "last_id": "a"}),
        httpx.Response(200, json={"data": [{"id": "b"}], "has_more": False, "last_id": "b"}),
    ]
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert "anthropic/a" in ids
    assert "anthropic/b" in ids
    assert route.calls[1].request.url.params["after_id"] == "a"
    assert route.calls[0].request.headers["x-api-key"] == "test-anthropic_api_key"


def test_get_single_model(client):
    assert client.get("/v1/models/gemini/gemini-flash").json()["owned_by"] == "gemini"
    assert client.get("/v1/models/unknown").status_code == 404


def test_unsupported_endpoint(client):
    resp = client.post("/v1/responses", json={})
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "unsupported_endpoint"


def test_client_model_name_cannot_forge_log_lines(client, mock, caplog):
    mock.post(f"{OPENAI}/chat/completions").respond(json={"choices": []})
    # CR/LF would start a fake log entry; ESC [2J would clear an operator's terminal.
    model = "openai/gpt\x1b[2J\r\nINFO api_router: forged\u2028entry"
    with caplog.at_level(logging.INFO, logger="api_router"):
        client.post("/v1/chat/completions", json={"model": model, "messages": []})
    chat_lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("chat ")]
    escaped = "openai/gpt\\x1b[2J\\r\\nINFO api_router: forged\\u2028entry"
    assert chat_lines == [f"chat {escaped} -> {escaped}"]
