import json

import httpx

from conftest import GEMINI, MISTRAL, OPENAI

MSGS = [{"role": "user", "content": "hi"}]


def sent(route, i=0):
    return json.loads(route.calls[i].request.content)


def test_passthrough_non_stream(client, mock):
    upstream = {"id": "cmpl-1", "object": "chat.completion", "choices": [{"message": {"content": "hello"}}]}
    route = mock.post(f"{OPENAI}/chat/completions").respond(json=upstream)
    resp = client.post("/v1/chat/completions", json={"model": "openai/gpt-5-nano", "messages": MSGS})
    assert resp.status_code == 200
    assert resp.json() == upstream
    assert route.calls[0].request.headers["authorization"] == "Bearer test-openai_api_key"


def test_openai_max_tokens_renamed(client, mock):
    route = mock.post(f"{OPENAI}/chat/completions").respond(json={})
    client.post("/v1/chat/completions", json={"model": "openai/gpt-5-nano", "messages": MSGS, "max_tokens": 50})
    body = sent(route)
    assert body["max_completion_tokens"] == 50
    assert "max_tokens" not in body


def test_mistral_fixups(client, mock):
    route = mock.post(f"{MISTRAL}/chat/completions").respond(json={})
    client.post(
        "/v1/chat/completions",
        json={
            "model": "mistral/mistral-small-latest",
            "messages": MSGS,
            "seed": 7,
            "max_completion_tokens": 20,
            "user": "u1",
            "stream_options": {"include_usage": True},
            "temperature": 0.3,
        },
    )
    body = sent(route)
    assert body["random_seed"] == 7
    assert "seed" not in body
    assert body["max_tokens"] == 20
    assert "max_completion_tokens" not in body
    assert "user" not in body
    assert "stream_options" not in body
    assert body["temperature"] == 0.3


def test_configured_drop_params(env, tmp_path, mock):
    from conftest import make_client

    config = """
    [providers.gemini]
    kind = "gemini"
    drop_params = ["frequency_penalty"]
    """
    route = mock.post(f"{GEMINI}/chat/completions").respond(json={})
    with make_client(tmp_path, config) as c:
        c.post("/v1/chat/completions", json={"model": "gemini/g", "messages": MSGS, "frequency_penalty": 1})
    assert "frequency_penalty" not in sent(route)


def test_stream_passthrough(client, mock):
    sse = b'data: {"choices":[{"delta":{"content":"he"}}]}\n\ndata: {"choices":[{"delta":{"content":"llo"}}]}\n\ndata: [DONE]\n\n'
    mock.post(f"{GEMINI}/chat/completions").respond(content=sse, headers={"content-type": "text/event-stream"})
    with client.stream(
        "POST", "/v1/chat/completions", json={"model": "gemini/gemini-flash", "messages": MSGS, "stream": True}
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert b"".join(resp.iter_bytes()) == sse


def test_stream_upstream_error_returns_json(client, mock):
    mock.post(f"{GEMINI}/chat/completions").respond(
        429, json=[{"error": {"code": 429, "message": "quota exceeded", "status": "RESOURCE_EXHAUSTED"}}]
    )
    resp = client.post("/v1/chat/completions", json={"model": "gemini/g", "messages": MSGS, "stream": True})
    assert resp.status_code == 429
    err = resp.json()["error"]
    assert err["message"] == "[gemini] quota exceeded"
    assert err["code"] == "429"


def test_mistral_validation_error_normalized(client, mock):
    mock.post(f"{MISTRAL}/chat/completions").respond(422, json={"detail": [{"msg": "Extra inputs are not permitted"}]})
    resp = client.post("/v1/chat/completions", json={"model": "mistral/m", "messages": MSGS})
    assert resp.status_code == 422
    assert "Extra inputs are not permitted" in resp.json()["error"]["message"]


def test_non_json_upstream_error(client, mock):
    mock.post(f"{OPENAI}/chat/completions").respond(502, text="<html>Bad gateway</html>")
    resp = client.post("/v1/chat/completions", json={"model": "openai/x", "messages": MSGS})
    assert resp.status_code == 502
    assert resp.json()["error"]["message"].startswith("[openai] <html>")


def test_timeout_is_504(client, mock):
    mock.post(f"{OPENAI}/chat/completions").mock(side_effect=httpx.ReadTimeout("slow"))
    resp = client.post("/v1/chat/completions", json={"model": "openai/x", "messages": MSGS})
    assert resp.status_code == 504
    assert resp.json()["error"]["type"] == "timeout_error"


def test_connect_error_is_502(client, mock):
    mock.post(f"{OPENAI}/chat/completions").mock(side_effect=httpx.ConnectError("refused"))
    resp = client.post("/v1/chat/completions", json={"model": "openai/x", "messages": MSGS, "stream": True})
    assert resp.status_code == 502


def test_embeddings(client, mock):
    route = mock.post(f"{MISTRAL}/embeddings").respond(json={"object": "list", "data": [{"embedding": [0.1]}]})
    resp = client.post("/v1/embeddings", json={"model": "mistral/mistral-embed", "input": "hi"})
    assert resp.status_code == 200
    assert sent(route)["model"] == "mistral-embed"


def test_anthropic_embeddings_unsupported(client):
    resp = client.post("/v1/embeddings", json={"model": "anthropic/claude-haiku-5-5", "input": "hi"})
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "unsupported_endpoint"
