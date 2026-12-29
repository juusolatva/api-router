"""Regression tests for issues found in code review."""

import asyncio
import json
import os

import httpx
import pytest
from fastapi.testclient import TestClient

from api_router.config import ConfigError, ProviderConfig, load_config, load_dotenv
from api_router.errors import RouterError
from api_router.providers.anthropic import StreamTranslator, TurnCache, build_request
from api_router.providers.base import iter_sse_data
from api_router.providers.openai_compat import OpenAICompatProvider

from conftest import ANTHROPIC, GEMINI, MISTRAL, OPENAI, make_client

CFG = ProviderConfig(name="anthropic", kind="anthropic", base_url=ANTHROPIC, api_key="k")


# -- SSE parsing ------------------------------------------------------------------


class ChunkStream(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


def parse(chunks):
    async def run():
        resp = httpx.Response(200, stream=ChunkStream(chunks))
        return [item async for item in iter_sse_data(resp)]

    return asyncio.run(run())


def test_sse_unicode_separators_stay_inside_data():
    payload = json.dumps({"t": "a b\u0085c\x0bd"}, ensure_ascii=False)
    assert parse([f"data: {payload}\n\n".encode()]) == [(None, payload)]


def test_sse_crlf_split_across_chunks_and_multibyte_split():
    text = "event: x\r\ndata: héllo\r\n\r\n".encode()
    cut = text.index(b"\r\n") + 1  # split between CR and LF
    mb = text.index("é".encode()) + 1  # split inside a UTF-8 sequence
    assert parse([text[:cut], text[cut:mb], text[mb:]]) == [("x", "héllo")]


def test_sse_unterminated_event_discarded():
    assert parse([b"data: one\n\ndata: two"]) == [(None, "one")]


# -- model listing ------------------------------------------------------------------


def test_models_survive_garbage_and_back_off(client, mock):
    mock.get(f"{MISTRAL}/models").respond(200, text="<html>login</html>")
    gemini = mock.get(f"{GEMINI}/models").respond(200, json=[1, 2])
    mock.get(f"{OPENAI}/models").respond(200, json={"data": [{"id": 5}, {"id": "gpt-5-nano"}]})
    mock.get(f"{ANTHROPIC}/models").mock(side_effect=httpx.ConnectError("down"))
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    ids = [m["id"] for m in resp.json()["data"]]
    assert "openai/gpt-5-nano" in ids
    assert "local/qwen3-8b" in ids
    client.get("/v1/models")
    assert gemini.call_count == 1  # failed provider is not retried immediately


def test_request_timeout_keeps_short_connect_timeout():
    provider = OpenAICompatProvider(ProviderConfig(name="p", kind="openai", base_url=OPENAI, timeout=120))
    timeout = provider.timeout()
    assert timeout.connect == 10.0
    assert timeout.read == 120


# -- security and HTTP behaviour --------------------------------------------------------------


def test_foreign_host_header_rejected(client):
    resp = client.get("/v1/models", headers={"host": "evil.example.com"})
    assert resp.status_code == 403


def test_allowed_hosts_wildcard(env, tmp_path, mock):
    mock.get(f"{OPENAI}/models").respond(json={"data": []})
    config = '[server]\nallowed_hosts = ["*"]\n[providers.openai]\nkind = "openai"\n'
    with make_client(tmp_path, config) as c:
        assert c.get("/v1/models", headers={"host": "my-pc.lan:4000"}).status_code == 200


def test_post_requires_json_content_type(client):
    resp = client.post(
        "/v1/chat/completions",
        content=json.dumps({"model": "openai/x", "messages": []}),
        headers={"content-type": "text/plain"},
    )
    assert resp.status_code == 415


def test_cors_preflight_when_configured(env, tmp_path, monkeypatch):
    monkeypatch.setenv("ROUTER_API_KEY", "secret")
    config = '[server]\ncors_origins = ["http://localhost:3000"]\n[providers.openai]\nkind = "openai"\n'
    with make_client(tmp_path, config) as c:
        resp = c.options(
            "/v1/chat/completions",
            headers={"origin": "http://localhost:3000", "access-control-request-method": "POST"},
        )
    assert resp.status_code == 200
    assert resp.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_not_found_outside_v1_is_openai_shaped(client):
    resp = client.get("/nope")
    assert resp.status_code == 404
    assert "error" in resp.json()


# -- config ----------------------------------------------------------------------------


def write(tmp_path, text):
    path = tmp_path / "c.toml"
    path.write_text(text)
    return path


@pytest.mark.parametrize(
    "text",
    [
        '[providers.local]\nkind = "openai_compatible"\nbase_url = "http://x"\nmodels = "gpt-4o"\n',
        '[providers.local]\nkind = "openai_compatible"\nbase_url = "http://x"\ndrop_params = "user"\n',
        '[server]\nport = "abc"\n',
        "[server]\nmax_request_mb = 0\n",
        "[server]\nmax_request_mb = nan\n",
        "[server]\nmax_request_mb = inf\n",
        'providers = ["x"]\n',
        '[providers.local]\nkind = "openai_compatible"\nbase_url = "http://x"\ntimeout = "slow"\n',
    ],
)
def test_config_type_errors(tmp_path, text):
    path = write(tmp_path, text)
    with pytest.raises(ConfigError):
        load_config(path)


def test_empty_providers_table_enables_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    assert load_config(write(tmp_path, "[providers]\n")).providers == {}


def test_dotenv_bom_and_inline_comments(tmp_path, monkeypatch):
    names = ("BOM_KEY", "INLINE", "QUOTED_COMMENT", "HASH_IN_VALUE")
    for name in names:
        monkeypatch.delenv(name, raising=False)
    env = tmp_path / ".env"
    env.write_text(
        'BOM_KEY=1\nINLINE=abc  # prod key\nQUOTED_COMMENT="k v" # note\nHASH_IN_VALUE=a#b\n', encoding="utf-8-sig"
    )
    load_dotenv(env)
    try:
        assert os.environ["BOM_KEY"] == "1"
        assert os.environ["INLINE"] == "abc"
        assert os.environ["QUOTED_COMMENT"] == "k v"
        assert os.environ["HASH_IN_VALUE"] == "a#b"
    finally:
        for name in names:
            monkeypatch.delenv(name, raising=False)


# -- Anthropic --------------------------------------------------------------------------


def run_events(events, include_usage=False):
    translator = StreamTranslator("claude", False, include_usage)
    out = []
    for event in events:
        out.extend(translator.feed(event))
    return translator, [json.loads(c[6:]) for c in out if c.startswith(b"data: {")]


def test_stream_no_argument_tool_gets_empty_object():
    translator, chunks = run_events(
        [
            {"type": "message_start", "message": {"id": "m", "usage": {}}},
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": "t", "name": "now", "input": {}},
            },
            {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": ""}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 3}},
            {"type": "message_stop"},
        ]
    )
    args = "".join(
        tc["function"].get("arguments", "")
        for c in chunks
        if c["choices"]
        for tc in c["choices"][0]["delta"].get("tool_calls", [])
    )
    assert args == "{}"
    assert translator.completed


def test_stream_error_marks_not_completed():
    translator, _ = run_events(
        [
            {"type": "message_start", "message": {"id": "m", "usage": {}}},
            {"type": "error", "error": {"type": "overloaded_error", "message": "x"}},
        ]
    )
    assert translator.finished
    assert not translator.completed


def test_failed_stream_is_not_cached(client, mock):
    body = (
        'data: {"type":"message_start","message":{"id":"m","usage":{}}}\n\n'
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_x","name":"f","input":{}}}\n\n'
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"a\\":"}}\n\n'
        'data: {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}\n\n'
    )
    mock.post(f"{ANTHROPIC}/messages").respond(content=body.encode(), headers={"content-type": "text/event-stream"})
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={"model": "claude", "messages": [{"role": "user", "content": "x"}], "stream": True},
    ) as resp:
        list(resp.iter_lines())
    provider = client.app.state.router.providers["anthropic"]
    assert provider.turns.get([{"type": "tool_use", "id": "toolu_x", "name": "f", "input": {}}]) is None


def test_stream_skips_events_that_are_not_objects(client, mock):
    body = (
        'data: {"type":"message_start","message":{"id":"m","usage":{}}}\n\n'
        "data: [1, 2]\n\n"
        "data: not json\n\n"
        'data: {"type":["message_stop"]}\n\n'
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":"hi"}}\n\n'
        'data: {"type":"message_stop"}\n\n'
    )
    mock.post(f"{ANTHROPIC}/messages").respond(content=body.encode(), headers={"content-type": "text/event-stream"})
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={"model": "claude", "messages": [{"role": "user", "content": "x"}], "stream": True},
    ) as resp:
        lines = [line for line in resp.iter_lines() if line]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(line[6:]) for line in lines[:-1]]
    assert [c["choices"][0]["delta"].get("content") for c in chunks] == ["", "hi", None]
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_edited_history_is_not_replaced_by_cache():
    cache = TurnCache()
    cache.put(
        [
            {"type": "thinking", "thinking": "", "signature": "s"},
            {"type": "text", "text": "A"},
            {"type": "tool_use", "id": "t1", "name": "f", "input": {"x": 1}},
        ]
    )
    history = lambda text, args: [  # noqa: E731
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": text,
            "tool_calls": [{"id": "t1", "function": {"name": "f", "arguments": args}}],
        },
        {"role": "tool", "tool_call_id": "t1", "content": "r"},
    ]
    same = build_request({"messages": history("A", '{"x": 1}')}, "m", CFG, cache)
    assert same["messages"][1]["content"][0]["type"] == "thinking"
    edited = build_request({"messages": history("B", '{"x": 1}')}, "m", CFG, cache)
    assert edited["messages"][1]["content"] == [
        {"type": "text", "text": "B"},
        {"type": "tool_use", "id": "t1", "name": "f", "input": {"x": 1}},
    ]
    changed_args = build_request({"messages": history("A", '{"x": 2}')}, "m", CFG, cache)
    assert changed_args["messages"][1]["content"][0]["type"] == "text"


@pytest.mark.parametrize(
    "body",
    [
        {"messages": [{"role": "user", "content": "x"}], "tools": ["x"]},
        {"messages": [{"role": "user", "content": "x"}], "tools": {"a": 1}},
        {"messages": [{"role": "user", "content": [5]}]},
        {"messages": [{"role": "assistant", "content": "x", "tool_calls": ["bad"]}]},
        {"messages": [{"role": "user", "content": [{"type": "file", "file": "x"}]}]},
        {"messages": [{"role": "user", "content": "x"}], "tools": [{"function": {"name": "f"}}], "tool_choice": "any"},
        {
            "messages": [{"role": "user", "content": "x"}],
            "tools": [{"function": {"name": "f"}}],
            "tool_choice": {"type": "function", "function": {}},
        },
        {
            "messages": [{"role": "user", "content": "x"}],
            "response_format": {"type": "json_schema", "json_schema": "s"},
        },
        {"messages": [{"role": "user", "content": [{"type": "text", "text": 5}]}]},
        {"messages": [{"role": "system", "content": 5}, {"role": "user", "content": "x"}]},
        {"messages": [{"role": "system", "content": [{"type": "text", "text": 5}]}, {"role": "user", "content": "x"}]},
        {"messages": [{"role": "assistant", "tool_calls": [{"id": "a", "function": "f"}]}]},
        {"messages": [{"role": "assistant", "tool_calls": [{"id": ["a"], "function": {"name": "f"}}]}]},
        {"messages": [{"role": "user", "content": "x"}], "tools": [{"type": "function", "function": "f"}]},
        {
            "messages": [{"role": "user", "content": "x"}],
            "tools": [{"function": {"name": "f"}}],
            "tool_choice": {"type": "function", "function": "f"},
        },
        {"messages": [{"role": "user", "content": "x"}], "max_tokens": "abc"},
        {"messages": [{"role": "user", "content": "x"}], "max_completion_tokens": [5]},
        {"messages": [{"role": "user", "content": "x"}], "max_tokens": float("inf")},
        {"messages": [{"role": "user", "content": "x"}], "stop": 5},
        {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": ["high"]},
    ],
)
def test_malformed_requests_are_400(body):
    with pytest.raises(RouterError) as exc:
        build_request(body, "m", CFG, TurnCache())
    assert exc.value.status == 400


def test_null_text_in_system_message_is_empty():
    messages = [{"role": "system", "content": [{"type": "text", "text": None}]}, {"role": "user", "content": "x"}]
    assert "system" not in build_request({"messages": messages}, "m", CFG, TurnCache())


def test_malformed_stream_options_are_refused_before_calling_upstream(client, mock):
    route = mock.post(f"{ANTHROPIC}/messages").respond(200)
    body = {"model": "claude", "messages": [{"role": "user", "content": "x"}], "stream": True, "stream_options": "x"}
    resp = client.post("/v1/chat/completions", json=body)
    assert resp.status_code == 400
    assert resp.json()["error"]["param"] == "stream_options"
    assert not route.called


def test_unexpected_exception_is_500_in_openai_shape(client, monkeypatch):
    async def fail(*_args):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(client.app.state.router.providers["anthropic"], "chat", fail)
    quiet = TestClient(client.app, base_url="http://localhost", raise_server_exceptions=False)
    resp = quiet.post("/v1/chat/completions", json={"model": "claude", "messages": []})
    assert resp.status_code == 500
    assert resp.json()["error"]["type"] == "api_error"
    assert "secret detail" not in resp.text
