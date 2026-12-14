import json

import pytest

from api_router.config import ProviderConfig
from api_router.errors import RouterError
from api_router.providers.anthropic import TurnCache, build_request

from conftest import ANTHROPIC

URL = f"{ANTHROPIC}/messages"
CFG = ProviderConfig(name="anthropic", kind="anthropic", base_url=ANTHROPIC, api_key="k")


def req(body, cache=None):
    return build_request(body, "claude-haiku-5-5", CFG, cache or TurnCache())


def sse(*events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def chunks(resp):
    out = []
    for line in resp.iter_lines():
        if line.startswith("data: "):
            payload = line[len("data: ") :]
            out.append(payload if payload == "[DONE]" else json.loads(payload))
    return out


# -- request translation --------------------------------------------------------


def test_system_hoisted_and_sampling_dropped():
    r = req(
        {
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "developer", "content": [{"type": "text", "text": "Use English."}]},
                {"role": "user", "content": "hi"},
            ],
            "temperature": 0.2,
            "top_p": 0.9,
            "seed": 1,
            "presence_penalty": 0.5,
        }
    )
    assert r["system"] == "Be brief.\n\nUse English."
    assert r["messages"] == [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    for key in ("temperature", "top_p", "seed", "presence_penalty"):
        assert key not in r
    assert r["max_tokens"] == 16000


def test_max_tokens_and_stop():
    r = req({"messages": [{"role": "user", "content": "x"}], "max_completion_tokens": 77, "stop": ["END", "  "]})
    assert r["max_tokens"] == 77
    assert r["stop_sequences"] == ["END"]
    assert req({"messages": [{"role": "user", "content": "x"}], "max_tokens": 5, "stop": "X"})["stop_sequences"] == [
        "X"
    ]


def test_images():
    r = req(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what is this"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                        {"type": "image_url", "image_url": {"url": "https://example.com/cat.jpg"}},
                    ],
                }
            ]
        }
    )
    content = r["messages"][0]["content"]
    assert content[1] == {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    assert content[2] == {"type": "image", "source": {"type": "url", "url": "https://example.com/cat.jpg"}}


def test_audio_rejected():
    with pytest.raises(RouterError) as exc:
        req({"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}]})
    assert exc.value.status == 400


def test_n_greater_than_one_rejected():
    with pytest.raises(RouterError):
        req({"messages": [{"role": "user", "content": "x"}], "n": 2})


def test_tools_and_tool_history():
    r = req(
        {
            "messages": [
                {"role": "user", "content": "weather in Paris and Rome?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "weather", "arguments": '{"city":"Paris"}'},
                        },
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {"name": "weather", "arguments": '{"city":"Rome"}'},
                        },
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
                {"role": "tool", "tool_call_id": "call_2", "content": "rain"},
                {"role": "user", "content": "thanks"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "description": "Get weather",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                        "strict": True,
                    },
                }
            ],
            "tool_choice": "required",
            "parallel_tool_calls": False,
        }
    )
    assert r["tools"] == [
        {
            "name": "weather",
            "description": "Get weather",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
            "strict": True,
        }
    ]
    assert r["tool_choice"] == {"type": "any", "disable_parallel_tool_use": True}
    msgs = r["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert msgs[1]["content"][0] == {"type": "tool_use", "id": "call_1", "name": "weather", "input": {"city": "Paris"}}
    # both tool results and the follow-up text merged into one user turn, tool_results first
    assert [b["type"] for b in msgs[2]["content"]] == ["tool_result", "tool_result", "text"]
    assert msgs[2]["content"][0] == {"type": "tool_result", "tool_use_id": "call_1", "content": "sunny"}


def test_tool_choice_variants():
    tools = [{"type": "function", "function": {"name": "f"}}]
    base = {"messages": [{"role": "user", "content": "x"}], "tools": tools}
    assert "tool_choice" not in req(base)
    assert req({**base, "tool_choice": "none"})["tool_choice"] == {"type": "none"}
    assert req({**base, "tool_choice": {"type": "function", "function": {"name": "f"}}})["tool_choice"] == {
        "type": "tool",
        "name": "f",
    }
    assert "tool_choice" not in req({**base, "tool_choice": "auto"})
    assert req(base)["tools"][0]["input_schema"] == {"type": "object", "properties": {}}
    # parallel_tool_calls=false needs an explicit tool_choice, except with "none"
    serial = {**base, "parallel_tool_calls": False}
    assert req(serial)["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert req({**serial, "tool_choice": "none"})["tool_choice"] == {"type": "none"}
    # tool_choice without tools is dropped
    assert "tool_choice" not in req({"messages": base["messages"], "tool_choice": "required"})


def test_response_formats_and_effort():
    schema = {
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "required": ["a"],
        "additionalProperties": False,
    }
    r = req(
        {
            "messages": [{"role": "user", "content": "x"}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": schema, "strict": True}},
            "reasoning_effort": "minimal",
        }
    )
    assert r["output_config"] == {"format": {"type": "json_schema", "schema": schema}, "effort": "low"}
    r = req({"messages": [{"role": "user", "content": "x"}], "response_format": {"type": "json_object"}})
    assert "JSON object" in r["system"]
    assert "output_config" not in r


def test_expose_thinking_and_user_metadata():
    cfg = ProviderConfig(name="anthropic", kind="anthropic", base_url=ANTHROPIC, api_key="k", expose_thinking=True)
    r = build_request({"messages": [{"role": "user", "content": "x"}], "user": "u-1"}, "m", cfg, TurnCache())
    assert r["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert r["metadata"] == {"user_id": "u-1"}


def test_bad_tool_arguments():
    with pytest.raises(RouterError):
        req(
            {
                "messages": [
                    {"role": "user", "content": "x"},
                    {"role": "assistant", "tool_calls": [{"id": "c", "function": {"name": "f", "arguments": "{oops"}}]},
                ]
            }
        )


def test_only_system_messages_rejected():
    with pytest.raises(RouterError):
        req({"messages": [{"role": "system", "content": "x"}]})


# -- through the HTTP app --------------------------------------------------------------


MSG = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-5-5",
    "content": [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {"type": "text", "text": "Checking."},
        {"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {"city": "Paris"}},
    ],
    "stop_reason": "tool_use",
    "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 3, "cache_creation_input_tokens": 0},
}


def test_non_stream_response_and_turn_replay(client, mock):
    route = mock.post(URL).respond(json=MSG)
    resp = client.post(
        "/v1/chat/completions",
        json={"model": "claude", "messages": [{"role": "user", "content": "weather?"}], "temperature": 0.5},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["model"] == "claude"
    assert data["id"] == "chatcmpl-msg_1"
    choice = data["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] == "Checking."
    assert choice["message"]["tool_calls"] == [
        {"id": "toolu_1", "type": "function", "function": {"name": "weather", "arguments": '{"city": "Paris"}'}}
    ]
    assert "reasoning_content" not in choice["message"]
    assert data["usage"] == {
        "prompt_tokens": 13,
        "completion_tokens": 5,
        "total_tokens": 18,
        "prompt_tokens_details": {"cached_tokens": 3},
    }
    first = json.loads(route.calls[0].request.content)
    assert "temperature" not in first
    headers = route.calls[0].request.headers
    assert headers["x-api-key"] == "test-anthropic_api_key"
    assert headers["anthropic-version"] == "2026-10-21"

    # Second turn: the client sends back only text + tool_calls; the router replays the
    # original blocks (thinking + signature included).
    client.post(
        "/v1/chat/completions",
        json={
            "model": "claude",
            "messages": [
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "content": "Checking.", "tool_calls": choice["message"]["tool_calls"]},
                {"role": "tool", "tool_call_id": "toolu_1", "content": "sunny"},
            ],
        },
    )
    second = json.loads(route.calls[1].request.content)
    assert second["messages"][1]["content"] == MSG["content"]


def test_upstream_error_shape(client, mock):
    mock.post(URL).respond(
        400,
        json={"type": "error", "error": {"type": "invalid_request_error", "message": "tool_choice any not supported"}},
    )
    resp = client.post("/v1/chat/completions", json={"model": "claude", "messages": [{"role": "user", "content": "x"}]})
    assert resp.status_code == 400
    assert resp.json()["error"] == {
        "message": "[anthropic] tool_choice any not supported",
        "type": "invalid_request_error",
        "param": None,
        "code": None,
    }


def test_translation_error_is_400(client):
    resp = client.post(
        "/v1/chat/completions", json={"model": "claude", "messages": [{"role": "user", "content": "x"}], "n": 3}
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["param"] == "n"


STREAM = sse(
    {"type": "message_start", "message": {"id": "msg_9", "usage": {"input_tokens": 20, "output_tokens": 1}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hmm"}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "abc"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "ping"},
    {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Let me "}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "check."}},
    {"type": "content_block_stop", "index": 1},
    {
        "type": "content_block_start",
        "index": 2,
        "content_block": {"type": "tool_use", "id": "toolu_9", "name": "weather", "input": {}},
    },
    {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": '{"city":'}},
    {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": ' "Oslo"}'}},
    {"type": "content_block_stop", "index": 2},
    {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 30}},
    {"type": "message_stop"},
)


def test_stream_translation(client, mock):
    route = mock.post(URL).respond(content=STREAM, headers={"content-type": "text/event-stream"})
    body = {
        "model": "claude",
        "messages": [{"role": "user", "content": "weather in Oslo?"}],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    with client.stream("POST", "/v1/chat/completions", json=body) as resp:
        assert resp.status_code == 200
        events = chunks(resp)

    assert json.loads(route.calls[0].request.content)["stream"] is True
    assert events[-1] == "[DONE]"
    assert all(e["id"] == "chatcmpl-msg_9" for e in events[:-1])
    deltas = [e["choices"][0]["delta"] for e in events[:-1] if e["choices"]]
    assert deltas[0] == {"role": "assistant", "content": ""}
    assert "".join(d.get("content", "") for d in deltas) == "Let me check."
    assert not any("reasoning_content" in d for d in deltas)
    tool_deltas = [d["tool_calls"][0] for d in deltas if "tool_calls" in d]
    assert tool_deltas[0] == {
        "index": 0,
        "id": "toolu_9",
        "type": "function",
        "function": {"name": "weather", "arguments": ""},
    }
    assert "".join(t["function"]["arguments"] for t in tool_deltas) == '{"city": "Oslo"}'
    finish = [e["choices"][0]["finish_reason"] for e in events[:-1] if e["choices"]]
    assert finish[-1] == "tool_calls"
    usage_chunk = events[-2]
    assert usage_chunk["choices"] == []
    assert usage_chunk["usage"]["completion_tokens"] == 30
    assert usage_chunk["usage"]["prompt_tokens"] == 20

    # The streamed turn was cached: replaying it restores the thinking block and signature.
    mock.post(URL).respond(json={**MSG, "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"})
    client.post(
        "/v1/chat/completions",
        json={
            "model": "claude",
            "messages": [
                {"role": "user", "content": "weather in Oslo?"},
                {
                    "role": "assistant",
                    "content": "Let me check.",
                    "tool_calls": [
                        {
                            "id": "toolu_9",
                            "type": "function",
                            "function": {"name": "weather", "arguments": '{"city": "Oslo"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "toolu_9", "content": "cold"},
            ],
        },
    )
    replayed = json.loads(route.calls[-1].request.content)["messages"][1]["content"]
    assert replayed[0] == {"type": "thinking", "thinking": "hmm", "signature": "abc"}
    assert replayed[2] == {"type": "tool_use", "id": "toolu_9", "name": "weather", "input": {"city": "Oslo"}}


def test_stream_exposes_thinking_when_enabled(env, tmp_path, mock):
    from conftest import make_client

    config = """
    [providers.anthropic]
    kind = "anthropic"
    expose_thinking = true
    """
    mock.post(URL).respond(content=STREAM, headers={"content-type": "text/event-stream"})
    with (
        make_client(tmp_path, config) as c,
        c.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "anthropic/claude-haiku-5-5",
                "messages": [{"role": "user", "content": "x"}],
                "stream": True,
            },
        ) as resp,
    ):
        events = chunks(resp)
    deltas = [e["choices"][0]["delta"] for e in events[:-1] if e["choices"]]
    assert [d["reasoning_content"] for d in deltas if "reasoning_content" in d] == ["hmm"]
    # no usage chunk without stream_options.include_usage
    assert all(e["choices"] for e in events[:-1])


def test_stream_error_event(client, mock):
    body = sse(
        {"type": "message_start", "message": {"id": "msg_e", "usage": {}}},
        {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
    )
    mock.post(URL).respond(content=body, headers={"content-type": "text/event-stream"})
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={"model": "claude", "messages": [{"role": "user", "content": "x"}], "stream": True},
    ) as resp:
        events = chunks(resp)
    assert events[-1] == "[DONE]"
    assert "Overloaded" in events[-2]["error"]["message"]


def test_stream_truncated(client, mock):
    body = sse({"type": "message_start", "message": {"id": "msg_t", "usage": {}}})
    mock.post(URL).respond(content=body, headers={"content-type": "text/event-stream"})
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={"model": "claude", "messages": [{"role": "user", "content": "x"}], "stream": True},
    ) as resp:
        events = chunks(resp)
    assert "message_stop" in events[-2]["error"]["message"]


def test_stream_http_error_before_start(client, mock):
    mock.post(URL).respond(529, json={"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})
    resp = client.post(
        "/v1/chat/completions", json={"model": "claude", "messages": [{"role": "user", "content": "x"}], "stream": True}
    )
    assert resp.status_code == 529
    assert resp.json()["error"]["type"] == "overloaded_error"
