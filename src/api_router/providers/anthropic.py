"""Anthropic provider: translates OpenAI Chat Completions to the native Messages API and back."""

from __future__ import annotations

import copy
import json
import logging
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from typing import ClassVar

import httpx
from fastapi.responses import JSONResponse, Response

from ..errors import RouterError
from .base import (
    JSON_MEDIA_TYPE,
    MODELS_TIMEOUT,
    SSE_DONE,
    Provider,
    UpstreamHTTPError,
    iter_sse_data,
    sse_error,
    sse_event,
    streaming_response,
)

log = logging.getLogger(__name__)

FINISH_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "pause_turn": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}

# OpenAI reasoning_effort -> Anthropic output_config.effort
EFFORTS = {
    "none": "low",
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "max",
}

# Request fields with no Anthropic equivalent. Sampling parameters are rejected
# outright by API version 2026-10-21, so they are dropped rather than forwarded.
IGNORED_FIELDS = (
    "temperature",
    "top_p",
    "top_k",
    "seed",
    "frequency_penalty",
    "presence_penalty",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "store",
    "service_tier",
    "modalities",
    "audio",
    "prediction",
    "web_search_options",
    "functions",
    "function_call",
)

DATA_URI_PREFIX = "data:"

JSON_OBJECT_INSTRUCTION = (
    "Respond only with a single valid JSON object. Do not wrap it in Markdown or add any other text."
)


class TurnCache:
    """Remembers Claude's full assistant turns (incl. thinking blocks) keyed by tool_use ids.

    OpenAI-style clients only send back text and tool_calls, but Claude expects the turn
    that made a tool call to be replayed unchanged (thinking blocks included). When a
    client sends back an assistant message whose tool_call ids we produced, we replay
    the original content blocks instead of a reconstruction.
    """

    def __init__(self, max_entries: int = 2000):
        self._items: OrderedDict[str, list[dict]] = OrderedDict()
        self._max = max_entries

    def put(self, blocks: list[dict]) -> None:
        ids = [b["id"] for b in blocks if b.get("type") == "tool_use" and b.get("id")]
        for tool_id in ids:
            self._items[tool_id] = blocks
            self._items.move_to_end(tool_id)
        while len(self._items) > self._max:
            self._items.popitem(last=False)

    def get(self, rebuilt: list[dict]) -> list[dict] | None:
        """Return the cached original of a turn if it matches the client's version of it.

        `rebuilt` is the turn as reconstructed from the client's message. The cached turn is
        used only when its text and tool calls are the same, so edited history is respected.
        """
        tool_ids = [b["id"] for b in rebuilt if b.get("type") == "tool_use"]
        if not tool_ids:
            return None
        blocks = self._items.get(tool_ids[0])
        if blocks is None or _turn_signature(blocks) != _turn_signature(rebuilt):
            return None
        return copy.deepcopy(blocks)


def _turn_signature(blocks: list[dict]) -> tuple:
    text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
    calls = tuple(
        (b.get("id"), b.get("name"), json.dumps(b.get("input") or {}, sort_keys=True))
        for b in blocks
        if b.get("type") == "tool_use"
    )
    return text, calls


# -- request translation ------------------------------------------------------


def _require_dict(value: object, what: str, param: str) -> dict:
    if not isinstance(value, dict):
        raise RouterError(400, f"{what} must be an object", param=param)
    return value


def _function_of(owner: dict, what: str, param: str) -> dict:
    """The "function" object of a tool, tool_call or tool_choice; {} if it has none."""
    return _require_dict(owner.get("function") or {}, f"{what} function", param)


def _text(value: object) -> str:
    """The text of a content part; a missing or null text counts as empty."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise RouterError(400, "text in a content part must be a string", param="messages")
    return value


def _parse_data_uri(url: str) -> tuple[str, str]:
    header, _, data = url.partition(",")
    if not header.startswith(DATA_URI_PREFIX) or ";base64" not in header or not data:
        raise RouterError(
            400, "image and file data URIs must be base64-encoded (data:<type>;base64,...)", param="messages"
        )
    media_type = header[len(DATA_URI_PREFIX) :].split(";")[0]
    return media_type, data


def _base64_source(data_uri: str) -> dict:
    media_type, data = _parse_data_uri(data_uri)
    return {"type": "base64", "media_type": media_type, "data": data}


def _text_block(value: object) -> dict | None:
    text = _text(value)
    return {"type": "text", "text": text} if text else None


def _image_block(image) -> dict:
    url = image.get("url") if isinstance(image, dict) else image
    if not isinstance(url, str) or not url:
        raise RouterError(400, "image_url part is missing its url", param="messages")
    if url.startswith(DATA_URI_PREFIX):
        return {"type": "image", "source": _base64_source(url)}
    return {"type": "image", "source": {"type": "url", "url": url}}


def _file_block(file) -> dict:
    file_data = file.get("file_data") if isinstance(file, dict) else None
    if isinstance(file_data, str) and file_data.startswith(DATA_URI_PREFIX):
        source = _base64_source(file_data)
        if source["media_type"] == "application/pdf":
            return {"type": "document", "source": source}
    raise RouterError(400, "only base64 PDF file parts are supported for Anthropic models", param="messages")


def _part_to_block(part: dict) -> dict | None:
    ptype = part.get("type")
    if ptype in ("text", "input_text"):
        return _text_block(part.get("text"))
    if ptype == "refusal":
        return _text_block(part.get("refusal"))
    if ptype == "image_url":
        return _image_block(part.get("image_url"))
    if ptype == "file":
        return _file_block(part.get("file"))
    raise RouterError(400, f"content part type {ptype!r} is not supported for Anthropic models", param="messages")


def _as_part(part) -> dict:
    if isinstance(part, str):
        return {"type": "text", "text": part}
    return _require_dict(part, "each content part", "messages")


def _content_blocks(content) -> list[dict]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if not isinstance(content, list):
        raise RouterError(400, "message content must be a string or a list of parts", param="messages")
    blocks = (_part_to_block(_as_part(part)) for part in content)
    return [block for block in blocks if block is not None]


def _system_part_text(part: object) -> str | None:
    """Text of one part of a system/developer message; None for parts that aren't text."""
    if isinstance(part, str):
        return part
    if isinstance(part, dict) and part.get("type") in ("text", "input_text"):
        return _text(part.get("text"))
    return None


def _text_of(content: object) -> str:
    """Plain text of a system/developer message."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise RouterError(400, "message content must be a string or a list of parts", param="messages")
    texts = map(_system_part_text, content)
    return "\n".join(text for text in texts if text is not None)


def _tool_input(arguments) -> dict:
    if isinstance(arguments, dict):
        return arguments
    if arguments in (None, ""):
        return {}
    try:
        value = json.loads(arguments)
    except (TypeError, ValueError) as exc:
        raise RouterError(400, f"tool_call arguments are not valid JSON: {exc}", param="messages") from exc
    if not isinstance(value, dict):
        raise RouterError(400, "tool_call arguments must be a JSON object", param="messages")
    return value


def _tool_use_block(tool_call: object) -> dict:
    call = _require_dict(tool_call, "each tool_call", "messages")
    fn = _function_of(call, "tool_call", "messages")
    tool_id = call.get("id") or f"toolu_{uuid.uuid4().hex[:24]}"
    if not isinstance(tool_id, str):
        raise RouterError(400, "tool_call id must be a string", param="messages")
    return {
        "type": "tool_use",
        "id": tool_id,
        "name": fn.get("name", ""),
        "input": _tool_input(fn.get("arguments")),
    }


def _assistant_blocks(msg: dict, cache: TurnCache) -> list[dict]:
    tool_calls = msg.get("tool_calls") or []
    if not isinstance(tool_calls, list):
        raise RouterError(400, "tool_calls must be a list", param="messages")
    blocks = _content_blocks(msg.get("content"))
    blocks.extend(_tool_use_block(tool_call) for tool_call in tool_calls)
    return cache.get(blocks) or blocks


def _tool_result_block(msg: dict) -> dict:
    tool_call_id = msg.get("tool_call_id")
    if not tool_call_id:
        raise RouterError(400, "tool message is missing tool_call_id", param="messages")
    content = msg.get("content")
    if isinstance(content, list):
        result = _content_blocks(content)
    elif isinstance(content, str):
        result = content
    elif content is None:
        result = ""
    else:
        result = json.dumps(content)
    return {"type": "tool_result", "tool_use_id": tool_call_id, "content": result}


def _message_turn(msg: dict, cache: TurnCache) -> tuple[str, list[dict]]:
    """(Anthropic role, content blocks) for a user, assistant or tool message."""
    role = msg.get("role")
    if role == "user":
        return "user", _content_blocks(msg.get("content"))
    if role == "assistant":
        return "assistant", _assistant_blocks(msg, cache)
    if role == "tool":
        return "user", [_tool_result_block(msg)]
    raise RouterError(400, f"unsupported message role {role!r}", param="messages")


def _append_turn(turns: list[tuple[str, list[dict]]], role: str, blocks: list[dict]) -> None:
    if not blocks:
        return
    # The Messages API wants alternating roles: merge consecutive same-role turns.
    if turns and turns[-1][0] == role:
        turns[-1][1].extend(blocks)
    else:
        turns.append((role, blocks))


def _turn_message(role: str, blocks: list[dict]) -> dict:
    if role == "user":
        # tool_result blocks must come before any other content in a user turn (the sort is stable).
        blocks = sorted(blocks, key=lambda block: block["type"] != "tool_result")
    return {"role": role, "content": blocks}


def _message_list(messages: object) -> list[dict]:
    if not isinstance(messages, list) or not messages:
        raise RouterError(400, "messages must be a non-empty list", param="messages")
    return [_require_dict(msg, "each message", "messages") for msg in messages]


def translate_messages(messages: object, cache: TurnCache) -> tuple[str, list[dict]]:
    system_parts: list[str] = []
    turns: list[tuple[str, list[dict]]] = []
    for msg in _message_list(messages):
        if msg.get("role") in ("system", "developer"):
            system_parts.append(_text_of(msg.get("content")))
        else:
            _append_turn(turns, *_message_turn(msg, cache))

    if not turns:
        raise RouterError(
            400, "messages must contain at least one non-empty user or assistant message", param="messages"
        )
    return "\n\n".join(filter(None, system_parts)), [_turn_message(role, blocks) for role, blocks in turns]


def _translate_tool(item: object) -> dict:
    tool = _require_dict(item, "each tool", "tools")
    if tool.get("type", "function") != "function":
        raise RouterError(400, f"tool type {tool.get('type')!r} is not supported", param="tools")
    fn = _function_of(tool, "tool", "tools")
    if not fn.get("name"):
        raise RouterError(400, "tool function is missing its name", param="tools")
    out = {
        "name": fn["name"],
        "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
    }
    if fn.get("description"):
        out["description"] = fn["description"]
    if fn.get("strict"):
        out["strict"] = True
    return out


# OpenAI tool_choice strings -> Anthropic tool_choice types
TOOL_CHOICE_TYPES = {"auto": "auto", "none": "none", "required": "any"}


def _parse_tool_choice(choice: object) -> dict:
    if isinstance(choice, str) and choice in TOOL_CHOICE_TYPES:
        return {"type": TOOL_CHOICE_TYPES[choice]}
    if isinstance(choice, dict) and choice.get("type") == "function":
        name = _function_of(choice, "tool_choice", "tool_choice").get("name")
        if not name:
            raise RouterError(400, "tool_choice function is missing its name", param="tool_choice")
        return {"type": "tool", "name": name}
    raise RouterError(400, f"unsupported tool_choice {choice!r}", param="tool_choice")


def _translate_tool_choice(choice: object, serial: bool) -> dict | None:
    """Anthropic tool_choice, or None to use its default (auto, parallel calls allowed).

    `serial` is true when the client sent parallel_tool_calls=false.
    """
    tc = _parse_tool_choice("auto" if choice is None else choice)
    if serial and tc["type"] != "none":
        return {**tc, "disable_parallel_tool_use": True}
    return None if tc["type"] == "auto" else tc


def translate_tools(body: dict) -> dict:
    tools = body.get("tools")
    if not tools:
        return {}
    if not isinstance(tools, list):
        raise RouterError(400, "tools must be a list", param="tools")
    out: dict = {"tools": [_translate_tool(tool) for tool in tools]}
    tool_choice = _translate_tool_choice(body.get("tool_choice"), body.get("parallel_tool_calls") is False)
    if tool_choice is not None:
        out["tool_choice"] = tool_choice
    return out


def _response_format_type(body: dict) -> str | None:
    response_format = body.get("response_format")
    return response_format.get("type") if isinstance(response_format, dict) else None


def _output_format(body: dict) -> dict | None:
    if _response_format_type(body) != "json_schema":
        return None
    json_schema = body["response_format"].get("json_schema")
    schema = json_schema.get("schema") if isinstance(json_schema, dict) else None
    if not isinstance(schema, dict):
        raise RouterError(400, "response_format.json_schema.schema is required", param="response_format")
    return {"type": "json_schema", "schema": schema}


def _effort(body: dict) -> str | None:
    effort = body.get("reasoning_effort")
    if not effort:
        return None
    if not isinstance(effort, str):
        raise RouterError(400, "reasoning_effort must be a string", param="reasoning_effort")
    return EFFORTS.get(effort, effort)


def _output_config(body: dict) -> dict:
    config = {"format": _output_format(body), "effort": _effort(body)}
    return {key: value for key, value in config.items() if value}


def _system_prompt(system: str, body: dict) -> str:
    if _response_format_type(body) != "json_object":
        return system
    return f"{system}\n\n{JSON_OBJECT_INSTRUCTION}" if system else JSON_OBJECT_INSTRUCTION


def _stop_sequences(stop: object) -> list[str]:
    if not stop:
        return []
    stops = [stop] if isinstance(stop, str) else stop
    if not isinstance(stops, list):
        raise RouterError(400, "stop must be a string or a list of strings", param="stop")
    return [s for s in stops if isinstance(s, str) and s.strip()]


def _max_tokens(body: dict, default: int) -> int:
    for param in ("max_completion_tokens", "max_tokens"):
        value = body.get(param)
        if value:
            try:
                return int(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise RouterError(400, f"{param} must be an integer", param=param) from exc
    return default


def _metadata(body: dict) -> dict | None:
    user = body.get("user")
    return {"user_id": user} if isinstance(user, str) and user else None


def build_request(body: dict, upstream_model: str, provider_cfg, cache: TurnCache) -> dict:
    if body.get("n") not in (None, 1):
        raise RouterError(400, "n > 1 is not supported for Anthropic models", param="n")

    system, messages = translate_messages(body.get("messages"), cache)
    request: dict = {
        "model": upstream_model,
        "max_tokens": _max_tokens(body, provider_cfg.default_max_tokens),
        "messages": messages,
    }
    optional = {
        "output_config": _output_config(body),
        "system": _system_prompt(system, body),
        "stop_sequences": _stop_sequences(body.get("stop")),
        "metadata": _metadata(body),
        "thinking": {"type": "adaptive", "display": "summarized"} if provider_cfg.expose_thinking else None,
        "stream": bool(body.get("stream")),
    }
    request.update({key: value for key, value in optional.items() if value})
    request.update(translate_tools(body))

    dropped = [key for key in IGNORED_FIELDS if key in body]
    if dropped:
        log.debug("anthropic: ignoring unsupported fields %s", dropped)
    return request


def _include_usage(body: dict) -> bool:
    options = _require_dict(body.get("stream_options") or {}, "stream_options", "stream_options")
    return bool(options.get("include_usage"))


# -- response translation -----------------------------------------------------


def openai_usage(usage: dict) -> dict:
    cache_read = usage.get("cache_read_input_tokens") or 0
    cache_write = usage.get("cache_creation_input_tokens") or 0
    prompt = (usage.get("input_tokens") or 0) + cache_read + cache_write
    completion = usage.get("output_tokens") or 0
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": cache_read},
    }


def _openai_tool_call(block: dict) -> dict:
    return {
        "id": block["id"],
        "type": "function",
        "function": {
            "name": block["name"],
            "arguments": json.dumps(block.get("input", {}), ensure_ascii=False),
        },
    }


def _openai_message(content: list[dict], expose_thinking: bool) -> dict:
    texts = [block.get("text", "") for block in content if block.get("type") == "text"]
    tool_calls = [_openai_tool_call(block) for block in content if block.get("type") == "tool_use"]
    message: dict = {"role": "assistant", "content": "".join(texts) if texts or not tool_calls else None}
    if tool_calls:
        message["tool_calls"] = tool_calls
    reasoning = _reasoning_text(content) if expose_thinking else ""
    if reasoning:
        message["reasoning_content"] = reasoning
    return message


def _reasoning_text(content: list[dict]) -> str:
    thoughts = (block.get("thinking") for block in content if block.get("type") == "thinking")
    return "\n\n".join(filter(None, thoughts))


def to_openai_response(msg: dict, requested_model: str, expose_thinking: bool) -> dict:
    return {
        "id": f"chatcmpl-{msg.get('id', uuid.uuid4().hex)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": requested_model,
        "choices": [
            {
                "index": 0,
                "message": _openai_message(msg.get("content") or [], expose_thinking),
                "finish_reason": FINISH_REASONS.get(msg.get("stop_reason") or "", "stop"),
                "logprobs": None,
            }
        ],
        "usage": openai_usage(msg.get("usage") or {}),
    }


class StreamTranslator:
    """Converts Anthropic stream events into OpenAI chat.completion.chunk SSE events."""

    def __init__(self, requested_model: str, expose_thinking: bool, include_usage: bool):
        self.model = requested_model
        self.expose_thinking = expose_thinking
        self.include_usage = include_usage
        self.id = f"chatcmpl-{uuid.uuid4().hex}"
        self.created = int(time.time())
        self.blocks: dict[int, dict] = {}
        self.partial_json: dict[int, str] = {}
        self.tool_index: dict[int, int] = {}
        self.usage: dict = {}
        self.stop_reason: str | None = None
        self.finished = False  # no more events will be translated
        self.completed = False  # message_stop was received
        self.args_sent: set[int] = set()

    def _chunk(self, delta: dict, finish_reason: str | None = None) -> bytes:
        return sse_event(
            {
                "id": self.id,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason, "logprobs": None}],
            }
        )

    def final_blocks(self) -> list[dict]:
        blocks = []
        for index in sorted(self.blocks):
            block = self.blocks[index]
            if block.get("type") == "tool_use":
                raw = self.partial_json.get(index, "")
                try:
                    block["input"] = json.loads(raw) if raw else block.get("input") or {}
                except ValueError:
                    block["input"] = {}
            blocks.append(block)
        return blocks

    def feed(self, event: dict) -> list[bytes]:
        """Translate one Anthropic stream event into zero or more OpenAI SSE chunks."""
        etype = event.get("type")
        handler = self._HANDLERS.get(etype) if isinstance(etype, str) else None
        # ping and unknown events are ignored.
        return handler(self, event) if handler else []

    def _on_message_start(self, event: dict) -> list[bytes]:
        message = event.get("message") or {}
        if message.get("id"):
            self.id = f"chatcmpl-{message['id']}"
        self.usage.update(message.get("usage") or {})
        return [self._chunk({"role": "assistant", "content": ""})]

    def _on_content_block_start(self, event: dict) -> list[bytes]:
        index = event["index"]
        block = dict(event.get("content_block") or {})
        self.blocks[index] = block
        if block.get("type") == "tool_use":
            position = len(self.tool_index)
            self.tool_index[index] = position
            self.partial_json[index] = ""
            tool_call = {
                "index": position,
                "id": block.get("id"),
                "type": "function",
                "function": {"name": block.get("name"), "arguments": ""},
            }
            return [self._chunk({"tool_calls": [tool_call]})]
        if block.get("type") == "text" and block.get("text"):
            return [self._chunk({"content": block["text"]})]
        return []

    def _on_content_block_delta(self, event: dict) -> list[bytes]:
        index = event["index"]
        delta = event.get("delta") or {}
        block = self.blocks.setdefault(index, {})
        dtype = delta.get("type")
        handler = self._DELTA_HANDLERS.get(dtype) if isinstance(dtype, str) else None
        # citations_delta and unknown deltas are not representable; skip.
        return handler(self, index, block, delta) if handler else []

    def _on_text_delta(self, _index: int, block: dict, delta: dict) -> list[bytes]:
        text = delta.get("text", "")
        block["text"] = block.get("text", "") + text
        return [self._chunk({"content": text})] if text else []

    def _on_input_json_delta(self, index: int, _block: dict, delta: dict) -> list[bytes]:
        partial = delta.get("partial_json", "")
        self.partial_json[index] = self.partial_json.get(index, "") + partial
        if not partial or index not in self.tool_index:
            return []
        self.args_sent.add(index)
        return [self._arguments_chunk(index, partial)]

    def _on_thinking_delta(self, _index: int, block: dict, delta: dict) -> list[bytes]:
        text = delta.get("thinking", "")
        block["thinking"] = block.get("thinking", "") + text
        return [self._chunk({"reasoning_content": text})] if text and self.expose_thinking else []

    def _on_signature_delta(self, _index: int, block: dict, delta: dict) -> list[bytes]:
        block["signature"] = block.get("signature", "") + delta.get("signature", "")
        return []

    def _on_content_block_stop(self, event: dict) -> list[bytes]:
        index = event.get("index")
        if index not in self.tool_index or index in self.args_sent:
            return []
        # OpenAI clients json.loads() the accumulated arguments; never leave them empty.
        self.args_sent.add(index)
        start_input = self.blocks.get(index, {}).get("input") or {}
        return [self._arguments_chunk(index, json.dumps(start_input, ensure_ascii=False))]

    def _on_message_delta(self, event: dict) -> list[bytes]:
        delta = event.get("delta") or {}
        if delta.get("stop_reason"):
            self.stop_reason = delta["stop_reason"]
        self.usage.update({k: v for k, v in (event.get("usage") or {}).items() if v is not None})
        return []

    def _on_message_stop(self, _event: dict) -> list[bytes]:
        self.finished = True
        self.completed = True
        out = [self._chunk({}, FINISH_REASONS.get(self.stop_reason or "", "stop"))]
        if self.include_usage:
            out.append(self._usage_chunk())
        out.append(SSE_DONE)
        return out

    def _on_error(self, event: dict) -> list[bytes]:
        err = event.get("error") or {}
        self.finished = True
        return [
            sse_error(502, f"[anthropic] {err.get('type', 'error')}: {err.get('message', 'stream error')}"),
            SSE_DONE,
        ]

    def _arguments_chunk(self, index: int, arguments: str) -> bytes:
        return self._chunk({"tool_calls": [{"index": self.tool_index[index], "function": {"arguments": arguments}}]})

    def _usage_chunk(self) -> bytes:
        return sse_event(
            {
                "id": self.id,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model,
                "choices": [],
                "usage": openai_usage(self.usage),
            }
        )

    _HANDLERS: ClassVar[dict[str, Callable[[StreamTranslator, dict], list[bytes]]]] = {
        "message_start": _on_message_start,
        "content_block_start": _on_content_block_start,
        "content_block_delta": _on_content_block_delta,
        "content_block_stop": _on_content_block_stop,
        "message_delta": _on_message_delta,
        "message_stop": _on_message_stop,
        "error": _on_error,
    }
    _DELTA_HANDLERS: ClassVar[dict[str, Callable[[StreamTranslator, int, dict, dict], list[bytes]]]] = {
        "text_delta": _on_text_delta,
        "input_json_delta": _on_input_json_delta,
        "thinking_delta": _on_thinking_delta,
        "signature_delta": _on_signature_delta,
    }


# -- provider -----------------------------------------------------------------


class AnthropicProvider(Provider):
    def __init__(self, config):
        super().__init__(config)
        self.turns = TurnCache()

    def headers(self) -> dict[str, str]:
        return {
            "Content-Type": JSON_MEDIA_TYPE,
            "x-api-key": self.config.api_key or "",
            "anthropic-version": self.config.anthropic_version,
        }

    async def list_models(self, client: httpx.AsyncClient) -> list[str]:
        if self.config.models:
            return list(self.config.models)
        ids: list[str] = []
        params: dict = {"limit": 1000}
        while True:
            data = await self.get_json(client, "models", params=params, read_timeout=MODELS_TIMEOUT)
            items = data.get("data")
            if not isinstance(items, list):
                raise RouterError(502, f"[{self.name}] /models response has no data list")
            ids.extend(item["id"] for item in items if isinstance(item, dict) and isinstance(item.get("id"), str))
            if not data.get("has_more") or not data.get("last_id"):
                return ids
            params = {"limit": 1000, "after_id": data["last_id"]}

    async def chat(self, client: httpx.AsyncClient, body: dict, upstream_model: str, requested_model: str) -> Response:
        request = build_request(body, upstream_model, self.config, self.turns)
        expose = self.config.expose_thinking

        if not request.get("stream"):
            resp = await self.post_json(client, "messages", request)
            if resp.status_code >= 400:
                return self.upstream_error_response(resp)
            msg = resp.json()
            content = msg.get("content") or []
            if msg.get("stop_reason") == "tool_use":
                self.turns.put(content)
            return JSONResponse(to_openai_response(msg, requested_model, expose))

        include_usage = _include_usage(body)
        try:
            resp = await self.open_stream(client, "messages", request)
        except UpstreamHTTPError as exc:
            return exc.response()

        translator = StreamTranslator(requested_model, expose, include_usage)
        return streaming_response(self._translate_stream(resp, translator))

    async def _translate_stream(self, resp: httpx.Response, translator: StreamTranslator) -> AsyncIterator[bytes]:
        try:
            async for _, data in iter_sse_data(resp):
                for chunk in translator.feed(self._parse_event(data)):
                    yield chunk
                if translator.finished:
                    break
            for chunk in self._finish_stream(translator):
                yield chunk
        except httpx.HTTPError as exc:
            log.warning("[%s] stream interrupted: %s", self.name, exc)
            yield sse_error(502, f"[{self.name}] stream interrupted: {type(exc).__name__}")
            yield SSE_DONE
        finally:
            await resp.aclose()

    def _parse_event(self, data: str) -> dict:
        """Decode one stream event; malformed events become {} and are skipped by the translator."""
        try:
            event = json.loads(data)
        except ValueError:
            event = None
        if not isinstance(event, dict):
            log.warning("[%s] skipping malformed stream event", self.name)
            return {}
        return event

    def _finish_stream(self, translator: StreamTranslator) -> list[bytes]:
        """Chunks to send after the upstream stream ends; caches completed tool-use turns."""
        if not translator.finished:
            return [sse_error(502, f"[{self.name}] stream ended before message_stop"), SSE_DONE]
        if translator.completed and translator.stop_reason == "tool_use":
            self.turns.put(translator.final_blocks())
        return []
