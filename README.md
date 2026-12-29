# api-router

[![CI](https://github.com/juusolatva/api-router/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/juusolatva/api-router/actions/workflows/ci.yml)
[![Quality Gate Status](https://sonarcloud.io/api/project_badges/measure?project=juusolatva_api-router&metric=alert_status)](https://sonarcloud.io/summary/new_code?id=juusolatva_api-router)
[![CodeScene Average Code Health](https://codescene.io/projects/89037/status-badges/average-code-health)](https://codescene.io/projects/89037)
[![Coverage](https://sonarcloud.io/api/project_badges/measure?project=juusolatva_api-router&metric=coverage)](https://sonarcloud.io/summary/overall?id=juusolatva_api-router)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)](https://www.python.org/downloads/)

A small local server that speaks the OpenAI Chat Completions API (the same one LM Studio and
Ollama expose on `/v1`) and forwards each request to a cloud provider: **Mistral**, **Google
Gemini**, **OpenAI** or **Anthropic Claude**, using your own API keys. Point an app that already
works with LM Studio or Ollama at this server instead and it can use cloud models without code changes.

```
your app ──OpenAI API──▶ api-router (localhost:4000) ──▶ Mistral / Gemini / OpenAI / Anthropic / LM Studio
```

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env              # add the API keys you have
cp config.example.toml config.toml  # optional; without it every provider with a key is enabled
uv run api-router                 # listens on http://127.0.0.1:4000
```

Options: `--config PATH`, `--env-file PATH`, `--host`, `--port`, `--log-level debug`.
The config path can also come from `API_ROUTER_CONFIG`.

In your app, set the OpenAI-compatible base URL to `http://localhost:4000/v1`. The API key can
be anything unless you set `ROUTER_API_KEY`, in which case the app must send that value.

## Choosing a model

Model names are `<provider>/<upstream model id>`:

| Example | Goes to |
|---|---|
| `mistral/mistral-small-latest` | Mistral |
| `gemini/gemini-2.5-flash` | Gemini (OpenAI-compatible endpoint) |
| `openai/gpt-5-nano` | OpenAI |
| `anthropic/claude-haiku-5-5` | Anthropic Messages API (translated) |

`GET /v1/models` lists every model the enabled providers report, already prefixed, plus any
aliases from `config.toml` (for example `fast = "gemini/gemini-2.5-flash"`). Set
`server.default_provider` to also accept bare model names.

## Endpoints

| Endpoint | Notes |
|---|---|
| `POST /v1/chat/completions` | Streaming and non-streaming, tools, images, JSON output |
| `POST /v1/embeddings` | Mistral, Gemini, OpenAI and OpenAI-compatible providers; Anthropic has no embeddings API |
| `GET /v1/models`, `GET /v1/models/{id}` | Aggregated, cached for `models_cache_seconds` |
| `GET /health` | Lists enabled providers; never requires the router key |

## What the router changes per provider

**OpenAI, Mistral, Gemini and other OpenAI-compatible servers** get the request almost unchanged
(streamed bytes are passed straight through). Small fixes:

- OpenAI: `max_tokens` → `max_completion_tokens` (reasoning models reject `max_tokens`).
- Mistral, Gemini, others: `max_completion_tokens` → `max_tokens`.
- Mistral: `seed` → `random_seed`; OpenAI-only fields (`user`, `store`, `metadata`,
  `service_tier`, `logit_bias`, `stream_options`, `modalities`, `audio`) are removed.
- Gemini: `store`, `service_tier`, `metadata`, `logit_bias` are removed.
- Add more per provider with `drop_params`.

**Anthropic** is translated to the native Messages API (Anthropic's own OpenAI-compatible
endpoint is documented as a testing aid, not for production):

- `system`/`developer` messages become the top-level `system` prompt.
- Images (`image_url` with a data URI or https URL) and base64 PDF `file` parts are converted.
  Audio is rejected with a 400.
- `tools`, `tool_calls` and `tool` messages map to `tool_use`/`tool_result` blocks.
  `tool_choice: "required"` → `any`, a named function → `tool`, `parallel_tool_calls: false` →
  `disable_parallel_tool_use`. **Claude Opus 5.5, Sonnet 5.5 and Fable 5.1+ reject forced tool
  choice** (`required` or a named function); the router passes that 400 back rather than
  silently changing it.
- `response_format: json_schema` → structured outputs (`output_config.format`);
  `json_object` adds a "reply with JSON only" instruction to the system prompt.
- `reasoning_effort` → `output_config.effort` (`minimal`/`none` → `low`).
- `max_tokens` is required by Claude; `default_max_tokens` (16000) is used when the client sends none.
- `temperature`, `top_p`, `top_k`, `seed`, penalties, `logit_bias` and `logprobs` are dropped:
  API version `2026-10-21` rejects sampling parameters on every model. `n > 1` is a 400.
- **Thinking replay.** Claude's newer models expect the assistant turn that made a tool call to be
  sent back unchanged, thinking blocks included. OpenAI-style apps only keep text and
  `tool_calls`, so the router keeps the last 2000 such turns in memory (keyed by tool call id) and
  substitutes the original blocks when the app sends the turn back. After a router restart the
  turn is rebuilt from what the app sent.
- With `expose_thinking = true`, summarized thinking is requested and returned as
  `reasoning_content` (message field and stream deltas).

Errors from every provider are returned in OpenAI's `{"error": {...}}` shape with the upstream
status code, prefixed with the provider name. Timeouts are 504, connection failures 502. Requests
the router can't translate for Anthropic get a 400, and an unexpected failure inside the router is
a 500 in the same shape.
If one provider's model list can't be fetched, `/v1/models` still lists the others and retries
that provider after 30 seconds.

## Security

The router spends your API credits, so it only listens on `127.0.0.1` by default.

- **`ROUTER_API_KEY`**: when set, every `/v1/*` request must send `Authorization: Bearer <key>`
  (or `x-api-key`). Set it before binding to another address (`--host 0.0.0.0`).
- **Host check**: when bound to localhost, requests must be addressed to `localhost`,
  `127.0.0.1` or `::1`. This blocks DNS-rebinding attacks, where a web page reaches your
  localhost under its own domain name. Use `server.allowed_hosts` to add names.
- **JSON only**: `POST` requests must use `Content-Type: application/json`, so a web page can't
  make your browser send drive-by requests to the router.
- **Request size**: request bodies over 50 MB get a 413, so a client can't fill the router's memory with one huge
  request. Change it with `server.max_request_mb`. There is no limit on concurrent requests; if you expose the
  router beyond your own machine, set one in a reverse proxy.
- **CORS** is off. List browser origins in `server.cors_origins` if a web app calls the router
  directly from the browser.
- API keys are read from the environment, and the router never logs them itself. Upstream error
  messages are logged and returned as-is, and OpenAI's "incorrect API key" error quotes part of
  the key.

## Known limitations

- Only the OpenAI-compatible `/v1` API is served. Apps that use Ollama's native API
  (`/api/chat`, `/api/tags`) are not supported yet.
- Responses from pass-through providers report the upstream model name (e.g. `gemini-2.5-flash`),
  not the prefixed name the app asked for. Anthropic responses use the requested name.
- Anthropic: no `logprobs`, no `n > 1`, no audio input, no prompt-caching controls.
- Gemini's and Mistral's handling of some OpenAI fields is undocumented; if a provider rejects
  a field your app sends, add it to that provider's `drop_params`.

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Tests fake every upstream API with `respx`, so they need no keys and cost nothing. CI runs the same checks on
Python 3.11 to 3.14.

## License

[MIT](LICENSE)
