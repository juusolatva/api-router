# AGENTS.md

Guidance for coding agents working in this repository. See `README.md` for user-facing documentation; keep it in
sync when you change endpoints, options, provider behaviour or limitations.

## Overview

api-router is a local server that speaks OpenAI's Chat Completions API and forwards each request to a cloud provider
(Mistral, Gemini, OpenAI, Anthropic) or an OpenAI-compatible server such as LM Studio, using the user's own API keys.
Models are addressed as `<provider>/<model>` or by an alias from the config file. OpenAI-compatible providers get
the request passed through with small fixes; Anthropic requests and responses, streaming included, are translated to
and from the Messages API.

## Layout

- `src/api_router/__main__.py`: the `api-router` CLI (argument parsing, `.env` loading, starting uvicorn).
- `src/api_router/app.py`: the FastAPI app: routing a model name to a provider, the `/v1/models` cache, and the
  middleware that checks the host name, the content type and the router's own API key.
- `src/api_router/config.py`: built-in provider defaults, the optional TOML file, environment variables and the
  `.env` loader.
- `src/api_router/errors.py`: `RouterError` and the conversion of any upstream error body to OpenAI's error format.
- `src/api_router/providers/base.py`: shared HTTP plumbing (timeouts, upstream errors, SSE parsing and writing).
- `src/api_router/providers/openai_compat.py`: OpenAI, Mistral, Gemini and other OpenAI-compatible servers.
- `src/api_router/providers/anthropic.py`: the Anthropic translation, including `TurnCache`, which replays Claude's
  thinking blocks on tool-call turns that OpenAI clients send back without them.
- `tests/`: pytest with `respx` faking every upstream API; `conftest.py` holds the shared fixtures and URLs.
  `test_cli.py` runs `main()` with `uvicorn.run` patched out, from a temporary directory so no real `.env` or
  `config.toml` is read.

## Constraints

- Listen on localhost by default. A non-loopback host without `ROUTER_API_KEY` must keep logging its warning.
- Never log or return API keys, either the providers' or the router's own.
- Keep every error the router returns in OpenAI's `{"error": {...}}` format, streaming errors included.
- Keep the browser protections in `app.py`: the host-name check against DNS rebinding and the
  `Content-Type: application/json` requirement against cross-site "simple" POSTs.
- Read request bodies through `_read_json` in `app.py`, which enforces `server.max_request_mb`; never call
  `request.json()` or `request.body()` directly.
- Pass client-supplied values, the request path included, through `_for_log` before logging them.
- Requests and responses follow OpenAI's Chat Completions API; don't invent fields clients wouldn't send or expect.

## Checking changes

```sh
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Tests fake every upstream API with `respx`, so they need no API keys. CI (`.github/workflows/ci.yml`) runs on
pushes to `main`, pull requests and weekly. It runs the same checks, checks that `uv.lock` is up to date, runs the
tests on Python 3.11 to 3.14 (every version `requires-python` allows; keep the README's Python badge in step) and
sends coverage to SonarQube Cloud. Coverage locally: `uv run coverage run -m pytest && uv run coverage report`.

The other checks:

- **SonarQube Cloud** (`sonar-project.properties`): project `juusolatva_api-router`, analysed by the `sonarqube` CI
  job; automatic analysis is off, so only CI runs the analysis. The job skips the scan with a warning when
  `SONAR_TOKEN` is unavailable (fork and Dependabot pull requests; don't add it as a Dependabot secret). Sonar's limit
  for cognitive complexity is 15 per function.
- **CodeScene** (`.codescene/code-health-rules.json`): default rules except that tests may take up to 8 arguments
  (pytest fixtures).
- **OSV-Scanner** (`.github/workflows/osv-scanner.yml`) scans dependencies on pushes to `main`, pull requests and
  weekly; findings fail the run and appear in its log. While the `OSV_UPLOAD_SARIF` repository variable is `true`
  (it is), scans of `main` and of same-repository pull requests also upload them to GitHub code scanning; fork pull
  requests get a read-only token, so their findings stay in the job log. Dependabot (`.github/dependabot.yml`)
  updates `uv.lock` and the pinned actions.

### CodeScene Code Health

After changing code, run `code_health_review` (CodeScene MCP) on the changed files. If Code Health drops, fix the
issues, run the review again, and use `code_health_score` to confirm the result. Before finishing, run
`pre_commit_code_health_safeguard` and only stop when it passes.

### Commits

Formatting-only commits go in `.git-blame-ignore-revs`.

## Backlog

Status as of 2026-12-14: CI runs ruff, the lockfile check, the tests on Python 3.11 to 3.14 (93% line and branch
coverage) and, when `SONAR_TOKEN` is available, the SonarQube Cloud scan; CodeQL, OSV-Scanner, Dependabot, CodeScene,
Gemini Code Assist and Sourcery are set up. Changes go through pull requests. `main` has no required status checks, by
choice.

Nothing is open.
