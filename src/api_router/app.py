"""FastAPI app exposing an OpenAI-compatible API in front of several providers."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import secrets
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__
from .config import Config
from .errors import RouterError
from .providers import Provider, make_provider
from .providers.base import JSON_MEDIA_TYPE

log = logging.getLogger("api_router")

FAILURE_BACKOFF_SECONDS = 30.0
LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


class Router:
    def __init__(self, config: Config):
        self.config = config
        self.providers: dict[str, Provider] = {name: make_provider(cfg) for name, cfg in config.providers.items()}
        self._models: dict[str, tuple[float, list[str]]] = {}
        self._failed: dict[str, float] = {}

    def resolve(self, model: object) -> tuple[Provider, str]:
        if not isinstance(model, str) or not model:
            raise RouterError(400, "model is required", param="model")
        target = self.config.aliases.get(model, model)
        prefix, sep, rest = target.partition("/")
        if sep and prefix in self.providers and rest:
            return self.providers[prefix], rest
        default = self.config.server.default_provider
        if default:
            return self.providers[default], target
        known = ", ".join(sorted(self.providers)) or "none enabled"
        raise RouterError(
            404,
            f"model {model!r} does not name a provider; use '<provider>/<model>' (providers: {known}) or an alias",
            code="model_not_found",
            param="model",
        )

    async def models_for(self, provider: Provider, client: httpx.AsyncClient) -> list[str]:
        ttl = self.config.server.models_cache_seconds
        cached = self._models.get(provider.name)
        now = time.monotonic()
        if cached and now - cached[0] < ttl:
            return cached[1]
        # After a failure, don't hit a dead provider again on every /v1/models call.
        failed_at = self._failed.get(provider.name)
        if failed_at is not None and now - failed_at < FAILURE_BACKOFF_SECONDS:
            return cached[1] if cached else []
        try:
            ids = await provider.list_models(client)
        except Exception as exc:  # one broken provider must not break the whole list
            message = exc.message if isinstance(exc, RouterError) else f"{type(exc).__name__}: {exc}"
            log.warning("could not list models for %s: %s", provider.name, message)
            self._failed[provider.name] = now
            return cached[1] if cached else []
        self._failed.pop(provider.name, None)
        self._models[provider.name] = (now, ids)
        return ids

    async def all_models(self, client: httpx.AsyncClient) -> list[dict]:
        providers = list(self.providers.values())
        results = await asyncio.gather(*(self.models_for(p, client) for p in providers))
        data = [
            {"id": alias, "object": "model", "created": 0, "owned_by": target.partition("/")[0] or "router"}
            for alias, target in self.config.aliases.items()
        ]
        for provider, ids in zip(providers, results, strict=True):
            data.extend(
                {"id": f"{provider.name}/{model_id}", "object": "model", "created": 0, "owned_by": provider.name}
                for model_id in ids
            )
        return data


# C0 and C1 control characters, DEL and the Unicode line/paragraph separators.
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")


def _for_log(value: object) -> str:
    """A client-supplied value made safe for a one-line log entry (log injection).

    CR and LF are escaped so the value can't forge extra log lines, and other control characters (such as ESC,
    which starts terminal escape sequences) are written as Python escapes, e.g. \\x1b.
    """
    text = str(value).replace("\r", "\\r").replace("\n", "\\n")
    return _CONTROL_CHARS.sub(lambda m: m.group().encode("unicode_escape").decode("ascii"), text)


def _allowed_hosts(config: Config) -> set[str]:
    allowed = set(config.server.allowed_hosts)
    if not allowed and config.server.host in LOOPBACK_HOSTS:
        return LOOPBACK_HOSTS
    return allowed


def _check_request(request: Request, allowed_hosts: set[str], api_key: str | None) -> RouterError | None:
    """The error to refuse a request with, or None if it may proceed."""
    # DNS-rebinding guard: a web page can make the browser talk to localhost under
    # its own domain name. Only accept requests addressed to an allowed host name.
    if not _host_allowed(request.url.hostname, allowed_hosts):
        return RouterError(403, f"host {request.url.hostname!r} is not allowed (see server.allowed_hosts)")
    if not request.url.path.startswith("/v1/"):
        return None
    # Browsers can send cross-site "simple" POSTs without a CORS preflight, but not
    # with Content-Type: application/json. Requiring it blocks drive-by requests.
    if request.method == "POST" and _media_type(request) != JSON_MEDIA_TYPE:
        return RouterError(415, f"Content-Type must be {JSON_MEDIA_TYPE}")
    if api_key and not secrets.compare_digest(_client_token(request).encode(), api_key.encode()):
        return RouterError(401, "invalid or missing API key", code="invalid_api_key")
    return None


def _host_allowed(hostname: str | None, allowed_hosts: set[str]) -> bool:
    """An empty set or "*" allows any host name."""
    return not allowed_hosts or "*" in allowed_hosts or hostname in allowed_hosts


def _media_type(request: Request) -> str:
    return request.headers.get("content-type", "").split(";")[0].strip().lower()


def _client_token(request: Request) -> str:
    """API key from `Authorization: Bearer <key>` or, failing that, `x-api-key`."""
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        return header[len("bearer ") :]
    return request.headers.get("x-api-key", "")


def _declared_length(request: Request) -> int:
    """Content-Length, or 0 if it is missing or malformed."""
    value = request.headers.get("content-length", "")
    return int(value) if value.isdecimal() else 0


async def _read_body(request: Request, max_mb: float) -> bytearray:
    """The request body, refused with a 413 as soon as it is known to exceed the limit."""
    max_bytes = max_mb * 1024 * 1024
    too_large = RouterError(413, f"request body is larger than {max_mb:g} MB (see server.max_request_mb)")
    if _declared_length(request) > max_bytes:
        raise too_large
    # Chunked requests declare no length, so count what actually arrives too.
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > max_bytes:
            raise too_large
        body += chunk
    return body


async def _read_json(request: Request, max_mb: float) -> dict:
    raw = await _read_body(request, max_mb)
    try:
        body = json.loads(raw)
    except ValueError as exc:
        raise RouterError(400, "request body must be valid JSON") from exc
    if not isinstance(body, dict):
        raise RouterError(400, "request body must be a JSON object")
    return body


def _add_error_handlers(app: FastAPI) -> None:
    """Return every error, unexpected ones included, in OpenAI's error format."""

    @app.exception_handler(RouterError)
    async def router_error_handler(_request: Request, exc: RouterError):
        return exc.response()

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(_request: Request, exc: StarletteHTTPException):
        return RouterError(exc.status_code, str(exc.detail)).response()

    @app.exception_handler(Exception)
    async def unexpected_error_handler(_request: Request, _exc: Exception):
        # Starlette re-raises the exception after this response, so uvicorn still logs the traceback.
        return RouterError(500, "internal error in api-router; see its log").response()


def create_app(config: Config) -> FastAPI:
    router = Router(config)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0)) as client:
            app.state.client = client
            yield

    app = FastAPI(title="api-router", version=__version__, lifespan=lifespan)
    app.state.router = router

    _add_error_handlers(app)

    allowed_hosts = _allowed_hosts(config)

    @app.middleware("http")
    async def auth_and_log(request: Request, call_next):
        started = time.monotonic()
        rejection = _check_request(request, allowed_hosts, config.server.api_key)
        if rejection is not None:
            return rejection.response()
        response = await call_next(request)
        log.info(
            "%s %s -> %s (%.0f ms)",
            request.method,
            _for_log(request.url.path),
            response.status_code,
            (time.monotonic() - started) * 1000,
        )
        return response

    if config.server.cors_origins:
        # Added last so it wraps the auth middleware and answers preflight requests itself.
        app.add_middleware(
            CORSMiddleware,
            allow_origins=config.server.cors_origins,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
        )

    @app.get("/")
    @app.get("/health")
    async def health():
        return {"status": "ok", "version": __version__, "providers": sorted(router.providers)}

    @app.get("/v1/models")
    async def list_models(request: Request):
        data = await router.all_models(request.app.state.client)
        return {"object": "list", "data": data}

    @app.get("/v1/models/{model_id:path}")
    async def get_model(model_id: str):
        provider, _ = router.resolve(model_id)
        return {"id": model_id, "object": "model", "created": 0, "owned_by": provider.name}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        body = await _read_json(request, config.server.max_request_mb)
        provider, upstream_model = router.resolve(body.get("model"))
        log.info(
            "chat %s -> %s/%s%s",
            _for_log(body.get("model")),
            provider.name,
            _for_log(upstream_model),
            " (stream)" if body.get("stream") else "",
        )
        return await provider.chat(request.app.state.client, body, upstream_model, body["model"])

    @app.post("/v1/embeddings")
    async def embeddings(request: Request) -> Response:
        body = await _read_json(request, config.server.max_request_mb)
        provider, upstream_model = router.resolve(body.get("model"))
        return await provider.embeddings(request.app.state.client, body, upstream_model)

    @app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    async def unsupported(path: str):
        return JSONResponse(
            RouterError(404, f"endpoint /v1/{path} is not supported by api-router", code="unsupported_endpoint").body(),
            status_code=404,
        )

    return app
