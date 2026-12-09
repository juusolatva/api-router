"""FastAPI app exposing an OpenAI-compatible API in front of several providers."""

from __future__ import annotations

import asyncio
import logging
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
        for provider, ids in zip(providers, results):
            data.extend(
                {"id": f"{provider.name}/{model_id}", "object": "model", "created": 0, "owned_by": provider.name}
                for model_id in ids
            )
        return data


def create_app(config: Config) -> FastAPI:
    router = Router(config)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0)) as client:
            app.state.client = client
            yield

    app = FastAPI(title="api-router", version=__version__, lifespan=lifespan)
    app.state.router = router

    @app.exception_handler(RouterError)
    async def router_error_handler(_request: Request, exc: RouterError):
        return exc.response()

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(_request: Request, exc: StarletteHTTPException):
        return RouterError(exc.status_code, str(exc.detail)).response()

    allowed_hosts = set(config.server.allowed_hosts)
    if not allowed_hosts and config.server.host in LOOPBACK_HOSTS:
        allowed_hosts = LOOPBACK_HOSTS

    @app.middleware("http")
    async def auth_and_log(request: Request, call_next):
        started = time.monotonic()
        # DNS-rebinding guard: a web page can make the browser talk to localhost under
        # its own domain name. Only accept requests addressed to an allowed host name.
        if allowed_hosts and "*" not in allowed_hosts and request.url.hostname not in allowed_hosts:
            return RouterError(403, f"host {request.url.hostname!r} is not allowed (see server.allowed_hosts)").response()
        # Browsers can send cross-site "simple" POSTs without a CORS preflight, but not
        # with Content-Type: application/json. Requiring it blocks drive-by requests.
        if request.method == "POST" and request.url.path.startswith("/v1/"):
            content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
            if content_type != "application/json":
                return RouterError(415, "Content-Type must be application/json").response()
        expected = config.server.api_key
        if expected and request.url.path.startswith("/v1/"):
            header = request.headers.get("authorization", "")
            token = header[7:] if header.lower().startswith("bearer ") else request.headers.get("x-api-key", "")
            if not secrets.compare_digest(token.encode(), expected.encode()):
                return RouterError(401, "invalid or missing API key", code="invalid_api_key").response()
        response = await call_next(request)
        log.info(
            "%s %s -> %s (%.0f ms)",
            request.method,
            request.url.path,
            response.status_code,
            (time.monotonic() - started) * 1000,
        )
        return response

    async def read_json(request: Request) -> dict:
        try:
            body = await request.json()
        except ValueError as exc:
            raise RouterError(400, "request body must be valid JSON") from exc
        if not isinstance(body, dict):
            raise RouterError(400, "request body must be a JSON object")
        return body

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
        body = await read_json(request)
        provider, upstream_model = router.resolve(body.get("model"))
        log.info("chat %s -> %s/%s%s", body.get("model"), provider.name, upstream_model, " (stream)" if body.get("stream") else "")
        return await provider.chat(request.app.state.client, body, upstream_model, body["model"])

    @app.post("/v1/embeddings")
    async def embeddings(request: Request) -> Response:
        body = await read_json(request)
        provider, upstream_model = router.resolve(body.get("model"))
        return await provider.embeddings(request.app.state.client, body, upstream_model)

    @app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    async def unsupported(path: str):
        return JSONResponse(
            RouterError(404, f"endpoint /v1/{path} is not supported by api-router", code="unsupported_endpoint").body(),
            status_code=404,
        )

    return app
