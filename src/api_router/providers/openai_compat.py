"""Providers that already speak OpenAI's Chat Completions format: OpenAI, Mistral, Gemini, LM Studio, Ollama..."""

from __future__ import annotations

import logging

import httpx
from fastapi.responses import Response

from ..errors import RouterError
from .base import (
    JSON_MEDIA_TYPE,
    MODELS_TIMEOUT,
    SSE_DONE,
    Provider,
    UpstreamHTTPError,
    sse_error,
    streaming_response,
)

log = logging.getLogger(__name__)

# OpenAI-only request fields that a provider is known or likely to reject.
# Extend per provider with `drop_params` in the config file.
DEFAULT_DROPS: dict[str, tuple[str, ...]] = {
    "openai": (),
    "mistral": ("store", "service_tier", "metadata", "logit_bias", "user", "stream_options", "modalities", "audio"),
    "gemini": ("store", "service_tier", "metadata", "logit_bias"),
    "openai_compatible": (),
}


class OpenAICompatProvider(Provider):
    def headers(self) -> dict[str, str]:
        headers = {"Content-Type": JSON_MEDIA_TYPE}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    async def list_models(self, client: httpx.AsyncClient) -> list[str]:
        if self.config.models:
            return list(self.config.models)
        data = await self.get_json(client, "models", read_timeout=MODELS_TIMEOUT)
        items = data.get("data")
        if not isinstance(items, list):
            raise RouterError(502, f"[{self.name}] /models response has no data list")
        ids = []
        for item in items:
            model_id = item.get("id") if isinstance(item, dict) else None
            if not isinstance(model_id, str) or not model_id:
                continue
            # Gemini lists models as "models/<id>" but accepts the bare id.
            if model_id.startswith("models/"):
                model_id = model_id[len("models/") :]
            ids.append(model_id)
        return ids

    def prepare_chat(self, body: dict, upstream_model: str) -> dict:
        payload = dict(body)
        payload["model"] = upstream_model
        kind = self.config.kind

        if kind == "openai":
            # max_tokens is deprecated and rejected by reasoning models.
            if "max_tokens" in payload and "max_completion_tokens" not in payload:
                payload["max_completion_tokens"] = payload.pop("max_tokens")
        else:
            if "max_completion_tokens" in payload:
                value = payload.pop("max_completion_tokens")
                payload.setdefault("max_tokens", value)

        if kind == "mistral" and "seed" in payload:
            payload.setdefault("random_seed", payload.pop("seed"))

        for key in (*DEFAULT_DROPS.get(kind, ()), *self.config.drop_params):
            payload.pop(key, None)
        return payload

    async def chat(self, client: httpx.AsyncClient, body: dict, upstream_model: str, requested_model: str) -> Response:
        payload = self.prepare_chat(body, upstream_model)

        if not payload.get("stream"):
            resp = await self.post_json(client, "chat/completions", payload)
            if resp.status_code >= 400:
                return self.upstream_error_response(resp)
            return Response(resp.content, status_code=resp.status_code, media_type=JSON_MEDIA_TYPE)

        try:
            resp = await self.open_stream(client, "chat/completions", payload)
        except UpstreamHTTPError as exc:
            return exc.response()

        async def passthrough():
            try:
                async for chunk in resp.aiter_bytes():
                    yield chunk
            except httpx.HTTPError as exc:
                log.warning("[%s] stream interrupted: %s", self.name, exc)
                yield sse_error(502, f"[{self.name}] stream interrupted: {type(exc).__name__}")
                yield SSE_DONE
            finally:
                await resp.aclose()

        return streaming_response(passthrough())

    async def embeddings(self, client: httpx.AsyncClient, body: dict, upstream_model: str) -> Response:
        payload = dict(body)
        payload["model"] = upstream_model
        for key in self.config.drop_params:
            payload.pop(key, None)
        resp = await self.post_json(client, "embeddings", payload)
        if resp.status_code >= 400:
            return self.upstream_error_response(resp)
        return Response(resp.content, status_code=resp.status_code, media_type=JSON_MEDIA_TYPE)
