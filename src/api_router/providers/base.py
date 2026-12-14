"""Shared provider plumbing."""

from __future__ import annotations

import codecs
import json
import logging
import re
from collections.abc import AsyncIterator

import httpx
from fastapi.responses import JSONResponse, Response, StreamingResponse

from ..config import ProviderConfig
from ..errors import RouterError, error_body, normalize_upstream_error

log = logging.getLogger(__name__)

CONNECT_TIMEOUT = 10.0
MODELS_TIMEOUT = 15.0
SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
SSE_DONE = b"data: [DONE]\n\n"
JSON_MEDIA_TYPE = "application/json"


class Provider:
    """Base class: one configured upstream provider."""

    def __init__(self, config: ProviderConfig):
        self.config = config

    @property
    def name(self) -> str:
        return self.config.name

    def headers(self) -> dict[str, str]:
        raise NotImplementedError

    async def list_models(self, client: httpx.AsyncClient) -> list[str]:
        raise NotImplementedError

    async def chat(self, client: httpx.AsyncClient, body: dict, upstream_model: str, requested_model: str) -> Response:
        raise NotImplementedError

    async def embeddings(self, client: httpx.AsyncClient, body: dict, upstream_model: str) -> Response:
        raise RouterError(400, f"provider {self.name!r} does not support embeddings", code="unsupported_endpoint")

    # -- helpers -----------------------------------------------------------

    def url(self, path: str) -> str:
        return f"{self.config.base_url}/{path.lstrip('/')}"

    def timeout(self, read: float | None = None) -> httpx.Timeout:
        return httpx.Timeout(read if read is not None else self.config.timeout, connect=CONNECT_TIMEOUT)

    async def get_json(
        self, client: httpx.AsyncClient, path: str, params: dict | None = None, read_timeout: float | None = None
    ) -> dict:
        resp = await self._send(client, "GET", path, params=params, timeout=self.timeout(read_timeout))
        if resp.status_code >= 400:
            body = normalize_upstream_error(resp.status_code, resp.content, self.name)
            raise RouterError(resp.status_code, body["error"]["message"])
        try:
            data = resp.json()
        except ValueError as exc:
            raise RouterError(502, f"[{self.name}] upstream returned a non-JSON response for {path}") from exc
        if not isinstance(data, dict):
            raise RouterError(502, f"[{self.name}] upstream returned an unexpected response for {path}")
        return data

    async def post_json(self, client: httpx.AsyncClient, path: str, payload: dict) -> httpx.Response:
        return await self._send(client, "POST", path, json=payload)

    async def _send(self, client: httpx.AsyncClient, method: str, path: str, **kwargs) -> httpx.Response:
        try:
            kwargs.setdefault("timeout", self.timeout())
            return await client.request(method, self.url(path), headers=self.headers(), **kwargs)
        except httpx.TimeoutException as exc:
            raise RouterError(504, f"[{self.name}] upstream timed out: {type(exc).__name__}") from exc
        except httpx.HTTPError as exc:
            raise RouterError(502, f"[{self.name}] upstream request failed: {type(exc).__name__}: {exc}") from exc

    async def open_stream(self, client: httpx.AsyncClient, path: str, payload: dict) -> httpx.Response:
        """Start a streaming POST. Raises RouterError for transport errors and upstream HTTP errors."""
        request = client.build_request(
            "POST", self.url(path), json=payload, headers=self.headers(), timeout=self.timeout()
        )
        try:
            resp = await client.send(request, stream=True)
        except httpx.TimeoutException as exc:
            raise RouterError(504, f"[{self.name}] upstream timed out: {type(exc).__name__}") from exc
        except httpx.HTTPError as exc:
            raise RouterError(502, f"[{self.name}] upstream request failed: {type(exc).__name__}: {exc}") from exc
        if resp.status_code >= 400:
            try:
                content = await resp.aread()
            finally:
                await resp.aclose()
            raise UpstreamHTTPError(resp.status_code, normalize_upstream_error(resp.status_code, content, self.name))
        return resp

    def upstream_error_response(self, resp: httpx.Response) -> JSONResponse:
        return JSONResponse(
            normalize_upstream_error(resp.status_code, resp.content, self.name), status_code=resp.status_code
        )


class UpstreamHTTPError(Exception):
    """Upstream returned an HTTP error status; body is already OpenAI-shaped."""

    def __init__(self, status: int, body: dict):
        super().__init__(body["error"]["message"])
        self.status = status
        self.body = body

    def response(self) -> JSONResponse:
        return JSONResponse(self.body, status_code=self.status)


def sse_event(data: dict | str) -> bytes:
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"data: {payload}\n\n".encode()


def sse_error(status: int, message: str) -> bytes:
    return sse_event(error_body(status, message))


def streaming_response(chunks: AsyncIterator[bytes]) -> StreamingResponse:
    return StreamingResponse(chunks, media_type="text/event-stream", headers=SSE_HEADERS)


async def iter_sse_lines(resp: httpx.Response) -> AsyncIterator[str]:
    """Split a byte stream into lines on CR, LF or CRLF only, as the SSE spec requires.

    httpx's aiter_lines() also splits on Unicode separators such as U+2028, which can
    appear inside JSON strings and would cut events in half.
    """
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    buffer = ""
    async for chunk in resp.aiter_bytes():
        buffer += decoder.decode(chunk)
        while True:
            match = _LINE_END.search(buffer)
            if match is None:
                break
            # A trailing CR may be the first half of a CRLF split across chunks.
            if match.group() == "\r" and match.end() == len(buffer):
                break
            yield buffer[: match.start()]
            buffer = buffer[match.end() :]
    buffer += decoder.decode(b"", final=True)
    if buffer.endswith("\r"):
        buffer = buffer[:-1]
        yield buffer
        buffer = ""
    if buffer:
        yield buffer


_LINE_END = re.compile(r"\r\n|\r|\n")


async def iter_sse_data(resp: httpx.Response) -> AsyncIterator[tuple[str | None, str]]:
    """Yield (event, data) pairs from an SSE response. Handles multi-line data fields.

    An event that is not terminated by a blank line before EOF is discarded (SSE spec).
    """
    event: str | None = None
    data_lines: list[str] = []
    async for line in iter_sse_lines(resp):
        if line == "":
            if data_lines:
                yield event, "\n".join(data_lines)
            event, data_lines = None, []
            continue
        if line.startswith(":"):
            continue
        field_name, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field_name == "event":
            event = value
        elif field_name == "data":
            data_lines.append(value)
