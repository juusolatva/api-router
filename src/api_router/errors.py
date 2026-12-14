"""OpenAI-shaped error responses."""

from __future__ import annotations

import json

from fastapi.responses import JSONResponse

_TYPE_BY_STATUS = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    413: "invalid_request_error",
    422: "invalid_request_error",
    429: "rate_limit_error",
    502: "upstream_error",
    503: "upstream_error",
    504: "timeout_error",
}


class RouterError(Exception):
    """An error the router reports to the client in OpenAI's error format."""

    def __init__(self, status: int, message: str, code: str | None = None, param: str | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.code = code
        self.param = param

    def body(self) -> dict:
        return error_body(self.status, self.message, self.code, self.param)

    def response(self) -> JSONResponse:
        return JSONResponse(self.body(), status_code=self.status)


def error_body(status: int, message: str, code: str | None = None, param: str | None = None, type_: str | None = None) -> dict:
    return {
        "error": {
            "message": message,
            "type": type_ or _TYPE_BY_STATUS.get(status, "api_error" if status >= 500 else "invalid_request_error"),
            "param": param,
            "code": code,
        }
    }


def normalize_upstream_error(status: int, content: bytes, provider: str) -> dict:
    """Turn any upstream error body into OpenAI's {"error": {...}} shape."""
    text = content.decode("utf-8", errors="replace")
    try:
        data = json.loads(text)
    except ValueError:
        data = None

    # Gemini's compat layer sometimes wraps the error in a list.
    if isinstance(data, list) and data and isinstance(data[0], dict):
        data = data[0]

    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            # Anthropic nests type and message in an "error" object next to type "error";
            # OpenAI and Gemini put message, type, code and param in the "error" object.
            message = err.get("message") or json.dumps(err)
            code = err.get("code")
            return error_body(
                status,
                f"[{provider}] {message}",
                code=str(code) if code is not None else None,
                param=err.get("param"),
                type_=err.get("type") if isinstance(err.get("type"), str) else None,
            )
        if isinstance(err, str):
            return error_body(status, f"[{provider}] {err}")
        # Mistral validation errors: {"detail": [...]} or {"message": ...}
        for key in ("message", "detail"):
            if key in data:
                detail = data[key]
                message = detail if isinstance(detail, str) else json.dumps(detail)
                return error_body(status, f"[{provider}] {message}")

    snippet = text.strip()[:500] or f"HTTP {status}"
    return error_body(status, f"[{provider}] {snippet}")
