"""Configuration: built-in provider defaults, optional TOML file, environment variables."""

from __future__ import annotations

import logging
import math
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

# Provider kinds the router knows how to talk to.
KINDS = ("openai", "mistral", "gemini", "anthropic", "openai_compatible")

# Defaults used when a provider of that kind does not set its own values.
KIND_DEFAULTS: dict[str, dict[str, str]] = {
    "openai": {"base_url": "https://api.openai.com/v1", "api_key_env": "OPENAI_API_KEY"},
    "mistral": {"base_url": "https://api.mistral.ai/v1", "api_key_env": "MISTRAL_API_KEY"},
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "api_key_env": "GEMINI_API_KEY",
    },
    "anthropic": {"base_url": "https://api.anthropic.com/v1", "api_key_env": "ANTHROPIC_API_KEY"},
    "openai_compatible": {},
}

# Used when no config file exists: one provider per kind, named after the kind.
DEFAULT_PROVIDERS = ("mistral", "gemini", "openai", "anthropic")


class ConfigError(Exception):
    pass


@dataclass
class ProviderConfig:
    name: str
    kind: str
    base_url: str
    api_key: str | None = None
    # Optional fixed model list; when empty, the upstream /models endpoint is queried.
    models: list[str] = field(default_factory=list)
    # Request fields removed before forwarding (OpenAI-compatible kinds).
    drop_params: list[str] = field(default_factory=list)
    # Anthropic only.
    default_max_tokens: int = 16000
    expose_thinking: bool = False
    anthropic_version: str = "2026-10-21"
    timeout: float = 600.0


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 4000
    api_key: str | None = None
    models_cache_seconds: int = 600
    # Larger request bodies are refused with a 413 instead of being read into memory.
    max_request_mb: float = 50.0
    default_provider: str | None = None
    # Host names clients may address the server by. Empty: loopback names when bound to
    # localhost, anything otherwise. ["*"] disables the check.
    allowed_hosts: list[str] = field(default_factory=list)
    # Browser origins allowed to call the API (CORS). Empty: none.
    cors_origins: list[str] = field(default_factory=list)


@dataclass
class Config:
    server: ServerConfig
    providers: dict[str, ProviderConfig]
    aliases: dict[str, str] = field(default_factory=dict)


def load_dotenv(path: Path) -> None:
    """Minimal .env loader: KEY=VALUE lines; never overrides variables already set."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        parsed = _parse_dotenv_line(raw)
        if parsed is None:
            continue
        key, value = parsed
        if key and key not in os.environ:
            os.environ[key] = value


def _parse_dotenv_line(raw: str) -> tuple[str, str] | None:
    """Split one .env line into (key, value); None for blank lines, comments and junk."""
    line = raw.strip()
    if not line or line.startswith("#") or "=" not in line:
        return None
    key, _, value = line.removeprefix("export ").partition("=")
    return key.strip(), _dotenv_value(value.strip())


def _dotenv_value(value: str) -> str:
    if value[:1] in ("'", '"'):
        end = value.find(value[0], 1)
        return value[1:end] if end != -1 else value[1:]
    # Unquoted values end at an inline comment: KEY=value  # comment
    for marker in (" #", "\t#"):
        if marker in value:
            value = value[: value.index(marker)].rstrip()
    return value


def _env(name: str | None) -> str | None:
    if not name:
        return None
    value = os.environ.get(name, "").strip()
    return value or None


def _str_list(where: str, value) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ConfigError(f"{where} must be a list of strings")
    return list(value)


def _number(where: str, value, cast):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where} must be a number")
    return cast(value)


def _positive_number(where: str, value, cast):
    number = _number(where, value, cast)
    if not math.isfinite(number) or number <= 0:
        raise ConfigError(f"{where} must be a finite number greater than 0")
    return number


def _table(where: str, value) -> dict:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"{where} must be a table")
    return value


def _key_env_setting(name: str, raw: dict, default: str | None) -> str | None:
    value = raw.get("api_key_env", default)
    if value is not None and not isinstance(value, str):
        raise ConfigError(f"providers.{name}.api_key_env must be a string (the name of an environment variable)")
    return value


def _warn_missing_key(provider: str, api_key_env: str | None, default: str | None) -> None:
    """Warn that a provider has no API key without ever logging a configured api_key_env value.

    Only the kind's built-in variable name (a constant) is named: a configured value may be the key itself,
    pasted into api_key_env by mistake.
    """
    if default is not None and api_key_env == default:
        log.warning("provider %r disabled: environment variable %s is not set", provider, default)
    else:
        log.warning(
            "provider %r disabled: the environment variable named by its api_key_env setting is not set "
            "(api_key_env holds the variable's name, not the key)",
            provider,
        )


def _build_provider(name: str, raw: dict) -> ProviderConfig | None:
    if "/" in name:
        raise ConfigError(f"provider name {name!r} must not contain '/'")
    kind = raw.get("kind", name)
    if kind not in KINDS:
        raise ConfigError(f"provider {name!r}: unknown kind {kind!r} (expected one of {', '.join(KINDS)})")
    defaults = KIND_DEFAULTS[kind]
    base_url = raw.get("base_url") or defaults.get("base_url")
    if not base_url:
        raise ConfigError(f"provider {name!r}: base_url is required for kind {kind!r}")

    default_key_env = defaults.get("api_key_env")
    api_key_env = _key_env_setting(name, raw, default_key_env)
    api_key = _env(api_key_env)
    if api_key is None and kind != "openai_compatible":
        _warn_missing_key(name, api_key_env, default_key_env)
        return None

    if raw.get("enabled", True) is False:
        log.info("provider %r disabled in config", name)
        return None

    where = f"providers.{name}"
    return ProviderConfig(
        name=name,
        kind=kind,
        base_url=base_url.rstrip("/"),
        api_key=api_key,
        models=_str_list(f"{where}.models", raw.get("models")),
        drop_params=_str_list(f"{where}.drop_params", raw.get("drop_params")),
        default_max_tokens=_number(f"{where}.default_max_tokens", raw.get("default_max_tokens", 16000), int),
        expose_thinking=bool(raw.get("expose_thinking", False)),
        anthropic_version=str(raw.get("anthropic_version", "2026-10-21")),
        timeout=_number(f"{where}.timeout", raw.get("timeout", 600.0), float),
    )


def load_config(path: Path | None) -> Config:
    """Load config from a TOML file, or build the default config when path is None."""
    raw: dict = {}
    if path is not None:
        try:
            with path.open("rb") as fh:
                raw = tomllib.load(fh)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"{path}: {exc}") from exc

    server_raw = _table("server", raw.get("server"))
    server = ServerConfig(
        host=str(server_raw.get("host", "127.0.0.1")),
        port=_number("server.port", server_raw.get("port", 4000), int),
        api_key=_env(server_raw.get("api_key_env", "ROUTER_API_KEY")),
        models_cache_seconds=_number("server.models_cache_seconds", server_raw.get("models_cache_seconds", 600), int),
        max_request_mb=_positive_number("server.max_request_mb", server_raw.get("max_request_mb", 50.0), float),
        default_provider=server_raw.get("default_provider"),
        allowed_hosts=_str_list("server.allowed_hosts", server_raw.get("allowed_hosts")),
        cors_origins=_str_list("server.cors_origins", server_raw.get("cors_origins")),
    )

    if "providers" in raw:
        providers_raw = _table("providers", raw["providers"])
    else:
        providers_raw = {name: {"kind": name} for name in DEFAULT_PROVIDERS}
    providers: dict[str, ProviderConfig] = {}
    for name, provider_raw in providers_raw.items():
        provider = _build_provider(name, _table(f"providers.{name}", provider_raw))
        if provider is not None:
            providers[name] = provider

    aliases = {str(k): str(v) for k, v in _table("aliases", raw.get("aliases")).items()}

    if server.default_provider and server.default_provider not in providers:
        log.warning("default_provider %r is not an enabled provider; ignoring", server.default_provider)
        server.default_provider = None

    if not providers:
        log.warning("no providers are enabled; set API keys in the environment or .env")

    return Config(server=server, providers=providers, aliases=aliases)
