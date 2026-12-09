import textwrap

import pytest
import respx
from fastapi.testclient import TestClient

from api_router.app import create_app
from api_router.config import load_config

CONFIG = """
[server]
models_cache_seconds = 0

[providers.mistral]
kind = "mistral"

[providers.gemini]
kind = "gemini"

[providers.openai]
kind = "openai"

[providers.anthropic]
kind = "anthropic"

[providers.local]
kind = "openai_compatible"
base_url = "http://localhost:1234/v1"
models = ["qwen3-8b"]

[aliases]
fast = "gemini/gemini-flash"
claude = "anthropic/claude-haiku-5-5"
"""

MISTRAL = "https://api.mistral.ai/v1"
GEMINI = "https://generativelanguage.googleapis.com/v1beta/openai"
OPENAI = "https://api.openai.com/v1"
ANTHROPIC = "https://api.anthropic.com/v1"
LOCAL = "http://localhost:1234/v1"


@pytest.fixture
def env(monkeypatch):
    for name in ("MISTRAL_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(name, f"test-{name.lower()}")
    monkeypatch.delenv("ROUTER_API_KEY", raising=False)


def make_client(tmp_path, text: str = CONFIG) -> TestClient:
    path = tmp_path / "config.toml"
    path.write_text(textwrap.dedent(text))
    return TestClient(create_app(load_config(path)), base_url="http://localhost")


@pytest.fixture
def client(env, tmp_path):
    with make_client(tmp_path) as test_client:
        yield test_client


@pytest.fixture
def mock():
    with respx.mock(assert_all_called=False) as router:
        yield router
