import logging
import os

import pytest

from api_router.config import ConfigError, load_config, load_dotenv


def write(tmp_path, text):
    path = tmp_path / "config.toml"
    path.write_text(text)
    return path


def test_defaults_without_file_enable_providers_with_keys(monkeypatch):
    for name in ("MISTRAL_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    monkeypatch.setenv("MISTRAL_API_KEY", "  ")  # blank counts as unset
    config = load_config(None)
    assert list(config.providers) == ["gemini"]
    assert config.providers["gemini"].base_url == "https://generativelanguage.googleapis.com/v1beta/openai"
    assert config.server.port == 4000
    assert config.server.host == "127.0.0.1"
    assert config.server.api_key is None


def test_custom_provider_and_key_env(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_KEY", "abc")
    config = load_config(
        write(
            tmp_path,
            """
[providers.work]
kind = "openai"
api_key_env = "MY_KEY"
base_url = "https://proxy.example.com/v1/"
""",
        )
    )
    provider = config.providers["work"]
    assert provider.api_key == "abc"
    assert provider.base_url == "https://proxy.example.com/v1"


def test_disabled_provider(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    config = load_config(write(tmp_path, "[providers.openai]\nenabled = false\n"))
    assert config.providers == {}


@pytest.mark.parametrize(
    "text",
    [
        pytest.param('[providers.x]\nkind = "bogus"\n', id="unknown-kind"),
        pytest.param('[providers."a/b"]\nkind = "openai_compatible"\nbase_url = "http://x"\n', id="slash-in-name"),
        pytest.param('[providers.x]\nkind = "openai_compatible"\n', id="missing-base-url"),
        pytest.param("not toml [", id="invalid-toml"),
    ],
)
def test_bad_kind_and_names(tmp_path, text):
    path = write(tmp_path, text)
    with pytest.raises(ConfigError):
        load_config(path)


def test_unknown_default_provider_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    config = load_config(write(tmp_path, '[server]\ndefault_provider = "gone"\n[providers.openai]\n'))
    assert config.server.default_provider is None


def test_dotenv(tmp_path, monkeypatch):
    monkeypatch.setenv("KEEP", "original")
    monkeypatch.delenv("NEW_ONE", raising=False)
    monkeypatch.delenv("QUOTED", raising=False)
    env = tmp_path / ".env"
    env.write_text('# comment\nKEEP=changed\nexport NEW_ONE=1\nQUOTED="a b"\nbroken line\n')
    load_dotenv(env)
    assert os.environ["KEEP"] == "original"
    assert os.environ["NEW_ONE"] == "1"
    assert os.environ["QUOTED"] == "a b"
    monkeypatch.delenv("NEW_ONE")
    monkeypatch.delenv("QUOTED")


def test_missing_key_warning_names_the_variable(monkeypatch, caplog):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with caplog.at_level(logging.WARNING, logger="api_router.config"):
        load_config(None)
    assert "environment variable OPENAI_API_KEY is not set" in caplog.text


@pytest.mark.parametrize("value", ["sk-proj-abc123", "AIzaSyExampleExampleExample", "lowercase_name", ""])
def test_missing_key_warning_does_not_echo_key_like_values(tmp_path, caplog, value):
    """A key pasted into api_key_env must not end up in the log."""
    path = write(tmp_path, f'[providers.openai]\napi_key_env = "{value}"\n')
    with caplog.at_level(logging.WARNING, logger="api_router.config"):
        config = load_config(path)
    assert config.providers == {}
    assert "providers.openai.api_key_env" in caplog.text
    if value:
        assert value not in caplog.text
