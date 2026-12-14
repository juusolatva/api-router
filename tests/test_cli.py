"""The `api-router` command line (api_router.__main__.main), with uvicorn.run patched out."""

import logging

import pytest

from api_router import __main__ as cli


@pytest.fixture
def served(env, tmp_path, monkeypatch):
    """Run main() from an empty directory (no stray .env or config.toml) and record what it would serve."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("API_ROUTER_CONFIG", raising=False)
    calls = []

    def fake_run(app, **kwargs):
        calls.append({"app": app, **kwargs})

    monkeypatch.setattr(cli.uvicorn, "run", fake_run)
    return calls


def write_config(path, port):
    path.write_text(f"[server]\nport = {port}\n")
    return path


def router_config(call):
    return call["app"].state.router.config


def test_defaults_without_config_file(served):
    assert cli.main([]) == 0
    assert len(served) == 1
    call = served[0]
    assert call["host"] == "127.0.0.1"
    assert call["port"] == 4000
    assert call["log_level"] == "info"
    assert call["access_log"] is False
    assert sorted(router_config(call).providers) == ["anthropic", "gemini", "mistral", "openai"]


def test_config_option_wins_over_env_and_cwd(served, tmp_path, monkeypatch):
    write_config(tmp_path / "config.toml", 4001)
    monkeypatch.setenv("API_ROUTER_CONFIG", str(write_config(tmp_path / "env.toml", 4002)))
    option = write_config(tmp_path / "option.toml", 4003)
    assert cli.main(["--config", str(option)]) == 0
    assert served[0]["port"] == 4003


def test_env_variable_wins_over_cwd(served, tmp_path, monkeypatch):
    write_config(tmp_path / "config.toml", 4001)
    monkeypatch.setenv("API_ROUTER_CONFIG", str(write_config(tmp_path / "env.toml", 4002)))
    assert cli.main([]) == 0
    assert served[0]["port"] == 4002


def test_config_toml_in_cwd_is_used(served, tmp_path):
    write_config(tmp_path / "config.toml", 4001)
    assert cli.main([]) == 0
    assert served[0]["port"] == 4001


def test_host_and_port_options_override_config(served, tmp_path):
    config = write_config(tmp_path / "c.toml", 4001)
    assert cli.main(["--config", str(config), "--host", "::1", "--port", "5000", "--log-level", "debug"]) == 0
    call = served[0]
    assert call["host"] == "::1"
    assert call["port"] == 5000
    assert call["log_level"] == "debug"
    # The app sees the overridden host, which decides the default allowed host names.
    assert router_config(call).server.host == "::1"


def test_port_zero_is_passed_through(served, tmp_path):
    """--port 0 asks the OS for a free port; it must not fall back to the configured port."""
    config = write_config(tmp_path / "c.toml", 4001)
    assert cli.main(["--config", str(config), "--port", "0"]) == 0
    assert served[0]["port"] == 0


@pytest.mark.parametrize("source", ["option", "env"])
def test_missing_config_file_exits_2(served, tmp_path, monkeypatch, capsys, source):
    missing = tmp_path / "nope.toml"
    if source == "option":
        argv = ["--config", str(missing)]
    else:
        argv = []
        monkeypatch.setenv("API_ROUTER_CONFIG", str(missing))
    assert cli.main(argv) == 2
    assert served == []
    assert f"config file not found: {missing}" in capsys.readouterr().err


def test_invalid_config_exits_2(served, tmp_path, capsys):
    bad = tmp_path / "bad.toml"
    bad.write_text("[server]\nport = 'abc'\n")
    assert cli.main(["--config", str(bad)]) == 2
    assert served == []
    assert "server.port must be a number" in capsys.readouterr().err


def test_env_file_is_loaded(served, tmp_path, monkeypatch):
    # Recorded by monkeypatch, so the variable load_dotenv sets is removed again after the test.
    monkeypatch.setenv("ROUTER_API_KEY", "placeholder")
    monkeypatch.delenv("ROUTER_API_KEY")
    env_file = tmp_path / "custom.env"
    env_file.write_text("ROUTER_API_KEY=from-env-file\n")
    assert cli.main(["--env-file", str(env_file)]) == 0
    assert router_config(served[0]).server.api_key == "from-env-file"


@pytest.mark.parametrize(
    ("host", "api_key", "warned"),
    [
        ("0.0.0.0", None, True),
        ("0.0.0.0", "secret", False),
        ("127.0.0.1", None, False),
        ("localhost", None, False),
    ],
)
def test_warns_when_listening_publicly_without_api_key(served, monkeypatch, caplog, host, api_key, warned):
    if api_key:
        monkeypatch.setenv("ROUTER_API_KEY", api_key)
    with caplog.at_level(logging.WARNING, logger="api_router"):
        assert cli.main(["--host", host]) == 0
    assert ("without ROUTER_API_KEY" in caplog.text) is warned
