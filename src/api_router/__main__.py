"""Command-line entry point: `api-router` or `python -m api_router`."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import uvicorn

from .app import create_app
from .config import ConfigError, load_config, load_dotenv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="api-router", description=__doc__)
    parser.add_argument("--config", type=Path, help="TOML config file (default: ./config.toml if present)")
    parser.add_argument("--env-file", type=Path, default=Path(".env"), help="dotenv file to load (default: ./.env)")
    parser.add_argument("--host", help="override the listen address")
    parser.add_argument("--port", type=int, help="override the listen port")
    parser.add_argument("--log-level", default="info", choices=["debug", "info", "warning", "error"])
    args = parser.parse_args(argv)

    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    load_dotenv(args.env_file)

    config_path = args.config or (
        Path(os.environ["API_ROUTER_CONFIG"]) if os.environ.get("API_ROUTER_CONFIG") else None
    )
    if config_path is None and Path("config.toml").is_file():
        config_path = Path("config.toml")
    if config_path is not None and not config_path.is_file():
        print(f"api-router: config file not found: {config_path}", file=sys.stderr)
        return 2

    try:
        config = load_config(config_path)
    except ConfigError as exc:
        print(f"api-router: {exc}", file=sys.stderr)
        return 2

    host = args.host if args.host is not None else config.server.host
    # `is not None`, not `or`: --port 0 asks for any free port and must reach uvicorn.
    port = args.port if args.port is not None else config.server.port
    config.server.host = host
    if host not in ("127.0.0.1", "localhost", "::1") and not config.server.api_key:
        logging.getLogger("api_router").warning(
            "listening on %s without ROUTER_API_KEY: anyone who can reach this port can spend your API credits", host
        )

    uvicorn.run(create_app(config), host=host, port=port, log_level=args.log_level, access_log=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
