"""Importable combined ASGI application for production-style launchers.

Examples:
    python server.py
    uvicorn server:app --host 127.0.0.1 --port 7860 --no-proxy-headers

`python server.py` reads PLN_FORWARDED_ALLOW_IPS (config.uvicorn_proxy_kwargs):
unset, uvicorn ignores X-Forwarded-For, so the rate limit and the log see the
real peer. Launching uvicorn directly, pass `--no-proxy-headers`, or
`--forwarded-allow-ips <proxy address>` behind a proxy that overwrites the
header: uvicorn's own default trusts X-Forwarded-For from 127.0.0.1.
"""
from __future__ import annotations

import uvicorn

from app import create_combined_app
from config import PLN_SERVER_HOST, PLN_SERVER_PORT, uvicorn_proxy_kwargs


app = create_combined_app()


if __name__ == "__main__":
    uvicorn.run(app, host=PLN_SERVER_HOST, port=PLN_SERVER_PORT, **uvicorn_proxy_kwargs())
