"""Waiting for llama-server at startup.

start_all.sh launches llama-server, the brain and speech-to-speech side by side, so the
brain is up long before the model has loaded. Until then llama-server answers every
request with HTTP 503, and /health with 503 as well; /health returns 200 only once the
model is loaded. A 503 or a refused connection is therefore "not ready yet", which the
brain waits out (app.main), not a failure.
"""
from __future__ import annotations

import time
from typing import Callable
from urllib.parse import urlsplit, urlunsplit

import requests


def health_url(base_url: str) -> str:
    """llama-server's /health, at the server root: the upstream base_url ends in /v1."""
    parts = urlsplit(base_url)
    path = parts.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    return urlunsplit((parts.scheme, parts.netloc, path + "/health", "", ""))


def not_ready(exc: BaseException) -> bool:
    """Whether an error from llama-server means it is still loading or not listening yet.
    A read timeout or any other status is a real failure, not this."""
    if isinstance(exc, requests.HTTPError):
        return exc.response is not None and exc.response.status_code == 503
    return isinstance(exc, requests.ConnectionError)  # a ReadTimeout is not one


def llama_healthy(url: str, *, timeout_s: float = 2.0) -> bool:
    try:
        return requests.get(url, timeout=timeout_s).status_code == 200
    except requests.RequestException:
        return False


def wait_until(check: Callable[[], bool], *, timeout_s: float, poll_s: float,
               clock: Callable[[], float] = time.monotonic,
               sleep: Callable[[float], None] = time.sleep) -> bool:
    """Call check every poll_s until it returns True (True) or timeout_s passes (False)."""
    deadline = clock() + timeout_s
    while True:
        if check():
            return True
        if clock() >= deadline:
            return False
        sleep(poll_s)
