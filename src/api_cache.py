"""Disk cache and quota pacing for the football-data.org client.

The free plan is 10 requests/minute and reports its own budget on every
response: ``x-requests-available-minute`` is what is left, and
``X-RequestCounter-Reset`` is seconds until the window reopens. Reading those
beats sleeping blind, because a page can queue up several calls at once.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import requests

BACKOFF_SECONDS = 2.0
_requests_left = 10
_resets_at = 0.0


def as_float(value: str | None) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def note_quota(response: requests.Response) -> None:
    """Track the server's view of the per-minute budget."""
    global _requests_left, _resets_at
    left = as_float(response.headers.get("x-requests-available-minute"))
    if left is not None:
        _requests_left = int(left)
    reset = as_float(response.headers.get("X-RequestCounter-Reset"))
    if reset is not None:
        _resets_at = time.monotonic() + reset


def throttle() -> None:
    """Block until the quota window reopens when the budget is spent."""
    global _requests_left
    if _requests_left > 0:
        return
    wait = _resets_at - time.monotonic()
    if wait > 0:
        time.sleep(wait + 0.5)
    _requests_left = 1  # one slot is enough to get headers that correct us


def mark_spent() -> None:
    """A 429 means the budget is gone regardless of what the headers claimed."""
    global _requests_left
    _requests_left = 0


def cache_path(cache_dir: Path, path: str, params: dict | None) -> Path:
    """The same resource with different query strings is a different response."""
    query_key = hashlib.sha256(
        json.dumps(params or {}, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:12]
    return Path(cache_dir) / f"{path.strip('/').replace('/', '_')}_{query_key}.json"


def read_cache(path: Path) -> dict:
    return json.loads(path.read_text())


def write_cache(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload))
