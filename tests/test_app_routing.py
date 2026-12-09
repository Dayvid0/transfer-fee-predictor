"""Routing tests: API-only pages must not pull the snapshot or fit models, and
player pages must survive a failed load instead of crashing the dashboard."""
from __future__ import annotations

from contextlib import nullcontext

import pytest

import app


@pytest.mark.parametrize("page", list(app.API_PAGES))
def test_api_pages_do_not_load_player_data(monkeypatch, page: str) -> None:
    calls = []

    def fail_load():
        pytest.fail(f"{page} must not call _load_real()")

    monkeypatch.setattr(app, "_load_real", fail_load)
    monkeypatch.setitem(app.API_PAGES, page, lambda: calls.append(page))

    app._render_real(page)
    assert calls == [page]


@pytest.mark.parametrize("page", list(app.PLAYER_PAGES))
def test_player_pages_report_a_load_failure(monkeypatch, page: str) -> None:
    errors = []

    def fail_load():
        raise FileNotFoundError("real_players.csv missing")

    monkeypatch.setattr(app, "_load_real", fail_load)
    monkeypatch.setattr(app.st, "spinner", lambda _: nullcontext())
    monkeypatch.setattr(app.st, "error", errors.append)
    monkeypatch.setitem(
        app.PLAYER_PAGES, page,
        lambda data: pytest.fail(f"{page} rendered without data"),
    )

    app._render_real(page)
    assert len(errors) == 1
    assert "real_players.csv missing" in errors[0]
