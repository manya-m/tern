from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest

from tern.config import Settings
from tern.exec import LocalExec
from tern.tools import ToolContext

from .fake_api import FakeAPI


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep tests away from the real spend log and the real API."""
    home = tmp_path / "tern-home"
    monkeypatch.setenv("TERN_HOME", str(home))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    for var in ("TERN_MODEL", "TERN_PROVIDER", "TERN_BASE_URL", "TERN_TOTAL_BUDGET"):
        monkeypatch.delenv(var, raising=False)
    return home


@pytest.fixture
def api() -> Iterator[FakeAPI]:
    server = FakeAPI().start()
    yield server
    server.stop()


@pytest.fixture
def settings(api: FakeAPI) -> Settings:
    s = Settings.from_env()
    s.base_url = api.url
    return s


@pytest.fixture
def workdir(tmp_path: Path) -> Path:
    d = tmp_path / "work"
    d.mkdir()
    return d


@pytest.fixture
def ctx(workdir: Path, tmp_path: Path) -> ToolContext:
    return ToolContext(LocalExec(str(workdir)), str(workdir), str(tmp_path / "state"))


def run(coro):  # small helper so tests need no async plugin
    return asyncio.run(coro)
