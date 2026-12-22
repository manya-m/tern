"""Saved interactive sessions: one JSON file per session under ~/.tern/sessions."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .budget import Usage
from .config import tern_home


def sessions_dir() -> Path:
    return tern_home() / "sessions"


@dataclass
class Session:
    id: str = field(default_factory=lambda: time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4])
    cwd: str = ""
    model: str = ""
    title: str = ""  # first user message, shortened
    messages: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    updated: float = 0.0

    @property
    def path(self) -> Path:
        return sessions_dir() / f"{self.id}.json"

    def save(self, messages: list[dict[str, Any]], usage: Usage, model: str) -> None:
        self.messages, self.usage, self.model = messages, asdict(usage), model
        if not self.title:
            first = next((m["content"] for m in messages if m["role"] == "user"), "")
            self.title = " ".join(str(first).split())[:70]
        self.updated = time.time()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self)))
        tmp.replace(self.path)


def list_sessions(limit: int = 10) -> list[Session]:
    d = sessions_dir()
    if not d.exists():
        return []
    files = sorted(d.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]
    return [load_session(p.stem) for p in files]


def load_session(session_id: str) -> Session:
    path = sessions_dir() / f"{session_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"no saved session {session_id!r}")
    return Session(**json.loads(path.read_text()))
