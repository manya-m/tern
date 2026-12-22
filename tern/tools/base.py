"""Tool definition and the shared context tools run in."""

from __future__ import annotations

import base64
import posixpath
import shlex
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from ..exec import Exec

MAX_TOOL_OUTPUT = 2_000_000  # hard cap on raw output; the agent trims what the model sees
WRITE_CHUNK = 60_000  # base64 bytes per command, under Linux's 128 KiB argument limit


class ToolError(Exception):
    """An expected failure; its message goes back to the model."""


@dataclass
class ToolContext:
    exec: Exec
    cwd: str  # the shell's current directory, kept up to date by the bash tool
    state_dir: str  # scratch directory for shell state and job logs
    background_pids: list[int] = field(default_factory=list)
    tmux_ready: bool = False
    todos: list[dict[str, str]] = field(default_factory=list)

    def resolve(self, path: str) -> str:
        if not path:
            raise ToolError("path is empty")
        return posixpath.normpath(posixpath.join(self.cwd, path))

    async def sh(self, command: str, timeout: float = 60) -> tuple[str, int]:
        result = await self.exec.run(command, timeout)
        if result.timed_out:
            raise ToolError(f"command timed out after {timeout:g}s")
        return result.output, result.exit_code

    async def read_bytes(self, path: str) -> bytes:
        q = shlex.quote(path)
        out, code = await self.sh(
            f"if [ -d {q} ]; then echo __TERN_DIR__; elif [ ! -e {q} ]; then echo __TERN_MISSING__; "
            f"else base64 < {q}; fi"
        )
        if code != 0:
            raise ToolError(f"cannot read {path}: {out.strip()}")
        if out.startswith("__TERN_DIR__"):
            raise ToolError(f"{path} is a directory")
        if out.startswith("__TERN_MISSING__"):
            raise ToolError(f"{path} does not exist")
        return base64.b64decode("".join(out.split()))

    async def write_bytes(self, path: str, data: bytes) -> None:
        q = shlex.quote(path)
        encoded = base64.b64encode(data).decode()
        _, code = await self.sh(f"mkdir -p \"$(dirname {q})\" && : > {q}")
        if code != 0:
            raise ToolError(f"cannot write {path}")
        for i in range(0, len(encoded), WRITE_CHUNK):
            part = encoded[i : i + WRITE_CHUNK]
            out, code = await self.sh(f"printf %s {part} | base64 -d >> {q}")
            if code != 0:
                raise ToolError(f"cannot write {path}: {out.strip()}")


Runner = Callable[[dict[str, Any], ToolContext], Awaitable[str]]


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    run: Runner
    read_only: bool = False

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }


def params(required: list[str], **props: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


def clip(text: str, limit: int = MAX_TOOL_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [output truncated, {len(text) - limit} more characters]"
