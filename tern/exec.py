"""Where commands run. Every tool is built on `Exec.run`, so pointing the agent
at a container only means swapping the Exec implementation."""

from __future__ import annotations

import asyncio
import os
import signal
from dataclasses import dataclass
from typing import Protocol


@dataclass
class ExecResult:
    output: str  # stdout and stderr, interleaved
    exit_code: int
    timed_out: bool = False


class Exec(Protocol):
    async def run(self, command: str, timeout: float) -> ExecResult: ...


class LocalExec:
    """Runs each command in a fresh `bash -c` on this machine."""

    def __init__(self, cwd: str | None = None) -> None:
        self.cwd = cwd or os.getcwd()

    async def run(self, command: str, timeout: float) -> ExecResult:
        proc = await asyncio.create_subprocess_exec(
            "bash", "-c", command,
            cwd=self.cwd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,  # own process group, so a timeout kills children too
        )
        buf = bytearray()
        reader = asyncio.create_task(_pump(proc.stdout, buf))
        timed_out = False
        try:
            await asyncio.wait_for(proc.wait(), timeout)
        except asyncio.TimeoutError:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()
        # A child left running in the background may hold the pipe open; don't wait for it.
        try:
            await asyncio.wait_for(reader, 2)
        except asyncio.TimeoutError:
            pass
        code = -1 if timed_out else (proc.returncode or 0)
        return ExecResult(buf.decode(errors="replace"), code, timed_out)


async def _pump(stream: asyncio.StreamReader | None, buf: bytearray) -> None:
    assert stream is not None
    while chunk := await stream.read(65536):
        buf.extend(chunk)
