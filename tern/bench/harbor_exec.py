"""Run commands inside a Harbor task container."""

from __future__ import annotations

import math
import shlex
import time
from typing import Any

from ..exec import ExecResult

# Harbor's own timeout only kills the host-side `docker exec` client and can
# leave the command running in the container, so we wrap each command in the
# container's `timeout` (which signals the whole process group) and keep
# Harbor's timeout as a backstop.
BACKSTOP_SECONDS = 20


class HarborExec:
    def __init__(self, environment: Any, has_timeout_cmd: bool = True) -> None:
        self.env = environment
        self.has_timeout_cmd = has_timeout_cmd

    async def run(self, command: str, timeout: float) -> ExecResult:
        t = max(1, math.ceil(timeout))
        script = f"exec 2>&1\n{command}"
        if self.has_timeout_cmd:
            full = f"timeout -k 5 {t} bash -c {shlex.quote(script)}"
        else:
            full = script
        start = time.monotonic()
        try:
            r = await self.env.exec(full, timeout_sec=t + BACKSTOP_SECONDS)
        except RuntimeError as e:
            if "timed out" in str(e):
                return ExecResult("", -1, timed_out=True)
            raise
        output = (r.stdout or "") + (r.stderr or "")
        elapsed = time.monotonic() - start
        timed_out = self.has_timeout_cmd and r.return_code in (124, 137) and elapsed >= t - 1
        return ExecResult(output, r.return_code, timed_out)
