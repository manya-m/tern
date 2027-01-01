"""Harbor adapter for tern-ts, the TypeScript port: `--agent tern.bench.harbor_ts_agent:TernTsAgent`.

Harbor only loads Python agents, so this adapter is the bridge. It starts tern-ts (`node
dist/cli.js`) on the host and serves a tiny local HTTP "exec bridge": each command tern-ts
wants to run is posted here and runs inside the task container through the same HarborExec as
the Python tern. Same instructions, limits and test-path guard; only the agent differs.

The tern-ts checkout is $TERN_TS_DIR (default ~/tern-ts) and must be built (`npm run build`).
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import signal
import time
from pathlib import Path
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from ..config import BENCH_TRIAL_MAX_USD
from .harbor_agent import BENCH_INSTRUCTIONS, STATE_DIR, _float, describe_skills
from .harbor_exec import HarborExec

MAX_BODY = 50_000_000


def ts_dir() -> Path:
    return Path(os.environ.get("TERN_TS_DIR", Path.home() / "tern-ts"))


class ExecBridge:
    """A minimal HTTP server on 127.0.0.1: POST {command, timeout} -> {output, exit_code, timed_out}."""

    def __init__(self, exec: HarborExec) -> None:
        self.exec = exec
        self.token = secrets.token_hex(16)
        self.server: asyncio.base_events.Server | None = None
        self.port = 0

    async def start(self) -> None:
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self.server:
            self.server.close()
            await self.server.wait_closed()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await reader.readline()  # request line
            headers: dict[str, str] = {}
            while (line := (await reader.readline()).decode().strip()):
                k, _, v = line.partition(":")
                headers[k.strip().lower()] = v.strip()
            length = int(headers.get("content-length", "0"))
            if headers.get("authorization") != f"Bearer {self.token}" or length > MAX_BODY:
                await self._reply(writer, 403, {"error": "forbidden"})
                return
            req = json.loads(await reader.readexactly(length))
            r = await self.exec.run(str(req["command"]), float(req.get("timeout") or 120))
            await self._reply(writer, 200, {"output": r.output, "exit_code": r.exit_code, "timed_out": r.timed_out})
        except Exception as e:  # report, never crash the bridge
            await self._reply(writer, 500, {"error": f"{type(e).__name__}: {e}"})

    @staticmethod
    async def _reply(writer: asyncio.StreamWriter, status: int, body: dict[str, Any]) -> None:
        data = json.dumps(body).encode()
        writer.write(f"HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n"
                     f"Connection: close\r\n\r\n".encode() + data)
        try:
            await writer.drain()
        finally:
            writer.close()


class TernTsAgent(BaseAgent):
    capabilities = AgentCapabilities(skills=True)

    def __init__(self, logs_dir: Path, model_name: str | None = None, *args: Any,
                 max_cost: Any = None, time_limit: Any = None, **kwargs: Any) -> None:
        super().__init__(logs_dir, model_name, *args, **kwargs)
        self.max_cost = min(_float(max_cost) or BENCH_TRIAL_MAX_USD, BENCH_TRIAL_MAX_USD)
        self.time_limit = _float(time_limit)

    @staticmethod
    def name() -> str:
        return "tern-ts"

    def version(self) -> str:
        pkg = json.loads((ts_dir() / "package.json").read_text())
        return str(pkg.get("version", "0"))

    async def setup(self, environment: BaseEnvironment) -> None:
        pass  # nothing is installed in the container

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        cli = ts_dir() / "dist" / "cli.js"
        if not cli.exists():
            raise RuntimeError(f"{cli} not found: run `npm run build` in {ts_dir()}")
        probe = await environment.exec("pwd; command -v timeout >/dev/null && echo HAS_TIMEOUT")
        lines = (probe.stdout or "").split()
        cwd = lines[0] if lines and lines[0].startswith("/") else "/"
        exec = HarborExec(environment, has_timeout_cmd="HAS_TIMEOUT" in lines)
        instructions = BENCH_INSTRUCTIONS
        if self.skills_dir and (skills := await describe_skills(exec, self.skills_dir)):
            instructions += "\n\n" + skills

        logs = self.logs_dir
        logs.mkdir(parents=True, exist_ok=True)
        (logs / "task.txt").write_text(instruction)
        (logs / "instructions.md").write_text(instructions)
        bridge = ExecBridge(exec)
        await bridge.start()
        cmd = ["node", str(cli), "--task-file", str(logs / "task.txt"), "--yes", "--bench",
               "--cwd", cwd, "--state-dir", STATE_DIR, "--exec-url", f"http://127.0.0.1:{bridge.port}/exec",
               "--instructions-file", str(logs / "instructions.md"), "--max-cost", str(self.max_cost),
               "--transcript", str(logs / "transcript.json"), "--summary", str(logs / "tern-summary.json"),
               "--log", str(logs / "tern.log")]
        if self.time_limit:
            cmd += ["--time-limit", str(self.time_limit)]
        if self.model_name:
            cmd += ["--model", self.model_name.removeprefix("openrouter/")]
        env = {**os.environ, "TERN_EXEC_TOKEN": bridge.token}
        proc = None
        try:
            with (logs / "tern-ts.out").open("w") as out:
                proc = await asyncio.create_subprocess_exec(*cmd, stdin=asyncio.subprocess.DEVNULL,
                                                            stdout=out, stderr=asyncio.subprocess.STDOUT, env=env)
                await proc.wait()
        finally:
            if proc is not None and proc.returncode is None:  # Harbor cancelled us: let tern-ts save its files
                with (logs / "tern-ts.out").open("a") as out:
                    out.write(f"\n[adapter] run() cancelled at {time.strftime('%H:%M:%S')}; sending SIGTERM\n")
                proc.send_signal(signal.SIGTERM)
                try:
                    await asyncio.wait_for(proc.wait(), 15)
                except asyncio.TimeoutError:
                    proc.kill()
            await bridge.stop()
            self._report(context)
            if proc is not None:
                context.metadata["exit_code"] = proc.returncode
                with (logs / "tern-ts.out").open("a") as out:
                    out.write(f"\n[adapter] tern-ts exited with {proc.returncode} at {time.strftime('%H:%M:%S')}\n")

    def _report(self, context: AgentContext) -> None:
        path = self.logs_dir / "tern-summary.json"
        s = json.loads(path.read_text()) if path.exists() else {}
        context.n_input_tokens = s.get("prompt_tokens")
        context.n_cache_tokens = s.get("cached_tokens")
        context.n_output_tokens = s.get("completion_tokens")
        context.cost_usd = s.get("cost_usd")
        context.metadata = {"agent": "tern-ts", "status": s.get("status", "killed"), "turns": s.get("turns"),
                            "model": s.get("model"), "provider": s.get("provider")}
