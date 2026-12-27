"""Harbor adapter: `harbor run --agent tern.bench.harbor_agent:TernAgent ...`.

The agent loop runs in the Harbor process on the host; every tool call runs
inside the task container through `environment.exec`. The API key stays on
the host and never enters the container.
"""

from __future__ import annotations

import json
import shlex
import time
from pathlib import Path
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from .. import __version__
from ..agent import Agent, Events, RunResult, approve_all
from ..config import BENCH_TRIAL_MAX_USD, Settings
from ..llm import Completion, ToolCall
from ..budget import Usage
from ..session import build_agent
from ..tools.shell import kill_background
from ..tools.terminal import close_all
from .guard import guarded
from .harbor_exec import HarborExec

BENCH_INSTRUCTIONS = """# Benchmark mode
You are running unattended: no human will read your messages or answer questions before you \
finish, so never ask for confirmation; make reasonable decisions yourself. When you stop, your \
work is checked automatically against the exact paths, file names and output formats the task \
asks for, so follow them precisely. Do not look for the benchmark's tests, reference solutions \
or source code; such tool calls are blocked."""

STATE_DIR = "/tmp/.tern"


class LogEvents(Events):
    """Append a readable progress log to a file on the host."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.start = time.monotonic()

    def _write(self, line: str) -> None:
        with self.path.open("a") as f:
            f.write(f"[{time.monotonic() - self.start:7.1f}s] {line}\n")

    def tool_start(self, call: ToolCall, args: dict[str, Any] | None) -> None:
        self._write(f"> {call.name} {json.dumps(args)[:400] if args else call.arguments[:400]}")

    def tool_end(self, call: ToolCall, result: str) -> None:
        self._write(f"< {result[:400]!r}")

    def turn_end(self, completion: Completion, total: Usage) -> None:
        if completion.content:
            self._write(f"assistant: {completion.content[:1000]!r}")
        self._write(f"usage: {total.prompt_tokens} in, {total.cached_tokens} cached, "
                    f"{total.completion_tokens} out, ${total.cost:.4f}")


def _float(value: Any) -> float | None:
    return None if value in (None, "", "none") else float(value)


async def describe_skills(exec: HarborExec, skills_dir: str) -> str | None:
    """List the task's skills (name and description from each SKILL.md header)."""
    q = shlex.quote(skills_dir)
    out = (await exec.run(f"for f in {q}/*/SKILL.md; do [ -f \"$f\" ] && echo \"== $f\" "
                          f"&& head -n 12 \"$f\"; done", 30)).output.strip()
    if not out:
        return None
    return (f"# Skills\nThe task provides skill guides under {skills_dir}. Each SKILL.md explains "
            f"how to do one kind of work; read the relevant ones in full before starting.\n{out[:6000]}")


class TernAgent(BaseAgent):
    capabilities = AgentCapabilities(skills=True)

    def __init__(self, logs_dir: Path, model_name: str | None = None, *args: Any,
                 max_cost: Any = None, time_limit: Any = None, finish_gate: Any = True,
                 reasoning: Any = None, subagents: Any = False, rlm: Any = False, review: Any = False,
                 **kwargs: Any) -> None:
        super().__init__(logs_dir, model_name, *args, **kwargs)
        requested = _float(max_cost) or BENCH_TRIAL_MAX_USD
        self.max_cost = min(requested, BENCH_TRIAL_MAX_USD)  # never above the per-trial cap
        self.time_limit = _float(time_limit)
        self.finish_gate = str(finish_gate).lower() not in ("false", "0", "no", "off")
        self.subagents = str(subagents).lower() in ("true", "1", "yes", "on")
        self.rlm = str(rlm).lower() in ("true", "1", "yes", "on")
        self.review = str(review).lower() in ("true", "1", "yes", "on")
        self.reasoning = str(reasoning) if reasoning in ("low", "medium", "high") else None

    @staticmethod
    def name() -> str:
        return "tern"

    def version(self) -> str:
        return __version__

    async def setup(self, environment: BaseEnvironment) -> None:
        pass  # nothing is installed in the container

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        settings = Settings.from_env()
        if self.model_name:
            settings.model = self.model_name.removeprefix("openrouter/")
        settings.max_cost = self.max_cost
        settings.time_limit = self.time_limit
        settings.auto_approve = True  # only ever inside the task container
        settings.finish_gate = self.finish_gate
        settings.subagents = self.subagents
        settings.web = False  # web tools are never available in benchmark mode
        settings.rlm = self.rlm
        settings.review_gate = self.review
        if self.reasoning:
            settings.reasoning = self.reasoning

        probe = await environment.exec("pwd; command -v timeout >/dev/null && echo HAS_TIMEOUT")
        lines = (probe.stdout or "").split()
        cwd = lines[0] if lines and lines[0].startswith("/") else "/"
        exec = HarborExec(environment, has_timeout_cmd="HAS_TIMEOUT" in lines)

        instructions = BENCH_INSTRUCTIONS
        if self.skills_dir and (skills := await describe_skills(exec, self.skills_dir)):
            instructions += "\n\n" + skills
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        agent = await build_agent(
            settings, cwd=cwd, exec=exec, state_dir=STATE_DIR, approver=approve_all,
            events=LogEvents(self.logs_dir / "tern.log"),
            extra_instructions=instructions, tool_wrapper=guarded,
        )
        result: RunResult | None = None
        try:
            result = await agent.run(instruction)
        finally:
            self._save(agent, result, settings)
            u = agent.usage
            context.n_input_tokens = u.prompt_tokens
            context.n_cache_tokens = u.cached_tokens
            context.n_output_tokens = u.completion_tokens
            context.cost_usd = u.cost
            context.metadata = {"status": result.status if result else "killed",
                                "turns": result.turns if result else None,
                                "model": settings.model, "provider": settings.provider}
            try:
                await kill_background(agent.ctx)
                await close_all(agent.ctx)
            finally:
                await agent.client.aclose()

    def _save(self, agent: Agent, result: RunResult | None, settings: Settings) -> None:
        usage, compactions = agent.usage, agent.compactions
        (self.logs_dir / "transcript.json").write_text(json.dumps(agent.transcript, indent=1))
        summary = {
            "status": result.status if result else "killed",
            "error": result.error if result else "",
            "turns": result.turns if result else None,
            "elapsed_sec": result.elapsed if result else None,
            "model": settings.model,
            "provider": settings.provider,
            "max_cost": settings.max_cost,
            "time_limit": settings.time_limit,
            "prompt_tokens": usage.prompt_tokens,
            "cached_tokens": usage.cached_tokens,
            "completion_tokens": usage.completion_tokens,
            "cost_usd": usage.cost,
            "calls": usage.calls,
            "cache_hit_rate": round(usage.cache_hit_rate, 4),
            "compactions": compactions,
            "finish_gate": settings.finish_gate,
            "reasoning": settings.reasoning,
            "subagents": settings.subagents,
            "rlm": settings.rlm,
            "review_gate": settings.review_gate,
            "subagent_runs": agent.subagent_runs,
            "review_outcome": agent.review_outcome,
            "review_note": agent.review_note,
        }
        (self.logs_dir / "tern-summary.json").write_text(json.dumps(summary, indent=1))
