"""Command line entry point: `tern` (interactive) or `tern -p "task"` (headless)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

from .agent import Agent, Events, RunResult
from .approval import headline
from .budget import Usage
from .config import Settings
from .llm import Completion, ToolCall
from .session import build_agent, spend_log
from .tools import Tool
from .tools.shell import kill_background

EXIT_CODES = {"done": 0, "error": 1, "budget": 2, "time": 3, "max_turns": 4}


def summarize_args(call: ToolCall, args: dict[str, Any] | None) -> str:
    if args is None:
        return call.arguments[:120]
    key = next((k for k in ("command", "path", "pattern") if k in args), None)
    text = str(args[key]) if key else json.dumps(args)
    text = text.replace("\n", " ")
    return text[:120] + ("…" if len(text) > 120 else "")


class PlainEvents(Events):
    """Model text on stdout, tool activity on stderr."""

    def text(self, chunk: str) -> None:
        sys.stdout.write(chunk)
        sys.stdout.flush()

    def tool_start(self, call: ToolCall, args: dict[str, Any] | None) -> None:
        line = f"\n› {call.name}: {summarize_args(call, args)}"
        if call.name == "bash" and args and args.get("description"):
            line += f"\n  ({headline('bash', args)})"
        print(line, file=sys.stderr, flush=True)

    def tool_end(self, call: ToolCall, result: str) -> None:
        first = result.strip().splitlines()[0][:150] if result.strip() else ""
        lines = result.count("\n") + 1
        more = f" (+{lines - 1} lines)" if lines > 1 else ""
        print(f"  {first}{more}", file=sys.stderr, flush=True)

    def turn_end(self, completion: Completion, total: Usage) -> None:
        if completion.content and not completion.content.endswith("\n"):
            sys.stdout.write("\n")


def usage_line(u: Usage) -> str:
    return (f"{u.prompt_tokens:,} in ({u.cached_tokens:,} cached, {u.cache_hit_rate:.0%}) · "
            f"{u.completion_tokens:,} out · ${u.cost:.4f} · {u.calls} calls")


def make_cli_approver(auto: bool, interactive: bool):
    always: set[str] = set()

    async def approve(tool: Tool, args: dict[str, Any]) -> bool:
        if auto or tool.name in always:
            return True
        if not interactive:
            return False
        detail = args.get("command") or args.get("path") or ""
        prompt = f"  allow {tool.name} {detail[:200]!s}? [y]es / [n]o / [a]lways: "
        answer = (await asyncio.to_thread(input, prompt)).strip().lower()
        if answer in ("a", "always"):
            always.add(tool.name)
            return True
        return answer in ("y", "yes")

    return approve


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="tern", description="A small, cheap terminal coding agent.")
    p.add_argument("-p", "--print", dest="task", help="run one task headless and exit")
    p.add_argument("--model", help="model id (env TERN_MODEL)")
    p.add_argument("--provider", help="pinned provider; '' lets the router choose (env TERN_PROVIDER)")
    p.add_argument("--base-url", help="API base URL (env TERN_BASE_URL)")
    p.add_argument("--reasoning", choices=["low", "medium", "high"],
                   help="reasoning effort to request (env TERN_REASONING)")
    p.add_argument("--max-cost", type=float, help="stop this run before it spends more than this (USD)")
    p.add_argument("--time-limit", type=float, help="stop this run after this many seconds")
    p.add_argument("--max-turns", type=int, help="stop after this many model calls")
    p.add_argument("--no-finish-gate", action="store_true",
                   help="headless: don't make the model re-check requirements before finishing")
    p.add_argument("-y", "--yes", action="store_true", help="approve every tool call without asking")
    p.add_argument("--cwd", help="working directory (default: current)")
    p.add_argument("--subagents", action="store_true", help="add the task tool: fresh sub-agents for side jobs")
    p.add_argument("--rlm", action="store_true", help="add rlm_query: answer questions about huge files with code")
    p.add_argument("--review", action="store_true",
                   help="headless: an independent reviewer sub-agent checks the work before finishing")
    p.add_argument("--resume", metavar="ID", help="interactive: continue a saved session")
    p.add_argument("--spend", action="store_true", help="print the total logged API spend and exit")
    return p.parse_args(argv)


def settings_from(args: argparse.Namespace) -> Settings:
    s = Settings.from_env()
    if args.model:
        s.model = args.model
    if args.provider is not None:
        s.provider = args.provider
    if args.base_url:
        s.base_url = args.base_url
    if args.reasoning:
        s.reasoning = args.reasoning
    s.max_cost = args.max_cost
    s.time_limit = args.time_limit
    s.auto_approve = args.yes
    s.finish_gate = args.task is not None and not args.no_finish_gate
    s.subagents = s.subagents or args.subagents
    s.rlm = s.rlm or args.rlm
    s.review_gate = s.review_gate or args.review
    return s


async def run_headless(agent: Agent, task: str) -> RunResult:
    try:
        return await agent.run(task)
    finally:
        await kill_background(agent.ctx)
        await agent.client.aclose()


async def interactive(settings: Settings, args: argparse.Namespace) -> int:
    from rich.console import Console

    from .repl import Repl, make_approver
    from .ui import RichEvents

    console = Console(highlight=False)
    agent = await build_agent(settings, cwd=args.cwd, events=RichEvents(console),
                              approver=make_approver(console, auto=args.yes))
    agent.max_turns = args.max_turns
    agent.undo_enabled = True
    repl = Repl(agent, console)
    if args.resume:
        repl.resume(args.resume)
    try:
        await repl.loop()
    finally:
        await kill_background(agent.ctx)
        await agent.client.aclose()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.spend:
        print(f"total logged spend: ${spend_log().total():.4f}")
        return 0
    settings = settings_from(args)
    if not settings.api_key:
        print("error: OPENROUTER_API_KEY is not set", file=sys.stderr)
        return 1
    headless = args.task is not None

    async def go() -> int:
        if not headless:
            return await interactive(settings, args)
        approver = make_cli_approver(auto=args.yes, interactive=False)
        agent = await build_agent(settings, cwd=args.cwd, events=PlainEvents(), approver=approver)
        agent.max_turns = args.max_turns
        result = await run_headless(agent, args.task)
        if agent.review_outcome:  # --review: show what the independent reviewer did
            print(f"\n[review] {agent.review_outcome}", file=sys.stderr)
        note = f" ({result.error})" if result.error else ""
        print(f"\n[{result.status}{note}] {result.turns} turns · {result.elapsed:.0f}s · "
              f"{usage_line(result.usage)}", file=sys.stderr)
        return EXIT_CODES[result.status]

    try:
        return asyncio.run(go())
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
