"""The interactive prompt: chat with the agent, plus /slash commands."""

from __future__ import annotations

import asyncio
import copy
import datetime
import time
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from .agent import Agent
from .budget import Usage
from .approval import question
from .sessions import Session, list_sessions, load_session
from .session import spend_log
from .tools import Tool
from .ui import footer, welcome

HELP = """[bold]Commands[/]
  /help             show this help
  /cost             tokens and cost for this session, and total spend
  /model \\[name]     show the model, or switch to another one
  /plan \\[task]      toggle plan mode (read-only: investigate and propose a plan);
                    with a task, turn it on and send the task
  /undo             undo the last turn: restore files its edits changed and drop it
                    from the conversation (changes made through bash are not undone)
  /compact          summarise older history now to free up context
  /clear            start a new conversation (the old one stays saved)
  /resume \\[id]      list saved sessions, or continue one
  /exit             quit (Ctrl-D also works)
Anything else is sent to the agent. Ctrl-C stops the agent's current turn."""


def make_approver(console: Console, auto: bool):
    always: set[str] = set()

    async def approve(tool: Tool, args: dict[str, Any]) -> bool:
        kind = "edits" if tool.name in ("write_file", "edit_file") else tool.name  # "a" covers both edit tools
        if auto or kind in always:
            return True
        prompt = f"  [bold yellow]?[/] [yellow]{escape(question(tool.name))}[/] [bold yellow]›[/] "
        answer = (await asyncio.to_thread(console.input, prompt)).strip().lower()
        if answer in ("a", "always"):
            always.add(kind)
            return True
        return answer in ("y", "yes")

    return approve


def usage_delta(after: Usage, before: Usage) -> Usage:
    return Usage(after.prompt_tokens - before.prompt_tokens, after.cached_tokens - before.cached_tokens,
                 after.completion_tokens - before.completion_tokens, after.cost - before.cost,
                 after.calls - before.calls)


class Repl:
    def __init__(self, agent: Agent, console: Console, session: Session | None = None) -> None:
        self.agent = agent
        self.console = console
        self.session = session or Session(cwd=agent.ctx.cwd, model=agent.settings.model)
        self.running = True

    async def handle_command(self, line: str) -> None:
        cmd, _, arg = line.partition(" ")
        arg = arg.strip()
        c = self.console
        if cmd in ("/exit", "/quit"):
            self.running = False
        elif cmd == "/help":
            c.print(HELP)
        elif cmd == "/cost":
            u = self.agent.usage
            c.print(f"session: {u.calls} calls · {u.prompt_tokens:,} in ({u.cached_tokens:,} cached, "
                    f"{u.cache_hit_rate:.0%}) · {u.completion_tokens:,} out · [bold]${u.cost:.4f}[/]")
            c.print(f"all runs: ${spend_log().total():.4f} of ${self.agent.settings.total_budget:.2f} budget")
        elif cmd == "/model":
            s = self.agent.settings
            if arg:
                s.model = arg
                c.print(f"model is now [bold]{escape(arg)}[/] (provider {s.provider or 'auto'}); "
                        "the cache starts fresh with a new model")
            else:
                c.print(f"model [bold]{escape(s.model)}[/] · provider {escape(s.provider or 'auto')}")
        elif cmd == "/plan":
            if arg:
                self.agent.plan_mode = True
                c.print("[magenta]plan mode on[/] [dim](file edits blocked; /plan again to leave)[/]")
                await self.send(arg)
            else:
                self.agent.plan_mode = not self.agent.plan_mode
                c.print("[magenta]plan mode on[/] [dim](file edits blocked; /plan again to leave)[/]"
                        if self.agent.plan_mode else "[magenta]plan mode off[/]: edits allowed again")
        elif cmd == "/undo":
            await self.undo()
        elif cmd == "/compact":
            before = len(self.agent.messages)
            try:
                done = await self.agent.compact()
            except Exception as e:
                c.print(f"[red]compaction failed:[/] {escape(str(e))}")
                return
            c.print(f"[dim]compacted {before} → {len(self.agent.messages)} messages[/]" if done
                    else "[dim]nothing to compact yet[/]")
        elif cmd == "/clear":
            self.agent.messages = self.agent.messages[:1]
            self.agent.checkpoints.clear()
            self.session = Session(cwd=self.agent.ctx.cwd, model=self.agent.settings.model)
            c.print("[dim]started a new conversation[/]")
        elif cmd == "/resume":
            self.resume(arg)
        else:
            c.print(f"unknown command {escape(cmd)}; try /help")

    async def undo(self) -> None:
        c = self.console
        r = await self.agent.undo()
        if r is None:
            c.print("nothing to undo")
            return
        files = ", ".join(escape(f) for f in r.files) if r.files else "no files"
        c.print(f"undid the last turn: restored {files}"
                + ("" if r.conversation else "; history was compacted since, so the conversation stays"))
        if r.shell_used:
            c.print("[yellow]that turn also ran shell commands; their effects were not undone[/]")
        self.session.save(self.agent.messages, self.agent.usage, self.agent.settings.model)

    def resume(self, session_id: str) -> None:
        c = self.console
        if not session_id:
            sessions = [s for s in list_sessions() if s.messages]
            if not sessions:
                c.print("no saved sessions")
                return
            table = Table(box=None, pad_edge=False)
            for col in ("id", "updated", "first message"):
                table.add_column(col, style="dim" if col != "first message" else "")
            for s in sessions:
                when = datetime.datetime.fromtimestamp(s.updated).strftime("%b %d %H:%M")
                table.add_row(s.id, when, escape(s.title))
            c.print(table)
            c.print("[dim]continue one with /resume <id>[/]")
            return
        try:
            s = load_session(session_id)
        except FileNotFoundError as e:
            c.print(str(e))
            return
        system = self.agent.messages[0]
        self.agent.messages = [system, *[m for m in s.messages if m["role"] != "system"]]
        self.agent.checkpoints.clear()
        self.session = s
        c.print(f"resumed {escape(s.id)}: {escape(s.title)} ({len(s.messages)} messages)")

    async def send(self, line: str) -> None:
        before = copy.copy(self.agent.usage)
        started = time.monotonic()
        try:
            result = await self.agent.run(line)
            if result.status != "done":
                self.console.print(f"[yellow]stopped: {result.status}[/] {escape(result.error)}")
        except asyncio.CancelledError:
            task = asyncio.current_task()
            if task is not None:
                task.uncancel()
            self.agent.close_open_tool_calls("interrupted by the user")
            self.console.print("[yellow]interrupted[/]")
        self.console.print(footer(self.agent.usage, usage_delta(self.agent.usage, before), time.monotonic() - started))
        self.session.save(self.agent.messages, self.agent.usage, self.agent.settings.model)

    async def loop(self) -> None:
        s = self.agent.settings
        extras = [name for on, name in ((s.subagents, "sub-agents"), (s.rlm, "RLM"), (s.review_gate, "reviewer"),
                                        (s.auto_approve, "auto-approve")) if on]
        self.console.print(welcome(s.model, s.provider, self.agent.ctx.cwd, extras))
        while self.running:
            try:
                prompt = "\n[bold magenta]plan ❯[/] " if self.agent.plan_mode else "\n[bold cyan]❯[/] "
                line = (await asyncio.to_thread(self.console.input, prompt)).strip()
            except EOFError:
                break
            if not line:
                continue
            if line.startswith("/"):
                await self.handle_command(line)
            else:
                await self.send(line)
