"""Interactive terminal display: welcome box, spinner, streamed markdown, readable tool calls,
coloured diffs and a usage footer."""

from __future__ import annotations

import difflib
import time
from pathlib import Path
from typing import Any

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.spinner import Spinner
from rich.text import Text

from .agent import Events
from .approval import headline, risks
from .budget import Usage
from .llm import Completion, ToolCall

MAX_DIFF_LINES = 60
BAR = "  │ "  # gutter for the details under a tool call
KIND_COLOUR = {"bash": "cyan", "read_file": "blue", "write_file": "green", "edit_file": "green",
               "view_image": "magenta", "task": "magenta", "rlm_query": "magenta"}


def diff_lines(old: str, new: str, path: str) -> list[str]:
    p = path.lstrip("/")
    return list(difflib.unified_diff(old.splitlines(), new.splitlines(), f"a/{p}", f"b/{p}", lineterm="", n=2))


def render_diff(lines: list[str]) -> Text:
    """The diff under an edit, in a gutter; file headers are left out (the headline names the file)."""
    out = Text()
    body = [line for line in lines if not line.startswith(("+++", "---"))]
    shown = body[:MAX_DIFF_LINES]
    for line in shown:
        style = "cyan dim" if line.startswith("@@") else "green" if line.startswith("+") \
            else "red" if line.startswith("-") else "dim"
        out.append(BAR, style="dim")
        out.append(line + "\n", style=style)
    if len(body) > len(shown):
        out.append(f"{BAR}… {len(body) - len(shown)} more diff lines\n", style="dim")
    return out


def footer(u: Usage, turn: Usage | None = None, seconds: float | None = None) -> Text:
    t = Text("── ", style="dim")
    if turn is not None:
        t.append(f"this turn ${turn.cost:.4f} · ", style="dim")
    if seconds is not None:
        t.append(f"{seconds:.0f}s · ", style="dim")
    t.append(f"session {u.prompt_tokens:,} in ({u.cache_hit_rate:.0%} cached) · "
             f"{u.completion_tokens:,} out · ${u.cost:.4f} ──", style="dim")
    return t


def welcome(model: str, provider: str, cwd: str, extras: list[str]) -> Panel:
    home = str(Path.home())
    where = "~" + cwd[len(home):] if cwd.startswith(home) else cwd
    lines = Text.assemble(("✦ tern", "bold cyan"), "  ", (model, "bold"), (f" via {provider or 'auto'}", "dim"))
    lines.append(f"\n  {where}", style="dim")
    if extras:
        lines.append(f"\n  on: {' · '.join(extras)}", style="magenta")
    lines.append("\n  /help for commands · Ctrl-C stops a turn", style="dim")
    return Panel(lines, box=box.ROUNDED, border_style="cyan", expand=False, padding=(0, 1))


def summarize(call: ToolCall, args: dict[str, Any] | None) -> str:
    if args is None:
        return call.arguments[:100]
    for key in ("command", "path", "pattern", "action"):
        if key in args:
            text = " ".join(str(args[key]).split())
            return text[:100] + ("…" if len(text) > 100 else "")
    return ""


def failed(result: str) -> bool:
    return result.startswith(("Error:", "Not approved")) or "[exit code " in result[-200:]


class _Thinking:
    """A spinner with the seconds waited so far."""

    def __init__(self) -> None:
        self.start = time.monotonic()
        self.spinner = Spinner("dots", style="cyan")

    def __rich__(self) -> Spinner:
        self.spinner.text = Text(f" thinking… {time.monotonic() - self.start:.0f}s", style="dim")
        return self.spinner


class RichEvents(Events):
    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console(highlight=False)
        self._text = ""
        self._live: Live | None = None
        self._thinking: _Thinking | None = None

    def _render(self) -> Any:
        return Markdown(self._text) if self._text else (self._thinking or Text(""))

    def _start(self) -> None:
        if self._live is None:
            self._live = Live(console=self.console, refresh_per_second=12, transient=False,
                              get_renderable=self._render)
            self._live.start()

    def _end_stream(self) -> None:
        if self._live is not None:
            self._thinking = None  # the spinner line disappears; streamed text stays
            self._live.refresh()
            self._live.stop()
            self._live = None
        self._text = ""

    def call_start(self) -> None:
        self._end_stream()
        if self.console.is_terminal:
            self._thinking = _Thinking()
            self._start()

    def text(self, chunk: str) -> None:
        self._text += chunk
        self._start()

    def reasoning(self, chunk: str) -> None:
        pass  # the spinner already says it is thinking

    def tool_start(self, call: ToolCall, args: dict[str, Any] | None) -> None:
        self._end_stream()
        colour = KIND_COLOUR.get(call.name, "cyan")
        if args is None:
            self.console.print(Text.assemble(("● ", colour), (call.name, "bold"), " ", summarize(call, args)))
            return
        self.console.print(Text.assemble(("● ", colour), (headline(call.name, args), "bold")))
        if call.name == "bash" and "command" in args:
            self.console.print(Text(BAR + "$ " + " ".join(str(args["command"]).split())[:300], style="dim"))
            for warning in risks(str(args["command"])):
                self.console.print(Text(f"  ⚠ {warning}", style="bold yellow"))
        elif call.name == "edit_file" and "old_string" in args and "new_string" in args:
            self.console.print(render_diff(diff_lines(str(args["old_string"]), str(args["new_string"]),
                                                      str(args.get("path", "")))), end="")
        elif call.name == "write_file" and "content" in args:
            self.console.print(render_diff(["+" + line for line in str(args["content"]).splitlines()]), end="")

    def tool_end(self, call: ToolCall, result: str) -> None:
        lines = result.strip().splitlines() or [""]
        more = f"  (+{len(lines) - 1} lines)" if len(lines) > 1 else ""
        if failed(result):
            self.console.print(Text(f"  ✗ {lines[0][:160]}{more}", style="red"))
        else:
            self.console.print(Text(f"  ⎿ {lines[0][:160]}{more}", style="dim"))

    def turn_end(self, completion: Completion, total: Usage) -> None:
        self._end_stream()
