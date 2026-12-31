"""Interactive terminal display: streamed markdown, coloured diffs, usage footer."""

from __future__ import annotations

import difflib
from typing import Any

from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.text import Text

from .agent import Events
from .approval import headline, risks
from .budget import Usage
from .llm import Completion, ToolCall

MAX_DIFF_LINES = 60


def diff_lines(old: str, new: str, path: str) -> list[str]:
    diff = difflib.unified_diff(old.splitlines(), new.splitlines(), f"a/{path}", f"b/{path}", lineterm="", n=2)
    return list(diff)


def render_diff(lines: list[str]) -> Text:
    out = Text()
    shown = lines[:MAX_DIFF_LINES]
    for line in shown:
        if line.startswith(("+++", "---")):
            style = "bold"
        elif line.startswith("@@"):
            style = "cyan"
        elif line.startswith("+"):
            style = "green"
        elif line.startswith("-"):
            style = "red"
        else:
            style = "dim"
        out.append(line + "\n", style=style)
    if len(lines) > len(shown):
        out.append(f"… {len(lines) - len(shown)} more diff lines\n", style="dim")
    return out


def footer(u: Usage, turn: Usage | None = None) -> Text:
    t = Text(style="dim")
    if turn is not None:
        t.append(f"this turn ${turn.cost:.4f} · ")
    t.append(f"session {u.prompt_tokens:,} in ({u.cache_hit_rate:.0%} cached) · "
             f"{u.completion_tokens:,} out · ${u.cost:.4f}")
    return t


def summarize(call: ToolCall, args: dict[str, Any] | None) -> str:
    if args is None:
        return call.arguments[:100]
    for key in ("command", "path", "pattern", "action"):
        if key in args:
            text = " ".join(str(args[key]).split())
            return text[:100] + ("…" if len(text) > 100 else "")
    return ""


class RichEvents(Events):
    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console(highlight=False)
        self._text = ""
        self._thinking = 0
        self._live: Live | None = None

    # streamed assistant text, re-rendered as markdown as it grows
    def _show(self) -> None:
        parts = []
        if self._thinking and not self._text:
            parts.append(Text(f"thinking… ({self._thinking:,} chars)", style="dim italic"))
        if self._text:
            parts.append(Markdown(self._text))
        if self._live is None:
            self._live = Live(Group(*parts), console=self.console, refresh_per_second=12, transient=False)
            self._live.start()
        else:
            self._live.update(Group(*parts))

    def _end_stream(self) -> None:
        if self._live is not None:
            if not self._text:
                self._live.update(Text(""))
            self._live.stop()
            self._live = None
        self._text, self._thinking = "", 0

    def text(self, chunk: str) -> None:
        self._text += chunk
        self._show()

    def reasoning(self, chunk: str) -> None:
        self._thinking += len(chunk)
        self._show()

    def tool_start(self, call: ToolCall, args: dict[str, Any] | None) -> None:
        self._end_stream()
        if call.name == "bash" and args and "command" in args:
            self.console.print(Text.assemble(("● ", "cyan"), (headline("bash", args), "bold")))
            self.console.print(Text("    $ " + " ".join(str(args["command"]).split())[:300], style="dim"))
            for warning in risks(str(args["command"])):
                self.console.print(Text(f"    ⚠ {warning}", style="yellow"))
            return
        if args is None:
            self.console.print(Text.assemble(("● ", "cyan"), (call.name, "bold"), " ", (summarize(call, args), "")))
        else:
            self.console.print(Text.assemble(("● ", "cyan"), (headline(call.name, args), "bold")))
        if args and call.name == "edit_file" and "old_string" in args and "new_string" in args:
            self.console.print(render_diff(diff_lines(str(args["old_string"]), str(args["new_string"]),
                                                      str(args.get("path", "")))))
        elif args and call.name == "write_file" and "content" in args:
            lines = ["+" + line for line in str(args["content"]).splitlines()]
            self.console.print(render_diff([f"+++ b/{args.get('path', '')}", *lines]))

    def tool_end(self, call: ToolCall, result: str) -> None:
        lines = result.strip().splitlines() or [""]
        style = "red" if result.startswith(("Error:", "Not approved")) or "[exit code " in result[-200:] else "dim"
        more = f"  (+{len(lines) - 1} lines)" if len(lines) > 1 else ""
        self.console.print(Text(f"  ⎿ {lines[0][:160]}{more}", style=style))

    def turn_end(self, completion: Completion, total: Usage) -> None:
        self._end_stream()
