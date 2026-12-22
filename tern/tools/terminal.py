"""A tmux-backed terminal for interactive programs (REPLs, prompts, TUIs, servers).

Unlike bash, the session keeps running between calls, so the agent can start a
program, type into it, and read the screen. Uses a private tmux socket so it
never touches tmux sessions that belong to the task.
"""

from __future__ import annotations

import asyncio
import re
import shlex
from typing import Any

from .base import Tool, ToolContext, ToolError, params

TMUX = "tmux -L tern"
HISTORY_LINES = 200
INSTALL = ("command -v tmux >/dev/null 2>&1 || "
           "( (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq tmux) "
           "|| apk add --no-cache tmux || dnf install -y tmux || yum install -y tmux ) >/dev/null 2>&1; "
           "command -v tmux >/dev/null 2>&1 && echo TMUX_OK")
_SESSION = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


async def _ensure_tmux(ctx: ToolContext) -> None:
    if ctx.tmux_ready:
        return
    out, _ = await ctx.sh(INSTALL, timeout=240)
    if "TMUX_OK" not in out:
        raise ToolError("tmux is not installed and could not be installed; use the bash tool instead")
    ctx.tmux_ready = True


async def _screen(ctx: ToolContext, session: str) -> str:
    out, code = await ctx.sh(f"{TMUX} capture-pane -p -J -t {session} -S -{HISTORY_LINES}", timeout=15)
    if code != 0:
        raise ToolError(f"no terminal session named {session!r}; start one first")
    lines = out.rstrip().splitlines()
    return "\n".join(lines[-HISTORY_LINES:]) or "(screen is empty)"


async def terminal(args: dict[str, Any], ctx: ToolContext) -> str:
    action = args["action"]
    session = args.get("session") or "main"
    if not _SESSION.match(session):
        raise ToolError("session names may only use letters, digits, - and _")
    wait = min(max(float(args.get("wait", 1.0)), 0.0), 60.0)
    await _ensure_tmux(ctx)

    if action == "start":
        env = shlex.quote(f"{ctx.state_dir}/env.sh")
        _, code = await ctx.sh(
            f"mkdir -p {shlex.quote(ctx.state_dir)}; {TMUX} new-session -d -s {session} -x 200 -y 50 "
            f"-c {shlex.quote(ctx.cwd)} 'bash --noprofile --norc'", timeout=15)
        if code != 0:
            raise ToolError(f"could not start session {session!r} (does it already exist?)")
        await ctx.sh(f"{TMUX} send-keys -t {session} {shlex.quote(f'[ -f {env} ] && . {env}; clear')} Enter",
                     timeout=15)
        if command := args.get("command"):
            await ctx.sh(f"{TMUX} send-keys -t {session} -l -- {shlex.quote(command)} && "
                         f"{TMUX} send-keys -t {session} Enter", timeout=15)
    elif action == "send":
        if text := args.get("text"):
            await ctx.sh(f"{TMUX} send-keys -t {session} -l -- {shlex.quote(text)}", timeout=15)
        if key := args.get("key"):
            if not re.match(r"^[A-Za-z0-9-]{1,12}$", key):
                raise ToolError("key must be a tmux key name such as Enter, C-c, C-d, Up, Escape, Tab")
            await ctx.sh(f"{TMUX} send-keys -t {session} {key}", timeout=15)
        elif args.get("enter", True) and text:
            await ctx.sh(f"{TMUX} send-keys -t {session} Enter", timeout=15)
    elif action == "read":
        pass
    elif action == "close":
        await ctx.sh(f"{TMUX} kill-session -t {session} 2>/dev/null; true", timeout=15)
        return f"Closed session {session}."
    else:
        raise ToolError("action must be one of start, send, read, close")
    await asyncio.sleep(wait)
    return await _screen(ctx, session)


async def close_all(ctx: ToolContext) -> None:
    if ctx.tmux_ready:
        await ctx.exec.run(f"{TMUX} kill-server 2>/dev/null; true", 10)


TOOLS = [
    Tool(
        "terminal",
        "A persistent terminal (tmux) for interactive programs: REPLs, prompts that wait for "
        "input, editors, TUIs, long-running servers you need to watch. Actions: start (opens a "
        "session, optionally running `command`), send (types `text`, then Enter unless enter=false; "
        "or presses `key`, e.g. C-c, C-d, Up, Escape), read (shows the screen), close. Each "
        "action waits `wait` seconds (default 1) and returns the screen. Use bash for ordinary "
        "commands.",
        params(
            ["action"],
            action={"type": "string", "enum": ["start", "send", "read", "close"]},
            session={"type": "string", "description": "Session name (default: main)"},
            command={"type": "string", "description": "For start: command to run in the session"},
            text={"type": "string", "description": "For send: text to type"},
            key={"type": "string", "description": "For send: a special key such as Enter, C-c, Tab"},
            enter={"type": "boolean", "description": "For send: press Enter after text (default true)"},
            wait={"type": "number", "description": "Seconds to wait before reading the screen"},
        ),
        terminal,
    ),
]
