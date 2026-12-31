"""The bash tool.

Each call runs in a fresh shell, but the working directory and exported
environment are saved on exit and restored on the next call, so `cd` and
`export` (and `source venv/bin/activate`) persist. This works the same on the
host and inside a container, because it needs nothing but bash.
"""

from __future__ import annotations

import re
import shlex
from typing import Any

from .base import Tool, ToolContext, ToolError, clip, params

DEFAULT_TIMEOUT = 120
MAX_TIMEOUT = 600
_CWD_MARK = "__TERN_CWD__"


def _restore(ctx: ToolContext) -> str:
    env = shlex.quote(f"{ctx.state_dir}/env.sh")
    return f"cd {shlex.quote(ctx.cwd)} 2>/dev/null || cd ~\n[ -f {env} ] && . {env} >/dev/null 2>&1\n"


async def bash(args: dict[str, Any], ctx: ToolContext) -> str:
    command = args["command"]
    if args.get("run_in_background"):
        return await _background(command, ctx)
    timeout = min(float(args.get("timeout") or DEFAULT_TIMEOUT), MAX_TIMEOUT)
    env = shlex.quote(f"{ctx.state_dir}/env.sh")
    save = (f'__tern_save() {{ __tern_ec=$?; export -p > {env}; '
            f'printf "\\n{_CWD_MARK}%s\\n" "$PWD"; exit $__tern_ec; }}')
    script = (f"mkdir -p {shlex.quote(ctx.state_dir)}\n{_restore(ctx)}"
              f"{save}\ntrap __tern_save EXIT\n{command}\n")
    result = await ctx.exec.run(script, timeout)
    output = result.output
    if m := re.search(rf"\n?{_CWD_MARK}(.*)\n?$", output):
        ctx.cwd = m.group(1).strip() or ctx.cwd
        output = output[: m.start()]
    output = output.rstrip()
    if result.timed_out:
        return clip(output) + (f"\n[timed out after {timeout:g}s and was killed. For long-running "
                               "commands use run_in_background or a larger timeout.]")
    footer = f"\n[exit code {result.exit_code}]" if result.exit_code != 0 else ""
    return (clip(output) or "(no output)") + footer


async def _background(command: str, ctx: ToolContext) -> str:
    n = len(ctx.background_pids) + 1
    log = f"{ctx.state_dir}/job{n}.log"
    inner = _restore(ctx) + command
    script = (f"mkdir -p {shlex.quote(ctx.state_dir)}\n"
              f"nohup bash -c {shlex.quote(inner)} > {shlex.quote(log)} 2>&1 < /dev/null &\necho $!")
    out, code = await ctx.sh(script, timeout=30)
    try:
        pid = int(out.strip().splitlines()[-1])
    except (ValueError, IndexError):
        raise ToolError(f"could not start background job: {out.strip()}")
    ctx.background_pids.append(pid)
    return (f"Started background job {n} (pid {pid}). Output goes to {log}; "
            f"check it with `tail {log}` and stop it with `kill {pid}`.")


async def kill_background(ctx: ToolContext) -> None:
    if ctx.background_pids:
        pids = " ".join(str(p) for p in ctx.background_pids)
        await ctx.exec.run(f"kill {pids} 2>/dev/null; true", 10)
        ctx.background_pids.clear()


TOOLS = [
    Tool(
        "bash",
        "Run a bash command. The working directory and exported variables persist between calls. "
        f"Default timeout {DEFAULT_TIMEOUT}s, max {MAX_TIMEOUT}s. Use run_in_background for servers "
        "and other long-running processes; it returns a pid and a log file. Avoid interactive "
        "commands: stdin is closed.",
        params(
            ["command", "description"],
            command={"type": "string"},
            description={"type": "string", "description": "One short sentence, in plain words a non-programmer "
                         "understands, saying what this command does and why (e.g. 'Run the tests to check "
                         "the fix'). The user sees it when approving."},
            timeout={"type": "number", "description": f"Seconds (default {DEFAULT_TIMEOUT}, max {MAX_TIMEOUT})"},
            run_in_background={"type": "boolean"},
        ),
        bash,
    ),
]
