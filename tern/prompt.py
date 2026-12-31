"""The system prompt. It is built once per session and never changes after,
so the provider can cache it."""

from __future__ import annotations

import datetime
import shlex

from .tools.base import ToolContext

IDENTITY = """You are tern, a terminal coding agent. You complete software engineering tasks \
by using your tools to inspect and change the machine you are running on."""

RULES = """# Working rules
- Work on your own until the task is completely done. If something is ambiguous, pick the most \
reasonable reading, state it, and carry on.
- Look before you change things: read the relevant files and follow the conventions already there.
- Use edit_file for small changes to existing files and write_file for new files, and read_file \
rather than cat. Search with grep, rg or find in bash.
- The bash working directory and exported variables persist between calls. bash has no stdin: \
pass flags such as -y or pipe input in. Start servers and other long-running processes with \
run_in_background.
- Give every bash call a `description`: one short sentence in plain words that a non-programmer \
understands, saying what the command does and why.
- Verify your work: run the code, the tests or a quick check after every change. Never claim \
something works without having seen it work.
- If an approach fails twice, step back and try a different one instead of repeating it.
- Do not delete or overwrite things outside the scope of the task.
- When you are finished, reply without calling any tool. Keep that reply short: what you \
changed and how you checked it."""

SUBAGENT_RULES = """# Sub-agents
- The task tool starts a fresh copy of you (same tools, empty history) on a self-contained job and \
returns only its final reply, which keeps your own context small. Use it for side jobs such as \
reading and summarising a lot of material, or checking finished work independently."""

RLM_RULES = """# Large files and outputs
- For files or outputs too large to read (big logs, data dumps, long test output), use rlm_query \
with the path and a precise question: a separate model explores the whole file with code and \
returns only the answer. Use grep in bash for simple lookups."""

NOTES_FILES = ("AGENTS.md", "CLAUDE.md")
MAX_NOTES = 20_000


async def gather_environment(ctx: ToolContext) -> str:
    probe = (
        "echo \"os: $(uname -sm)\"; echo \"user: $(whoami)\"; "
        "git rev-parse --is-inside-work-tree >/dev/null 2>&1 && echo 'git repo: yes' || echo 'git repo: no'; "
        "printf 'available:'; for c in python3 pip node npm gcc make cargo go java rg; do "
        "command -v $c >/dev/null 2>&1 && printf ' %s' $c; done; echo"
    )
    out, _ = await ctx.sh(f"cd {shlex.quote(ctx.cwd)} && {probe}", timeout=20)
    today = datetime.date.today().isoformat()
    return f"working directory: {ctx.cwd}\ndate: {today}\n{out.strip()}"


async def read_project_notes(ctx: ToolContext) -> str | None:
    for name in NOTES_FILES:
        try:
            data = await ctx.read_bytes(ctx.resolve(name))
        except Exception:
            continue
        text = data.decode("utf-8", errors="replace")[:MAX_NOTES]
        return f"# Project instructions ({name})\n{text}"
    return None


def build_system_prompt(environment: str, notes: str | None, extra: str | None = None) -> str:
    parts = [IDENTITY, RULES]
    if extra:
        parts.append(extra)
    parts.append(f"# Environment\n{environment}")
    if notes:
        parts.append(notes)
    return "\n\n".join(parts)
