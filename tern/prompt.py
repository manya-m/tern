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
- Use edit_file for small changes to existing files and write_file for new files. Use read_file, \
grep and find_files rather than cat, grep or find in bash. You may call several read-only tools \
at once.
- The bash working directory and exported variables persist between calls. bash has no stdin: \
pass flags such as -y, and use the terminal tool for programs that need interactive input \
(REPLs, prompts, TUIs). Start servers and other long-running processes with run_in_background.
- For tasks with several steps or requirements, keep a todo list with todo_write and mark items \
done only after checking them.
- Verify your work: run the code, the tests or a quick check after every change. Never claim \
something works without having seen it work.
- If an approach fails twice, step back and try a different one instead of repeating it.
- Do not delete or overwrite things outside the scope of the task.
- When you are finished, reply without calling any tool. Keep that reply short: what you \
changed and how you checked it."""

SUBAGENT_RULES = """# Sub-agents
- You can hand self-contained jobs to fresh sub-agents with the task tool; you get back only their \
short report, which keeps your own context small and focused.
- At the start of a task with long instructions, many files or unfamiliar code, send one or more \
explore sub-agents to read and summarise the material (what exists, where, formats, constraints) \
before you build anything. Give each a precise question.
- Use a reviewer sub-agent to check a finished piece of work against its requirements."""

RLM_RULES = """# Large files and outputs
- For files or outputs too large to read (big logs, data dumps, long test output), use rlm_query \
with the path and a precise question: a separate model explores the whole file with code and \
returns only the answer. Prefer grep for simple lookups."""

NOTES_FILES = ("AGENTS.md", "CLAUDE.md")
MAX_NOTES = 20_000


async def gather_environment(ctx: ToolContext) -> str:
    probe = (
        "echo \"os: $(uname -sm)\"; echo \"user: $(whoami)\"; "
        "git rev-parse --is-inside-work-tree >/dev/null 2>&1 && echo 'git repo: yes' || echo 'git repo: no'; "
        "printf 'available:'; for c in python3 pip node npm gcc make cargo go java rg tmux; do "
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
