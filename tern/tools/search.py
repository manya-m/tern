"""grep and find_files, implemented with whatever the machine has (rg or grep, find)."""

from __future__ import annotations

import shlex
from typing import Any

from .base import Tool, ToolContext, params

MAX_RESULTS = 200
SKIP_DIRS = (".git", "node_modules", "__pycache__", ".venv", "venv")


async def grep(args: dict[str, Any], ctx: ToolContext) -> str:
    pattern = args["pattern"]
    path = ctx.resolve(args.get("path") or ".")
    glob = args.get("glob")
    flags = "-i" if args.get("ignore_case") else ""
    q, qp = shlex.quote(pattern), shlex.quote(path)
    rg_skip = " ".join(f"-g '!{d}'" for d in SKIP_DIRS)  # rg only honours .gitignore, not these
    rg = (f"rg -n --no-heading --color=never {flags} {rg_skip} "
          f"{'-g ' + shlex.quote(glob) if glob else ''} -e {q} {qp}")
    excludes = " ".join(f"--exclude-dir={d}" for d in SKIP_DIRS)
    include = f"--include={shlex.quote(glob)}" if glob else ""
    gnu = f"grep -rnIE {flags} {excludes} {include} -e {q} {qp}"
    cmd = f"if command -v rg >/dev/null 2>&1; then {rg}; else {gnu}; fi 2>&1 | head -n {MAX_RESULTS + 1}"
    out, _ = await ctx.sh(cmd, timeout=60)
    lines = out.splitlines()
    if not lines:
        return "No matches."
    if len(lines) > MAX_RESULTS:
        return "\n".join(lines[:MAX_RESULTS]) + f"\n[more than {MAX_RESULTS} matches; narrow the search]"
    return "\n".join(lines)


async def find_files(args: dict[str, Any], ctx: ToolContext) -> str:
    pattern = args["pattern"]
    path = ctx.resolve(args.get("path") or ".")
    test = "-path" if "/" in pattern else "-name"
    if test == "-path" and not pattern.startswith(("*", "/")):
        pattern = "*/" + pattern
    prune = " -o ".join(f"-name {d}" for d in SKIP_DIRS)
    cmd = (f"find {shlex.quote(path)} \\( {prune} \\) -prune -o {test} {shlex.quote(pattern)} -print "
           f"2>/dev/null | head -n {MAX_RESULTS + 1}")
    out, _ = await ctx.sh(cmd, timeout=60)
    lines = out.splitlines()
    if not lines:
        return "No files found."
    if len(lines) > MAX_RESULTS:
        return "\n".join(lines[:MAX_RESULTS]) + f"\n[more than {MAX_RESULTS} files; narrow the pattern]"
    return "\n".join(lines)


TOOLS = [
    Tool(
        "grep",
        "Search file contents with a regular expression. Returns file:line:text. "
        "Skips .git, node_modules and virtualenvs.",
        params(
            ["pattern"],
            pattern={"type": "string", "description": "Extended regular expression"},
            path={"type": "string", "description": "File or directory (default: cwd)"},
            glob={"type": "string", "description": "Only files matching this name glob, e.g. *.py"},
            ignore_case={"type": "boolean"},
        ),
        grep,
        read_only=True,
    ),
    Tool(
        "find_files",
        "Find files by name glob (e.g. '*.py', or 'src/*/test_*.py' to match the path).",
        params(["pattern"], pattern={"type": "string"},
               path={"type": "string", "description": "Directory to search (default: cwd)"}),
        find_files,
        read_only=True,
    ),
]
