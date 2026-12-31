"""Plain-language approval prompts: what a tool call will do, and what to watch out for.

The model gives every bash call a one-sentence `description` for a non-programmer; the raw
command is still shown underneath. `risks` flags the commands worth a second look.
"""

from __future__ import annotations

import re
from typing import Any

# (pattern, warning) — checked against the raw command, case-insensitive
_RISKS: list[tuple[str, str]] = [
    (r"(^|[\s;&|(])(rm|rmdir|shred|unlink)\s|find\b[^|;&]*\s-delete\b|git\s+clean\b", "deletes files"),
    (r"(^|[\s;&|(])(sudo|su|doas)\s", "uses admin rights"),
    (r"(curl|wget)\b[^|;&]*\|\s*(sudo\s+)?(ba|z)?sh\b|(curl|wget)\b[^|;&]*\|\s*python", "downloads and runs code"),
    (r"git\s+push\b|git\s+reset\s+--hard|git\s+rebase\b|git\s+push\s+--force|git\s+checkout\s+--\s",
     "changes git history or a remote"),
    (r"(^|[\s;&|(])(pip3?|npm|pnpm|yarn|apt(-get)?|brew|cargo|gem)\s+(install|add|i)\b", "installs software"),
    (r"(^|[\s;&|(])(kill|pkill|killall)\s", "stops running programs"),
    (r"(^|[\s;&|(])(chmod|chown)\s+-R\b|(^|[\s;&|(])mkfs|(^|[\s;&|(])dd\s", "changes permissions or disks"),
]


def risks(command: str) -> list[str]:
    """Warnings for a shell command, most serious first, without duplicates."""
    found: list[str] = []
    for pattern, warning in _RISKS:
        if re.search(pattern, command, re.IGNORECASE) and warning not in found:
            found.append(warning)
    return found


def headline(tool: str, args: dict[str, Any] | None) -> str:
    """One line saying what the call will do, in plain words."""
    args = args or {}
    if tool == "bash":
        desc = " ".join(str(args.get("description") or "").split())
        return desc or "Run a command"
    path = args.get("path", "")
    return {
        "write_file": f"Create or overwrite {path}",
        "edit_file": f"Edit {path}",
        "read_file": f"Read {path}",
        "view_image": f"Look at the image {path}",
        "task": f"Start a sub-agent: {args.get('description') or 'side job'}",
        "rlm_query": f"Search {path} with code",
    }.get(tool, f"Use {tool}")


def question(tool: str) -> str:
    """The approval question, with what each answer means."""
    kind = {"bash": "commands", "write_file": "file edits", "edit_file": "file edits"}.get(tool, f"{tool} calls")
    what = {"bash": "this command", "write_file": "this change", "edit_file": "this change"}.get(tool, "this")
    return f"Allow {what}?  y = yes · n = no · a = allow all {kind} this session"
