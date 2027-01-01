"""Keeping the context small without breaking the prompt cache.

Two mechanisms, both append-only from the cache's point of view until the
very last resort:

1. Long tool output is trimmed to its head and tail before it ever enters
   the history. The full text is saved to a file the agent can read or grep.
2. Only when a call's context reaches the compaction threshold (150k tokens)
   is old history replaced by a summary. The system prompt, the original
   request and the most recent messages are kept word for word.
"""

from __future__ import annotations

import json
from typing import Any

from .tools import ToolContext

TRIM_LIMIT = 10_000  # characters; longer tool output is trimmed
TRIM_HEAD = 4_000
TRIM_TAIL = 4_000
MAX_SAVED = 2_000_000  # characters of full output kept on disk
KEEP_RECENT_CHARS = 60_000  # roughly 20k tokens of recent history kept verbatim
KEEP_RECENT_CHARS_MANUAL = 8_000  # /compact: the user asked, so keep only the latest exchange or so

SUMMARY_REQUEST = """Your context is nearly full, so the older part of this conversation is \
about to be replaced by a summary that you write now. Do not call any tools. Write notes for \
yourself to continue from, covering:
- the task's exact requirements: every path, file name, output format and constraint
- key facts you discovered: file locations, commands that work, versions, values, error messages
- what is done, and how each part was verified
- what failed, so you don't repeat it
- what remains, and your next steps
Be specific and complete; use exact names. Stay under 1500 words."""

SUMMARY_HEADER = "[Summary of earlier work in this session, written by you before the older messages were removed]\n\n"


async def trim_tool_output(result: str, ctx: ToolContext, tool_name: str, n: int,
                           rlm: bool = False) -> str:
    """Return `result`, or its head and tail with a pointer to the full text."""
    if len(result) <= TRIM_LIMIT:
        return result
    omitted = len(result) - TRIM_HEAD - TRIM_TAIL
    if tool_name == "read_file":
        where = "Read the omitted part with read_file using offset and limit."
    else:
        path = f"{ctx.state_dir}/outputs/{n}.txt"
        try:
            await ctx.write_bytes(path, result[:MAX_SAVED].encode())
            where = f"The full output ({len(result)} characters) is saved at {path}; use read_file with offset/limit or grep on it."
            if rlm:
                where += (f" To get an answer that needs the whole text (counts, patterns, what went "
                          f"wrong), call rlm_query with path={path} and your question.")
        except Exception as e:  # saving is best effort; trimming still happens
            where = f"(Saving the full output failed: {e}.)"
    return f"{result[:TRIM_HEAD]}\n\n[... {omitted} characters omitted. {where}]\n\n{result[-TRIM_TAIL:]}"


def recent_start(messages: list[dict[str, Any]], first_kept: int, keep_chars: int = KEEP_RECENT_CHARS) -> int:
    """Index where the verbatim recent tail begins.

    The tail starts at an assistant message, so a tool result is never separated
    from the call that produced it. Returns len(messages) if nothing can be cut.
    """
    size = 0
    start = len(messages)
    for i in range(len(messages) - 1, first_kept - 1, -1):
        size += len(json.dumps(messages[i]))
        if messages[i]["role"] == "assistant":
            if size > keep_chars and start < len(messages):
                break
            start = i
    return start


def compacted(messages: list[dict[str, Any]], n_head: int, start: int, summary: str) -> list[dict[str, Any]]:
    """Head (system prompt + original request) + summary + recent tail."""
    return [*messages[:n_head], {"role": "user", "content": SUMMARY_HEADER + summary}, *messages[start:]]
