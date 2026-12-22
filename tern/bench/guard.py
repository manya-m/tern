"""Benchmark hygiene, enforced in code.

The agent must never look at the benchmark's tests, reference solutions, or
the benchmark's own website and repository. Any tool call whose arguments
mention them is refused before it runs.
"""

from __future__ import annotations

import dataclasses
import json
import re
from typing import Any

from ..tools import Tool, ToolContext, ToolError

BLOCKED = re.compile(
    r"terminal[-_ ]?bench|tbench|harborframework|harbor-framework|laude-institute"
    r"|(?<![\w.~/-])/(?:tests|solution|oracle)(?![\w.-])",
    re.IGNORECASE,
)


def check(args: dict[str, Any]) -> None:
    text = json.dumps(args)
    if m := BLOCKED.search(text):
        raise ToolError(f"blocked in benchmark mode: arguments mention {m.group(0)!r}. "
                        "Benchmark tests, solutions and sources are off limits; solve the task yourself.")


def guarded(tool: Tool) -> Tool:
    inner = tool.run

    async def run(args: dict[str, Any], ctx: ToolContext) -> str:
        check(args)
        return await inner(args, ctx)

    return dataclasses.replace(tool, run=run)


def guard_tools(tools: list[Tool]) -> list[Tool]:
    return [guarded(t) for t in tools]
