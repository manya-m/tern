"""A todo list the model keeps for itself. It lives in memory and touches nothing else."""

from __future__ import annotations

from typing import Any

from .base import Tool, ToolContext, ToolError, params

STATUSES = ("pending", "in_progress", "done")
MARKS = {"pending": "[ ]", "in_progress": "[~]", "done": "[x]"}


def render(todos: list[dict[str, str]]) -> str:
    if not todos:
        return "Todo list is empty."
    lines = [f"{MARKS[t['status']]} {t['content']}" for t in todos]
    left = sum(t["status"] != "done" for t in todos)
    return "\n".join(lines) + f"\n({left} of {len(todos)} not done)"


async def todo_write(args: dict[str, Any], ctx: ToolContext) -> str:
    items = args["todos"]
    if not isinstance(items, list):
        raise ToolError("todos must be a list")
    todos = []
    for item in items:
        content = str(item.get("content", "")).strip() if isinstance(item, dict) else ""
        status = item.get("status", "pending") if isinstance(item, dict) else ""
        if not content or status not in STATUSES:
            raise ToolError(f"each todo needs non-empty content and a status in {STATUSES}")
        todos.append({"content": content, "status": status})
    ctx.todos = todos
    return render(todos)


TOOLS = [
    Tool(
        "todo_write",
        "Keep a todo list for multi-step tasks. Send the whole list each time (it replaces the "
        "old one). Use it to track every requirement of the task and mark items done only "
        "after verifying them.",
        params(["todos"], todos={
            "type": "array",
            "items": {"type": "object", "properties": {
                "content": {"type": "string"},
                "status": {"type": "string", "enum": list(STATUSES)},
            }, "required": ["content", "status"]},
        }),
        todo_write,
        read_only=True,
    ),
]
