"""The tool registry."""

from __future__ import annotations

from . import files, search, shell, terminal, todo
from .base import Tool, ToolContext, ToolError

__all__ = ["Tool", "ToolContext", "ToolError", "default_tools"]


def default_tools() -> list[Tool]:
    # Order is fixed so the tool definitions sent to the API never change (prompt caching).
    return [*files.TOOLS, *search.TOOLS, *shell.TOOLS, *terminal.TOOLS, *todo.TOOLS]
