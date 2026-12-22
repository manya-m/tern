"""read_file, write_file and edit_file."""

from __future__ import annotations

from typing import Any

from .base import Tool, ToolContext, ToolError, params

MAX_LINE = 2000


def _decode(data: bytes, path: str) -> str:
    if b"\x00" in data[:8192]:
        raise ToolError(f"{path} looks like a binary file ({len(data)} bytes); inspect it with bash")
    return data.decode("utf-8", errors="replace")


async def read_file(args: dict[str, Any], ctx: ToolContext) -> str:
    path = ctx.resolve(args["path"])
    offset = max(int(args.get("offset") or 1), 1)
    limit = max(int(args.get("limit") or 2000), 1)
    lines = _decode(await ctx.read_bytes(path), path).splitlines()
    if not lines:
        return f"{path} is empty"
    chunk = lines[offset - 1 : offset - 1 + limit]
    if not chunk:
        raise ToolError(f"offset {offset} is past the end of {path} ({len(lines)} lines)")
    body = "\n".join(
        f"{n:6}\t{line[:MAX_LINE] + (' [line truncated]' if len(line) > MAX_LINE else '')}"
        for n, line in enumerate(chunk, start=offset)
    )
    end = offset + len(chunk) - 1
    if end < len(lines):
        body += f"\n[showing lines {offset}-{end} of {len(lines)}; use offset to read more]"
    return body


async def write_file(args: dict[str, Any], ctx: ToolContext) -> str:
    path = ctx.resolve(args["path"])
    data = args["content"].encode()
    await ctx.write_bytes(path, data)
    return f"Wrote {len(data)} bytes to {path}"


async def edit_file(args: dict[str, Any], ctx: ToolContext) -> str:
    path = ctx.resolve(args["path"])
    old, new = args["old_string"], args["new_string"]
    if not old:
        raise ToolError("old_string is empty; use write_file to create a file")
    if old == new:
        raise ToolError("old_string and new_string are identical")
    text = _decode(await ctx.read_bytes(path), path)
    count = text.count(old)
    if count == 0:
        raise ToolError(f"old_string not found in {path}. Read the file and copy the text exactly, "
                        "including whitespace.")
    if count > 1:
        raise ToolError(f"old_string occurs {count} times in {path}; include more surrounding lines "
                        "so it is unique")
    await ctx.write_bytes(path, text.replace(old, new, 1).encode())
    line = text[: text.index(old)].count("\n") + 1
    return f"Edited {path} at line {line} (-{old.count(chr(10)) + 1} +{new.count(chr(10)) + 1} lines)"


TOOLS = [
    Tool(
        "read_file",
        "Read a text file. Returns numbered lines. Use offset/limit for large files.",
        params(
            ["path"],
            path={"type": "string", "description": "File path, absolute or relative to the shell's cwd"},
            offset={"type": "integer", "description": "First line to read, from 1"},
            limit={"type": "integer", "description": "Number of lines (default 2000)"},
        ),
        read_file,
        read_only=True,
    ),
    Tool(
        "write_file",
        "Create or overwrite a file with the given content. Parent directories are created.",
        params(["path", "content"], path={"type": "string"}, content={"type": "string"}),
        write_file,
    ),
    Tool(
        "edit_file",
        "Replace one exact, unique occurrence of old_string with new_string in a file. "
        "old_string must match the file byte for byte, including indentation.",
        params(["path", "old_string", "new_string"], path={"type": "string"},
               old_string={"type": "string"}, new_string={"type": "string"}),
        edit_file,
    ),
]
