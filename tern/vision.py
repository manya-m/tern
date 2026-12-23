"""The `view_image` tool.

If the main model reads images (the default model does), the image is added to
the conversation as a user message right after the tool results. Otherwise a
configurable vision model describes it and the description comes back as text.
"""

from __future__ import annotations

import base64
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from .llm import LLMClient
from .tools import Tool, ToolContext, ToolError
from .tools.base import params

if TYPE_CHECKING:
    from .agent import Agent

MAX_IMAGE_BYTES = 5_000_000
SIGNATURES = {
    b"\x89PNG\r\n\x1a\n": "image/png",
    b"\xff\xd8\xff": "image/jpeg",
    b"GIF87a": "image/gif",
    b"GIF89a": "image/gif",
}


def image_type(data: bytes) -> str | None:
    for sig, mime in SIGNATURES.items():
        if data.startswith(sig):
            return mime
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def image_message(path: str, mime: str, data: bytes) -> dict[str, Any]:
    url = f"data:{mime};base64,{base64.b64encode(data).decode()}"
    return {"role": "user", "content": [{"type": "text", "text": f"[Image from view_image: {path}]"},
                                        {"type": "image_url", "image_url": {"url": url}}]}


def make_view_image_tool(agent: Agent) -> Tool:
    async def run(args: dict[str, Any], ctx: ToolContext) -> str:
        path = ctx.resolve(args["path"])
        data = await ctx.read_bytes(path)
        if len(data) > MAX_IMAGE_BYTES:
            raise ToolError(f"{path} is {len(data):,} bytes; images over {MAX_IMAGE_BYTES:,} bytes are not "
                            "supported. Make a smaller copy first (for example with Pillow or ImageMagick).")
        mime = image_type(data)
        if mime is None:
            raise ToolError(f"{path} is not a PNG, JPEG, GIF or WebP image")
        question = str(args.get("question") or "").strip()
        s = agent.settings
        if not s.vision_model:  # the main model looks at the image itself
            agent.queue_message(image_message(path, mime, data))
            return f"Loaded {path} ({mime}, {len(data):,} bytes). It is shown in the next message."
        vs = replace(s, model=s.vision_model, provider=s.vision_provider, reasoning=None)
        client = LLMClient(vs)
        prompt = question or "Describe this image in detail, including any text, numbers, labels and layout."
        msg = image_message(path, mime, data)
        msg["content"][0]["text"] = prompt
        try:
            agent.budget.check(0.01)
            completion = await client.complete([msg], [])
        finally:
            await client.aclose()
        agent.usage.add(completion.usage)
        agent.budget.record(agent.run_id, vs.model, vs.provider, completion.usage)
        return f"[{s.vision_model} looked at {path}]\n{completion.content.strip()}"

    return Tool(
        "view_image",
        "Look at an image file (PNG, JPEG, GIF, WebP): screenshots, plots, diagrams, scanned text. "
        "Optionally say what to look for in `question`.",
        params(["path"], path={"type": "string"},
               question={"type": "string", "description": "What to look for (optional)"}),
        run,
        read_only=True,
    )
