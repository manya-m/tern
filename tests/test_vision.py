from __future__ import annotations

import struct
import zlib

from tern.bench.guard import guarded
from tern.session import build_agent
from tern.vision import image_type

from .conftest import run
from .fake_api import text_reply, tool_reply


def tiny_png() -> bytes:
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * 4 for _ in range(4))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def _go(settings, workdir, **kw):
    async def go():
        agent = await build_agent(settings, cwd=str(workdir), **kw)
        try:
            return agent, await agent.run("look at the picture")
        finally:
            await agent.client.aclose()
    return run(go())


def test_image_type_detection():
    assert image_type(tiny_png()) == "image/png"
    assert image_type(b"\xff\xd8\xff\xe0rest") == "image/jpeg"
    assert image_type(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "image/webp"
    assert image_type(b"hello") is None


def test_main_model_sees_the_image_after_tool_results(api, settings, workdir):
    (workdir / "shot.png").write_bytes(tiny_png())
    api.queue(tool_reply(("c1", "view_image", {"path": "shot.png"})), text_reply("It is red."))
    _, result = _go(settings, workdir)
    assert result.final_text == "It is red."
    msgs = api.requests[1]["messages"]
    assert msgs[-2]["role"] == "tool" and "shown in the next message" in msgs[-2]["content"]
    img = msgs[-1]
    assert img["role"] == "user" and img["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "view_image" in [t["function"]["name"] for t in api.requests[0]["tools"]]


def test_vision_model_describes_the_image(api, settings, workdir, monkeypatch):
    from tern import config
    monkeypatch.setitem(config.PRICES, ("vis/model", ""), config.Price(0.1, 0.4, 0.01))
    settings.vision_model = "vis/model"
    (workdir / "shot.png").write_bytes(tiny_png())
    api.queue(tool_reply(("c1", "view_image", {"path": "shot.png", "question": "what colour?"})),
              text_reply("A red square."),  # the vision model
              text_reply("The image is red."))
    agent, _ = _go(settings, workdir)
    vis = api.requests[1]
    assert vis["model"] == "vis/model" and "tools" not in vis
    assert vis["messages"][0]["content"][0]["text"] == "what colour?"
    result = api.requests[2]["messages"][-1]
    assert result["role"] == "tool" and "A red square." in result["content"]
    assert agent.usage.calls == 3  # vision call is counted


def test_view_image_rejects_non_images(api, settings, workdir):
    (workdir / "notes.txt").write_text("hello")
    api.queue(tool_reply(("c1", "view_image", {"path": "notes.txt"})), text_reply("ok"))
    _go(settings, workdir)
    assert "not a PNG, JPEG, GIF or WebP" in api.requests[1]["messages"][-1]["content"]


def test_tool_wrapper_guards_tools_added_by_build_agent(api, settings, workdir):
    settings.subagents = True
    api.queue(tool_reply(("c1", "view_image", {"path": "/tests/expected.png"})), text_reply("ok"))
    agent, _ = _go(settings, workdir, tool_wrapper=guarded)
    assert "blocked in benchmark mode" in api.requests[1]["messages"][-1]["content"]
    assert {"view_image", "task"} <= set(agent._by_name)


def test_images_are_pruned_in_batches_and_estimated_cheaply(api, settings, workdir):
    from tern.agent import KEEP_IMAGES, MAX_IMAGES, is_image_message, prompt_chars
    big = tiny_png() + b"\x00" * 400_000  # a large image file
    for i in range(MAX_IMAGES + 1):
        (workdir / f"s{i}.png").write_bytes(big)
    api.queue(*[tool_reply((f"c{i}", "view_image", {"path": f"s{i}.png"})) for i in range(MAX_IMAGES + 1)],
              text_reply("done"))
    agent, result = _go(settings, workdir)
    assert result.status == "done"  # the estimate did not trip the cost cap
    before_prune = api.requests[MAX_IMAGES]["messages"]
    assert sum(is_image_message(m) for m in before_prune) == MAX_IMAGES
    last = api.requests[-1]["messages"]
    # the newest image (asked for in the last turn) was not seen yet, so it stays, plus KEEP_IMAGES older ones
    assert sum(is_image_message(m) for m in last) == KEEP_IMAGES + 1
    assert "image removed from context" in str(last)
    assert prompt_chars(before_prune) < 200_000  # 8 images of ~530k base64 chars each


def test_images_requested_together_are_not_pruned_before_the_model_sees_them(api, settings, workdir):
    from tern.agent import MAX_IMAGES, is_image_message
    n = MAX_IMAGES + 1  # one batch bigger than the limit
    for i in range(n):
        (workdir / f"b{i}.png").write_bytes(tiny_png())
    calls = [(f"c{i}", "view_image", {"path": f"b{i}.png"}) for i in range(n)]
    api.queue(tool_reply(*calls), text_reply("saw them all"))
    agent, result = _go(settings, workdir)
    assert result.status == "done" and result.final_text == "saw them all"
    last = api.requests[-1]["messages"]
    assert sum(is_image_message(m) for m in last) == n
    texts = [p.get("text", "") for m in last if is_image_message(m) for p in m["content"]]
    assert all(f"b{i}.png" in str(texts) for i in range(n))
    assert "image removed from context" not in str(last)
