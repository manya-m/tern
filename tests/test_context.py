from __future__ import annotations

import json
from pathlib import Path

import pytest

from tern import context
from tern.context import SUMMARY_HEADER, recent_start, trim_tool_output

from .conftest import run
from .fake_api import default_usage, text_reply, tool_reply
from .test_agent import _run_task


def test_short_output_is_untouched(ctx):
    assert run(trim_tool_output("hello", ctx, "bash", 1)) == "hello"


def test_long_output_keeps_head_and_tail_and_saves_full_text(ctx):
    text = "".join(f"line {i}\n" for i in range(5000))
    out = run(trim_tool_output(text, ctx, "bash", 7))
    assert len(out) < 9_000
    assert out.startswith("line 0\n") and out.rstrip().endswith("line 4999")
    path = out.split("saved at ")[1].split(";")[0]
    assert path.endswith("/outputs/7.txt")
    assert Path(path).read_text() == text


def test_read_file_output_is_trimmed_without_saving(ctx, tmp_path):
    out = run(trim_tool_output("x" * 20_000, ctx, "read_file", 3))
    assert "offset and limit" in out
    assert not (tmp_path / "state" / "outputs").exists()


def _msgs(*roles: str, size: int = 10) -> list[dict]:
    return [{"role": r, "content": "x" * size} for r in roles]


def test_recent_start_never_splits_tool_results_from_their_call():
    msgs = _msgs("system", "user", "assistant", "tool", "tool", "assistant", "tool", "assistant", "tool")
    start = recent_start(msgs, 2, keep_chars=1)
    assert msgs[start]["role"] == "assistant" and start == 7  # at least the last group is kept
    assert recent_start(msgs, 2, keep_chars=10_000) == 2  # everything fits


def test_recent_start_with_no_assistant_message():
    assert recent_start(_msgs("system", "user", "tool"), 2, keep_chars=1) == 3


def test_agent_trims_long_tool_output(api, settings, workdir):
    api.queue(tool_reply(("c1", "bash", {"command": "seq 1 20000"})), text_reply("ok"))
    _run_task(settings, workdir)
    sent = api.requests[1]["messages"][-1]["content"]
    assert len(sent) < 9_000 and sent.startswith("1\n") and sent.rstrip().endswith("20000")
    assert "characters omitted" in sent


def test_compaction_keeps_head_and_recent_messages(api, settings, workdir, monkeypatch):
    settings.compact_at_tokens = 5_000
    monkeypatch.setattr(context, "KEEP_RECENT_CHARS", 1)
    small = default_usage(prompt=1000)
    big = default_usage(prompt=6000)
    api.queue(
        tool_reply(("c1", "bash", {"command": "echo one"}), usage=small),
        tool_reply(("c2", "bash", {"command": "echo two"}), usage=small),
        tool_reply(("c3", "bash", {"command": "echo three"}), usage=big),  # triggers compaction
        text_reply("SUMMARY: ran echo one, two, three."),  # the summary call
        text_reply("Finished."),
    )

    async def go():
        from tern.session import build_agent
        agent = await build_agent(settings, cwd=str(workdir))
        try:
            return agent, await agent.run("the original request")
        finally:
            await agent.client.aclose()

    agent, result = run(go())
    assert result.status == "done" and result.final_text == "Finished."
    assert agent.compactions == 1

    summary_req = api.requests[3]
    assert summary_req["tool_choice"] == "none"
    assert summary_req["tools"] == api.requests[2]["tools"]  # same tools → cached prefix
    # the summary request is the previous history plus one appended message (cache-friendly)
    prev = api.requests[2]["messages"]
    assert summary_req["messages"][: len(prev)] == prev
    assert summary_req["messages"][-1] == {"role": "user", "content": context.SUMMARY_REQUEST}

    after = api.requests[4]["messages"]
    assert after[0] == api.requests[0]["messages"][0]  # system prompt byte-identical
    assert after[1] == {"role": "user", "content": "the original request"}
    assert after[2]["role"] == "user" and after[2]["content"] == SUMMARY_HEADER + "SUMMARY: ran echo one, two, three."
    # the most recent call and its result survive word for word
    assert after[3]["role"] == "assistant" and "echo three" in json.dumps(after[3])
    assert after[4] == {"role": "tool", "tool_call_id": "c3", "content": "three"}
    assert len(after) == 5
    # the transcript keeps everything
    assert any("echo one" in json.dumps(m) for m in agent.transcript)
    assert result.usage.calls == 5


def test_no_compaction_below_threshold(api, settings, workdir):
    api.queue(tool_reply(("c1", "bash", {"command": "true"})), text_reply("ok"))
    _run_task(settings, workdir)
    assert all("tool_choice" not in r for r in api.requests)


@pytest.mark.parametrize("n", [3])
def test_prefix_is_stable_across_calls(api, settings, workdir, n):
    api.queue(*[tool_reply((f"c{i}", "bash", {"command": f"echo {i}"})) for i in range(n)], text_reply("ok"))
    _run_task(settings, workdir)
    for prev, cur in zip(api.requests, api.requests[1:]):
        assert json.dumps(cur["messages"][: len(prev["messages"])]) == json.dumps(prev["messages"])
        assert json.dumps(cur["tools"]) == json.dumps(prev["tools"])
