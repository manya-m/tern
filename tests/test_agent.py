from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from tern.agent import Agent
from tern.nudges import FINISH_GATE
from tern.budget import Usage
from tern.session import build_agent, spend_log
from tern.tools import Tool
from tern.tools.base import params

from .conftest import run
from .fake_api import default_usage, text_reply, tool_reply


async def _agent(settings, workdir: Path, **kw) -> Agent:
    agent = await build_agent(settings, cwd=str(workdir), **kw)
    agent.client.base_delay = 0.01
    return agent


def _run_task(settings, workdir, task="do it", **kw):
    async def go():
        agent = await _agent(settings, workdir, **kw)
        try:
            return agent, await agent.run(task)
        finally:
            await agent.client.aclose()
    return run(go())


def tool_messages(api, request_index: int) -> list[str]:
    return [m["content"] for m in api.requests[request_index]["messages"] if m["role"] == "tool"]


def test_runs_tools_until_model_stops(api, settings, workdir):
    api.queue(
        tool_reply(("c1", "write_file", {"path": "hello.py", "content": "print('hi')\n"})),
        tool_reply(("c2", "bash", {"command": "python3 hello.py"})),
        text_reply("Created hello.py and ran it."),
    )
    agent, result = _run_task(settings, workdir)
    assert result.status == "done" and result.turns == 3
    assert result.final_text == "Created hello.py and ran it."
    assert (workdir / "hello.py").exists()
    assert tool_messages(api, 2)[-1] == "hi"
    # history only grows: each request starts with the previous request's messages
    assert api.requests[1]["messages"][: len(api.requests[0]["messages"])] == api.requests[0]["messages"]
    assert api.requests[0]["tools"] == api.requests[2]["tools"]


def test_tool_errors_go_back_to_the_model(api, settings, workdir):
    api.queue(
        tool_reply(("c1", "read_file", {"path": "missing.txt"}),
                   ("c2", "nonexistent_tool", {}),
                   ("c3", "edit_file", '{"path": "x", "old_str'),  # truncated JSON
                   ("c4", "read_file", {})),  # missing argument
        text_reply("done"),
    )
    _, result = _run_task(settings, workdir)
    assert result.status == "done"
    errors = tool_messages(api, 1)
    assert errors[0].startswith("Error:") and "does not exist" in errors[0]
    assert "unknown tool 'nonexistent_tool'" in errors[1]
    assert "not valid JSON" in errors[2]
    assert "missing required argument 'path'" in errors[3]


def test_tool_crash_does_not_kill_run(api, settings, workdir):
    async def boom(args, ctx):
        raise RuntimeError("kaput")

    async def go():
        agent = await _agent(settings, workdir)
        agent.tools.append(Tool("boom", "explodes", params([]), boom, read_only=True))
        agent.__post_init__()
        try:
            return await agent.run("x")
        finally:
            await agent.client.aclose()

    api.queue(tool_reply(("c1", "boom", {})), text_reply("ok"))
    assert run(go()).status == "done"
    assert tool_messages(api, 1) == ["Error: RuntimeError: kaput"]


def test_read_only_tools_run_in_parallel_and_keep_order(api, settings, workdir):
    async def slow(args, ctx):
        await asyncio.sleep(0.5)
        return f"slow {args['n']}"

    async def go():
        agent = await _agent(settings, workdir)
        agent.tools.append(Tool("slow", "sleeps", params(["n"], n={"type": "integer"}), slow, read_only=True))
        agent.__post_init__()
        start = time.monotonic()
        try:
            await agent.run("x")
        finally:
            await agent.client.aclose()
        return time.monotonic() - start

    api.queue(tool_reply(*[(f"c{i}", "slow", {"n": i}) for i in range(4)]), text_reply("ok"))
    elapsed = run(go())
    assert elapsed < 1.5  # 4 x 0.5s sequentially would be 2s
    assert tool_messages(api, 1) == ["slow 0", "slow 1", "slow 2", "slow 3"]


def test_declined_tool_is_not_run(api, settings, workdir):
    asked: list[str] = []

    async def deny(tool, args):
        asked.append(tool.name)
        return False

    api.queue(tool_reply(("c1", "read_file", {"path": "."}),
                         ("c2", "write_file", {"path": "x.txt", "content": "x"})), text_reply("ok"))
    _run_task(settings, workdir, approver=deny)
    assert asked == ["write_file"]  # read-only tools never ask
    assert not (workdir / "x.txt").exists()
    assert tool_messages(api, 1)[1].startswith("Not approved")


def test_stops_at_run_cost_cap(api, settings, workdir):
    settings.max_cost = 0.01
    api.queue(*[tool_reply((f"c{i}", "bash", {"command": "true"}), usage=default_usage(cost=0.004))
                for i in range(10)])
    _, result = _run_task(settings, workdir)
    assert result.status == "budget" and "run cost cap" in result.error
    assert result.usage.cost <= 0.01
    assert spend_log().total() == result.usage.cost


def test_stops_at_total_budget_across_runs(api, settings, workdir):
    settings.total_budget = 0.5
    spend_log().append("earlier", "m", "p", Usage(cost=0.499))
    api.queue(text_reply("never sent"))
    _, result = _run_task(settings, workdir)
    assert result.status == "budget" and "total budget" in result.error
    assert api.requests == []


def test_stops_at_time_limit(api, settings, workdir):
    settings.time_limit = 1.0
    api.queue(*[tool_reply((f"c{i}", "bash", {"command": "sleep 0.4"})) for i in range(10)])
    start = time.monotonic()
    _, result = _run_task(settings, workdir)
    assert result.status == "time"
    assert time.monotonic() - start < 3


def test_bash_timeout_is_clipped_to_remaining_time(api, settings, workdir):
    settings.time_limit = 1.5
    api.queue(tool_reply(("c1", "bash", {"command": "sleep 20", "timeout": 600})))
    start = time.monotonic()
    _, result = _run_task(settings, workdir)
    assert time.monotonic() - start < 5 and result.status == "time"


def test_system_prompt_has_environment_and_project_notes(api, settings, workdir):
    (workdir / "AGENTS.md").write_text("Always use tabs.")
    api.queue(text_reply("ok"), text_reply("ok again"))

    async def go():
        agent = await _agent(settings, workdir)
        try:
            await agent.run("first")
            await agent.run("second")
        finally:
            await agent.client.aclose()

    run(go())
    system = api.requests[0]["messages"][0]
    assert system["role"] == "system"
    assert "You are tern" in system["content"]
    assert f"working directory: {workdir}" in system["content"]
    assert "Always use tabs." in system["content"]
    # second user turn reuses the identical system prompt and history
    assert api.requests[1]["messages"][0] == system
    assert [m["role"] for m in api.requests[1]["messages"]] == ["system", "user", "assistant", "user"]


def test_usage_accumulates(api, settings, workdir):
    api.queue(tool_reply(("c1", "bash", {"command": "true"}), usage=default_usage(1000, 0, 10, 0.001)),
              text_reply("ok", usage=default_usage(1500, 1000, 20, 0.0005)))
    _, result = _run_task(settings, workdir)
    u = result.usage
    assert (u.prompt_tokens, u.cached_tokens, u.completion_tokens, u.calls) == (2500, 1000, 30, 2)
    assert abs(u.cost - 0.0015) < 1e-9 and abs(u.cache_hit_rate - 0.4) < 1e-9
    lines = (spend_log().path.read_text().splitlines())
    assert len(lines) == 2 and json.loads(lines[0])["cost"] == 0.001


def _length_reply(text: str = "thinking..."):
    r = text_reply(text)
    r.chunks[-2]["choices"][0]["finish_reason"] = "length"
    return r


def test_reply_cut_off_at_output_limit_is_not_treated_as_done(api, settings, workdir):
    api.queue(_length_reply(), text_reply("All done."))
    _, result = _run_task(settings, workdir)
    assert result.status == "done" and result.final_text == "All done." and result.turns == 2
    last = api.requests[1]["messages"][-1]
    assert last["role"] == "user" and "cut off" in last["content"]


def test_truncated_tool_call_gets_error_and_note(api, settings, workdir):
    r = tool_reply(("c1", "write_file", '{"path": "a.txt", "content": "abc'))
    r.chunks[-2]["choices"][0]["finish_reason"] = "length"
    api.queue(r, text_reply("ok"))
    _run_task(settings, workdir)
    msgs = api.requests[1]["messages"]
    assert msgs[-2]["role"] == "tool" and "not valid JSON" in msgs[-2]["content"]
    assert msgs[-1]["role"] == "user" and "cut off" in msgs[-1]["content"]


def test_repeated_truncation_eventually_stops(api, settings, workdir):
    api.queue(*[_length_reply() for _ in range(6)])
    _, result = _run_task(settings, workdir)
    assert result.turns == 4  # 3 continuations, then give up


def _empty_reply(finish_reason: str = "stop"):
    r = text_reply("")
    r.chunks[-2]["choices"][0]["finish_reason"] = finish_reason
    return r


def test_empty_reply_is_not_treated_as_done(api, settings, workdir):
    api.queue(_empty_reply(), text_reply("All done."))
    _, result = _run_task(settings, workdir)
    assert result.status == "done" and result.final_text == "All done." and result.turns == 2
    last = api.requests[1]["messages"][-1]
    assert last["role"] == "user" and "empty" in last["content"]


def test_repeated_empty_replies_eventually_error(api, settings, workdir):
    api.queue(*[_empty_reply() for _ in range(6)])
    _, result = _run_task(settings, workdir)
    assert result.status == "error" and result.turns == 4
    assert "empty replies" in result.error


def test_empty_reply_does_not_fire_finish_gate(api, settings, workdir):
    settings.finish_gate = True
    api.queue(_empty_reply(), text_reply("Done"), text_reply("Verified"))
    agent, result = _run_task(settings, workdir)
    assert result.status == "done" and result.final_text == "Verified"
    assert result.turns == 3 and agent.gate_fired and not agent.review_note
    # the gate note only follows "Done", never the empty reply
    assert api.requests[1]["messages"][-1]["role"] == "user"
    assert "empty" in api.requests[1]["messages"][-1]["content"]
    assert api.requests[2]["messages"][-1] == {"role": "user", "content": FINISH_GATE}
