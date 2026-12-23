from __future__ import annotations

from tern.session import build_agent, spend_log

from .conftest import run
from .fake_api import default_usage, text_reply, tool_reply


def _go(settings, workdir, task="do it"):
    async def go():
        agent = await build_agent(settings, cwd=str(workdir))
        try:
            return agent, await agent.run(task)
        finally:
            await agent.client.aclose()
    return run(go())


def test_task_tool_only_when_enabled(api, settings, workdir):
    api.queue(text_reply("ok"))
    _go(settings, workdir)
    assert "task" not in [t["function"]["name"] for t in api.requests[0]["tools"]]


def test_explore_subagent_reads_and_reports(api, settings, workdir):
    settings.subagents = True
    (workdir / "config.ini").write_text("port = 8123\n")
    api.queue(
        tool_reply(("p1", "task", {"type": "explore", "prompt": "Find the configured port."})),
        tool_reply(("s1", "read_file", {"path": "config.ini"})),  # sub-agent
        text_reply("The port is 8123 (config.ini line 1)."),  # sub-agent report
        text_reply("Port is 8123."),  # parent
    )
    agent, result = _go(settings, workdir)
    assert result.final_text == "Port is 8123." and agent.subagent_runs == 1

    parent_tools = [t["function"]["name"] for t in api.requests[0]["tools"]]
    child_req = api.requests[1]
    child_tools = [t["function"]["name"] for t in child_req["tools"]]
    assert "task" in parent_tools
    assert child_tools == ["read_file", "grep", "find_files"]  # read-only, and no nested sub-agents
    assert "You are a sub-agent (explore)" in child_req["messages"][0]["content"]
    assert child_req["messages"][1] == {"role": "user", "content": "Find the configured port."}

    report = api.requests[3]["messages"][-1]["content"]
    assert report.startswith("[explore sub-agent finished: done, 2 steps, $0.0002")
    assert "The port is 8123" in report
    # parent context holds only the report, not the sub-agent's file read
    assert all("port = 8123" not in str(m.get("content")) for m in api.requests[3]["messages"])
    assert result.usage.calls == 4 and abs(result.usage.cost - 0.0004) < 1e-9
    assert abs(spend_log().total() - 0.0004) < 1e-9


def test_worker_subagent_can_edit_but_not_spawn(api, settings, workdir):
    settings.subagents = True
    api.queue(
        tool_reply(("p1", "task", {"type": "worker", "prompt": "Create out.txt containing hi."})),
        tool_reply(("s1", "write_file", {"path": "out.txt", "content": "hi"})),
        text_reply("Created out.txt."),
        text_reply("Done."),
    )
    _go(settings, workdir)
    assert (workdir / "out.txt").read_text() == "hi"
    child_tools = [t["function"]["name"] for t in api.requests[1]["tools"]]
    assert "write_file" in child_tools and "bash" in child_tools and "task" not in child_tools


def test_subagent_cost_cap_and_parent_cap(api, settings, workdir):
    settings.subagents = True
    settings.max_cost = 0.5
    settings.max_output_tokens = 100
    expensive = default_usage(cost=0.02)
    api.queue(
        tool_reply(("p1", "task", {"type": "explore", "prompt": "look around", "max_cost": 0.03})),
        # each sub-agent call costs $0.02: after two ($0.04 > $0.03) it must stop
        *[tool_reply((f"s{i}", "find_files", {"pattern": "*"}), usage=expensive) for i in range(2)],
        text_reply("parent done"),
    )
    agent, result = _go(settings, workdir)
    assert len(api.requests) == 4
    report = next(m["content"] for m in api.requests[-1]["messages"] if m.get("tool_call_id") == "p1")
    assert "budget" in report.split("]")[0] and "sub-agent cost cap $0.03" in report
    assert agent.budget.run_spent <= 0.5 and result.status == "done"


def test_subagent_errors_are_reported(api, settings, workdir):
    settings.subagents = True
    api.queue(tool_reply(("p1", "task", {"type": "boss", "prompt": "x"})), text_reply("ok"))
    _go(settings, workdir)
    assert "type must be one of explore, worker, reviewer" in api.requests[1]["messages"][-1]["content"]


def test_sub_model_setting(api, settings, workdir, monkeypatch):
    from tern import config
    monkeypatch.setitem(config.PRICES, ("cheap/model", ""), config.Price(0.01, 0.02, 0.001))
    settings.subagents = True
    settings.sub_model = "cheap/model"
    api.queue(tool_reply(("p1", "task", {"type": "explore", "prompt": "x"})),
              text_reply("report"), text_reply("ok"))
    _go(settings, workdir)
    assert api.requests[0]["model"] == settings.model
    assert api.requests[1]["model"] == "cheap/model" and "provider" not in api.requests[1]
