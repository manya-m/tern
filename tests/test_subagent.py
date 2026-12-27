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
        tool_reply(("p1", "task", {"description": "sub job", "type": "explore", "prompt": "Find the configured port."})),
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
    assert report == "The port is 8123 (config.ini line 1)."  # the sub-agent's final text, as is
    # parent context holds only the report, not the sub-agent's file read
    assert all("port = 8123" not in str(m.get("content")) for m in api.requests[3]["messages"])
    assert result.usage.calls == 4 and abs(result.usage.cost - 0.0004) < 1e-9
    assert abs(spend_log().total() - 0.0004) < 1e-9


def test_worker_subagent_can_edit_but_not_spawn(api, settings, workdir):
    settings.subagents = True
    api.queue(
        tool_reply(("p1", "task", {"description": "sub job", "type": "worker", "prompt": "Create out.txt containing hi."})),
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
        tool_reply(("p1", "task", {"description": "sub job", "type": "explore", "prompt": "look around", "max_cost": 0.03})),
        # each sub-agent call costs $0.02: after two ($0.04 > $0.03) it must stop
        *[tool_reply((f"s{i}", "find_files", {"pattern": "*"}), usage=expensive) for i in range(2)],
        text_reply("partial: found 3 files"),  # forced report after the cap
        text_reply("parent done"),
    )
    agent, result = _go(settings, workdir)
    assert len(api.requests) == 5 and api.requests[3]["tool_choice"] == "none"
    report = next(m["content"] for m in api.requests[-1]["messages"] if m.get("tool_call_id") == "p1")
    assert "budget" in report.split("]")[0] and "sub-agent cost cap $0.03" in report
    assert "partial: found 3 files" in report
    assert agent.budget.run_spent <= 0.5 and result.status == "done"


def test_subagent_errors_are_reported(api, settings, workdir):
    settings.subagents = True
    api.queue(tool_reply(("p1", "task", {"description": "sub job", "type": "boss", "prompt": "x"})), text_reply("ok"))
    _go(settings, workdir)
    assert "type must be one of general, explore, worker, reviewer" in api.requests[1]["messages"][-1]["content"]


def test_sub_model_setting(api, settings, workdir, monkeypatch):
    from tern import config
    monkeypatch.setitem(config.PRICES, ("cheap/model", ""), config.Price(0.01, 0.02, 0.001))
    settings.subagents = True
    settings.sub_model = "cheap/model"
    api.queue(tool_reply(("p1", "task", {"description": "sub job", "type": "explore", "prompt": "x"})),
              text_reply("report"), text_reply("ok"))
    _go(settings, workdir)
    assert api.requests[0]["model"] == settings.model
    assert api.requests[1]["model"] == "cheap/model" and "provider" not in api.requests[1]


def test_review_gate_runs_a_verifier_and_passes_its_report_back(api, settings, workdir):
    settings.review_gate = True
    settings.finish_gate = True
    settings.max_cost = 0.5
    api.queue(
        text_reply("Done: wrote out.txt."),                       # parent claims done
        tool_reply(("v1", "bash", {"command": "ls"})),           # verifier checks
        text_reply("1. out.txt does not exist (ls shows nothing)."),  # verifier report
        tool_reply(("p1", "write_file", {"path": "out.txt", "content": "x"})),  # parent fixes
        text_reply("Fixed: out.txt now exists."),               # parent final
    )
    agent, result = _go(settings, workdir, task="Create out.txt.")
    assert result.status == "done" and result.final_text == "Fixed: out.txt now exists."
    verifier = api.requests[1]
    assert [t["function"]["name"] for t in verifier["tools"]] == ["read_file", "grep", "find_files", "bash"]
    job = verifier["messages"][1]["content"]
    assert "Create out.txt." in job and "Done: wrote out.txt." in job
    note = api.requests[3]["messages"][-1]["content"]
    assert note.startswith("Before you finish: an independent reviewer")
    assert "[verifier sub-agent finished: done, 2 steps" in note and "out.txt does not exist" in note
    assert agent.subagent_runs == 1 and (workdir / "out.txt").exists()
    # the verifier's cost cap is min($0.05, 10% of the run cap)
    from tern.subagent import REVIEW_MAX_COST
    assert REVIEW_MAX_COST == 0.08


def test_review_gate_falls_back_to_self_check_when_reviewer_fails(api, settings, workdir):
    from tern.nudges import FINISH_GATE
    settings.finish_gate = True

    async def broken(agent, claim):
        return None

    async def go():
        from tern.session import build_agent
        agent = await build_agent(settings, cwd=str(workdir))
        agent.reviewer = broken
        try:
            return await agent.run("task")
        finally:
            await agent.client.aclose()

    api.queue(text_reply("done"), text_reply("really done"))
    run(go())
    assert api.requests[1]["messages"][-1]["content"] == FINISH_GATE


def test_prompt_rules_and_rlm_hint_follow_settings(api, settings, workdir):
    settings.subagents = True
    settings.rlm = True
    api.queue(tool_reply(("c1", "bash", {"command": "seq 1 20000"})), text_reply("ok"))
    _go(settings, workdir)
    system = api.requests[0]["messages"][0]["content"]
    assert "# Sub-agents" in system and "# Large files and outputs" in system
    trimmed = api.requests[1]["messages"][-1]["content"]
    assert "characters omitted" in trimmed and "call rlm_query with path=" in trimmed


def test_no_rules_or_hint_when_off(api, settings, workdir):
    api.queue(tool_reply(("c1", "bash", {"command": "seq 1 20000"})), text_reply("ok"))
    _go(settings, workdir)
    assert "# Sub-agents" not in api.requests[0]["messages"][0]["content"]
    assert "rlm_query" not in api.requests[1]["messages"][-1]["content"]


def test_subagent_cut_off_by_its_limit_still_reports(api, settings, workdir):
    settings.review_gate = True
    settings.finish_gate = True
    settings.max_cost = 0.5
    from tern import subagent
    api.queue(
        text_reply("Done."),
        *[tool_reply((f"v{i}", "find_files", {"pattern": "*"})) for i in range(3)],  # verifier, 3 steps
        text_reply("1. Could not confirm the output format (ran out of steps)."),  # forced report
        text_reply("Checked; final."),
    )
    old = subagent.REVIEW_STEPS
    subagent.REVIEW_STEPS = 3
    try:
        agent, result = _go(settings, workdir, task="Do the thing.")
    finally:
        subagent.REVIEW_STEPS = old
    report_req = api.requests[4]
    assert report_req["tool_choice"] == "none"
    assert "reached your step, time or cost limit" in report_req["messages"][-1]["content"]
    note = api.requests[5]["messages"][-1]["content"]
    assert "max_turns" in note and "Could not confirm the output format" in note
    assert agent.review_outcome.startswith("[verifier sub-agent finished: max_turns, 3 steps")



def test_default_task_is_a_fresh_copy_of_the_parent_and_auto_approves(api, settings, workdir):
    """Step 8: same system prompt, same tools minus `task`, empty history, auto-approve, final text back."""
    settings.subagents = True
    asked: list[str] = []

    async def deny_writes(tool, args):  # the human approves the task call, but denies everything else
        asked.append(tool.name)
        return tool.name == "task"

    api.queue(
        tool_reply(("p1", "task", {"description": "write a file", "prompt": "Create out.txt with hi."})),
        tool_reply(("s1", "write_file", {"path": "out.txt", "content": "hi"})),  # sub-agent
        text_reply("Created out.txt containing hi."),                           # sub-agent final text
        text_reply("ok"),
    )

    async def go():
        from tern.session import build_agent
        agent = await build_agent(settings, cwd=str(workdir), approver=deny_writes)
        try:
            return agent, await agent.run("delegate it")
        finally:
            await agent.client.aclose()

    agent, _ = run(go())
    parent_req, child_req = api.requests[0], api.requests[1]
    parent_tools = [t["function"]["name"] for t in parent_req["tools"]]
    child_tools = [t["function"]["name"] for t in child_req["tools"]]
    assert child_tools == [n for n in parent_tools if n != "task"]  # everything except itself
    assert child_req["messages"][0] == parent_req["messages"][0]     # the same system prompt
    assert child_req["messages"][1:] == [{"role": "user", "content": "Create out.txt with hi."}]  # fresh
    assert (workdir / "out.txt").read_text() == "hi"                 # auto-approved inside
    assert asked == ["task"]                                         # only the spawn was asked about
    assert api.requests[3]["messages"][-1]["content"] == "Created out.txt containing hi."
    task_tool = next(t for t in agent.tools if t.name == "task")
    assert not task_tool.read_only
    assert task_tool.parameters["required"] == ["description", "prompt"]


def test_task_requires_a_description(api, settings, workdir):
    settings.subagents = True
    api.queue(tool_reply(("p1", "task", {"prompt": "x"})), text_reply("ok"))
    _go(settings, workdir)
    assert "description is empty" in api.requests[1]["messages"][-1]["content"]


def test_review_gate_keeps_the_parent_approval_rules(api, settings, workdir):
    """Nobody approved the reviewer, so without --yes its bash calls are declined."""
    settings.review_gate = True
    settings.finish_gate = True
    settings.max_cost = 0.5

    async def read_only_human(tool, args):
        return False  # declines every non-read-only call

    api.queue(text_reply("Done."),
              tool_reply(("v1", "bash", {"command": "touch reviewer_was_here"})),  # reviewer tries bash
              text_reply("1. Could not run checks."),
              text_reply("Final."))

    async def go():
        from tern.session import build_agent
        agent = await build_agent(settings, cwd=str(workdir), approver=read_only_human)
        try:
            return await agent.run("task")
        finally:
            await agent.client.aclose()

    run(go())
    assert not (workdir / "reviewer_was_here").exists()
    assert "Not approved" in api.requests[2]["messages"][-1]["content"]
