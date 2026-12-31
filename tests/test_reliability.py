from __future__ import annotations

import time


from tern.nudges import FINISH_GATE, LoopDetector, failed
from tern.tools import ToolError, default_tools

from .conftest import run
from .fake_api import default_usage, text_reply, tool_reply
from .test_agent import _run_task

TOOLS = {t.name: t for t in default_tools()}


def call(name, ctx, **args):
    return run(TOOLS[name].run(args, ctx))


# --- loop detection ---------------------------------------------------------------

def test_failure_classification():
    assert failed("Error: boom")
    assert failed("make: *** [all] Error 2\n[exit code 2]")
    assert failed("partial\n[timed out after 5s and was killed.]")
    assert not failed("all good")


def test_loop_detector_fires_once_on_third_identical_failure():
    d = LoopDetector()
    args = '{"command": "make"}'
    assert d.record("bash", args, "[exit code 2]") is None
    assert d.record("bash", args, "ok") is None  # successes don't count
    assert d.record("bash", '{"command": "make all"}', "[exit code 2]") is None  # different call
    assert d.record("bash", args, "[exit code 2]") is None
    note = d.record("bash", args, "[exit code 2]")
    assert note and "same failing bash call 3 times" in note
    assert d.record("bash", args, "[exit code 2]") is None  # only once


def test_agent_warns_after_repeated_failing_action(api, settings, workdir):
    api.queue(*[tool_reply((f"c{i}", "bash", {"command": "false"})) for i in range(3)], text_reply("ok"))
    _run_task(settings, workdir)
    last = api.requests[3]["messages"][-1]
    assert last["role"] == "user" and "same failing bash call 3 times" in last["content"]
    earlier = [m for m in api.requests[2]["messages"][2:] if m["role"] == "user"]
    assert not earlier  # no warning before the third failure


# --- wrap-up note at 80% ----------------------------------------------------------

def test_wrap_up_note_at_80_percent_of_cost_cap(api, settings, workdir):
    settings.max_cost = 0.1
    settings.max_output_tokens = 100  # keep the pre-call estimate small
    api.queue(*[tool_reply((f"c{i}", "bash", {"command": "true"}), usage=default_usage(cost=0.03))
                for i in range(3)], text_reply("ok"))
    _run_task(settings, workdir)
    notes = {m["content"] for r in api.requests for m in r["messages"] if m["role"] == "user"}
    wrap = [n for n in notes if "cost budget" in n]
    assert len(wrap) == 1 and "$0.09" in wrap[0]  # fired after the 3rd call (90% ≥ 80%)
    assert api.requests[2]["messages"][-1]["role"] == "tool"  # not after the 2nd (60%)


def test_wrap_up_note_at_80_percent_of_time_limit(api, settings, workdir):
    settings.time_limit = 2.0
    api.queue(tool_reply(("c1", "bash", {"command": "sleep 1.7"})), text_reply("ok"))
    start = time.monotonic()
    _run_task(settings, workdir)
    assert time.monotonic() - start < 5
    assert "time limit" in api.requests[1]["messages"][-1]["content"]


# --- finish gate ----------------------------------------------------------------------

def test_finish_gate_asks_for_one_check(api, settings, workdir):
    settings.finish_gate = True
    api.queue(text_reply("Done!"), tool_reply(("c1", "bash", {"command": "ls"})), text_reply("Verified."))
    agent, result = _run_task(settings, workdir)
    assert result.final_text == "Verified." and result.turns == 3 and agent.gate_fired
    assert api.requests[1]["messages"][-1] == {"role": "user", "content": FINISH_GATE}
    # only once: the second "done" ends the run
    assert sum(m.get("content") == FINISH_GATE for m in api.requests[2]["messages"]) == 1


def test_finish_gate_off_by_default(api, settings, workdir):
    api.queue(text_reply("Done!"))
    agent, result = _run_task(settings, workdir)
    assert result.turns == 1 and not agent.gate_fired
