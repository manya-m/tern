from __future__ import annotations

import shutil
import time

import pytest

from tern.nudges import FINISH_GATE, LoopDetector, failed
from tern.tools import ToolError, default_tools
from tern.tools.terminal import close_all

from .conftest import run
from .fake_api import default_usage, text_reply, tool_reply
from .test_agent import _run_task

TOOLS = {t.name: t for t in default_tools()}


def call(name, ctx, **args):
    return run(TOOLS[name].run(args, ctx))


# --- terminal (tmux) ---------------------------------------------------------

needs_tmux = pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux not installed")


@needs_tmux
def test_terminal_drives_an_interactive_program(ctx):
    try:
        out = call("terminal", ctx, action="start", command="python3 -q", wait=1.5)
        assert ">>>" in out
        call("terminal", ctx, action="send", text="x = 6 * 7", wait=0.5)
        out = call("terminal", ctx, action="send", text="print(x)", wait=0.8)
        assert "42" in out
        # an interactive prompt that bash (stdin closed) could not answer
        call("terminal", ctx, action="send", key="C-d", wait=0.5)
        call("terminal", ctx, action="send", text="read -p 'name? ' n && echo hello-$n", wait=0.5)
        out = call("terminal", ctx, action="send", text="tern", wait=0.8)
        assert "hello-tern" in out
        assert "Closed" in call("terminal", ctx, action="close")
    finally:
        run(close_all(ctx))


@needs_tmux
def test_terminal_keeps_shell_state_and_rejects_bad_input(ctx, workdir):
    try:
        call("bash", ctx, command="export TERN_T=99")
        out = call("terminal", ctx, action="start", command="echo $TERN_T; pwd", session="s1")
        assert "99" in out and workdir.name in out
        with pytest.raises(ToolError, match="no terminal session"):
            call("terminal", ctx, action="read", session="nope")
        with pytest.raises(ToolError, match="session names"):
            call("terminal", ctx, action="read", session="bad;touch injected1")
        with pytest.raises(ToolError, match="key must be"):
            call("terminal", ctx, action="send", key="C-c;touch injected2", session="s1")
        assert not (workdir / "injected1").exists() and not (workdir / "injected2").exists()
    finally:
        run(close_all(ctx))


# --- todo ----------------------------------------------------------------------

def test_todo_list_replaces_and_renders(ctx):
    out = call("todo_write", ctx, todos=[{"content": "write parser", "status": "done"},
                                          {"content": "add tests", "status": "in_progress"},
                                          {"content": "update docs", "status": "pending"}])
    assert out.splitlines()[:3] == ["[x] write parser", "[~] add tests", "[ ] update docs"]
    assert "(2 of 3 not done)" in out and len(ctx.todos) == 3
    with pytest.raises(ToolError):
        call("todo_write", ctx, todos=[{"content": "", "status": "done"}])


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
