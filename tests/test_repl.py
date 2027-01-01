from __future__ import annotations

import io
import subprocess
import sys

from rich.console import Console

from tern.budget import Usage
from tern.repl import Repl
from tern.session import build_agent, spend_log
from tern.sessions import Session, list_sessions, load_session
from tern.ui import RichEvents, diff_lines, footer, render_diff

from .conftest import run
from .fake_api import text_reply, tool_reply


def recording_console() -> Console:
    return Console(file=io.StringIO(), width=100, force_terminal=False, highlight=False)


def test_session_save_load_list(isolated_home):
    s = Session(cwd="/w")
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "fix   the\nbug please"}]
    s.save(msgs, Usage(10, 5, 2, 0.01, 1), "m/x")
    loaded = load_session(s.id)
    assert loaded.messages == msgs and loaded.title == "fix the bug please" and loaded.model == "m/x"
    assert loaded.usage["cost"] == 0.01
    assert [x.id for x in list_sessions()] == [s.id]


def test_diff_rendering_colours_lines():
    lines = diff_lines("a = 1\nb = 2\n", "a = 1\nb = 3\n", "f.py")
    assert "-b = 2" in lines and "+b = 3" in lines
    text = render_diff(lines)
    styles = {str(span.style) for span in text.spans}
    assert {"red", "green"} <= styles


def test_footer_shows_tokens_and_cost():
    t = footer(Usage(1000, 900, 50, 0.0123, 3), Usage(100, 90, 5, 0.001, 1)).plain
    assert "$0.0123" in t and "90% cached" in t and "this turn $0.0010" in t


async def _repl(settings, workdir):
    console = recording_console()
    agent = await build_agent(settings, cwd=str(workdir), events=RichEvents(console))
    return Repl(agent, console), console


def test_repl_turn_shows_diff_and_footer_and_saves_session(api, settings, workdir):
    (workdir / "f.py").write_text("x = 1\n")
    api.queue(tool_reply(("c1", "edit_file", {"path": "f.py", "old_string": "x = 1", "new_string": "x = 2"})),
              text_reply("Changed **x** to 2."))

    async def go():
        repl, console = await _repl(settings, workdir)
        try:
            await repl.send("set x to 2")
            await repl.handle_command("/cost")
            return repl, console.file.getvalue()
        finally:
            await repl.agent.client.aclose()

    repl, out = run(go())
    assert (workdir / "f.py").read_text() == "x = 2\n"
    assert "● Edit f.py" in out and "-x = 1" in out and "+x = 2" in out
    assert "Changed x to 2." in out  # markdown rendered (bold markers gone)
    assert "this turn $0.0002" in out and "session: 2 calls" in out
    saved = load_session(repl.session.id)
    assert saved.title == "set x to 2" and saved.messages[-1]["content"] == "Changed **x** to 2."


def test_repl_model_clear_resume(api, settings, workdir):
    api.queue(text_reply("first answer"), text_reply("second answer"))

    async def go():
        repl, console = await _repl(settings, workdir)
        try:
            await repl.send("first question")
            first_id = repl.session.id
            await repl.handle_command("/model other/model")
            assert repl.agent.settings.model == "other/model"
            await repl.handle_command("/clear")
            assert len(repl.agent.messages) == 1 and repl.session.id != first_id
            await repl.handle_command("/resume")
            await repl.handle_command(f"/resume {first_id}")
            assert [m["content"] for m in repl.agent.messages[1:]] == ["first question", "first answer"]
            await repl.send("follow-up")
            await repl.handle_command("/help")
            await repl.handle_command("/bogus")
            return console.file.getvalue()
        finally:
            await repl.agent.client.aclose()

    out = run(go())
    assert api.requests[1]["model"] == "other/model"
    assert [m["content"] for m in api.requests[1]["messages"][1:]] == ["first question", "first answer", "follow-up"]
    assert "first question" in out and "resumed" in out and "/resume [id]" in out and "unknown command" in out


def test_close_open_tool_calls_repairs_history(api, settings, workdir):
    async def go():
        agent = await build_agent(settings, cwd=str(workdir))
        await agent.client.aclose()
        agent.messages.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "bash", "arguments": "{}"}},
            {"id": "b", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]})
        agent.messages.append({"role": "tool", "tool_call_id": "a", "content": "done"})
        agent.close_open_tool_calls("interrupted by the user")
        return agent.messages

    msgs = run(go())
    assert msgs[-1] == {"role": "tool", "tool_call_id": "b", "content": "Error: interrupted by the user"}


def test_interactive_cli_end_to_end(api, workdir, isolated_home):
    """Drive the real `tern` entry point through stdin."""
    api.queue(text_reply("Hello from **tern**."))
    env = {"TERN_HOME": str(isolated_home), "OPENROUTER_API_KEY": "test-key", "TERN_BASE_URL": api.url,
           "PATH": "/usr/bin:/bin", "HOME": str(isolated_home)}
    proc = subprocess.run([sys.executable, "-m", "tern.cli", "--cwd", str(workdir)],
                          input="/help\nhi there\n/cost\n/exit\n", capture_output=True, text=True,
                          env=env, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "/model [name]" in proc.stdout and "Hello from tern." in proc.stdout
    assert "session: 1 calls" in proc.stdout
    assert spend_log().total() > 0


def test_plan_mode_blocks_edits_and_marks_messages(api, settings, workdir):
    (workdir / "f.py").write_text("x = 1\n")
    api.queue(tool_reply(("c1", "edit_file", {"path": "f.py", "old_string": "x = 1", "new_string": "x = 2"})),
              text_reply("Plan: 1. change x."), text_reply("ok"))

    async def go():
        repl, console = await _repl(settings, workdir)
        try:
            await repl.handle_command("/plan make x 2")
            assert repl.agent.plan_mode
            await repl.handle_command("/plan")
            assert not repl.agent.plan_mode
            await repl.send("go ahead")
        finally:
            await repl.agent.client.aclose()
        return console.file.getvalue()

    out = run(go())
    assert (workdir / "f.py").read_text() == "x = 1\n"
    first = api.requests[0]["messages"][-1]["content"]
    assert first.startswith("[Plan mode is on") and first.endswith("make x 2")
    assert "plan mode is on, so file edits are blocked" in api.requests[1]["messages"][-1]["content"]
    assert api.requests[2]["messages"][-1]["content"] == "go ahead"
    assert "plan mode on" in out and "plan mode off" in out


def test_undo_restores_files_and_conversation(api, settings, workdir):
    (workdir / "f.py").write_text("x = 1\n")
    api.queue(text_reply("hello"),
              tool_reply(("c1", "edit_file", {"path": "f.py", "old_string": "x = 1", "new_string": "x = 2"}),
                         ("c2", "write_file", {"path": "new.txt", "content": "made"})),
              tool_reply(("c3", "bash", {"command": "true"})),
              text_reply("done"))

    async def go():
        repl, console = await _repl(settings, workdir)
        repl.agent.undo_enabled = True
        try:
            await repl.send("hi")
            n = len(repl.agent.messages)
            await repl.send("change things")
            assert (workdir / "f.py").read_text() == "x = 2\n" and (workdir / "new.txt").exists()
            await repl.handle_command("/undo")
            assert len(repl.agent.messages) == n
            await repl.handle_command("/undo")
            await repl.handle_command("/undo")
        finally:
            await repl.agent.client.aclose()
        return console.file.getvalue()

    out = run(go())
    assert (workdir / "f.py").read_text() == "x = 1\n" and not (workdir / "new.txt").exists()
    assert "restored" in out and "f.py" in out and "new.txt" in out
    assert "ran shell commands; their effects were not undone" in out
    assert "nothing to undo" in out


def test_compact_command(api, settings, workdir, monkeypatch):
    from tern import context
    monkeypatch.setattr(context, "KEEP_RECENT_CHARS_MANUAL", 10)
    api.queue(text_reply("one"), text_reply("two"), text_reply("SUMMARY: we said hi twice"))

    async def go():
        repl, console = await _repl(settings, workdir)
        try:
            await repl.handle_command("/compact")
            await repl.send("first")
            await repl.send("second")
            await repl.handle_command("/compact")
        finally:
            await repl.agent.client.aclose()
        return repl, console.file.getvalue()

    repl, out = run(go())
    assert "nothing to compact yet" in out and "compacted 5 →" in out
    assert api.requests[-1]["tool_choice"] == "none"
    assert any("we said hi twice" in str(m.get("content")) for m in repl.agent.messages)
