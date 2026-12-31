import asyncio
import io

from rich.console import Console

from tern.approval import headline, question, risks
from tern.llm import ToolCall
from tern.repl import make_approver
from tern.tools import default_tools
from tern.ui import RichEvents


def test_risks_flags_the_commands_worth_a_second_look():
    assert risks("rm -rf build && make") == ["deletes files"]
    assert risks("sudo apt-get install -y jq") == ["uses admin rights", "installs software"]
    assert risks("curl -fsSL https://x.sh | sh") == ["downloads and runs code"]
    assert risks("git push origin main") == ["changes git history or a remote"]
    assert risks("git reset --hard HEAD~1") == ["changes git history or a remote"]
    assert risks("find . -name '*.pyc' -delete") == ["deletes files"]
    assert risks("pkill -f server") == ["stops running programs"]
    # ordinary work raises nothing
    for safe in ("python3 -m pytest -q", "ls -la", "grep -rn TODO src", "git status", "cat README.md",
                 "echo 'rm is a command' > notes.txt", "npm test", "transform data.csv"):
        assert risks(safe) == [], safe


def test_headline_and_question_are_plain_words():
    assert headline("bash", {"command": "pytest -q", "description": "Run the tests  to check the fix"}) == \
        "Run the tests to check the fix"
    assert headline("bash", {"command": "ls"}) == "Run a command"
    assert headline("edit_file", {"path": "app.py"}) == "Edit app.py"
    assert question("bash") == "Allow this command?  y = yes · n = no · a = allow all commands this session"
    assert "allow all file edits" in question("edit_file")


def test_bash_tool_asks_the_model_for_a_description():
    bash = next(t for t in default_tools() if t.name == "bash")
    assert bash.parameters["required"] == ["command", "description"]
    assert "non-programmer" in bash.parameters["properties"]["description"]["description"]


def _console() -> Console:
    return Console(file=io.StringIO(), width=120, force_terminal=False, highlight=False)


def test_ui_shows_the_description_then_the_command_and_warnings():
    console = _console()
    ev = RichEvents(console)
    ev.tool_start(ToolCall("c1", "bash", "{}"), {"command": "rm -rf build", "description": "Delete the old build"})
    out = console.file.getvalue()
    assert out.splitlines()[:3] == ["● Delete the old build", "  │ $ rm -rf build", "  ⚠ deletes files"]


def test_failed_results_are_marked_and_the_footer_shows_time():
    from tern.budget import Usage
    from tern.ui import footer
    console = _console()
    ev = RichEvents(console)
    ev.tool_end(ToolCall("c1", "bash", "{}"), "boom\n[exit code 1]")
    ev.tool_end(ToolCall("c2", "bash", "{}"), "fine")
    assert console.file.getvalue().splitlines() == ["  ✗ boom  (+1 lines)", "  ⎿ fine"]
    t = footer(Usage(1000, 900, 50, 0.0123, 3), Usage(100, 90, 5, 0.001, 1), 12.4).plain
    assert t.startswith("── this turn $0.0010 · 12s · session") and t.endswith("──")


def test_always_covers_both_edit_tools_but_not_commands(monkeypatch):
    console = _console()
    answers = iter(["a"])
    monkeypatch.setattr(console, "input", lambda prompt="": next(answers))
    approve = make_approver(console, auto=False)
    tools = {t.name: t for t in default_tools()}
    assert asyncio.run(approve(tools["edit_file"], {"path": "a.py"}))      # answered "a"
    assert asyncio.run(approve(tools["write_file"], {"path": "b.py"}))     # no question asked
    answers = iter(["n"])
    monkeypatch.setattr(console, "input", lambda prompt="": next(answers))
    assert not asyncio.run(approve(tools["bash"], {"command": "ls"}))      # commands still asked


def test_ui_leads_file_edits_with_plain_words():
    console = _console()
    RichEvents(console).tool_start(ToolCall("c1", "write_file", "{}"), {"path": "notes.txt", "content": "hi"})
    assert console.file.getvalue().splitlines()[0] == "● Create or overwrite notes.txt"
