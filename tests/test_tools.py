from __future__ import annotations

import time
from pathlib import Path

import pytest

from tern.tools import ToolError, default_tools
from tern.tools.shell import kill_background

from .conftest import run

TOOLS = {t.name: t for t in default_tools()}


def call(name: str, ctx, **args) -> str:
    return run(TOOLS[name].run(args, ctx))


def test_tool_schemas_are_stable_and_read_only_flags():
    names = [t.name for t in default_tools()]
    assert names == ["read_file", "write_file", "edit_file", "grep", "find_files", "bash", "terminal", "todo_write"]
    assert {t.name for t in default_tools() if t.read_only} == {"read_file", "grep", "find_files", "todo_write"}
    assert default_tools()[0].schema() == default_tools()[0].schema()


def test_read_file_numbers_lines_and_pages(ctx, workdir: Path):
    (workdir / "f.txt").write_text("".join(f"line {i}\n" for i in range(1, 11)))
    out = call("read_file", ctx, path="f.txt", offset=3, limit=2)
    assert out.splitlines()[:2] == ["     3\tline 3", "     4\tline 4"]
    assert "showing lines 3-4 of 10" in out


def test_read_file_errors(ctx, workdir: Path):
    (workdir / "bin").write_bytes(b"\x00\x01\x02")
    with pytest.raises(ToolError, match="does not exist"):
        call("read_file", ctx, path="nope.txt")
    with pytest.raises(ToolError, match="binary"):
        call("read_file", ctx, path="bin")
    with pytest.raises(ToolError, match="directory"):
        call("read_file", ctx, path=".")


def test_write_file_creates_dirs_and_handles_large_and_odd_content(ctx, workdir: Path):
    content = "quote ' \" $HOME `x` \\ ünïcødé\n" * 8000  # ~280 KB: several write chunks
    call("write_file", ctx, path="deep/er/f.txt", content=content)
    assert (workdir / "deep/er/f.txt").read_text() == content


def test_edit_file_requires_exact_unique_match(ctx, workdir: Path):
    f = workdir / "a.py"
    f.write_text("x = 1\ny = 1\nx = 1\n")
    with pytest.raises(ToolError, match="occurs 2 times"):
        call("edit_file", ctx, path="a.py", old_string="x = 1", new_string="x = 2")
    with pytest.raises(ToolError, match="not found"):
        call("edit_file", ctx, path="a.py", old_string="z = 1", new_string="z = 2")
    out = call("edit_file", ctx, path="a.py", old_string="y = 1", new_string="y = 2")
    assert "line 2" in out
    assert f.read_text() == "x = 1\ny = 2\nx = 1\n"


def test_grep_and_find(ctx, workdir: Path):
    (workdir / "src").mkdir()
    (workdir / "src/a.py").write_text("def hello():\n    return 1\n")
    (workdir / "src/b.txt").write_text("hello world\n")
    (workdir / "node_modules").mkdir()
    (workdir / "node_modules/x.py").write_text("hello\n")
    out = call("grep", ctx, pattern="hel+o", glob="*.py")
    assert "src/a.py:1:def hello():" in out and "b.txt" not in out and "node_modules" not in out
    assert call("grep", ctx, pattern="nomatch_xyz") == "No matches."
    found = call("find_files", ctx, pattern="*.py")
    assert found.strip().endswith("src/a.py") and "node_modules" not in found
    assert call("find_files", ctx, pattern="src/*.txt").strip().endswith("src/b.txt")


def test_bash_keeps_cwd_and_env_between_calls(ctx, workdir: Path):
    call("bash", ctx, command="mkdir -p sub && cd sub && export TERN_T=42 && FOO_LOCAL=1")
    out = call("bash", ctx, command="pwd; echo $TERN_T")
    pwd, value = out.splitlines()
    assert pwd.endswith("/work/sub") and value == "42"
    assert ctx.cwd.endswith("/sub")
    # relative file paths now resolve against the new cwd
    call("write_file", ctx, path="here.txt", content="x")
    assert (workdir / "sub/here.txt").exists()


def test_bash_reports_exit_code_and_survives_exit(ctx):
    out = call("bash", ctx, command="cd /tmp; echo out; echo err >&2; exit 7")
    assert "out" in out and "err" in out and "[exit code 7]" in out
    assert ctx.cwd in ("/tmp", "/private/tmp")


def test_bash_timeout_kills_command(ctx):
    start = time.monotonic()
    out = call("bash", ctx, command="echo started; sleep 30", timeout=1)
    assert time.monotonic() - start < 10
    assert "started" in out and "timed out after 1s" in out


def test_bash_background_job(ctx, workdir: Path):
    out = call("bash", ctx, command="echo begin; sleep 0.3; echo end > done.txt", run_in_background=True)
    assert "Started background job 1" in out
    time.sleep(1.5)
    assert (workdir / "done.txt").read_text().strip() == "end"
    log = out.split("Output goes to ")[1].split(";")[0]
    assert Path(log).read_text().strip() == "begin"
    run(kill_background(ctx))
    assert ctx.background_pids == []
