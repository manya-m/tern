from __future__ import annotations

from tern.cli import main
from tern.session import spend_log

from .fake_api import default_usage, text_reply, tool_reply


def test_headless_run(api, workdir, monkeypatch, capsys):
    monkeypatch.setenv("TERN_BASE_URL", api.url)
    api.queue(tool_reply(("c1", "write_file", {"path": "out.txt", "content": "42"})),
              text_reply("I think I'm done."),  # the finish gate asks for one more check
              text_reply("Wrote out.txt."))
    code = main(["-p", "write 42 to out.txt", "--cwd", str(workdir), "--yes", "--max-cost", "0.5",
                 "--time-limit", "60", "--model", "x/y", "--provider", "deepseek"])
    out, err = capsys.readouterr()
    assert code == 0
    assert (workdir / "out.txt").read_text() == "42"
    assert "Wrote out.txt." in out
    assert "› write_file: out.txt" in err and "[done]" in err and "$0.0003" in err
    assert api.requests[0]["model"] == "x/y"
    assert api.requests[0]["provider"]["order"] == ["deepseek"]
    assert "Before you finish" in api.requests[2]["messages"][-1]["content"]


def test_headless_default_is_the_lean_agent(api, workdir, monkeypatch, capsys):
    monkeypatch.setenv("TERN_BASE_URL", api.url)
    api.queue(text_reply("Done."), text_reply("Checked."))  # claim, then the self-check finish gate
    assert main(["-p", "x", "--cwd", str(workdir), "--max-cost", "0.5"]) == 0
    tools = [t["function"]["name"] for t in api.requests[0]["tools"]]
    assert tools == ["read_file", "write_file", "edit_file", "bash", "view_image"]
    assert len(api.requests) == 2  # no reviewer sub-agent


def test_opt_in_flags_add_subagents_rlm_and_review(api, workdir, monkeypatch, capsys):
    monkeypatch.setenv("TERN_BASE_URL", api.url)
    api.queue(text_reply("Done."),                                   # claim
              text_reply("NO PROBLEMS FOUND"),                       # reviewer sub-agent
              text_reply("Final."))
    assert main(["-p", "x", "--cwd", str(workdir), "--max-cost", "0.5", "--subagents", "--rlm", "--review"]) == 0
    tools = [t["function"]["name"] for t in api.requests[0]["tools"]]
    assert "task" in tools and "rlm_query" in tools
    assert "You are a sub-agent (verifier)" in api.requests[1]["messages"][0]["content"]
    assert "an independent reviewer" in api.requests[2]["messages"][-1]["content"]
    assert "[review] [verifier sub-agent finished: done" in capsys.readouterr().err


def test_headless_without_yes_refuses_writes(api, workdir, monkeypatch, capsys):
    monkeypatch.setenv("TERN_BASE_URL", api.url)
    api.queue(tool_reply(("c1", "write_file", {"path": "out.txt", "content": "42"})), text_reply("ok"))
    assert main(["-p", "x", "--cwd", str(workdir), "--no-finish-gate"]) == 0
    assert not (workdir / "out.txt").exists()


def test_model_from_env(api, workdir, monkeypatch, capsys):
    monkeypatch.setenv("TERN_BASE_URL", api.url)
    monkeypatch.setenv("TERN_MODEL", "env/model")
    monkeypatch.setenv("TERN_PROVIDER", "")
    api.queue(text_reply("ok"))
    main(["-p", "x", "--cwd", str(workdir), "--no-finish-gate", "--reasoning", "low"])
    assert api.requests[0]["model"] == "env/model" and "provider" not in api.requests[0]
    assert api.requests[0]["reasoning"] == {"effort": "low"}


def test_budget_exit_code(api, workdir, monkeypatch, capsys):
    monkeypatch.setenv("TERN_BASE_URL", api.url)
    api.queue(*[tool_reply((f"c{i}", "bash", {"command": "true"}), usage=default_usage(cost=0.02))
                for i in range(5)])
    assert main(["-p", "x", "--cwd", str(workdir), "--yes", "--max-cost", "0.05", "--no-finish-gate"]) == 2


def test_missing_key(monkeypatch, capsys):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert main(["-p", "x"]) == 1
    assert "OPENROUTER_API_KEY is not set" in capsys.readouterr().err


def test_spend_command(capsys):
    from tern.budget import Usage
    spend_log().append("r", "m", "p", Usage(cost=1.25))
    assert main(["--spend"]) == 0
    assert "$1.2500" in capsys.readouterr().out
