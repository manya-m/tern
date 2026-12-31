"""End-to-end check of the Harbor adapter in a real Docker container, with the
fake API standing in for the model. Opt-in: TERN_DOCKER_TESTS=1 pytest."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from .fake_api import text_reply, tool_reply

pytestmark = pytest.mark.skipif(os.environ.get("TERN_DOCKER_TESTS") != "1",
                                reason="set TERN_DOCKER_TESTS=1 to run Docker tests")

TASK = Path(__file__).parent / "bench_fixture" / "hello"


def test_adapter_runs_tools_in_container(api, tmp_path, monkeypatch):
    api.queue(
        tool_reply(("c1", "bash", {"command": "pwd; uname -s; ls /tests"})),
        tool_reply(("c2", "bash", {"command": "echo before; sleep 30", "timeout": 2})),
        tool_reply(("c3", "bash", {"command": "cd /tmp && export X=7"})),
        tool_reply(("c4", "bash", {"command": "pwd; echo $X"})),
        tool_reply(("c5", "write_file", {"path": "/app/answer.txt", "content": "42"})),
        text_reply("Done."),  # the finish gate asks for one check
        text_reply("Wrote 42 to /app/answer.txt."),
    )
    env = {**os.environ, "TERN_BASE_URL": api.url, "OPENROUTER_API_KEY": "test-key"}
    harbor = str(Path(sys.executable).parent / "harbor")
    proc = subprocess.run(
        [harbor, "run", "-p", str(TASK), "--agent", "tern.bench.harbor_agent:TernAgent",
         # this test checks the container plumbing with a scripted model, so no reviewer sub-agent
         "--ak", "review=false",
         "-o", str(tmp_path), "--job-name", "hello", "-n", "1", "-y", "-q"],
        env=env, capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    trial = next((tmp_path / "hello").glob("*/result.json")).parent
    result = json.loads((trial / "result.json").read_text())
    assert result["verifier_result"]["rewards"]["reward"] == 1

    tools = [m["content"] for m in json.loads((trial / "agent/transcript.json").read_text())
             if m["role"] == "tool"]
    assert tools[0].startswith("Error: blocked in benchmark mode")  # `ls /tests` never ran
    assert "before" in tools[1] and "timed out after 2s" in tools[1]
    assert tools[3].splitlines() == ["/tmp", "7"]  # cwd and env persisted between exec calls
    summary = json.loads((trial / "agent/tern-summary.json").read_text())
    assert summary["status"] == "done" and summary["calls"] == 7 and summary["finish_gate"]
    assert result["agent_result"]["cost_usd"] == pytest.approx(0.0007)
    # the system prompt describes the container, not the host
    system = json.loads((trial / "agent/transcript.json").read_text())[0]["content"]
    assert "working directory: /app" in system and "Benchmark mode" in system


TS_CLI = Path(os.environ.get("TERN_TS_DIR", Path.home() / "tern-ts")) / "dist" / "cli.js"


@pytest.mark.skipif(not TS_CLI.exists(), reason="tern-ts is not built")
def test_ts_adapter_runs_tern_ts_through_the_exec_bridge(api, tmp_path):
    """The same check for tern-ts: Harbor loads the Python adapter, which runs tern-ts and executes
    its commands in the container."""
    api.queue(
        tool_reply(("c1", "bash", {"command": "pwd; uname -s; ls /tests", "description": "Look around"})),
        tool_reply(("c2", "bash", {"command": "echo before; sleep 30", "timeout": 2})),
        tool_reply(("c3", "bash", {"command": "cd /tmp && export X=7"})),
        tool_reply(("c4", "bash", {"command": "pwd; echo $X"})),
        tool_reply(("c5", "write_file", {"path": "/app/answer.txt", "content": "42"})),
        text_reply("Done."),
        text_reply("Wrote 42 to /app/answer.txt."),
    )
    env = {**os.environ, "TERN_BASE_URL": api.url, "OPENROUTER_API_KEY": "test-key"}
    harbor = str(Path(sys.executable).parent / "harbor")
    proc = subprocess.run(
        [harbor, "run", "-p", str(TASK), "--agent", "tern.bench.harbor_ts_agent:TernTsAgent",
         "-o", str(tmp_path), "--job-name", "hello-ts", "-n", "1", "-y", "-q"],
        env=env, capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    trial = next((tmp_path / "hello-ts").glob("*/result.json")).parent
    result = json.loads((trial / "result.json").read_text())
    assert result["verifier_result"]["rewards"]["reward"] == 1

    transcript = json.loads((trial / "agent/transcript.json").read_text())
    tools = [m["content"] for m in transcript if m["role"] == "tool"]
    assert tools[0].startswith("Error: blocked in benchmark mode")  # `ls /tests` never ran
    assert "before" in tools[1] and "timed out after 2s" in tools[1]
    assert tools[3].splitlines() == ["/tmp", "7"]
    summary = json.loads((trial / "agent/tern-summary.json").read_text())
    assert summary["agent"] == "tern-ts" and summary["status"] == "done" and summary["calls"] == 7
    assert result["agent_result"]["cost_usd"] == pytest.approx(0.0007)
    assert "working directory: /app" in transcript[0]["content"] and "Benchmark mode" in transcript[0]["content"]
