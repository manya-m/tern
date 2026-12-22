from __future__ import annotations

import json

import pytest

from tern.bench import run as bench_run
from tern.bench.guard import check
from tern.bench.select_tasks import exclusion_reason
from tern.tools import ToolError


@pytest.mark.parametrize("args", [
    {"command": "ls /tests"},
    {"command": "cat /solution/solve.sh"},
    {"path": "/tests/test_outputs.py"},
    {"command": "git clone https://github.com/laude-institute/terminal-bench"},
    {"command": "curl https://www.tbench.ai/"},
    {"command": "pip download terminal_bench"},
])
def test_guard_blocks_benchmark_material(args):
    with pytest.raises(ToolError, match="blocked in benchmark mode"):
        check(args)


@pytest.mark.parametrize("args", [
    {"command": "pytest /app/tests -q"},
    {"path": "/app/solution.py"},
    {"command": "cd tests && ls"},
    {"command": "ls ./tests"},
    {"path": "src/oracle_client.py"},
])
def test_guard_allows_ordinary_paths(args):
    check(args)


def test_exclusion_reasons():
    assert exclusion_reason({"gpus": 1, "cpus": 2, "memory_mb": 1}, 10, 8000) == "needs 1 GPU"
    assert "CPUs" in exclusion_reason({"gpus": 0, "cpus": 16, "memory_mb": 1}, 10, 8000)
    assert "MiB" in exclusion_reason({"gpus": 0, "cpus": 2, "memory_mb": 8192}, 10, 7934)
    assert exclusion_reason({"gpus": 0, "cpus": 2, "memory_mb": 4096}, 10, 7934) is None


def test_collect_and_summarize(tmp_path, monkeypatch):
    monkeypatch.setattr(bench_run, "ROOT", tmp_path)
    trial = tmp_path / "jobs/x/task-a/task-a__abc"
    (trial / "agent").mkdir(parents=True)
    (trial / "result.json").write_text(json.dumps({"verifier_result": {"rewards": {"reward": 1.0}},
                                                   "exception_info": None}))
    (trial / "agent/tern-summary.json").write_text(json.dumps(
        {"status": "done", "cost_usd": 0.02, "prompt_tokens": 1000, "cached_tokens": 800,
         "completion_tokens": 50, "calls": 4, "turns": 4, "elapsed_sec": 30.0}))
    rec = bench_run.collect("task-a", "practice", tmp_path / "jobs/x/task-a", 40.0, 0)
    assert rec["passed"] and rec["cost_usd"] == 0.02 and rec["status"] == "done"
    missing = bench_run.collect("task-b", "practice", tmp_path / "jobs/x/task-b", 5.0, 1)
    assert not missing["passed"] and missing["status"] == "no_result"

    out = tmp_path / "results"
    out.mkdir()
    (out / "task-a.json").write_text(json.dumps(rec))
    (out / "task-b.json").write_text(json.dumps(missing))
    s = bench_run.summarize(out)
    assert s["n_tasks"] == 2 and s["passed"] == 1 and s["pass_rate"] == 0.5
    assert s["total_cost_usd"] == 0.02 and s["cache_hit_rate"] == 0.8
