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


def test_report_tables_and_chart_come_from_result_files(tmp_path, monkeypatch):
    import json
    from tern.bench import report
    run_dir = tmp_path / "final-x"
    run_dir.mkdir()
    for task, ok, cost in [("a", True, 0.1), ("b", False, 0.3)]:
        (run_dir / f"{task}.json").write_text(json.dumps(
            {"task": task, "passed": ok, "cost_usd": cost, "prompt_tokens": 100, "cached_tokens": 90,
             "wall_sec": 1800}))
    (run_dir / "summary.json").write_text("{}")
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    table = report.results_table(["final-x"])
    assert "| final-x | 2 | 1 | 50.0% | $0.40 | $0.200 | 90% | 1.0 h |" in table
    assert "| a | ✅ $0.100 |" in report.per_task_table(["final-x"])
    report.svg_chart([("final-x", 0.2, 0.5)], tmp_path / "c.svg")
    assert "<circle" in (tmp_path / "c.svg").read_text()


def test_benchmark_defaults_are_the_lean_agent():
    """v0's lean setup scored best on the final test (6/30 vs 3/30), so the extras are opt-in."""
    import inspect
    from tern.bench.harbor_agent import TernAgent
    sig = inspect.signature(TernAgent.__init__)
    assert sig.parameters["subagents"].default is False
    assert sig.parameters["rlm"].default is False
    assert sig.parameters["review"].default is False


def test_selfimprove_patch_drops_caches_and_applies(tmp_path):
    import subprocess
    from tern.bench.selfimprove import make_patch
    work = tmp_path / "w"
    for top in ("original", "src"):
        (work / top / "tern").mkdir(parents=True)
        (work / top / "tern" / "a.py").write_text("x = 1\n")
        (work / top / "tern" / "gone.py").write_text("old\n")
    (work / "src" / "tern" / "a.py").write_text("x = 2\n")              # changed
    (work / "src" / "tern" / "gone.py").unlink()                         # deleted
    (work / "src" / "tern" / "new.py").write_text("y = 3\n")             # added
    (work / "src" / "tern" / "__pycache__").mkdir()
    (work / "src" / "tern" / "__pycache__" / "a.cpython-312.pyc").write_bytes(b"\0junk")
    (work / "src" / ".pytest_cache").mkdir()
    (work / "src" / ".pytest_cache" / "README.md").write_text("cache\n")
    patch = make_patch(work)
    assert "pycache" not in patch and "pytest_cache" not in patch
    assert "/original/" not in patch and "/src/" not in patch
    repo = tmp_path / "repo"
    (repo / "tern").mkdir(parents=True)
    (repo / "tern" / "a.py").write_text("x = 1\n")
    (repo / "tern" / "gone.py").write_text("old\n")
    (tmp_path / "c.patch").write_text(patch)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "apply", str(tmp_path / "c.patch")], cwd=repo, check=True)
    assert (repo / "tern" / "a.py").read_text() == "x = 2\n"
    assert (repo / "tern" / "new.py").read_text() == "y = 3\n"
    assert not (repo / "tern" / "gone.py").exists()


def test_selfimprove_verdict_rules():
    from tern.bench.selfimprove import verdict_for
    assert verdict_for(2, 2.66, 3, 4.0).startswith("kept")            # more passes wins at any cost
    assert verdict_for(2, 2.66, 2, 2.10).startswith("kept")           # tie at 20%+ cheaper
    assert verdict_for(2, 2.66, 2, 2.20).startswith("rejected")       # tie, not cheap enough
    # early decision: 1/9 at $2.67 vs 2/10 at $2.66 — even a free 10th pass gives a 2/10 tie at
    # higher cost, so the verdict is fixed
    assert verdict_for(2, 2.66, 1 + 1, 2.67).startswith("rejected")


def test_selfimprove_previous_rounds_keeps_the_latest_decision(tmp_path, monkeypatch):
    import json
    import tern.bench.selfimprove as si
    monkeypatch.setattr(si, "OUT", tmp_path)
    (tmp_path / "log.jsonl").write_text("\n".join(json.dumps(e) for e in [
        {"round": 1, "event": "decision", "verdict": "rejected: patch did not apply", "hypothesis": "H"},
        {"round": 1, "event": "decision", "verdict": "rejected: not better", "hypothesis": "H"},
        {"round": 2, "event": "decision", "verdict": "kept", "hypothesis": "H2"},
    ]) + "\n")
    text = si.previous_rounds(2)
    assert "not better" in text and "did not apply" not in text and "Round 2" not in text


def test_report_selfimprove_table(tmp_path):
    import json
    from tern.bench.report import selfimprove_table
    log = tmp_path / "log.jsonl"
    log.write_text("\n".join(json.dumps(e) for e in [
        {"round": 1, "event": "proposed", "cost_usd": 0.1254},
        {"round": 1, "event": "decision", "verdict": "rejected: patch did not apply", "hypothesis": "# Hypothesis: X"},
        {"round": 1, "event": "decision", "verdict": "rejected: not better (decided after 9 of 10 trials: …)",
         "hypothesis": "# Hypothesis: empty replies\n\nmore", "current_passed": 2, "current_cost": 2.6616,
         "new_passed": 1, "new_cost": 2.9197, "trials_each": 10},
    ]) + "\n")
    table = selfimprove_table(log)
    assert "| 1 | empty replies | $0.125 | 2/10, $2.66 | 1/9, $2.92 | rejected: not better |" in table
    assert "did not apply" not in table


def test_report_splices_only_between_markers(tmp_path):
    from tern.bench.report import splice_readme
    readme = tmp_path / "README.md"
    readme.write_text("intro\n<!-- report:start -->\nold\n<!-- report:end -->\noutro\n")
    assert splice_readme(readme, "NEW\n")
    assert readme.read_text() == "intro\n<!-- report:start -->\nNEW\n<!-- report:end -->\noutro\n"
    plain = tmp_path / "plain.md"
    plain.write_text("no markers\n")
    assert not splice_readme(plain, "x") and plain.read_text() == "no markers\n"


def test_battery_floor_applies_even_when_battery_is_allowed(monkeypatch):
    import subprocess
    import sys
    import tern.bench.run as run
    out = {"text": ""}
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, out["text"], ""))
    batt = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t{}%; discharging; 3:00 remaining\n"
    monkeypatch.setenv("TERN_ALLOW_BATTERY", "1")
    out["text"] = batt.format(73)
    assert not run.on_battery()
    out["text"] = batt.format(12)
    assert run.on_battery()                      # too low: wait for AC
    out["text"] = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t12%; charging\n"
    assert not run.on_battery()
    monkeypatch.delenv("TERN_ALLOW_BATTERY")
    out["text"] = batt.format(90)
    assert run.on_battery()                      # default: always wait for AC


def test_public_hides_the_home_folder():
    from pathlib import Path
    from tern.bench.run import public
    home = str(Path.home())
    assert public(f"{home}/tern-si/r1 and {home}/tern") == "~/tern-si/r1 and ~/tern"
    assert home not in public(f"error at {home}/x")


def test_report_tool_usage_reads_the_saved_file(tmp_path, monkeypatch):
    import json
    import tern.bench.report as rep
    monkeypatch.setattr(rep, "RESULTS", tmp_path)
    (tmp_path / "tool-usage.json").write_text(json.dumps(
        {"runs": ["a"], "trials": 4, "calls": {"bash": 30, "read_file": 10}, "trials_using": {"bash": 4, "read_file": 2}}))
    table = rep.tool_usage(["a"])
    assert "| `bash` | 30 | 75.0% | 4/4 |" in table and "| `read_file` | 10 | 25.0% | 2/4 |" in table
