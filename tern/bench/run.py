"""Resumable benchmark runner: one Harbor job per task, one result file per task.

    python -m tern.bench.run --split practice --name practice-01 --limit 1

Re-running the same command skips tasks that already have a result, so an
interrupted run picks up where it stopped. Results land in bench/results/<name>/.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

from ..config import BENCH_TRIAL_MAX_USD, Settings
from ..session import spend_log

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "bench" / "splits.json"
RESULTS = ROOT / "bench" / "results"
JOBS = ROOT / "jobs"
AGENT = "tern.bench.harbor_agent:TernAgent"
AGENTS = {"tern": AGENT, "tern-ts": "tern.bench.harbor_ts_agent:TernTsAgent"}  # tern-ts: the TypeScript port
MAX_PRACTICE_TRIALS = 60  # raised from 50 by the user on 2026-12-24 (Phases 6A/6B)
GRACE_SECONDS = 60  # our own stop comes this long before Harbor's agent timeout


def account_credit() -> float | None:
    """Prepaid credit left on the OpenRouter account, or None if it can't be read."""
    import httpx

    try:
        r = httpx.get("https://openrouter.ai/api/v1/credits", timeout=20,
                      headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
        d = r.json()["data"]
        return float(d["total_credits"]) - float(d["total_usage"])
    except Exception:
        return None


LOW_BATTERY_PCT = 20


def public(text: str) -> str:
    """Text that goes into committed result files: the home folder becomes `~`."""
    return text.replace(str(Path.home()), "~")


def battery_status(out: str) -> tuple[bool, int | None]:
    """(on battery, charge %) from `pmset -g batt` output."""
    m = re.search(r"(\d+)%", out)
    return "Battery Power" in out, int(m.group(1)) if m else None


def on_battery() -> bool:
    """macOS only: True if the next trial should wait for AC (a drained battery hibernates the Mac
    mid-trial). With TERN_ALLOW_BATTERY=1 trials run on battery, but not below LOW_BATTERY_PCT."""
    if sys.platform != "darwin":
        return False
    on_batt, pct = battery_status(subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout)
    if os.environ.get("TERN_ALLOW_BATTERY") == "1":
        return on_batt and pct is not None and pct < LOW_BATTERY_PCT
    return on_batt


def practice_trials_used() -> int:
    return sum(
        1 for f in RESULTS.glob("*/*.json")
        if f.name not in ("summary.json", "run.json")
        and json.loads(f.read_text()).get("split") == "practice"
    )


def agent_timeout(task_dir: Path) -> float:
    cfg = tomllib.loads((task_dir / "task.toml").read_text())
    return float(cfg.get("agent", {}).get("timeout_sec", 3600))


def run_task(task: str, task_dir: Path, name: str, split: str, extra_ak: list[str],
             agent_src: Path | None = None, agent: str = AGENT) -> dict[str, Any]:
    job_dir = JOBS / name
    trial_root = job_dir / task
    if trial_root.exists():  # a previous attempt was interrupted
        shutil.rmtree(trial_root)
    job_dir.mkdir(parents=True, exist_ok=True)
    timeout = agent_timeout(task_dir)
    cmd = [
        str(Path(sys.executable).parent / "harbor"), "run",
        "-p", str(task_dir), "--agent", agent,
        "--ak", f"time_limit={max(timeout - GRACE_SECONDS, 60)}",
        "--ak", f"max_cost={BENCH_TRIAL_MAX_USD}",
        *[x for kv in extra_ak for x in ("--ak", kv)],
        "-o", str(job_dir), "--job-name", task, "-n", "1", "-y", "-q",
    ]
    env = dict(os.environ)
    if agent_src is not None:  # import tern from another checkout (a self-improvement candidate)
        env["PYTHONPATH"] = str(agent_src)
    start, start_clock = time.monotonic(), time.time()
    with (job_dir / f"{task}.harbor.log").open("w") as log:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
    wall = time.monotonic() - start
    record = collect(task, split, trial_root, wall, proc.returncode)
    # On macOS the monotonic clock stops while the machine sleeps; the wall clock doesn't.
    slept = (time.time() - start_clock) - wall
    if slept > 60:
        record["slept_sec"] = round(slept)
    return record


def collect(task: str, split: str, trial_root: Path, wall: float, harbor_exit: int) -> dict[str, Any]:
    result_files = [p for p in trial_root.glob("*/result.json")]
    record: dict[str, Any] = {"task": task, "split": split, "wall_sec": round(wall, 1),
                              "harbor_exit": harbor_exit}
    if not result_files:
        record.update(passed=False, status="no_result", reward=None)
        return record
    trial = json.loads(result_files[0].read_text())
    rewards = (trial.get("verifier_result") or {}).get("rewards") or {}
    reward = rewards.get("reward")
    exc = trial.get("exception_info")
    summary_path = result_files[0].parent / "agent" / "tern-summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    record.update(
        passed=reward is not None and float(reward) >= 1.0,
        reward=reward,
        status=summary.get("status", "unknown"),
        exception=(exc or {}).get("exception_type"),
        cost_usd=summary.get("cost_usd", 0.0),
        prompt_tokens=summary.get("prompt_tokens", 0),
        cached_tokens=summary.get("cached_tokens", 0),
        completion_tokens=summary.get("completion_tokens", 0),
        calls=summary.get("calls", 0),
        turns=summary.get("turns"),
        agent_sec=summary.get("elapsed_sec"),
        model=summary.get("model"),
        provider=summary.get("provider"),
        trial_dir=str(result_files[0].parent.relative_to(ROOT)),
    )
    return record


def summarize(out_dir: Path) -> dict[str, Any]:
    rows = [json.loads(f.read_text()) for f in sorted(out_dir.glob("*.json"))
            if f.name not in ("summary.json", "run.json")]
    n = len(rows)
    passed = sum(r["passed"] for r in rows)
    cost = sum(r.get("cost_usd") or 0 for r in rows)
    prompt = sum(r.get("prompt_tokens") or 0 for r in rows)
    cached = sum(r.get("cached_tokens") or 0 for r in rows)
    summary = {
        "n_tasks": n,
        "passed": passed,
        "pass_rate": round(passed / n, 4) if n else 0.0,
        "total_cost_usd": round(cost, 4),
        "mean_cost_usd": round(cost / n, 4) if n else 0.0,
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "completion_tokens": sum(r.get("completion_tokens") or 0 for r in rows),
        "cache_hit_rate": round(cached / prompt, 4) if prompt else 0.0,
        "mean_wall_sec": round(sum(r["wall_sec"] for r in rows) / n, 1) if n else 0.0,
        "statuses": {s: sum(r.get("status") == s for r in rows) for s in {r.get("status") for r in rows}},
        "tasks": {r["task"]: r["passed"] for r in rows},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["practice", "final"], required=True)
    p.add_argument("--name", required=True, help="results folder name, e.g. practice-01")
    p.add_argument("--tasks-dir", type=Path, default=Path.home() / "tern-data/tasks/terminal-bench")
    p.add_argument("--limit", type=int, help="run at most this many tasks from the split")
    p.add_argument("--only", help="comma-separated task names (must be in the split)")
    p.add_argument("--ak", action="append", default=[], help="extra agent kwarg key=value")
    p.add_argument("--agent-src", type=Path, help="run the tern code in this checkout instead of this one")
    p.add_argument("--agent", choices=sorted(AGENTS), default="tern",
                   help="tern (Python) or tern-ts (the TypeScript port, from $TERN_TS_DIR, default ~/tern-ts)")
    args = p.parse_args()

    if not os.environ.get("OPENROUTER_API_KEY"):
        print("OPENROUTER_API_KEY is not set", file=sys.stderr)
        return 1
    splits = json.loads(SPLITS.read_text())
    tasks: list[str] = splits[args.split]
    if args.only:
        wanted = args.only.split(",")
        unknown = set(wanted) - set(tasks)
        if unknown:
            print(f"not in the {args.split} split: {sorted(unknown)}", file=sys.stderr)
            return 1
        tasks = [t for t in tasks if t in wanted]
    if args.limit:
        tasks = tasks[: args.limit]
    out_dir = RESULTS / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = out_dir / "run.json"
    if not meta.exists():
        s = Settings.from_env()
        meta.write_text(json.dumps({"split": args.split, "dataset": splits["dataset"], "model": s.model,
                                    "provider": s.provider, "agent_kwargs": args.ak,
                                    "agent_src": public(str(args.agent_src)) if args.agent_src else None,
                                    "agent": args.agent,
                                    "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2) + "\n")

    total_budget = Settings.from_env().total_budget
    for i, task in enumerate(tasks, 1):
        result_file = out_dir / f"{task}.json"
        if result_file.exists():
            continue
        if args.split == "practice" and practice_trials_used() >= MAX_PRACTICE_TRIALS:
            print(f"practice trial limit ({MAX_PRACTICE_TRIALS}) reached; stopping", file=sys.stderr)
            break
        spent = spend_log().total()
        if spent + BENCH_TRIAL_MAX_USD > total_budget:
            print(f"total budget would be exceeded (spent ${spent:.2f}); stopping", file=sys.stderr)
            break
        credit = account_credit()
        if credit is not None and credit < BENCH_TRIAL_MAX_USD + 0.1:
            print(f"OpenRouter credit is ${credit:.2f}, less than one trial's cap; stopping. "
                  "Add credit and re-run the same command to resume.", file=sys.stderr)
            break
        if on_battery():
            print("on battery power (or below the low-battery floor): waiting for AC before the next trial",
                  flush=True)
            while on_battery():
                time.sleep(30)
        print(f"[{i}/{len(tasks)}] {task} ...", flush=True)
        record = run_task(task, args.tasks_dir / task, args.name, args.split, args.ak, args.agent_src,
                          AGENTS[args.agent])
        result_file.write_text(json.dumps(record, indent=2) + "\n")
        print(f"    {'PASS' if record['passed'] else 'fail'} · {record['status']} · "
              f"${record.get('cost_usd') or 0:.4f} · {record['wall_sec']:.0f}s", flush=True)
        if "slept_sec" in record:
            print(f"    WARNING: the machine slept {record['slept_sec']}s during this trial "
                  "(infrastructure failure; move the record aside and rerun)", flush=True)
    s = summarize(out_dir)
    print(f"{args.name}: {s['passed']}/{s['n_tasks']} passed · ${s['total_cost_usd']:.4f} total · "
          f"${s['mean_cost_usd']:.4f}/task · cache {s['cache_hit_rate']:.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
