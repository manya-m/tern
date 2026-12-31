"""Phase 6B: tern proposes one improvement to its own code per round.

Isolation: tern runs on the host (the API key stays here) but every tool runs
with `docker exec` in a throwaway container with no network. The container holds
only a cleaned copy of the agent's source (no benchmark runner, task lists,
results, progress notes or git history) and tern's own transcripts of failed
practice trials (no verifier output). The proposal comes back as a patch, is
applied to a git worktree branch, and must pass the offline tests there.

  uv run python -m tern.bench.selfimprove propose --round 1 --from phase6-ref-a,phase6-ref-b
  uv run python -m tern.bench.selfimprove decide --round 1 --current A,B --new C,D

Running the practice comparisons in between uses the normal runner, with
--agent-src pointing at the candidate worktree, so they count towards the
practice-trial cap like every other trial.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from ..config import Settings
from ..exec import DockerExec
from ..session import build_agent
from .guard import guarded
from .run import RESULTS, ROOT, public, summarize

IMAGE = "tern-selfimprove:1"
DOCKERFILE = """FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends tmux git ripgrep && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "httpx>=0.27" "rich>=13" pytest
"""
OUT = ROOT / "bench" / "selfimprove"
WORKTREES = Path.home() / "tern-si"
# What the proposer may see: the agent and its tests, minus everything that evaluates it.
EXCLUDE = {"tern/bench/run.py", "tern/bench/select_tasks.py", "tern/bench/rlm_eval.py",
           "tern/bench/selfimprove.py", "tests/test_bench.py", "tests/test_harbor_docker.py"}
INCLUDE_TOP = ("tern", "tests", "pyproject.toml")
MAX_COST, TIME_LIMIT = 0.50, 2400.0

INSTRUCTIONS = """You are improving a terminal coding agent. Its source code is in /work/src (it is the \
agent you are running as). It failed every practice task listed in /work/failures/INDEX.md. Each task \
folder there holds the agent's own transcript (transcript.json: the full message history), its log \
(tern.log) and its run summary. You cannot see the tasks' checkers.

Your job, in this order:
1. Study the failures. Transcripts are large: use grep, python and head/tail rather than reading \
them whole. Look for a cause that is GENERAL (would plausibly hurt many different tasks), not \
something about one task's subject.
2. Pick ONE hypothesis, and make ONE focused change to /work/src that addresses it. Nothing \
task-specific: no task names, file names or domain knowledge from these tasks in the code or prompts.
3. Keep the code style (small, readable, type hints). Add or update tests in /work/src/tests.
4. Run the offline tests: cd /work/src && python -m pytest -q. All must pass.
5. Write /work/HYPOTHESIS.md: the evidence (which transcripts, what you saw), the hypothesis, \
the change, and what you expect it to improve. Be honest about uncertainty.
Previous rounds (if any) are described in /work/PREVIOUS.md; do not repeat a rejected idea."""


def sh(*cmd: str, cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, check=check, capture_output=True, text=True)


def clean_source(dest: Path) -> None:
    """Export HEAD's tracked files (no history), keeping only the agent and its tests."""
    files = sh("git", "ls-files", cwd=ROOT).stdout.split()
    for f in files:
        if not f.startswith(INCLUDE_TOP) or f in EXCLUDE:
            continue
        target = dest / f
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, target)


def failure_bundle(dest: Path, sources: list[str]) -> list[dict]:
    """Copy tern's own files from failed practice trials in these result folders. No verifier output."""
    rows = []
    for f in sorted(p for name in sources for p in (RESULTS / name).glob("*.json")):
        if f.name in ("run.json", "summary.json"):
            continue
        r = json.loads(f.read_text())
        if r.get("split") != "practice" or r.get("passed") or not r.get("trial_dir"):
            continue
        if r.get("reward") is None:  # never scored (verifier crashed): not a known failure
            continue
        agent_dir = ROOT / r["trial_dir"] / "agent"
        if not (agent_dir / "transcript.json").exists():
            continue
        name = f"{f.parent.name}__{r['task']}"
        (dest / name).mkdir(parents=True)
        for keep in ("transcript.json", "tern.log", "tern-summary.json"):
            if (agent_dir / keep).exists():
                shutil.copy2(agent_dir / keep, dest / name / keep)
        rows.append({"folder": name, "status": r.get("status"), "cost_usd": r.get("cost_usd"),
                     "calls": r.get("calls"), "agent_sec": r.get("agent_sec")})
    lines = ["# Failed practice trials (all scored as failures)", "",
             "| folder | agent stop reason | cost | model calls | seconds |", "|---|---|---|---|---|"]
    lines += [f"| {x['folder']} | {x['status']} | ${x['cost_usd'] or 0:.3f} | {x['calls']} | "
              f"{(x['agent_sec'] or 0):.0f} |" for x in rows]
    (dest / "INDEX.md").write_text("\n".join(lines) + "\n")
    return rows


def previous_rounds(round_no: int) -> str:
    log = OUT / "log.jsonl"
    if not log.exists():
        return "No previous rounds.\n"
    latest: dict[int, dict] = {}  # a later decision for a round (e.g. after a retest) replaces an earlier one
    for line in log.read_text().splitlines():
        e = json.loads(line)
        if e["round"] < round_no and e.get("event") == "decision":
            latest[e["round"]] = e
    out = [f"Round {r}: {e['verdict']}. Hypothesis: {e.get('hypothesis', '?')[:600]}"
           for r, e in sorted(latest.items())]
    return "\n\n".join(out) or "No previous rounds.\n"


JUNK_DIRS = ("__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache")


def make_patch(work: Path) -> str:
    """The change from work/original to work/src as a `git apply`-able patch, minus build junk.

    Running the tests inside the sandbox leaves caches in src; they are deleted first. Paths are
    rewritten to a/<path> and b/<path> on both sides (git uses the new path on both sides for an
    added file, and the old one for a deleted file)."""
    for junk in JUNK_DIRS:
        for d in list((work / "src").rglob(junk)):
            shutil.rmtree(d, ignore_errors=True)
    for f in list((work / "src").rglob("*.pyc")):
        f.unlink()
    diff = sh("git", "diff", "--no-index", "--", "original", "src", cwd=work, check=False).stdout
    for side in ("a", "b"):
        for top in ("original", "src"):
            diff = diff.replace(f"{side}/{top}/", f"{side}/")
    return diff


def log_event(event: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    event = json.loads(public(json.dumps(event)))
    with (OUT / "log.jsonl").open("a") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **event}) + "\n")


async def propose(round_no: int, sources: list[str]) -> int:
    rdir = OUT / f"round-{round_no}"
    if rdir.exists():
        print(f"{rdir} exists; remove it to redo this round", file=sys.stderr)
        return 1
    rdir.mkdir(parents=True)
    build = subprocess.run(["docker", "build", "-q", "-t", IMAGE, "-"], input=DOCKERFILE, text=True,
                           capture_output=True)
    if build.returncode != 0:
        print(build.stderr, file=sys.stderr)
        return 1
    work = Path(tempfile.mkdtemp(prefix="tern-si-"))
    clean_source(work / "src")
    original = work / "original"
    shutil.copytree(work / "src", original)
    rows = failure_bundle(work / "failures", sources)
    if not rows:
        print("no scored practice failures in those result folders", file=sys.stderr)
        return 1
    (work / "PREVIOUS.md").write_text(previous_rounds(round_no))
    container = f"tern-si-r{round_no}"
    sh("docker", "rm", "-f", container, check=False)
    sh("docker", "run", "-d", "--name", container, "--network", "none", "--memory", "4g",
       "-v", f"{work / 'src'}:/work/src", "-v", f"{work / 'failures'}:/work/failures:ro",
       "-v", f"{work / 'PREVIOUS.md'}:/work/PREVIOUS.md:ro", IMAGE, "sleep", "infinity")
    log_event({"round": round_no, "event": "start", "sources": sources, "failures": [r["folder"] for r in rows],
               "workdir": str(work)})
    print(f"round {round_no}: container {container}, {len(rows)} failed transcripts, sandbox {work}")

    settings = Settings.from_env()
    settings.max_cost, settings.time_limit, settings.finish_gate, settings.web = MAX_COST, TIME_LIMIT, True, False
    agent = await build_agent(settings, cwd="/work/src", exec=DockerExec(container, "/work/src"),
                              state_dir="/tmp/.tern", extra_instructions=None, tool_wrapper=guarded)
    try:
        result = await agent.run(INSTRUCTIONS)
        hypothesis = sh("docker", "exec", container, "cat", "/work/HYPOTHESIS.md", check=False).stdout
    finally:
        await agent.client.aclose()
        sh("docker", "rm", "-f", container, check=False)
    (rdir / "transcript.json").write_text(public(json.dumps(agent.transcript, indent=1)))
    (rdir / "HYPOTHESIS.md").write_text(hypothesis or "(not written)\n")
    diff = make_patch(work)
    (rdir / "change.patch").write_text(diff)
    event = {"round": round_no, "event": "proposed", "status": result.status, "cost_usd": agent.usage.cost,
             "calls": agent.usage.calls, "patch_lines": diff.count("\n"), "hypothesis": hypothesis[:2000]}
    if not diff.strip():
        log_event({**event, "event": "decision", "verdict": "rejected: no change produced"})
        print("no change produced; round rejected")
        return 0
    verdict = apply_and_test(round_no, rdir / "change.patch")
    log_event({**event, "tests": verdict})
    print(f"round {round_no}: {result.status}, ${agent.usage.cost:.4f}, patch {event['patch_lines']} lines, "
          f"tests: {verdict}")
    if verdict != "passed":
        log_event({"round": round_no, "event": "decision", "verdict": f"rejected: offline tests {verdict}",
                   "hypothesis": hypothesis[:2000]})
    return 0


def apply_and_test(round_no: int, patch: Path) -> str:
    wt = WORKTREES / f"r{round_no}"
    branch = f"selfimprove/r{round_no}"
    sh("git", "worktree", "add", "-b", branch, str(wt), "HEAD", cwd=ROOT)
    applied = sh("git", "apply", "--whitespace=nowarn", str(patch), cwd=wt, check=False)
    if applied.returncode != 0:
        return f"patch did not apply: {applied.stderr.strip()[:300]}"
    sh("git", "add", "-A", cwd=wt)
    sh("git", "commit", "-qm", f"selfimprove round {round_no} (proposed by tern)", cwd=wt)
    tests = subprocess.run(["uv", "run", "--extra", "bench", "pytest", "-q"], cwd=wt, capture_output=True, text=True)
    (patch.parent / "tests.txt").write_text(public(tests.stdout[-5000:] + tests.stderr[-2000:]))
    return "passed" if tests.returncode == 0 else "failed"


def totals(names: list[str]) -> tuple[int, float, int]:
    passed, cost, n = 0, 0.0, 0
    for name in names:
        s = summarize(RESULTS / name)
        passed, cost, n = passed + s["passed"], cost + s["total_cost_usd"], n + s["n_tasks"]
    return passed, cost, n


def verdict_for(cp: int, cc: float, np_: int, nc: float) -> str:
    if np_ > cp:
        return "kept: passes more tasks"
    if np_ == cp and nc <= 0.8 * cc:
        return "kept: same passes at 20%+ lower cost"
    return "rejected: not better"


def decide(round_no: int, current: list[str], new: list[str]) -> int:
    cp, cc, cn = totals(current)
    np_, nc, nn = totals(new)
    if nn > cn:
        print(f"more new trials than current: current {cn}, new {nn}", file=sys.stderr)
        return 1
    if nn < cn:
        # Decide early only if the verdict is already fixed: even with every missing trial passing
        # at no cost, the candidate would still be rejected.
        if verdict_for(cp, cc, np_ + (cn - nn), nc).startswith("kept"):
            print(f"unequal trial counts: current {cn}, new {nn}, and the verdict is still open",
                  file=sys.stderr)
            return 1
    verdict = verdict_for(cp, cc, np_, nc)
    if nn < cn:
        verdict += f" (decided after {nn} of {cn} trials: rejected even if the rest passed at no cost)"
    hyp = (OUT / f"round-{round_no}" / "HYPOTHESIS.md").read_text()
    log_event({"round": round_no, "event": "decision", "verdict": verdict, "current": current, "new": new,
               "current_passed": cp, "current_cost": round(cc, 4), "new_passed": np_, "new_cost": round(nc, 4),
               "trials_each": cn, "new_trials": nn, "hypothesis": hyp[:2000]})
    print(f"round {round_no}: current {cp}/{cn} ${cc:.4f} vs new {np_}/{nn} ${nc:.4f} → {verdict}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("propose")
    a.add_argument("--round", type=int, required=True, choices=[1, 2])
    a.add_argument("--from", dest="sources", required=True,
                   help="comma-separated practice result folders whose failures to learn from "
                        "(runs of the current code)")
    d = sub.add_parser("decide")
    d.add_argument("--round", type=int, required=True, choices=[1, 2])
    d.add_argument("--current", required=True, help="comma-separated result names for the current version")
    d.add_argument("--new", required=True, help="comma-separated result names for the candidate")
    args = p.parse_args()
    if args.cmd == "propose":
        return asyncio.run(propose(args.round, args.sources.split(",")))
    return decide(args.round, args.current.split(","), args.new.split(","))


if __name__ == "__main__":
    sys.exit(main())
