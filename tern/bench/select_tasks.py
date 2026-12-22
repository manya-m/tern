"""Pick the practice and final-test task lists, reproducibly.

    python -m tern.bench.select_tasks --tasks-dir ~/tern-data/tasks/terminal-bench

Reads each task's task.toml (resource needs). The only other check scans the
test folder for the token "pidfd": that syscall is missing under Docker's
Rosetta amd64 emulation, so such verifiers always crash on an Apple Silicon Mac.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import tomllib
from pathlib import Path

SEED = 41
DATASET = "terminal-bench/terminal-bench@4.1.0"
PRACTICE, FINAL = 15, 30
OUT = Path(__file__).resolve().parents[2] / "bench" / "splits.json"


def docker_resources() -> tuple[int, int]:
    out = subprocess.run(["docker", "info", "--format", "{{.NCPU}} {{.MemTotal}}"],
                         capture_output=True, text=True, check=True).stdout.split()
    return int(out[0]), int(out[1]) // (1024 * 1024)


def needs(task_dir: Path) -> dict[str, int]:
    cfg = tomllib.loads((task_dir / "task.toml").read_text())
    envs = [cfg.get("environment", {}), cfg.get("verifier", {}).get("environment", {})]
    return {k: max(int(e.get(k, 0) or 0) for e in envs) for k in ("gpus", "cpus", "memory_mb")}


def uses_pidfd(task_dir: Path) -> bool:
    for f in (task_dir / "tests").rglob("*"):
        if f.is_file() and b"pidfd" in f.read_bytes():
            return True
    return False


def exclusion_reason(n: dict[str, int], cpus: int, mem_mb: int) -> str | None:
    if n["gpus"] > 0:
        return f"needs {n['gpus']} GPU"
    if n["cpus"] > cpus:
        return f"needs {n['cpus']} CPUs, Docker has {cpus}"
    if n["memory_mb"] > mem_mb:
        return f"needs {n['memory_mb']} MiB, Docker has {mem_mb}"
    return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks-dir", type=Path, required=True)
    args = p.parse_args()
    cpus, mem_mb = docker_resources()
    eligible, excluded = [], {}
    for d in sorted(x for x in args.tasks_dir.iterdir() if (x / "task.toml").exists()):
        reason = exclusion_reason(needs(d), cpus, mem_mb)
        if not reason and uses_pidfd(d):
            reason = "verifier calls pidfd_open, unsupported under Rosetta amd64 emulation"
        if reason:
            excluded[d.name] = reason
        else:
            eligible.append(d.name)
    shuffled = eligible[:]
    random.Random(SEED).shuffle(shuffled)
    n_practice, n_final = PRACTICE, FINAL
    if len(shuffled) < PRACTICE + FINAL:
        n_practice = len(shuffled) // 3
        n_final = len(shuffled) - n_practice
    splits = {
        "dataset": DATASET,
        "seed": SEED,
        "docker": {"cpus": cpus, "memory_mib": mem_mb},
        "criteria": "no GPU; CPUs and memory (agent and verifier containers) within Docker's limits; "
                    "verifier must not need pidfd_open (missing under Rosetta)",
        "n_tasks_in_dataset": len(eligible) + len(excluded),
        "n_eligible": len(eligible),
        "practice": sorted(shuffled[:n_practice]),
        "final": sorted(shuffled[n_practice : n_practice + n_final]),
        "unused_eligible": sorted(shuffled[n_practice + n_final :]),
        "excluded": excluded,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(splits, indent=2) + "\n")
    print(f"{len(eligible)} eligible of {splits['n_tasks_in_dataset']}; "
          f"practice {len(splits['practice'])}, final {len(splits['final'])} -> {OUT}")


if __name__ == "__main__":
    main()
