"""RLM vs plain truncation on a file larger than the model's context window.

A synthetic service log (fixed seed, 5.2M chars, ~2.25M tokens) holds facts at
known places. Each question is asked two ways:
  truncation: the model sees the head and tail of the file that fit in its window
  rlm:        rlm_query explores the whole file with code and sub-model calls
Answers are scored against ground truth computed by the generator.

Run: uv run python -m tern.bench.rlm_eval   (writes bench/results/rlm-vs-truncation.json)
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from ..budget import Budget
from ..config import Settings
from ..llm import LLMClient
from ..rlm import run_rlm
from ..session import build_agent, spend_log

SEED = 7
TARGET_CHARS = 5_200_000
TRUNC_CHARS = 2_000_000  # head + tail kept for the truncation baseline (~870k tokens at 2.31 chars/token)
OUT = Path("bench/results/rlm-vs-truncation.json")
SERVICES = ["auth", "billing", "search", "gateway", "ingest", "notify", "reports", "storage"]
LEVELS = ["INFO"] * 14 + ["DEBUG"] * 4 + ["WARN"] * 2 + ["ERROR"]
CODES = ["E401", "E404", "E409", "E429", "E500", "E502", "E503", "E504"]
MESSAGES = ["request completed", "cache miss for key", "retrying upstream call", "connection pool resized",
            "user session refreshed", "queue depth sampled", "slow query detected", "token validated",
            "batch flushed to disk", "health check ok", "config reloaded", "worker heartbeat"]


def make_log() -> tuple[str, list[dict[str, str]]]:
    rng = random.Random(SEED)
    weights = [1, 1, 1, 1, 1, 1, 1, 1]
    weights[SERVICES.index("ingest")] = 1.25  # ingest errs most, but not by an obvious margin
    lines: list[str] = []
    size, t = 0, 1_766_000_000
    errors_by_service: Counter[str] = Counter()
    e503 = 0
    n_target = None
    while size < TARGET_CHARS:
        t += rng.randint(0, 3)
        svc = rng.choice(SERVICES)
        lvl = rng.choice(LEVELS)
        if lvl == "ERROR":
            svc = rng.choices(SERVICES, weights)[0]
            code = rng.choice(CODES)
            errors_by_service[svc] += 1
            e503 += code == "E503"
            msg = f"{code} upstream failure req={rng.getrandbits(48):012x}"
        else:
            msg = f"{rng.choice(MESSAGES)} req={rng.getrandbits(48):012x} ms={rng.randint(1, 900)}"
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime(t))}Z {lvl:<5} [{svc}] {msg}"
        lines.append(line)
        size += len(line) + 1
        if n_target is None and size > TARGET_CHARS * 0.02:
            n_target = len(lines)
            lines.append(f"{time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime(t))}Z INFO  [deploy] release "
                         "v4.18.2 rolled out by operator kestrel-ops")
    middle = len(lines) // 2
    note = ("INFO  [oncall] INCIDENT NOTE INC-4471: billing latency spike. After two hours we found that "
            "a nightly reindex job had been scheduled on the primary database instead of the replica, "
            "starving the connection pool. Moved the job to the replica; latency recovered.")
    lines.insert(middle, f"2025-12-17T03:12:44Z {note}")
    lines.insert(int(len(lines) * 0.41), "2025-12-16T22:40:05Z WARN  [auth] quota override granted to "
                                         "account acct-58213 by admin user u-90417")
    text = "\n".join(lines) + "\n"
    top = errors_by_service.most_common(2)
    questions = [
        {"id": "head-fact", "kind": "fact near the start",
         "q": "Which release version was rolled out, and by which operator?",
         "truth": "v4.18.2 by kestrel-ops", "must": ["4.18.2", "kestrel-ops"]},
        {"id": "middle-needle", "kind": "fact in the middle",
         "q": "Which admin user granted a quota override, and to which account?",
         "truth": "u-90417 to acct-58213", "must": ["u-90417", "acct-58213"]},
        {"id": "middle-note", "kind": "free-text note in the middle",
         "q": "According to the incident note for INC-4471, what was the root cause?",
         "truth": "nightly reindex job scheduled on the primary database instead of the replica",
         "must": ["reindex", "primary"]},
        {"id": "count", "kind": "needs the whole file",
         "q": "How many ERROR lines have the code E503? Give the exact number.",
         "truth": str(e503), "must": [str(e503)]},
        {"id": "argmax", "kind": "needs the whole file",
         "q": f"Which service (the name in square brackets) has the most ERROR lines? "
              f"Answer with the service name.",
         "truth": f"{top[0][0]} ({top[0][1]} vs {top[1][0]} {top[1][1]})", "must": [top[0][0]]},
    ]
    return text, questions


def score(answer: str | None, q: dict) -> bool:
    if not answer:
        return False
    a = answer.lower()
    if q["id"] == "count":  # the number must appear as a whole number
        return bool(re.search(rf"(?<![\d,]){q['must'][0]}(?![\d,])", a.replace(",", "")))
    if q["id"] == "argmax":  # the first service named must be the right one
        named = re.findall(rf"\b({'|'.join(SERVICES)})\b", a)
        return bool(named) and named[0] == q["must"][0]
    return all(m.lower() in a for m in q["must"])


async def truncation(settings: Settings, budget: Budget, text: str, q: str) -> tuple[str, dict]:
    half = TRUNC_CHARS // 2
    shown = text[:half] + f"\n[... {len(text) - TRUNC_CHARS:,} characters omitted ...]\n" + text[-half:]
    client = LLMClient(settings)
    try:
        budget.check(0.08)
        msgs = [{"role": "system", "content": "Answer questions about the log below. Be exact and brief.\n\n"
                                              + shown},
                {"role": "user", "content": q}]
        c = await client.complete(msgs, [])
    finally:
        await client.aclose()
    budget.record("rlm-eval", settings.model, settings.provider, c.usage)
    return c.content.strip(), {"cost": c.usage.cost, "prompt_tokens": c.usage.prompt_tokens,
                               "cached_tokens": c.usage.cached_tokens, "calls": 1}


async def main() -> None:
    text, questions = make_log()
    settings = Settings.from_env()
    settings.max_cost = 1.0
    budget = Budget(spend_log(), settings.total_budget, 1.0)
    work = tempfile.mkdtemp(prefix="tern-rlm-eval-")
    agent = await build_agent(settings, cwd=work)
    agent.budget = budget
    print(f"log: {len(text):,} chars, {text.count(chr(10)):,} lines")
    rows = []
    for q in questions:
        t0 = time.time()
        t_answer, t_meta = await truncation(settings, budget, text, q["q"])
        t_time = time.time() - t0
        t0 = time.time()
        r = await run_rlm(agent, text, q["q"], max_steps=15, max_cost=0.12)
        row = {**{k: q[k] for k in ("id", "kind", "q", "truth")},
               "truncation": {"answer": t_answer, "correct": score(t_answer, q), "seconds": round(t_time, 1),
                              **t_meta},
               "rlm": {"answer": r.answer, "correct": score(r.answer, q), "status": r.status, "steps": r.steps,
                       "calls": r.usage.calls, "cost": r.usage.cost, "seconds": round(time.time() - t0, 1)}}
        rows.append(row)
        print(f"{q['id']:<14} truncation {'OK ' if row['truncation']['correct'] else 'BAD'} "
              f"${t_meta['cost']:.4f} | rlm {'OK ' if row['rlm']['correct'] else 'BAD'} ${r.usage.cost:.4f} "
              f"{r.steps} steps ({r.status}) | truth {q['truth']}", flush=True)
    await agent.client.aclose()
    summary = {m: {"correct": sum(r[m]["correct"] for r in rows), "of": len(rows),
                   "cost": round(sum(r[m]["cost"] for r in rows), 4)} for m in ("truncation", "rlm")}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"seed": SEED, "log_chars": len(text), "truncation_chars": TRUNC_CHARS,
                               "model": settings.model, "provider": settings.provider,
                               "summary": summary, "questions": rows}, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
