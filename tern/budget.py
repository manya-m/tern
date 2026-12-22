"""Usage accounting and spend limits.

Every API call is appended to a JSONL spend log shared by all runs, so the
project-wide budget holds across processes. Before each call the agent asks
`Budget.check` whether the *estimated* cost of that call still fits under both
the per-run cap and the total cap, so neither cap is crossed by a call.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import Price


@dataclass
class Usage:
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    cost: float = 0.0
    calls: int = 0

    def add(self, other: Usage) -> None:
        self.prompt_tokens += other.prompt_tokens
        self.cached_tokens += other.cached_tokens
        self.completion_tokens += other.completion_tokens
        self.cost += other.cost
        self.calls += other.calls

    @property
    def cache_hit_rate(self) -> float:
        return self.cached_tokens / self.prompt_tokens if self.prompt_tokens else 0.0


def compute_cost(usage: Usage, price: Price) -> float:
    uncached = max(usage.prompt_tokens - usage.cached_tokens, 0)
    return (
        uncached * price.input
        + usage.cached_tokens * price.cached_input
        + usage.completion_tokens * price.output
    ) / 1e6


class BudgetExceeded(Exception):
    pass


class SpendLog:
    """Append-only JSONL log of every API call's cost."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def total(self) -> float:
        if not self.path.exists():
            return 0.0
        total = 0.0
        for line in self.path.read_text().splitlines():
            if line.strip():
                total += json.loads(line).get("cost", 0.0)
        return total

    def append(self, run_id: str, model: str, provider: str, usage: Usage) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {"ts": time.time(), "run": run_id, "model": model, "provider": provider}
        record.update(asdict(usage))
        line = json.dumps(record) + "\n"
        # O_APPEND writes of one short line are atomic enough for parallel runs.
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, line.encode())
        finally:
            os.close(fd)


class Budget:
    def __init__(self, log: SpendLog, total_cap: float, run_cap: float | None) -> None:
        self.log = log
        self.total_cap = total_cap
        self.run_cap = run_cap
        self.run_spent = 0.0

    def check(self, estimated_next: float) -> None:
        """Raise if a call costing `estimated_next` would cross a cap."""
        if self.run_cap is not None and self.run_spent + estimated_next > self.run_cap:
            raise BudgetExceeded(
                f"run cost cap ${self.run_cap:.2f} reached (spent ${self.run_spent:.4f})"
            )
        total = self.log.total()
        if total + estimated_next > self.total_cap:
            raise BudgetExceeded(
                f"total budget ${self.total_cap:.2f} reached (spent ${total:.4f})"
            )

    def record(self, run_id: str, model: str, provider: str, usage: Usage) -> None:
        self.run_spent += usage.cost
        self.log.append(run_id, model, provider, usage)


def estimate_call_cost(prompt_chars: int, max_output: int, price: Price) -> float:
    """Pessimistic cost of one call: ~3 chars per token, nothing cached, full output used."""
    return (prompt_chars / 3 * price.input + max_output * price.output) / 1e6
