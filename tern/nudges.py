"""Messages the agent loop adds on its own: wrap-up warning, loop warning, finish gate.

They are appended as user messages, so the history stays append-only (cache-friendly).
"""

from __future__ import annotations

import json
from typing import Any

WRAP_UP_AT = 0.8  # fraction of the time limit (or cost cap) that triggers the wrap-up note
LOOP_REPEATS = 3

FINISH_GATE = """Before you finish, check your work once, carefully:
1. Re-read the original task and list every requirement: each file or directory it names, each \
output format, value, command or behaviour it asks for, and any constraint.
2. Check each item with your tools: confirm paths exist with the exact names, inspect file \
contents and formats, run the code or tests, and compare the actual output with what was asked.
3. Fix anything missing or wrong, and clean up temporary changes that could get in the way.
When every item is verified, reply with a short final answer and no tool calls."""


def wrap_up_note(kind: str, used: str, left: str) -> str:
    return (f"Note: {used} of the {kind} is used ({left} left). Stop exploring new approaches now. "
            "Finish the most promising solution, make sure every required output exists in the exact "
            "place and format the task asks for, verify it, and then stop.")


def loop_note(tool: str, args: dict[str, Any]) -> str:
    shown = json.dumps(args)[:200]
    return (f"Note: you have now run the same failing {tool} call {LOOP_REPEATS} times ({shown}). "
            "Repeating it will not help. Work out why it fails, then try a different approach.")


def failed(result: str) -> bool:
    tail = result[-300:]
    return result.startswith("Error:") or "[exit code " in tail or "[timed out after" in tail


class LoopDetector:
    """Counts identical failing tool calls; reports once when one reaches LOOP_REPEATS."""

    def __init__(self) -> None:
        self.failures: dict[str, int] = {}

    def record(self, tool: str, raw_args: str, result: str) -> str | None:
        """raw_args is the argument text exactly as the model sent it."""
        if not failed(result):
            return None
        key = tool + "\x00" + raw_args.strip()
        self.failures[key] = self.failures.get(key, 0) + 1
        if self.failures[key] == LOOP_REPEATS:
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {"arguments": raw_args[:200]}
            return loop_note(tool, args if isinstance(args, dict) else {})
        return None
