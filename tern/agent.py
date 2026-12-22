"""The agent loop: ask the model, run the tools it calls, feed results back, repeat."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from .budget import Budget, BudgetExceeded, Usage, estimate_call_cost
from .config import Settings
from .llm import Completion, LLMClient, LLMError, ToolCall
from .tools import Tool, ToolContext, ToolError

Approver = Callable[[Tool, dict[str, Any]], Awaitable[bool]]

MAX_TRUNCATED_IN_A_ROW = 3
TRUNCATED_NOTE = (
    "Your last reply was cut off because it reached the output length limit, so it was not "
    "a finished answer and any tool call in it may be incomplete. Continue the task. Keep each "
    "reply short: think briefly, and write large files in several smaller pieces."
)


class Events:
    """Hooks for showing progress. The default does nothing."""

    def text(self, chunk: str) -> None: ...
    def reasoning(self, chunk: str) -> None: ...
    def tool_start(self, call: ToolCall, args: dict[str, Any] | None) -> None: ...
    def tool_end(self, call: ToolCall, result: str) -> None: ...
    def turn_end(self, completion: Completion, total: Usage) -> None: ...


async def approve_all(tool: Tool, args: dict[str, Any]) -> bool:
    return True


@dataclass
class RunResult:
    status: str  # done | budget | time | max_turns | error
    final_text: str
    usage: Usage
    turns: int
    elapsed: float
    error: str = ""


@dataclass
class Agent:
    settings: Settings
    client: LLMClient
    ctx: ToolContext
    tools: list[Tool]
    budget: Budget
    system_prompt: str
    approver: Approver = approve_all
    events: Events = field(default_factory=Events)
    max_turns: int | None = None
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    def __post_init__(self) -> None:
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        self.usage = Usage()
        self._by_name = {t.name: t for t in self.tools}
        self._schemas = [t.schema() for t in self.tools]
        self._started = time.monotonic()

    def remaining_time(self) -> float | None:
        if self.settings.time_limit is None:
            return None
        return self.settings.time_limit - (time.monotonic() - self._started)

    async def run(self, task: str) -> RunResult:
        """Add a user message and work until the model stops calling tools."""
        self.messages.append({"role": "user", "content": task})
        turns = 0
        final = ""
        status, error = "done", ""
        truncated_in_a_row = 0
        while True:
            remaining = self.remaining_time()
            if remaining is not None and remaining <= 0:
                status = "time"
                break
            if self.max_turns is not None and turns >= self.max_turns:
                status = "max_turns"
                break
            try:
                self.budget.check(self._estimate_next_call())
                completion = await self._call_model(remaining)
            except BudgetExceeded as e:
                status, error = "budget", str(e)
                break
            except asyncio.TimeoutError:
                status = "time"
                break
            except LLMError as e:
                status, error = "error", str(e)
                break
            turns += 1
            self.messages.append(completion.to_message())
            truncated = completion.finish_reason == "length"
            truncated_in_a_row = truncated_in_a_row + 1 if truncated else 0
            if not completion.tool_calls and not (truncated and truncated_in_a_row <= MAX_TRUNCATED_IN_A_ROW):
                final = completion.content
                break
            results = await self._run_tools(completion.tool_calls)
            for call, result in zip(completion.tool_calls, results):
                self.messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
            if truncated:
                self.messages.append({"role": "user", "content": TRUNCATED_NOTE})
        return RunResult(status, final, self.usage, turns, time.monotonic() - self._started, error)

    async def _call_model(self, remaining: float | None) -> Completion:
        coro = self.client.complete(self.messages, self._schemas,
                                    on_text=self.events.text, on_reasoning=self.events.reasoning)
        completion = await (asyncio.wait_for(coro, remaining) if remaining is not None else coro)
        self.usage.add(completion.usage)
        self.budget.record(self.run_id, self.settings.model, self.settings.provider, completion.usage)
        self.events.turn_end(completion, self.usage)
        return completion

    def _estimate_next_call(self) -> float:
        chars = len(json.dumps(self.messages)) + len(json.dumps(self._schemas))
        return estimate_call_cost(chars, self.settings.max_output_tokens, self.settings.price)

    async def _run_tools(self, calls: list[ToolCall]) -> list[str]:
        """Run calls in order; consecutive read-only calls run in parallel."""
        results: list[str] = []
        i = 0
        while i < len(calls):
            j = i
            while j < len(calls) and self._is_read_only(calls[j]):
                j += 1
            if j > i:
                results += await asyncio.gather(*(self._run_one(c) for c in calls[i:j]))
                i = j
            else:
                results.append(await self._run_one(calls[i]))
                i += 1
        return results

    def _is_read_only(self, call: ToolCall) -> bool:
        tool = self._by_name.get(call.name)
        return tool is not None and tool.read_only

    async def _run_one(self, call: ToolCall) -> str:
        args: dict[str, Any] | None = None
        try:
            tool = self._by_name.get(call.name)
            if tool is None:
                raise ToolError(f"unknown tool {call.name!r}; available: {', '.join(self._by_name)}")
            try:
                args = json.loads(call.arguments or "{}")
            except json.JSONDecodeError as e:
                raise ToolError(f"arguments are not valid JSON ({e}); resend the call") from e
            if not isinstance(args, dict):
                raise ToolError("arguments must be a JSON object")
            self.events.tool_start(call, args)
            if not tool.read_only and not await self.approver(tool, args):
                result = "Not approved: this tool call was declined. Do not retry it unchanged; try another way or explain what you need."
            else:
                if tool.name == "bash" and (remaining := self.remaining_time()) is not None:
                    args["timeout"] = max(1.0, min(float(args.get("timeout") or 120), remaining))
                result = await tool.run(args, self.ctx)
        except ToolError as e:
            result = f"Error: {e}"
        except KeyError as e:
            result = f"Error: missing required argument {e}"
        except Exception as e:  # a tool bug must never kill the run
            result = f"Error: {type(e).__name__}: {e}"
        if args is None:
            self.events.tool_start(call, None)
        self.events.tool_end(call, result)
        return result
