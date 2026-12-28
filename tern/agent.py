"""The agent loop: ask the model, run the tools it calls, feed results back, repeat."""

from __future__ import annotations

import asyncio
import json
import shlex
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from .budget import Budget, BudgetExceeded, Usage, estimate_call_cost
from .config import Settings
from . import context
from .context import SUMMARY_REQUEST, compacted, trim_tool_output
from .nudges import FINISH_GATE, WRAP_UP_AT, LoopDetector, wrap_up_note
from .llm import Completion, LLMClient, LLMError, ToolCall
from .tools import Tool, ToolContext, ToolError

Approver = Callable[[Tool, dict[str, Any]], Awaitable[bool]]

MAX_TRUNCATED_IN_A_ROW = 3
TRUNCATED_NOTE = (
    "Your last reply was cut off because it reached the output length limit, so it was not "
    "a finished answer and any tool call in it may be incomplete. Continue the task. Keep each "
    "reply short: think briefly, and write large files in several smaller pieces."
)
MAX_EMPTY_REPLIES = 3
EMPTY_REPLY_NOTE = (
    "Your last reply was empty: it had neither text nor a tool call (the output may have been spent "
    "on hidden reasoning). It was not treated as your answer. Continue the task now: call a tool to "
    "make progress, or write a short text reply. Keep each reply short."
)


PLAN_NOTE = ("[Plan mode is on: investigate with read-only tools, then reply with a concrete, step-by-step "
             "plan. Do not change anything; file edits are blocked until the user leaves plan mode.]")
EDIT_TOOLS = ("write_file", "edit_file")
IMAGE_TOKENS = 1_500  # rough upper bound for one image; its base64 text is not what gets billed
MAX_IMAGES, KEEP_IMAGES = 8, 2  # past MAX_IMAGES in context, drop all but the newest KEEP_IMAGES


def is_image_message(m: dict[str, Any]) -> bool:
    return m["role"] == "user" and isinstance(m.get("content"), list) and any(
        part.get("type") == "image_url" for part in m["content"])


def prompt_chars(messages: list[dict[str, Any]]) -> int:
    """Size of the history for cost estimates, counting each image as IMAGE_TOKENS, not its base64."""
    total = 0
    for m in messages:
        if is_image_message(m):
            text = [p for p in m["content"] if p.get("type") != "image_url"]
            n_images = len(m["content"]) - len(text)
            total += len(json.dumps(text)) + n_images * IMAGE_TOKENS * 3
        else:
            total += len(json.dumps(m))
    return total


@dataclass
class Checkpoint:
    """State before one user turn, for /undo."""

    n_messages: int
    compactions: int
    files: dict[str, bytes | None] = field(default_factory=dict)  # None: the file did not exist
    shell_used: bool = False


@dataclass
class UndoResult:
    files: list[str]
    conversation: bool  # False if history was compacted since the checkpoint
    shell_used: bool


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
        self.messages: list[dict[str, Any]] = []
        self.transcript: list[dict[str, Any]] = []  # everything, never compacted
        self._append({"role": "system", "content": self.system_prompt})
        self.usage = Usage()
        self.compactions = 0
        self.subagent_runs = 0
        self._n_head = 2  # system prompt + original request, always kept verbatim
        self._tool_calls_run = 0
        self._loops = LoopDetector()
        self._notes: list[str] = []
        self._queued: list[dict[str, Any]] = []  # added as one user message after the next tool results
        self.gate_fired = False
        self.wrap_up_fired = False
        self.plan_mode = False
        # called once when the model first says it is done (finish gate); returns the note to send
        self.reviewer: Callable[[Agent, str], Awaitable[str | None]] | None = None
        self.review_note: str | None = None
        self.review_outcome = ""  # what happened at the review gate, for run summaries
        self.undo_enabled = False  # the REPL turns this on; benchmark runs skip the extra reads
        self.checkpoints: list[Checkpoint] = []
        self._by_name = {t.name: t for t in self.tools}
        self._schemas = [t.schema() for t in self.tools]
        self._started = time.monotonic()

    def queue_message(self, message: dict[str, Any]) -> None:
        """Add a message (such as an image) right after the current tool results."""
        self._queued.append(message)

    def add_tool(self, tool: Tool) -> None:
        """Register a tool before the first model call (later additions would break the cache)."""
        self.tools.append(tool)
        self._by_name[tool.name] = tool
        self._schemas.append(tool.schema())

    def _append(self, message: dict[str, Any]) -> None:
        self.messages.append(message)
        self.transcript.append(message)

    def close_open_tool_calls(self, reason: str) -> None:
        """After an interruption, give every unanswered tool call a result so the history stays valid."""
        answered = {m.get("tool_call_id") for m in self.messages if m["role"] == "tool"}
        for m in reversed(self.messages):
            if m["role"] == "assistant":
                for c in m.get("tool_calls") or []:
                    if c["id"] not in answered:
                        self._append({"role": "tool", "tool_call_id": c["id"], "content": f"Error: {reason}"})
                break

    def remaining_time(self) -> float | None:
        if self.settings.time_limit is None:
            return None
        return self.settings.time_limit - (time.monotonic() - self._started)

    async def run(self, task: str) -> RunResult:
        """Add a user message and work until the model stops calling tools."""
        if self.undo_enabled:
            self.checkpoints.append(Checkpoint(len(self.messages), self.compactions))
        self._append({"role": "user", "content": f"{PLAN_NOTE}\n\n{task}" if self.plan_mode else task})
        turns = 0
        final = ""
        status, error = "done", ""
        truncated_in_a_row = 0
        empty_in_a_row = 0
        gate_open = not self.settings.finish_gate  # the gate fires once per task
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
            self._append(completion.to_message())
            truncated = completion.finish_reason == "length"
            truncated_in_a_row = truncated_in_a_row + 1 if truncated else 0
            empty = not completion.content.strip() and not completion.tool_calls
            empty_in_a_row = empty_in_a_row + 1 if empty else 0
            if empty and empty_in_a_row > MAX_EMPTY_REPLIES:
                status, error = "error", f"model returned {empty_in_a_row} empty replies in a row"
                break
            # An empty reply is never a finished answer, so it never opens the finish/review gate.
            continue_truncated = truncated and truncated_in_a_row <= MAX_TRUNCATED_IN_A_ROW
            if not completion.tool_calls and not empty and not continue_truncated:
                if gate_open:
                    final = completion.content
                    break
                gate_open = self.gate_fired = True
                note = None
                if self.reviewer is not None:
                    note = self.review_note = await self.reviewer(self, completion.content or "")
                self._append({"role": "user", "content": note or FINISH_GATE})
                continue
            results = await self._run_tools(completion.tool_calls)
            for call, result in zip(completion.tool_calls, results):
                self._append({"role": "tool", "tool_call_id": call.id, "content": result})
            for message in self._queued:
                self._append(message)
            self._queued.clear()
            self._prune_images()
            if truncated:
                self._notes.insert(0, TRUNCATED_NOTE)
            elif empty:
                self._notes.insert(0, EMPTY_REPLY_NOTE)
            self._check_wrap_up()
            if self._notes:
                self._append({"role": "user", "content": "\n\n".join(self._notes)})
                self._notes.clear()
            if completion.usage.prompt_tokens + completion.usage.completion_tokens >= self.settings.compact_at_tokens:
                try:
                    await self._compact()
                except (BudgetExceeded, LLMError, asyncio.TimeoutError) as e:
                    status, error = ("budget" if isinstance(e, BudgetExceeded) else "error"), str(e)
                    break
        return RunResult(status, final, self.usage, turns, time.monotonic() - self._started, error)

    def _check_wrap_up(self) -> None:
        """Once per run, at 80% of the time limit or cost cap, ask the model to finish up."""
        if self.wrap_up_fired:
            return
        s = self.settings
        if s.time_limit and (left := self.remaining_time()) is not None and left <= (1 - WRAP_UP_AT) * s.time_limit:
            used = s.time_limit - left
            self._notes.append(wrap_up_note("time limit", f"{used / 60:.0f} min", f"{left / 60:.0f} min"))
            self.wrap_up_fired = True
        elif s.max_cost and self.budget.run_spent >= WRAP_UP_AT * s.max_cost:
            self._notes.append(wrap_up_note("cost budget", f"${self.budget.run_spent:.2f}",
                                            f"${s.max_cost - self.budget.run_spent:.2f}"))
            self.wrap_up_fired = True

    def _prune_images(self) -> None:
        """Keep at most MAX_IMAGES images in the history.

        Every call re-sends every image, so they pile up. Pruning rewrites old
        messages (one cache miss), so it happens in batches: when the count passes
        MAX_IMAGES, all but the newest KEEP_IMAGES become a short text note.
        """
        idx = [i for i, m in enumerate(self.messages) if is_image_message(m)]
        if len(idx) <= MAX_IMAGES:
            return
        for i in idx[:-KEEP_IMAGES]:
            text = " ".join(p.get("text", "") for p in self.messages[i]["content"] if p.get("type") == "text")
            self.messages[i] = {"role": "user", "content": f"{text} (image removed from context to save "
                                                           "space; view it again if you need it)"}

    async def compact(self) -> bool:
        """Summarise old history now (the /compact command). Returns False if there was nothing to do."""
        return await self._compact()

    async def undo(self) -> UndoResult | None:
        """Restore files changed by the last turn's edit tools and drop that turn from the history."""
        if not self.checkpoints:
            return None
        cp = self.checkpoints.pop()
        for path, data in cp.files.items():
            if data is None:
                await self.ctx.sh(f"rm -f {shlex.quote(path)}")
            else:
                await self.ctx.write_bytes(path, data)
        rolled_back = cp.compactions == self.compactions
        if rolled_back:
            self.messages = self.messages[: cp.n_messages]
        self.transcript.append({"role": "system", "content": "[undo]"})
        return UndoResult(sorted(cp.files), rolled_back, cp.shell_used)

    async def _snapshot(self, tool: Tool, args: dict[str, Any]) -> None:
        cp = self.checkpoints[-1]
        if tool.name in ("bash", "terminal"):
            cp.shell_used = True
        elif tool.name in EDIT_TOOLS and "path" in args:
            path = self.ctx.resolve(args["path"])
            if path not in cp.files:
                try:
                    cp.files[path] = await self.ctx.read_bytes(path)
                except ToolError as e:
                    if "does not exist" in str(e):
                        cp.files[path] = None

    async def _compact(self) -> bool:
        """Replace old history with a summary the model writes itself.

        The summary request is appended to the current history and sent with the
        same tools, so the whole prefix is a cache hit; tool calls are disabled.
        """
        start = context.recent_start(self.messages, self._n_head, context.KEEP_RECENT_CHARS)
        if start <= self._n_head or start >= len(self.messages):
            return False  # nothing old enough to summarise, or no recent turn to keep
        request = {"role": "user", "content": SUMMARY_REQUEST}
        self.budget.check(self._estimate_next_call())
        completion = await self.client.complete([*self.messages, request], self._schemas, tool_choice="none")
        self.usage.add(completion.usage)
        self.budget.record(self.run_id, self.settings.model, self.settings.provider, completion.usage)
        self.messages = compacted(self.messages, self._n_head, start, completion.content.strip())
        self.transcript += [request, completion.to_message(), {"role": "system", "content": "[history compacted]"}]
        self.compactions += 1
        return True

    async def _call_model(self, remaining: float | None) -> Completion:
        coro = self.client.complete(self.messages, self._schemas,
                                    on_text=self.events.text, on_reasoning=self.events.reasoning)
        completion = await (asyncio.wait_for(coro, remaining) if remaining is not None else coro)
        self.usage.add(completion.usage)
        self.budget.record(self.run_id, self.settings.model, self.settings.provider, completion.usage)
        self.events.turn_end(completion, self.usage)
        return completion

    def _estimate_next_call(self) -> float:
        chars = prompt_chars(self.messages) + len(json.dumps(self._schemas))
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
            if self.plan_mode and tool.name in EDIT_TOOLS:
                raise ToolError("plan mode is on, so file edits are blocked. Finish the plan; the user "
                                "will leave plan mode to carry it out.")
            if not tool.read_only and not await self.approver(tool, args):
                result = "Not approved: this tool call was declined. Do not retry it unchanged; try another way or explain what you need."
            else:
                if tool.name == "bash" and (remaining := self.remaining_time()) is not None:
                    args["timeout"] = max(1.0, min(float(args.get("timeout") or 120), remaining))
                if self.undo_enabled and self.checkpoints:
                    await self._snapshot(tool, args)
                result = await tool.run(args, self.ctx)
                self._tool_calls_run += 1
                result = await trim_tool_output(result, self.ctx, tool.name, self._tool_calls_run,
                                                rlm="rlm_query" in self._by_name)
        except ToolError as e:
            result = f"Error: {e}"
        except KeyError as e:
            result = f"Error: missing required argument {e}"
        except Exception as e:  # a tool bug must never kill the run
            result = f"Error: {type(e).__name__}: {e}"
        if note := self._loops.record(call.name, call.arguments or "", result):
            self._notes.append(note)
        if args is None:
            self.events.tool_start(call, None)
        self.events.tool_end(call, result)
        return result
