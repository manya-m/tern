"""`rlm_query`: Recursive Language Model over a huge file.

The text goes into a separate Python worker process as the variable `context`.
A root model never sees the text itself: it writes code to inspect it and calls
llm_query() / llm_query_batch() to have a sub-model read pieces. Only the final
answer returns to the agent. Limits: steps, cost, a per-step timeout, and depth
(sub-model calls are plain model calls; they cannot start another RLM).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from .budget import BudgetExceeded, Usage
from .llm import LLMClient
from .subagent import SubBudget
from .tools import Tool, ToolContext, ToolError
from .tools.base import params

if TYPE_CHECKING:
    from .agent import Agent

DEFAULT_STEPS, MAX_STEPS = 15, 30
DEFAULT_COST, MAX_COST = 0.10, 0.25
STEP_TIMEOUT = 300.0
MAX_SUB_PROMPT = 120_000  # characters per sub-model call
MAX_BATCH = 64
SUB_CONCURRENCY = 8
SHOWN_OUTPUT = 4_000
MAX_CONTEXT = 50_000_000
FORBIDDEN = re.compile(r"__(subclasses|globals|builtins|class|bases|mro|code|getattribute|dict|loader|spec)__"
                       r"|\b(getattr|setattr|vars|globals|locals|eval|exec|compile|open|breakpoint)\s*\(")
CODE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)

ROOT_PROMPT = """You answer a question about a large text that is stored in the Python variable \
`context` ({chars:,} characters, {lines:,} lines). You cannot read it directly: it is far too big. \
Instead, write Python code in a ```python block each turn. The code runs in a persistent REPL and \
you see what it prints (output over {shown:,} characters is cut).

Available in the REPL:
- `context`: the full text (a str)
- `llm_query(prompt) -> str`: another model reads `prompt` (put a piece of text and a question in \
it, at most ~{sub:,} characters) and returns its answer
- `llm_query_batch(prompts) -> list[str]`: the same for many prompts, run in parallel (up to {batch})
- `FINAL(answer)`: call this with your final answer when you are sure
- modules: re, json, math, collections, itertools, statistics, string, textwrap, heapq, bisect, \
functools, datetime, operator, difflib (no files, network or subprocesses)

Strategy: look at the structure first (length, a few lines, separators), narrow down with string \
operations and regular expressions, and use llm_query only on the parts that need reading. For \
questions that need the whole text, split it into chunks and use llm_query_batch, then combine \
the answers in code. Be exact. Start of the text:
{head}
...
End of the text:
{tail}"""


@dataclass
class RLMResult:
    answer: str | None
    steps: int
    usage: Usage
    status: str  # done | steps | budget | timeout | error


class Worker:
    """The REPL process. Environment scrubbed, working directory empty."""

    def __init__(self) -> None:
        self.proc: asyncio.subprocess.Process | None = None
        self.tmp = tempfile.mkdtemp(prefix="tern-rlm-")

    async def start(self, context: str) -> None:
        env = {"PATH": "/usr/bin:/bin", "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
        script = os.path.join(os.path.dirname(__file__), "rlm_worker.py")
        self.proc = await asyncio.create_subprocess_exec(
            sys.executable, "-I", script, cwd=self.tmp, env=env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            limit=64 * 1024 * 1024)
        await self.send({"type": "init", "context": context})
        if (await self.recv())["type"] != "ready":
            raise ToolError("RLM worker failed to start")

    async def send(self, obj: dict[str, Any]) -> None:
        assert self.proc and self.proc.stdin
        self.proc.stdin.write((json.dumps(obj) + "\n").encode())
        await self.proc.stdin.drain()

    async def recv(self) -> dict[str, Any]:
        assert self.proc and self.proc.stdout
        line = await self.proc.stdout.readline()
        if not line:
            raise ToolError("RLM worker exited unexpectedly")
        return json.loads(line)

    async def stop(self) -> None:
        if self.proc and self.proc.returncode is None:
            self.proc.kill()
            await self.proc.wait()


async def run_rlm(agent: Agent, context: str, question: str, max_steps: int, max_cost: float,
                  step_timeout: float = STEP_TIMEOUT) -> RLMResult:
    s = agent.settings
    budget = SubBudget(agent.budget, max_cost)
    root_settings = replace(s, finish_gate=False)
    sub_settings = replace(s, model=s.sub_model or s.model,
                           provider=s.sub_provider if s.sub_model and s.sub_model != s.model else s.provider)
    root, sub = LLMClient(root_settings), LLMClient(sub_settings)
    usage = Usage()
    sem = asyncio.Semaphore(SUB_CONCURRENCY)

    async def call(client: LLMClient, settings, messages) -> str:
        budget.check(0.002)
        c = await client.complete(messages, [])
        usage.add(c.usage)
        budget.record(agent.run_id, settings.model, settings.provider, c.usage)
        return c.content

    async def sub_call(prompt: str) -> str:
        async with sem:
            return await call(sub, sub_settings, [{"role": "user", "content": prompt[:MAX_SUB_PROMPT]}])

    lines = context.count("\n") + 1
    system = ROOT_PROMPT.format(chars=len(context), lines=lines, shown=SHOWN_OUTPUT, sub=MAX_SUB_PROMPT,
                                batch=MAX_BATCH, head=context[:400], tail=context[-400:])
    messages: list[dict[str, Any]] = [{"role": "system", "content": system},
                                      {"role": "user", "content": f"Question: {question}"}]
    worker = Worker()
    status, answer, steps = "steps", None, 0
    try:
        await worker.start(context)
        while steps < max_steps:
            steps += 1
            reply = await call(root, root_settings, messages)
            messages.append({"role": "assistant", "content": reply})
            blocks = CODE.findall(reply)
            if not blocks:
                if m := re.search(r"FINAL:\s*(.+)", reply, re.DOTALL):
                    answer, status = m.group(1).strip(), "done"
                    break
                messages.append({"role": "user", "content": "Reply with a ```python block, or FINAL: <answer>."})
                continue
            code = "\n\n".join(blocks)
            if bad := FORBIDDEN.search(code):
                messages.append({"role": "user", "content": f"Refused: `{bad.group(0)}` is not allowed here. "
                                                            "Use plain string operations and the provided functions."})
                continue
            try:
                out = await asyncio.wait_for(_exec(worker, code, sub_call), step_timeout)
            except asyncio.TimeoutError:
                status = "timeout"
                break
            if out["final"] is not None:
                answer, status = out["final"], "done"
                break
            shown = (out["stdout"] or "") + (f"\nError:\n{out['error']}" if out["error"] else "")
            if len(shown) > SHOWN_OUTPUT:
                shown = shown[:SHOWN_OUTPUT] + f"\n[... output cut, {len(shown) - SHOWN_OUTPUT} more characters]"
            messages.append({"role": "user", "content": f"Output:\n{shown or '(nothing printed)'}"})
    except BudgetExceeded:
        status = "budget"
    finally:
        await worker.stop()
        await root.aclose()
        await sub.aclose()
    return RLMResult(answer, steps, usage, status)


async def _exec(worker: Worker, code: str, sub_call) -> dict[str, Any]:
    await worker.send({"type": "exec", "code": code})
    while True:
        msg = await worker.recv()
        if msg["type"] == "result":
            return msg
        if msg["type"] == "llm":
            prompts = msg["prompts"][:MAX_BATCH]
            try:
                texts = await asyncio.gather(*(sub_call(p) for p in prompts))
                await worker.send({"type": "llm_result", "texts": list(texts)})
            except BudgetExceeded as e:
                await worker.send({"type": "llm_result", "error": f"cost limit reached: {e}"})
                raise


def make_rlm_tool(agent: Agent) -> Tool:
    async def run(args: dict[str, Any], ctx: ToolContext) -> str:
        path = ctx.resolve(args["path"])
        question = str(args.get("question") or "").strip()
        if not question:
            raise ToolError("question is empty")
        data = await ctx.read_bytes(path)
        if len(data) > MAX_CONTEXT:
            raise ToolError(f"{path} is {len(data):,} bytes; the limit is {MAX_CONTEXT:,}")
        text = data.decode("utf-8", errors="replace")
        steps = min(int(args.get("max_steps") or DEFAULT_STEPS), MAX_STEPS)
        cap = min(float(args.get("max_cost") or DEFAULT_COST), MAX_COST)
        r = await run_rlm(agent, text, question, steps, cap)
        agent.usage.add(r.usage)
        header = f"[rlm_query on {path}: {r.status}, {r.steps} steps, ${r.usage.cost:.4f}]"
        return f"{header}\n{r.answer if r.answer is not None else '(no answer)'}"

    return Tool(
        "rlm_query",
        "Answer a question about a file too big to read (huge logs, data dumps, saved long outputs). "
        "A separate model explores the whole file with Python code and reads pieces with sub-model "
        "calls, then returns only the answer. Slower and costlier than grep: use it when the answer "
        "needs understanding spread across a big file.",
        params(["path", "question"], path={"type": "string"}, question={"type": "string"},
               max_steps={"type": "integer", "description": f"default {DEFAULT_STEPS}, max {MAX_STEPS}"},
               max_cost={"type": "number", "description": f"USD, default {DEFAULT_COST}, max {MAX_COST}"}),
        run,
        read_only=True,
    )
