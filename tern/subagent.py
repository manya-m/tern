"""The `task` tool: hand a self-contained job to a fresh sub-agent.

A sub-agent has its own history, step limit and cost limit, and returns only a
short report, so the parent's context stays small. Its spending is charged to
the parent's budget too, so it can never push a run past the parent's cap.
Sub-agents cannot start sub-agents.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from .budget import Budget, BudgetExceeded, Usage
from .config import Settings
from .llm import LLMClient
from .tools import Tool, ToolContext, ToolError
from .tools.base import params

if TYPE_CHECKING:
    from .agent import Agent

READ_ONLY_TOOLS = ("read_file", "grep", "find_files")
REPORT_CHARS = 4_000
DEFAULT_STEPS, MAX_STEPS = 25, 60
DEFAULT_COST, MAX_COST = 0.05, 0.15

ROLES = {
    "explore": ("Investigate and report facts. You can only read files and search; you cannot change "
                "anything or run commands. Answer the question you were given with specific paths, "
                "line numbers, names and values."),
    "worker": ("Carry out the job you were given, then verify it. You can edit files and run commands. "
               "Stay inside the scope of the job."),
    "verifier": ("Independently check finished work against its task. You can read files, search, and "
                 "run commands with bash to test the work (run programs, compare outputs, check formats), "
                 "but do not modify, create or delete anything outside /tmp. Be concrete and skeptical: "
                 "the agent that did the work believes it is correct, and your job is to find where it "
                 "is not."),
    "reviewer": ("Review the work described in your job and look for mistakes: unmet requirements, wrong "
                 "paths or formats, bugs, missing edge cases. You can only read files and search. List "
                 "concrete problems with evidence, or say clearly that you found none."),
}


TOOL_ROLES = ("general", "explore", "worker", "reviewer")  # what the task tool offers; "verifier" is the gate's
REVIEW_TOOLS = READ_ONLY_TOOLS + ("bash",)
REVIEW_STEPS, REVIEW_MAX_COST, REVIEW_SHARE = 80, 0.08, 0.16  # cap: min($0.08, 16% of the run's cap)
MAX_TASK_CHARS = 30_000
NO_PROBLEMS = "NO PROBLEMS FOUND"
REVIEW_JOB = """Check whether this task has really been completed.

THE TASK (exactly as the agent received it):
{task}

THE AGENT'S CLOSING CLAIM:
{claim}

List the task's requirements (each path and exact file name, output format, value, command, \
behaviour and constraint). Check each one yourself with the tools: inspect the files, run the \
program or tests where you can, and compare actual results with what the task asks for. Do not \
change anything outside /tmp.

Reply with a numbered list of concrete problems, most important first, each with its evidence \
(the command you ran and what it showed). If every requirement checks out, reply exactly: \
""" + NO_PROBLEMS

REVIEW_NOTE = """Before you finish: an independent reviewer (a fresh agent that saw only the task \
and your closing claim, and checked the work with its own tools) reports:

{header}
{report}

The reviewer can be wrong, so check each point yourself. Fix every real problem and verify the \
fix. Then re-read the task once more and reply with a short final answer and no tool calls."""


def sub_prompt(parent_prompt: str, role: str) -> str:
    return (f"{parent_prompt}\n\n# You are a sub-agent ({role})\n{ROLES[role]}\nYou were started by another "
            "agent, which sees only your final reply. Make that reply a short, self-contained report "
            "(under 300 words): what you found or did, with exact paths and values, and anything left "
            "unresolved.")


class SubBudget(Budget):
    """A cap for one sub-agent that also charges, and respects, the parent's budget."""

    def __init__(self, parent: Budget, cap: float) -> None:
        super().__init__(parent.log, parent.total_cap, cap)
        self.parent = parent

    def check(self, estimated_next: float) -> None:
        if self.run_spent + estimated_next > (self.run_cap or 0):
            raise BudgetExceeded(f"sub-agent cost cap ${self.run_cap:.2f} reached")
        self.parent.check(estimated_next)

    def record(self, run_id: str, model: str, provider: str, usage: Usage) -> None:
        self.run_spent += usage.cost
        self.parent.record(run_id, model, provider, usage)


def child_settings(parent: Settings, cost_cap: float, time_left: float | None) -> Settings:
    s = replace(parent, max_cost=cost_cap, time_limit=time_left, finish_gate=False, subagents=False, rlm=False,
                review_gate=False)
    if parent.sub_model and parent.sub_model != parent.model:
        s.model, s.provider = parent.sub_model, parent.sub_provider
    return s


@dataclass
class SubResult:
    report: str
    status: str
    turns: int
    cost: float
    error: str

    def header(self, role: str) -> str:
        return (f"[{role} sub-agent finished: {self.status}, {self.turns} steps, "
                f"${self.cost:.4f}{', ' + self.error if self.error else ''}]")


async def run_subagent(parent: Agent, role: str, job: str, steps: int, cap: float,
                       allowed: tuple[str, ...] | None, auto_approve: bool = True) -> SubResult:
    """Run a fresh agent on `job` with the parent's tools (optionally only `allowed`) and caps."""
    from .agent import Agent, approve_all  # import here: agent.py imports nothing from this module at load time

    # never the spawn tool itself, so sub-agents cannot start sub-agents (no recursion)
    tools = [t for t in parent.tools if t.name != "task" and (allowed is None or t.name in allowed)]
    settings = child_settings(parent.settings, cap, parent.remaining_time())
    child_ctx = copy.copy(parent.ctx)
    child_ctx.background_pids = parent.ctx.background_pids  # shared, so the parent cleans them up
    child = Agent(
        settings=settings,
        client=LLMClient(settings),
        ctx=child_ctx,
        tools=tools,
        budget=SubBudget(parent.budget, cap),
        # "general" is a plain copy of the parent: the very same system prompt
        system_prompt=parent.system_prompt if role == "general" else sub_prompt(parent.system_prompt, role),
        # a task-tool sub-agent auto-approves: the human already approved the task call that started
        # it. The review gate starts on its own, so it keeps the parent's approval rules.
        approver=approve_all if auto_approve else parent.approver,
        max_turns=steps,
    )
    try:
        result = await child.run(job)
        report = result.final_text.strip()
        if not report and result.status in ("budget", "max_turns", "time"):
            report = await final_report(child)
    finally:
        await child.client.aclose()
    parent.usage.add(child.usage)
    parent.subagent_runs += 1
    if not report:  # still nothing: fall back to its last words
        report = next((m["content"] for m in reversed(child.messages)
                       if m["role"] == "assistant" and m.get("content")), "") or "(no report)"
    if len(report) > REPORT_CHARS:
        report = report[:REPORT_CHARS] + " [report truncated]"
    return SubResult(report, result.status, result.turns, child.usage.cost, result.error)


LIMIT_REPORT = ("You have reached your step, time or cost limit, so stop investigating now. Reply with "
                "your report of what you found so far, in the format you were asked for. Say which "
                "checks you did not get to. No tool calls.")


async def final_report(child: Agent) -> str:
    """One last call with tools disabled, so a sub-agent cut off by its limits still reports.

    It is recorded against the budget but not checked, so it may go slightly over the cap;
    the history is a cache hit, so it costs about one short completion.
    """
    try:
        completion = await child.client.complete([*child.messages, {"role": "user", "content": LIMIT_REPORT}],
                                                 child._schemas, tool_choice="none")
    except Exception:
        return ""
    child.usage.add(completion.usage)
    child.budget.record(child.run_id, child.settings.model, child.settings.provider, completion.usage)
    return completion.content.strip()


def make_task_tool(parent: Agent) -> Tool:
    async def run(args: dict[str, Any], ctx: ToolContext) -> str:
        role = args.get("type") or "general"
        if role not in TOOL_ROLES:
            raise ToolError(f"type must be one of {', '.join(TOOL_ROLES)}")
        if not str(args.get("description") or "").strip():
            raise ToolError("description is empty: give the job a short (3-5 word) label")
        job = str(args.get("prompt") or "").strip()
        if not job:
            raise ToolError("prompt is empty: describe the job and what the report should contain")
        steps = min(int(args.get("max_steps") or DEFAULT_STEPS), MAX_STEPS)
        cap = min(float(args.get("max_cost") or DEFAULT_COST), MAX_COST)
        allowed = READ_ONLY_TOOLS if role in ("explore", "reviewer") else None
        r = await run_subagent(parent, role, job, steps, cap, allowed)
        if r.status == "done":
            return r.report  # the sub-agent's final text
        return f"{r.header(role)}\n{r.report}"  # stopped early: say why, then what it had

    return Tool(
        "task",
        "Start a fresh sub-agent for a self-contained job and get back its final reply. It starts "
        "with an empty history (it does not see this conversation), so give it everything it needs "
        "in `prompt`. By default it has your tools (except this one) and runs without asking for "
        "approval. Optional types: explore (read-only: find files, read code, answer questions), "
        "worker (can edit and run commands), reviewer (read-only: check finished work against the "
        "requirements). Use it to keep large investigations out of your own context.",
        params(
            ["description", "prompt"],
            description={"type": "string", "description": "A short (3-5 word) label for the job"},
            prompt={"type": "string", "description": "The full job description and what to report"},
            type={"type": "string", "enum": list(TOOL_ROLES)},
            max_steps={"type": "integer", "description": f"Model calls allowed (default {DEFAULT_STEPS}, max {MAX_STEPS})"},
            max_cost={"type": "number", "description": f"USD allowed (default {DEFAULT_COST}, max {MAX_COST})"},
        ),
        run,
    )


async def review_gate(parent: Agent, claim: str) -> str | None:
    """Have a fresh verifier sub-agent check the work. Returns the note for the parent, or None."""
    task = next((m["content"] for m in parent.messages if m["role"] == "user"
                 and isinstance(m.get("content"), str)), "")
    if not task:
        return None
    run_cap = parent.settings.max_cost or 0.5
    cap = min(REVIEW_MAX_COST, REVIEW_SHARE * run_cap)
    job = REVIEW_JOB.format(task=task[:MAX_TASK_CHARS], claim=(claim or "(no claim given)")[:4000])
    try:
        r = await run_subagent(parent, "verifier", job, REVIEW_STEPS, cap, REVIEW_TOOLS, auto_approve=False)
    except Exception as e:  # a reviewer failure must never end the run
        parent.review_outcome = f"reviewer crashed: {type(e).__name__}: {e}"
        return None
    parent.review_outcome = r.header("verifier")
    if r.status == "error" or not r.report.strip() or r.report == "(no report)":
        parent.review_outcome += " (no usable report; fell back to self-check)"
        return None
    return REVIEW_NOTE.format(header=r.header("verifier"), report=r.report)
