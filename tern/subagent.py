"""The `task` tool: hand a self-contained job to a fresh sub-agent.

A sub-agent has its own history, step limit and cost limit, and returns only a
short report, so the parent's context stays small. Its spending is charged to
the parent's budget too, so it can never push a run past the parent's cap.
Sub-agents cannot start sub-agents.
"""

from __future__ import annotations

import copy
from dataclasses import replace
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
    "reviewer": ("Review the work described in your job and look for mistakes: unmet requirements, wrong "
                 "paths or formats, bugs, missing edge cases. You can only read files and search. List "
                 "concrete problems with evidence, or say clearly that you found none."),
}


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
    s = replace(parent, max_cost=cost_cap, time_limit=time_left, finish_gate=False, subagents=False, rlm=False)
    if parent.sub_model and parent.sub_model != parent.model:
        s.model, s.provider = parent.sub_model, parent.sub_provider
    return s


def make_task_tool(parent: Agent) -> Tool:
    async def run(args: dict[str, Any], ctx: ToolContext) -> str:
        from .agent import Agent  # import here: agent.py imports nothing from this module

        role = args.get("type") or "explore"
        if role not in ROLES:
            raise ToolError(f"type must be one of {', '.join(ROLES)}")
        job = str(args.get("prompt") or "").strip()
        if not job:
            raise ToolError("prompt is empty: describe the job and what the report should contain")
        steps = min(int(args.get("max_steps") or DEFAULT_STEPS), MAX_STEPS)
        cap = min(float(args.get("max_cost") or DEFAULT_COST), MAX_COST)

        allowed = READ_ONLY_TOOLS if role in ("explore", "reviewer") else None
        tools = [t for t in parent.tools if t.name != "task" and (allowed is None or t.name in allowed)]
        settings = child_settings(parent.settings, cap, parent.remaining_time())
        child_ctx = copy.copy(ctx)
        child_ctx.background_pids = ctx.background_pids  # shared, so the parent cleans them up
        child = Agent(
            settings=settings,
            client=LLMClient(settings),
            ctx=child_ctx,
            tools=tools,
            budget=SubBudget(parent.budget, cap),
            system_prompt=sub_prompt(parent.system_prompt, role),
            approver=parent.approver,
            max_turns=steps,
        )
        try:
            result = await child.run(job)
        finally:
            await child.client.aclose()
        parent.usage.add(child.usage)
        parent.subagent_runs += 1
        report = result.final_text.strip()
        if not report:  # stopped early: fall back to its last words
            report = next((m["content"] for m in reversed(child.messages)
                           if m["role"] == "assistant" and m.get("content")), "") or "(no report)"
        if len(report) > REPORT_CHARS:
            report = report[:REPORT_CHARS] + " [report truncated]"
        header = (f"[{role} sub-agent finished: {result.status}, {result.turns} steps, "
                  f"${child.usage.cost:.4f}{', ' + result.error if result.error else ''}]")
        return f"{header}\n{report}"

    return Tool(
        "task",
        "Start a fresh sub-agent for a self-contained job and get back only its short report. "
        "It does not see this conversation, so give it everything it needs in `prompt`. Types: "
        "explore (read-only: find files, read code, answer questions), worker (can edit and run "
        "commands: do one well-defined piece of work), reviewer (read-only: check finished work "
        "against the requirements). Use it to keep large investigations out of your own context.",
        params(
            ["prompt", "type"],
            prompt={"type": "string", "description": "The full job description and what to report"},
            type={"type": "string", "enum": list(ROLES)},
            max_steps={"type": "integer", "description": f"Model calls allowed (default {DEFAULT_STEPS}, max {MAX_STEPS})"},
            max_cost={"type": "number", "description": f"USD allowed (default {DEFAULT_COST}, max {MAX_COST})"},
        ),
        run,
    )
