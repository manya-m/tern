"""Wiring: build a ready-to-run Agent from settings."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable

from .agent import Agent, Approver, Events, approve_all
from .budget import Budget, SpendLog
from .config import Settings, tern_home
from .exec import Exec, LocalExec
from .llm import LLMClient
from .prompt import build_system_prompt, gather_environment, read_project_notes
from .tools import Tool, ToolContext, default_tools


def spend_log() -> SpendLog:
    return SpendLog(tern_home() / "spend.jsonl")


async def build_agent(settings: Settings, *, cwd: str | None = None, exec: Exec | None = None,
                      state_dir: str | None = None, events: Events | None = None,
                      approver: Approver = approve_all, tools: list[Tool] | None = None,
                      extra_instructions: str | None = None,
                      tool_wrapper: Callable[[Tool], Tool] | None = None) -> Agent:
    cwd = cwd or os.getcwd()
    exec = exec or LocalExec(cwd)
    state_dir = state_dir or tempfile.mkdtemp(prefix="tern-")
    ctx = ToolContext(exec=exec, cwd=cwd, state_dir=state_dir)
    from .prompt import RLM_RULES, SUBAGENT_RULES

    extra_parts = [extra_instructions] if extra_instructions else []
    if settings.subagents:
        extra_parts.append(SUBAGENT_RULES)
    if settings.rlm:
        extra_parts.append(RLM_RULES)
    system_prompt = build_system_prompt(await gather_environment(ctx), await read_project_notes(ctx),
                                        "\n\n".join(extra_parts) or None)
    agent = Agent(
        settings=settings,
        client=LLMClient(settings),
        ctx=ctx,
        tools=tools if tools is not None else default_tools(),
        budget=Budget(spend_log(), settings.total_budget, settings.max_cost),
        system_prompt=system_prompt,
        approver=approver,
        events=events or Events(),
    )
    from .vision import make_view_image_tool

    extra = [make_view_image_tool(agent)]
    if settings.subagents:
        from .subagent import make_task_tool

        extra.append(make_task_tool(agent))
    if settings.web:
        from .tools.web import web_tools

        extra += web_tools(settings.firecrawl_key)
    if settings.rlm:
        from .rlm import make_rlm_tool

        extra.append(make_rlm_tool(agent))
    for tool in extra:
        agent.add_tool(tool)
    if settings.review_gate:
        from .subagent import review_gate

        agent.reviewer = review_gate
    if tool_wrapper is not None:
        agent.tools = [tool_wrapper(t) for t in agent.tools]
        agent._by_name = {t.name: t for t in agent.tools}
    return agent
