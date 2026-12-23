from __future__ import annotations

from tern.rlm import run_rlm
from tern.session import build_agent

from .conftest import run
from .fake_api import text_reply, tool_reply


def code(src: str):
    return text_reply(f"```python\n{src}\n```", pieces=1)


def _rlm(settings, workdir, context, question="q?", steps=6, cost=0.1, timeout=60.0):
    async def go():
        agent = await build_agent(settings, cwd=str(workdir))
        try:
            return agent, await run_rlm(agent, context, question, steps, cost, timeout)
        finally:
            await agent.client.aclose()
    return run(go())


def test_root_explores_with_code_and_sub_calls(api, settings, workdir):
    ctx = "\n".join(f"line {i}: {'needle=42' if i == 777 else 'hay'}" for i in range(2000))
    api.queue(
        code("print(len(context), context.count('needle'))"),
        code("i = context.index('needle')\nans = llm_query('What is the value? ' + context[i-20:i+20])\nprint(ans)"),
        text_reply("42"),  # the sub-model's answer
        code("FINAL(ans)"),
    )
    agent, r = _rlm(settings, workdir, ctx, "What is the needle value?")
    assert r.status == "done" and r.answer == "42" and r.steps == 3
    root_first = api.requests[0]
    assert "variable `context` (" in root_first["messages"][0]["content"]
    assert "tools" not in root_first
    # the root never receives the whole text, only what its code printed
    assert all(len(str(m["content"])) < 10_000 for r_ in api.requests for m in r_["messages"])
    assert "Output:\n" in api.requests[1]["messages"][-1]["content"]
    assert "needle=42" in api.requests[2]["messages"][0]["content"]  # sub-call saw the snippet
    assert r.usage.calls == 4 and agent.budget.run_spent == r.usage.cost


def test_batch_sub_calls_and_final_text(api, settings, workdir):
    api.queue(
        code("chunks = [context[i:i+10] for i in range(0, len(context), 10)]\nres = llm_query_batch(chunks)\nprint(res)"),
        text_reply("a"), text_reply("b"), text_reply("c"),
        text_reply("FINAL: three chunks"),
    )
    _, r = _rlm(settings, workdir, "x" * 30)
    assert r.answer == "three chunks" and r.usage.calls == 5


def test_sandbox_blocks_files_imports_and_escapes(api, settings, workdir):
    api.queue(
        code("import os\nprint(os.environ)"),
        code("print(().__class__.__bases__)"),
        code("print(open('/etc/hosts').read())"),
        code("import re\nprint(re.findall('b+', context))"),
        code("FINAL('ok')"),
    )
    _, r = _rlm(settings, workdir, "abbbc")
    outs = [req["messages"][-1]["content"] for req in api.requests[1:5]]
    assert "module 'os' is not available" in outs[0]
    assert outs[1].startswith("Refused") and outs[2].startswith("Refused")
    assert "['bbb']" in outs[3]
    assert r.answer == "ok"


def test_step_limit_and_timeout(api, settings, workdir):
    api.queue(*[code("print(1)") for _ in range(3)])
    _, r = _rlm(settings, workdir, "abc", steps=3)
    assert r.status == "steps" and r.answer is None

    api.queue(code("while True:\n    pass"))
    _, r = _rlm(settings, workdir, "abc", timeout=2.0)
    assert r.status == "timeout"


def test_cost_limit(api, settings, workdir):
    from .fake_api import default_usage
    settings.max_output_tokens = 100
    pricey = default_usage(cost=0.03)
    api.queue(*[text_reply("```python\nprint(1)\n```", pieces=1, usage=pricey) for _ in range(5)])
    _, r = _rlm(settings, workdir, "abc", cost=0.05)
    assert r.status == "budget" and r.usage.cost <= 0.06 + 1e-9


def test_rlm_tool_in_agent(api, settings, workdir):
    settings.rlm = True
    (workdir / "big.log").write_text("ERROR disk full\n" * 3 + "ok\n" * 100)
    api.queue(
        tool_reply(("c1", "rlm_query", {"path": "big.log", "question": "How many errors?"})),
        code("FINAL(context.count('ERROR'))"),
        text_reply("There are 3 errors."),
    )

    async def go():
        agent = await build_agent(settings, cwd=str(workdir))
        try:
            return await agent.run("count errors in big.log")
        finally:
            await agent.client.aclose()

    result = run(go())
    tool_msg = api.requests[2]["messages"][-1]["content"]
    assert tool_msg.startswith("[rlm_query on") and tool_msg.endswith("\n3")
    assert result.final_text == "There are 3 errors."
