from __future__ import annotations

import pytest

from tern.config import Price
from tern.llm import LLMClient, LLMError

from .conftest import run
from .fake_api import Reply, default_usage, text_reply, tool_reply


def client(settings) -> LLMClient:
    return LLMClient(settings, base_delay=0.01)


async def _complete(settings, **kw):
    c = client(settings)
    try:
        return await c.complete([{"role": "user", "content": "hi"}], [], **kw)
    finally:
        await c.aclose()


def test_streams_text_and_reports_usage(api, settings):
    api.queue(text_reply("Hello there, world", usage=default_usage(1200, 1000, 30, cost=0.00042)))
    seen: list[str] = []
    c = run(_complete(settings, on_text=seen.append))
    assert c.content == "Hello there, world"
    assert "".join(seen) == c.content and len(seen) > 1
    assert c.finish_reason == "stop"
    assert (c.usage.prompt_tokens, c.usage.cached_tokens, c.usage.completion_tokens) == (1200, 1000, 30)
    assert c.usage.cost == pytest.approx(0.00042)


def test_reassembles_fragmented_tool_calls(api, settings):
    api.queue(tool_reply(("c1", "read_file", {"path": "a.py"}),
                         ("c2", "bash", {"command": "echo 'x y z' && ls -la /tmp"})))
    c = run(_complete(settings))
    assert [(t.id, t.name) for t in c.tool_calls] == [("c1", "read_file"), ("c2", "bash")]
    assert c.tool_calls[1].arguments == '{"command": "echo \'x y z\' && ls -la /tmp"}'
    msg = c.to_message()
    assert msg["tool_calls"][0]["function"]["arguments"] == '{"path": "a.py"}'


def test_request_pins_provider_without_fallbacks(api, settings):
    settings.model, settings.provider = "some/model", "siliconflow/fp8"
    api.queue(text_reply("ok"))
    run(_complete(settings))
    body = api.requests[0]
    assert body["model"] == "some/model"
    assert body["provider"] == {"order": ["siliconflow/fp8"], "allow_fallbacks": False,
                                "require_parameters": True}
    assert body["stream"] is True and body["usage"] == {"include": True}
    assert api.auth_headers[0] == "Bearer test-key"


def test_empty_provider_lets_router_choose(api, settings):
    settings.provider = ""
    api.queue(text_reply("ok"))
    run(_complete(settings))
    assert "provider" not in api.requests[0]


@pytest.mark.parametrize("status", [429, 500, 502, 503])
def test_retries_transient_http_errors(api, settings, status):
    api.queue(Reply(status, body="busy"), Reply(status, body="busy"), text_reply("finally"))
    assert run(_complete(settings)).content == "finally"
    assert len(api.requests) == 3


def test_retries_error_inside_stream(api, settings):
    api.queue(Reply(raw_lines=['data: {"error": {"message": "provider overloaded"}}']), text_reply("ok"))
    assert run(_complete(settings)).content == "ok"


def test_retries_empty_stream(api, settings):
    api.queue(Reply(raw_lines=[]), text_reply("ok"))
    assert run(_complete(settings)).content == "ok"


def test_gives_up_after_max_retries(api, settings):
    api.queue(*[Reply(503, body="down")] * 6)
    with pytest.raises(LLMError, match="giving up after 6 attempts"):
        run(_complete(settings))


def test_does_not_retry_client_errors(api, settings):
    api.queue(Reply(401, body='{"error": "bad key"}'), text_reply("never"))
    with pytest.raises(LLMError, match="HTTP 401"):
        run(_complete(settings))
    assert len(api.requests) == 1


def test_computes_cost_when_api_does_not_report_it(api, settings, monkeypatch):
    monkeypatch.setattr(type(settings), "price", property(lambda s: Price(1.0, 2.0, 0.1)))
    api.queue(text_reply("ok", usage=default_usage(1_000_000, 400_000, 1_000_000, cost=None)))
    c = run(_complete(settings))
    # 600k uncached * $1/M + 400k cached * $0.1/M + 1M out * $2/M
    assert c.usage.cost == pytest.approx(0.6 + 0.04 + 2.0)


def test_reasoning_effort_is_sent_only_when_set(api, settings):
    api.queue(text_reply("a"), text_reply("b"))
    run(_complete(settings))
    settings.reasoning = "high"
    run(_complete(settings))
    assert "reasoning" not in api.requests[0]
    assert api.requests[1]["reasoning"] == {"effort": "high"}


def test_rides_out_a_network_outage_then_gives_up(api, settings, monkeypatch):
    import httpx
    from tern.llm import LLMClient, LLMError
    client = LLMClient(settings, base_delay=0.01, network_patience=0.05)
    real = client._stream_once
    fails = {"n": 12}  # far more than max_retries (5): connection errors use their own budget

    async def flaky(*a, **k):
        if fails["n"] > 0:
            fails["n"] -= 1
            raise httpx.ConnectError("nodename nor servname provided")
        return await real(*a, **k)

    monkeypatch.setattr(client, "_stream_once", flaky)
    client.network_patience = 10.0
    api.queue(text_reply("back online"))
    c = run(client.complete([{"role": "user", "content": "hi"}], []))
    assert c.content == "back online" and fails["n"] == 0

    fails["n"] = 10**6
    client.network_patience = 0.05
    with pytest.raises(LLMError, match="network unreachable"):
        run(client.complete([{"role": "user", "content": "hi"}], []))
    run(client.aclose())
