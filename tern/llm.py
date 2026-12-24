"""Streaming chat-completions client for OpenRouter (or any OpenAI-compatible API).

Handles server-sent events, reassembles tool calls that arrive in fragments,
retries transient failures with exponential backoff, and reports token usage
and cost for each call.
"""

from __future__ import annotations

import asyncio
import json
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from .budget import Usage, compute_cost
from .config import Settings

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}
TextCallback = Callable[[str], None]


class LLMError(Exception):
    """A failure that retrying will not fix (bad request, auth, no credits)."""


class _Retryable(Exception):
    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON text, parsed by the agent so bad JSON becomes a tool error


@dataclass
class Completion:
    content: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    usage: Usage = field(default_factory=Usage)

    def to_message(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or None}
        if self.tool_calls:
            msg["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                for c in self.tool_calls
            ]
        return msg


class StreamAssembler:
    """Accumulates streamed chunks into one Completion."""

    def __init__(self) -> None:
        self.completion = Completion()
        self._calls: dict[int, dict[str, str]] = {}
        self.raw_usage: dict[str, Any] | None = None

    def feed(self, chunk: dict[str, Any], on_text: TextCallback | None = None,
             on_reasoning: TextCallback | None = None) -> None:
        if err := chunk.get("error"):
            raise _Retryable(f"error in stream: {err.get('message', err)}")
        if chunk.get("usage"):
            self.raw_usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if text := delta.get("content"):
                self.completion.content += text
                if on_text:
                    on_text(text)
            if reasoning := delta.get("reasoning") or delta.get("reasoning_content"):
                self.completion.reasoning += reasoning
                if on_reasoning:
                    on_reasoning(reasoning)
            for frag in delta.get("tool_calls") or []:
                slot = self._calls.setdefault(frag.get("index", 0), {"id": "", "name": "", "arguments": ""})
                if frag.get("id"):
                    slot["id"] = frag["id"]
                fn = frag.get("function") or {}
                slot["name"] += fn.get("name") or ""
                slot["arguments"] += fn.get("arguments") or ""
            if choice.get("finish_reason"):
                self.completion.finish_reason = choice["finish_reason"]

    def finish(self, settings: Settings) -> Completion:
        c = self.completion
        c.tool_calls = [
            ToolCall(id=s["id"] or f"call_{i}", name=s["name"], arguments=s["arguments"])
            for i, s in sorted(self._calls.items())
        ]
        u = self.raw_usage or {}
        c.usage = Usage(
            prompt_tokens=u.get("prompt_tokens", 0),
            cached_tokens=(u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0,
            completion_tokens=u.get("completion_tokens", 0),
            calls=1,
        )
        reported = u.get("cost")
        c.usage.cost = float(reported) if reported is not None else compute_cost(c.usage, settings.price)
        return c


class LLMClient:
    def __init__(self, settings: Settings, max_retries: int = 5, base_delay: float = 1.0,
                 network_patience: float = 900.0,
                 timeout: float = 300.0) -> None:
        self.settings = settings
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.network_patience = network_patience
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=20.0))

    async def aclose(self) -> None:
        await self._http.aclose()

    def build_body(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
                   tool_choice: str | None = None) -> dict[str, Any]:
        s = self.settings
        body: dict[str, Any] = {
            "model": s.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "usage": {"include": True},
            "max_tokens": s.max_output_tokens,
        }
        if tools:
            body["tools"] = tools
        if tool_choice:
            body["tool_choice"] = tool_choice
        if s.reasoning:
            body["reasoning"] = {"effort": s.reasoning}
        if s.provider:
            body["provider"] = {"order": [s.provider], "allow_fallbacks": False, "require_parameters": True}
        return body

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
                       on_text: TextCallback | None = None,
                       on_reasoning: TextCallback | None = None,
                       tool_choice: str | None = None) -> Completion:
        body = self.build_body(messages, tools, tool_choice)
        attempt, offline_tries, offline_waited = 0, 0, 0.0
        while True:
            try:
                return await self._stream_once(body, on_text, on_reasoning)
            except (httpx.ConnectError, httpx.ConnectTimeout) as e:
                # The request never reached the server (DNS, refused, no route): nothing was
                # billed, so ride out a network outage instead of failing the whole run.
                if offline_waited >= self.network_patience:
                    raise LLMError(f"network unreachable for {offline_waited:.0f}s: {e}") from e
                delay = min(self.base_delay * 2**offline_tries, 30.0 * self.base_delay)
                await asyncio.sleep(delay)
                offline_tries += 1
                offline_waited += delay
            except (_Retryable, httpx.TransportError) as e:
                if attempt >= self.max_retries:
                    raise LLMError(f"giving up after {attempt + 1} attempts: {e}") from e
                delay = getattr(e, "retry_after", None) or min(self.base_delay * 2**attempt, 30.0)
                await asyncio.sleep(delay * (0.75 + random.random() / 2))
                attempt += 1

    async def _stream_once(self, body: dict[str, Any], on_text: TextCallback | None,
                           on_reasoning: TextCallback | None) -> Completion:
        headers = {
            "Authorization": f"Bearer {self.settings.api_key}",
            "Content-Type": "application/json",
            "X-Title": "tern",
        }
        url = self.settings.base_url.rstrip("/") + "/chat/completions"
        asm = StreamAssembler()
        async with self._http.stream("POST", url, json=body, headers=headers) as resp:
            if resp.status_code != 200:
                text = (await resp.aread()).decode(errors="replace")[:500]
                msg = f"HTTP {resp.status_code}: {text}"
                if resp.status_code in RETRYABLE_STATUS:
                    raise _Retryable(msg, _retry_after(resp))
                raise LLMError(msg)
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue  # blank lines and ": keep-alive" comments
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                asm.feed(chunk, on_text, on_reasoning)
        completion = asm.finish(self.settings)
        if completion.finish_reason is None and not completion.content and not completion.tool_calls:
            raise _Retryable("empty response")
        return completion


def _retry_after(resp: httpx.Response) -> float | None:
    try:
        return min(float(resp.headers["retry-after"]), 60.0)
    except (KeyError, ValueError):
        return None
