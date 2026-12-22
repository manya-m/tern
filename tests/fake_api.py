"""A local stand-in for the OpenRouter chat-completions endpoint.

Tests queue up scripted replies; each request pops the next one. Every request
body is recorded so tests can check what the client sent.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


@dataclass
class Reply:
    status: int = 200
    chunks: list[dict[str, Any]] = field(default_factory=list)
    body: str = ""  # for non-200 replies
    delay: float = 0.0
    headers: dict[str, str] = field(default_factory=dict)
    raw_lines: list[str] | None = None  # sent instead of chunks, verbatim


def text_reply(text: str, *, pieces: int = 3, usage: dict[str, Any] | None = None) -> Reply:
    step = max(len(text) // pieces, 1)
    chunks = [_delta({"content": text[i : i + step]}) for i in range(0, len(text), step)]
    chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    chunks.append({"choices": [], "usage": usage or default_usage()})
    return Reply(chunks=chunks)


def tool_reply(*calls: tuple[str, str, dict[str, Any] | str], usage: dict[str, Any] | None = None,
               text: str = "") -> Reply:
    """calls: (id, name, args). Arguments are streamed in small fragments."""
    chunks: list[dict[str, Any]] = []
    if text:
        chunks.append(_delta({"content": text}))
    for index, (call_id, name, args) in enumerate(calls):
        raw = args if isinstance(args, str) else json.dumps(args)
        chunks.append(_delta({"tool_calls": [{"index": index, "id": call_id, "type": "function",
                                              "function": {"name": name, "arguments": ""}}]}))
        for i in range(0, len(raw), 7):
            chunks.append(_delta({"tool_calls": [{"index": index, "function": {"arguments": raw[i : i + 7]}}]}))
    chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
    chunks.append({"choices": [], "usage": usage or default_usage()})
    return Reply(chunks=chunks)


def default_usage(prompt: int = 1000, cached: int = 600, completion: int = 50,
                  cost: float | None = 0.0001) -> dict[str, Any]:
    u: dict[str, Any] = {"prompt_tokens": prompt, "completion_tokens": completion,
                         "prompt_tokens_details": {"cached_tokens": cached}}
    if cost is not None:
        u["cost"] = cost
    return u


def _delta(delta: dict[str, Any]) -> dict[str, Any]:
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]}


class FakeAPI:
    def __init__(self) -> None:
        self.replies: list[Reply] = []
        self.requests: list[dict[str, Any]] = []
        self.auth_headers: list[str] = []
        api = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", 0))
                api.requests.append(json.loads(self.rfile.read(length)))
                api.auth_headers.append(self.headers.get("Authorization", ""))
                reply = api.replies.pop(0) if api.replies else Reply(500, body="no reply queued")
                if reply.delay:
                    time.sleep(reply.delay)
                if reply.status != 200:
                    self.send_response(reply.status)
                    for k, v in reply.headers.items():
                        self.send_header(k, v)
                    self.send_header("Content-Length", str(len(reply.body)))
                    self.end_headers()
                    self.wfile.write(reply.body.encode())
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                lines = reply.raw_lines if reply.raw_lines is not None else (
                    [": OPENROUTER PROCESSING"] + [f"data: {json.dumps(c)}" for c in reply.chunks]
                    + ["data: [DONE]"])
                for line in lines:
                    self.wfile.write((line + "\n\n").encode())
                    self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/api/v1"

    def queue(self, *replies: Reply) -> None:
        self.replies.extend(replies)

    def start(self) -> FakeAPI:
        self.thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
