from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tern.tools.base import ToolError
from tern.tools.web import html_to_text, web_tools

from .conftest import run


class FakeWeb(BaseHTTPRequestHandler):
    seen: list[tuple[str, dict, str]] = []

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeWeb.seen.append((self.path, body, self.headers.get("Authorization", "")))
        if self.path == "/search":
            self._send(200, json.dumps({"success": True, "data": {"web": [
                {"title": "Tern", "url": "https://x.test/tern", "description": "a seabird"}]}}))
        elif self.path == "/scrape":
            self._send(200, json.dumps({"data": {"markdown": "# Terns\nThey fly far."}}))

    def do_GET(self):
        if self.path == "/page":
            self._send(200, "<html><head><style>x{}</style></head><body><h1>Hi</h1><p>A &amp; B</p>"
                            "<script>evil()</script></body></html>", "text/html; charset=utf-8")
        elif self.path == "/bin":
            self._send(200, "xx", "application/octet-stream")
        else:
            self._send(404, "no")


@pytest.fixture
def web():
    FakeWeb.seen = []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeWeb)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def _tools(key, base):
    return {t.name: t for t in web_tools(key, base)}


def test_search_and_scrape_with_key(web):
    t = _tools("fc-test", web)
    out = run(t["web_search"].run({"query": "tern bird", "limit": 50}, None))
    assert "1. Tern\n   https://x.test/tern\n   a seabird" in out
    assert FakeWeb.seen[0] == ("/search", {"query": "tern bird", "limit": 10}, "Bearer fc-test")
    out = run(t["web_fetch"].run({"url": "https://example.test/a"}, None))
    assert out == "[https://example.test/a]\n# Terns\nThey fly far."
    assert not t["web_search"].read_only and not t["web_fetch"].read_only


def test_fetch_without_key_uses_plain_http(web):
    t = _tools(None, web)
    out = run(t["web_fetch"].run({"url": f"{web}/page"}, None))
    assert "Hi" in out and "A & B" in out and "evil" not in out and "x{}" not in out
    with pytest.raises(ToolError, match="not text"):
        run(t["web_fetch"].run({"url": f"{web}/bin"}, None))
    with pytest.raises(ToolError, match="HTTP 404"):
        run(t["web_fetch"].run({"url": f"{web}/missing"}, None))
    with pytest.raises(ToolError, match="needs FIRECRAWL_API_KEY"):
        run(t["web_search"].run({"query": "x"}, None))
    with pytest.raises(ToolError, match="must start with http"):
        run(t["web_fetch"].run({"url": "file:///etc/passwd"}, None))


def test_html_to_text():
    assert html_to_text("<p>a</p><p>b<br>c</p>") == "a\nb\nc"
    assert html_to_text("<div>x</div>\n\n\n\n<div>y</div>") == "x\n\ny"


def test_web_tools_on_in_cli_off_in_benchmark(api, settings, workdir, monkeypatch):
    from tern.cli import parse_args, settings_from
    assert settings_from(parse_args([])).web is True
    assert settings_from(parse_args(["--no-web"])).web is False
    from pathlib import Path
    import tern
    agent_src = (Path(tern.__file__).parent / "bench" / "harbor_agent.py").read_text()
    assert "settings.web = False" in agent_src
