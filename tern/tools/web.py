"""web_search and web_fetch, for interactive use only (never added in benchmark mode).

Search uses Firecrawl (FIRECRAWL_API_KEY). Fetch uses Firecrawl's scraper when
the key is set, and a plain HTTP GET with crude HTML-to-text otherwise. Both
need approval: a query or URL can carry data out of the machine.
"""

from __future__ import annotations

import html
import re
from typing import Any

import httpx

from .base import Tool, ToolContext, ToolError, params

FIRECRAWL = "https://api.firecrawl.dev/v2"
MAX_PAGE_CHARS = 60_000
TIMEOUT = 45.0


def html_to_text(page: str) -> str:
    page = re.sub(r"(?is)<(script|style|noscript|svg|head)\b.*?</\1>", " ", page)
    page = re.sub(r"(?i)<br\s*/?>|</(p|div|li|tr|h[1-6]|pre|section|article)>", "\n", page)
    page = html.unescape(re.sub(r"<[^>]+>", " ", page))
    page = re.sub(r"[ \t\r\f\v]+", " ", page)
    page = "\n".join(line.strip() for line in page.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", page).strip()


def _check_url(url: str) -> str:
    url = url.strip()
    if not re.match(r"https?://[^\s/]+", url):
        raise ToolError("url must start with http:// or https://")
    return url


def web_tools(api_key: str | None, base: str = FIRECRAWL) -> list[Tool]:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    async def search(args: dict[str, Any], ctx: ToolContext) -> str:
        if not api_key:
            raise ToolError("web search needs FIRECRAWL_API_KEY in the environment")
        query = str(args["query"]).strip()
        limit = max(1, min(int(args.get("limit") or 5), 10))
        async with httpx.AsyncClient(timeout=TIMEOUT) as c:
            r = await c.post(f"{base}/search", headers=headers, json={"query": query, "limit": limit})
        if r.status_code != 200:
            raise ToolError(f"search failed: HTTP {r.status_code}")
        data = r.json().get("data") or {}
        results = data.get("web") or [] if isinstance(data, dict) else data
        if not results:
            return f"No results for {query!r}"
        return "\n\n".join(f"{i}. {x.get('title') or '(no title)'}\n   {x.get('url')}\n   {x.get('description') or ''}"
                           for i, x in enumerate(results, 1))

    async def fetch(args: dict[str, Any], ctx: ToolContext) -> str:
        url = _check_url(str(args["url"]))
        async with httpx.AsyncClient(timeout=TIMEOUT, follow_redirects=True) as c:
            if api_key:
                r = await c.post(f"{base}/scrape", headers=headers,
                                 json={"url": url, "formats": ["markdown"], "onlyMainContent": True})
                if r.status_code != 200:
                    raise ToolError(f"fetch failed: HTTP {r.status_code}")
                text = (r.json().get("data") or {}).get("markdown") or ""
            else:
                r = await c.get(url, headers={"User-Agent": "tern/0.1"})
                if r.status_code >= 400:
                    raise ToolError(f"fetch failed: HTTP {r.status_code}")
                ctype = r.headers.get("content-type", "")
                if not ctype.startswith(("text/", "application/json", "application/xml")):
                    raise ToolError(f"{url} is {ctype or 'unknown content'}, not text")
                text = html_to_text(r.text) if "html" in ctype else r.text
        if len(text) > MAX_PAGE_CHARS:
            text = text[:MAX_PAGE_CHARS] + f"\n[... page cut at {MAX_PAGE_CHARS:,} characters]"
        return f"[{url}]\n{text or '(empty page)'}"

    return [
        Tool("web_search", "Search the web. Returns titles, URLs and snippets.",
             params(["query"], query={"type": "string"},
                    limit={"type": "integer", "description": "results, 1-10 (default 5)"}),
             search),
        Tool("web_fetch", "Fetch a web page and return its main text (markdown when available).",
             params(["url"], url={"type": "string"}), fetch),
    ]
