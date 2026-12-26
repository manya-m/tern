"""Settings, read from environment variables and overridden by CLI flags."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash-1214"
DEFAULT_PROVIDER = "stepfun/fp8"
TOTAL_BUDGET_USD = 45.0
REASONING_LEVELS = ("low", "medium", "high")
BENCH_TRIAL_MAX_USD = 0.50


@dataclass(frozen=True)
class Price:
    """USD per million tokens."""

    input: float
    output: float
    cached_input: float


# Fallback prices, used only when the API response carries no cost.
# Checked on the OpenRouter endpoints API on 2026-12-22.
PRICES: dict[tuple[str, str], Price] = {
    (DEFAULT_MODEL, "siliconflow/fp8"): Price(0.075, 0.30, 0.0015),
    (DEFAULT_MODEL, "deepseek"): Price(0.15, 0.60, 0.003),
    (DEFAULT_MODEL, "stepfun/fp8"): Price(0.075, 0.30, 0.0015),
    (DEFAULT_MODEL, "pareto-inference/fp8"): Price(0.075, 0.30, 0.0015),
    (DEFAULT_MODEL, "deepinfra/fp8"): Price(0.098, 0.294, 0.00294),
}
UNKNOWN_PRICE = Price(1.0, 4.0, 1.0)  # deliberately pessimistic


_fetched: dict[tuple[str, str], Price] = {}


def fetch_price(model: str, provider: str) -> Price | None:
    """Look a price up on OpenRouter's public endpoints API (no key needed).

    With no provider pinned, take the most expensive endpoint so estimates stay safe.
    """
    import httpx

    try:
        r = httpx.get(f"https://openrouter.ai/api/v1/models/{model}/endpoints", timeout=15)
        endpoints = r.json()["data"]["endpoints"]
    except Exception:
        return None
    prices = []
    for e in endpoints:
        if provider and e.get("tag") != provider:
            continue
        p = e.get("pricing") or {}
        try:
            prompt, completion = float(p["prompt"]) * 1e6, float(p["completion"]) * 1e6
            cached = float(p.get("input_cache_read") or p["prompt"]) * 1e6
        except (KeyError, TypeError, ValueError):
            continue
        prices.append(Price(prompt, completion, cached))
    if not prices:
        return None
    return max(prices, key=lambda x: x.output + x.input)


def price_for(model: str, provider: str, base_url: str = DEFAULT_BASE_URL) -> Price:
    key = (model, provider)
    if key in PRICES:
        return PRICES[key]
    if key not in _fetched and base_url.startswith("https://openrouter.ai"):
        if (found := fetch_price(model, provider)) is not None:
            _fetched[key] = found
    return _fetched.get(key, UNKNOWN_PRICE)


def tern_home() -> Path:
    return Path(os.environ.get("TERN_HOME", Path.home() / ".tern"))


@dataclass
class Settings:
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    provider: str = DEFAULT_PROVIDER  # empty string = let the router choose
    api_key: str = field(default="", repr=False)
    total_budget: float = TOTAL_BUDGET_USD
    max_cost: float | None = None  # per-run cap in USD
    time_limit: float | None = None  # per-run cap in seconds
    max_output_tokens: int = 16_000
    subagents: bool = False  # the `task` tool
    rlm: bool = False  # the `rlm_query` tool
    review_gate: bool = False  # finish gate uses an independent verifier sub-agent
    web: bool = False  # web_search / web_fetch; the CLI turns it on, benchmark runs never do
    firecrawl_key: str | None = field(default=None, repr=False)
    sub_model: str | None = None  # model for sub-agents; None = the main model
    sub_provider: str = ""  # provider for sub_model when it differs ("" = router chooses)
    vision_model: str | None = None  # None = the main model reads images itself
    vision_provider: str = ""
    reasoning: str | None = None  # low | medium | high, sent as OpenRouter's reasoning.effort
    finish_gate: bool = False  # on for headless and benchmark runs
    compact_at_tokens: int = 150_000  # summarise old history when a call's context reaches this
    auto_approve: bool = False

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ
        return cls(
            base_url=env.get("TERN_BASE_URL", DEFAULT_BASE_URL),
            model=env.get("TERN_MODEL", DEFAULT_MODEL),
            provider=env.get("TERN_PROVIDER", DEFAULT_PROVIDER),
            api_key=env.get("OPENROUTER_API_KEY", ""),
            total_budget=float(env.get("TERN_TOTAL_BUDGET", TOTAL_BUDGET_USD)),
            compact_at_tokens=int(env.get("TERN_COMPACT_AT", 150_000)),
            finish_gate=env.get("TERN_FINISH_GATE", "") == "1",
            reasoning=env.get("TERN_REASONING") or None,
            subagents=env.get("TERN_SUBAGENTS", "") == "1",
            rlm=env.get("TERN_RLM", "") == "1",
            review_gate=env.get("TERN_REVIEW_GATE", "") == "1",
            firecrawl_key=env.get("FIRECRAWL_API_KEY") or None,
            sub_model=env.get("TERN_SUB_MODEL") or None,
            sub_provider=env.get("TERN_SUB_PROVIDER", ""),
            vision_model=env.get("TERN_VISION_MODEL") or None,
            vision_provider=env.get("TERN_VISION_PROVIDER", ""),
        )

    @property
    def price(self) -> Price:
        return price_for(self.model, self.provider, self.base_url)
