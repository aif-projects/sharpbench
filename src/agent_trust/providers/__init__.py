"""Provider adapter registry.

Adding a provider = writing one adapter class and registering it here.
"""

from __future__ import annotations

from agent_trust.providers.base import ProviderAdapter, MissingAPIKeyError
from agent_trust.providers.brave import BraveAdapter
from agent_trust.providers.brightdata import BrightDataAdapter
from agent_trust.providers.exa import ExaAdapter
from agent_trust.providers.firecrawl import FirecrawlAdapter
from agent_trust.providers.jina import JinaAdapter
from agent_trust.providers.scrapingbee import ScrapingBeeAdapter
from agent_trust.providers.mock import MockAdapter
from agent_trust.providers.nimble import NimbleExtractAdapter, NimbleSearchAdapter
from agent_trust.providers.octen import (
    OctenExtractAdapter,
    OctenPremierAdapter,
    OctenSearchAdapter,
)
from agent_trust.providers.perplexity import PerplexityAdapter
from agent_trust.providers.sandboxes import (
    DaytonaAdapter,
    E2BAdapter,
    ModalAdapter,
    RunloopAdapter,
)
from agent_trust.providers.serper import SerperAdapter
from agent_trust.providers.tavily import TavilyAdapter
from agent_trust.providers.tinyfish import TinyFishAdapter

# One flat registry across categories — provider names are globally unique, and
# the category YAML decides which ones it runs.
REGISTRY: dict[str, type[ProviderAdapter]] = {
    # web-search
    "brave": BraveAdapter,
    "tavily": TavilyAdapter,
    "serper": SerperAdapter,
    "exa": ExaAdapter,
    "perplexity": PerplexityAdapter,
    "nimble": NimbleSearchAdapter,
    "octen": OctenSearchAdapter,
    # registered, in no category: one row per provider, and the runner
    # cannot pace its 2 QPS limit (see the adapter)
    "octen-premier": OctenPremierAdapter,
    # registered, in no category until the web-search suite has been
    # trialled from the benchmark host
    "tinyfish": TinyFishAdapter,
    # scraping
    "firecrawl": FirecrawlAdapter,
    "jina": JinaAdapter,
    "scrapingbee": ScrapingBeeAdapter,
    "brightdata": BrightDataAdapter,
    "nimble-extract": NimbleExtractAdapter,
    "octen-extract": OctenExtractAdapter,
    # code-execution
    "e2b": E2BAdapter,
    "daytona": DaytonaAdapter,
    "modal": ModalAdapter,
    "runloop": RunloopAdapter,
}

# Deterministic fake providers: let the harness be exercised end-to-end
# (including error/timeout paths) with no keys and no network.
MOCK_PROFILES = ("mock-fast", "mock-slow", "mock-flaky")


def build_adapter(name: str) -> ProviderAdapter:
    if name in MOCK_PROFILES:
        return MockAdapter(name)
    if name not in REGISTRY:
        known = sorted([*REGISTRY, *MOCK_PROFILES])
        raise KeyError(f"Unknown provider {name!r}. Known providers: {', '.join(known)}")
    return REGISTRY[name]()


__all__ = ["REGISTRY", "MOCK_PROFILES", "build_adapter", "ProviderAdapter", "MissingAPIKeyError"]
