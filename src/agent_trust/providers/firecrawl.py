from __future__ import annotations

import httpx

from agent_trust.harness.models import Document, ProviderResponse, Task
from agent_trust.providers.base import ProviderAdapter

API_URL = "https://api.firecrawl.dev/v2/scrape"

# Firecrawl serves from a 2-day cache by default, shared across its customers.
# The suite's URLs are popular pages re-scraped every 24 h, so on defaults
# nearly every call is a cache hit (measured 2026-11-25: 14 of 16, median
# 0.47 s against 1.63 s fresh). The other four scraping providers fetch fresh
# at that spacing, so the default would compare Firecrawl's cache with their
# scrapes. Pinned to 0 as a declared measurement condition, persisted in the
# config snapshot. Batches through 2026-11-25 ran on v1 with no maxAge and
# were cache hits: v1's docs give its default as 0, the service did not
# behave that way. PROJECT.md decisions log, 2026-11-25, has the measurements.
PARAMS = {"formats": ["markdown"], "maxAge": 0}


class FirecrawlAdapter(ProviderAdapter):
    """Firecrawl returns LLM-ready markdown for a URL.

    Cost is per credit and one scrape is one credit; the published per-credit
    price is recorded with every run. Flagged approximate in `pricing_ref`
    because it is derived from a monthly plan's credit allowance rather than a
    published per-call rate (see PROJECT.md open item #13).
    """

    name = "firecrawl"
    cost_per_unit_usd = 0.0032  # $16/mo for 5,000 credits, 1 credit per scrape
    pricing_ref = "https://www.firecrawl.dev/pricing, verified 2026-08-05 — approximate, derived from the Hobby plan's credit allowance"

    def __init__(self) -> None:
        self._api_key = self.require_env(self.name, "FIRECRAWL_API_KEY")

    def config(self) -> dict:
        return {**super().config(), "endpoint": API_URL, "params": dict(PARAMS)}

    async def run_task(self, task: Task, *, timeout_s: float) -> ProviderResponse:
        url = task.input["url"]
        payload = {"url": url, **PARAMS}
        request = {"method": "POST", "url": API_URL, "json": payload}
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.post(
                API_URL, json=payload, headers={"Authorization": f"Bearer {self._api_key}"}
            )
            resp.raise_for_status()
            body = resp.json()

        data = body.get("data") or {}
        metadata = data.get("metadata") or {}
        document = Document(
            url=metadata.get("sourceURL") or url,
            content=data.get("markdown") or "",
            title=metadata.get("title") or "",
            status_code=metadata.get("statusCode"),
        )
        return ProviderResponse(request=request, raw_response=body, results=[document])
