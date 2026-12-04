"""Nimble (nimbleway.com) — one vendor, two categories.

Nimble sells a Search API and an Extract API off one key, so both adapters
live here. Registry names must be globally unique, hence `nimble` (web-search)
and `nimble-extract` (scraping).
"""

from __future__ import annotations

import httpx

from agent_trust.harness.models import Document, ProviderResponse, SearchResult, Task
from agent_trust.providers.base import ProviderAdapter

SEARCH_URL = "https://sdk.nimbleway.com/v2/search"
EXTRACT_URL = "https://sdk.nimbleway.com/v2/extract"
ENV_VAR = "NIMBLE_API_KEY"


class NimbleSearchAdapter(ProviderAdapter):
    """Nimble Search at `search_depth: standard` — the API's default.

    `standard` is Nimble's own recommendation for grounding a Q&A agent
    (docs: "How to Evaluate Search APIs") and returns richer text than `lite`,
    making it the comparison point for tavily `basic` and exa highlights.
    `lite` ($1.10/1k, links and short snippets) is closer to serper, but it is
    not what an agent gets when it omits the parameter. `full_content` stays
    off: no other web-search adapter here pulls whole pages, and it adds
    $1/1k per URL. `locale`/`country` keep their defaults (en/US) — no other
    adapter here forwards a task's `language`, so neither does this one.
    """

    name = "nimble"
    cost_per_unit_usd = 0.005  # $5.00 / 1K inputs at search_depth=standard
    pricing_ref = "https://docs.nimbleway.com/nimble-sdk/admin/pricing, verified 2026-11-09 — $5.00/1K inputs at search_depth=standard (lite $1.10/1K), successful requests only"
    # Nimble limits Search to 10 requests/second per account, counted in
    # one-second windows (docs: nimble-sdk/admin/rate-limits, read 2026-11-20).
    # At ~0.7 s per call the runner's full-batch burst reached 13-17 starts in
    # a second on the first nightly (2026-11-20, batch 942032273416) and 11 of
    # 50 calls came back 429. Four in flight is ~6 req/s steady — under the
    # documented limit with room for window-boundary jitter, and still far
    # above the one call an agent makes at selection time.
    max_concurrency = 4

    def __init__(self) -> None:
        self._api_key = self.require_env(self.name, ENV_VAR)

    def config(self) -> dict:
        return {
            **super().config(),
            "endpoint": SEARCH_URL,
            "params": {"search_depth": "standard", "max_results": 10},
        }

    async def run_task(self, task: Task, *, timeout_s: float) -> ProviderResponse:
        payload = {"query": task.input["query"], "search_depth": "standard", "max_results": 10}
        request = {"method": "POST", "url": SEARCH_URL, "json": payload}
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.post(
                SEARCH_URL, json=payload, headers={"Authorization": f"Bearer {self._api_key}"}
            )
            resp.raise_for_status()
            body = resp.json()

        results = [
            SearchResult(
                title=r.get("title") or "",
                url=r.get("url") or "",
                # `description` carries the depth-dependent text; `content` is
                # the full scraped page and is "" unless full_content was set
                snippet=r.get("description") or "",
            )
            for r in body.get("results") or []
        ]
        return ProviderResponse(request=request, raw_response=body, results=results)


class NimbleExtractAdapter(ProviderAdapter):
    """Nimble Extract, markdown out, `driver: auto`.

    The API's bare default is `vx6` (plain HTTP, no JS). `auto` is what Nimble
    recommends for an unknown site mix: it starts on the cheapest driver and
    escalates through rendering and stealth only when a fetch fails, at the
    same $1/1k price — so a JS-only page is not scored as an empty one.
    `max` (every driver raced, $2.50/1k) is the premium option and not used.
    `markdown_backend` stays at the API default, `full_page`. Measured
    2026-11-09 on the 16-task suite: `main_content` (Readability first) strips
    nav chrome but also drops data tables — the tz-database table came back as
    7 KB of intro prose — and scored 0.71 quality vs full_page's 0.78. The cost
    of full_page, measured the same day, is that the two largest table pages
    (sc-011 IANA, sc-013 tz list) never return inside 90 s; that is the
    provider's behavior under the shared timeout and stays in reliability.
    The markdown is Nimble's own conversion, the same reason scrapingbee runs
    with `return_page_markdown`: we score their extraction, not ours.
    """

    name = "nimble-extract"
    cost_per_unit_usd = 0.001  # $1.00 / 1K URLs, Extraction Tools
    markdown_backend = "full_page"
    pricing_ref = "https://docs.nimbleway.com/nimble-sdk/admin/pricing, verified 2026-11-09 — Extraction Tools $1.00/1K URLs (max driver $2.50/1K, not used), successful requests only"

    def __init__(self) -> None:
        self._api_key = self.require_env(self.name, ENV_VAR)

    def config(self) -> dict:
        params = {"formats": ["markdown"], "driver": "auto", "markdown_backend": self.markdown_backend}
        return {**super().config(), "endpoint": EXTRACT_URL, "params": params}

    async def run_task(self, task: Task, *, timeout_s: float) -> ProviderResponse:
        url = task.input["url"]
        payload = {
            "url": url,
            "formats": ["markdown"],
            "driver": "auto",
            "markdown_backend": self.markdown_backend,
        }
        request = {"method": "POST", "url": EXTRACT_URL, "json": payload}
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.post(
                EXTRACT_URL, json=payload, headers={"Authorization": f"Bearer {self._api_key}"}
            )
            resp.raise_for_status()
            body = resp.json()

        # HTTP 200 with status "failed" is a provider failure, not an empty page
        if body.get("status") == "failed":
            raise RuntimeError(f"nimble extract failed: {body.get('error') or body.get('status_code')}")
        data = body.get("data") or {}
        document = Document(
            url=body.get("url") or url,
            content=data.get("markdown") or "",
            title="",
            status_code=body.get("status_code"),
        )
        return ProviderResponse(request=request, raw_response=body, results=[document])
