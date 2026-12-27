"""TinyFish Search (TinySearch) — web search at the API's defaults.

Written 2026-12-27 from the published API reference
(https://docs.tinyfish.ai/tinysearch/api/search). Registered, listed in no
category: listing waits on a trial of the web-search suite from the
benchmark host.

Trialled 2026-12-27 from a laptop into a scratch db: 50/50 ok on the
web-search suite, no 429, 7 to 10 results a call (493 in all), every snippet
non-empty at 28 to 200 characters (median 163). Snippets are short, as with
Brave and Serper; nothing here is marked `render: body`. Not measured: the
benchmark host, and judged quality.
"""

from __future__ import annotations

import httpx

from agent_trust.harness.models import ProviderResponse, SearchResult, Task
from agent_trust.providers.base import ProviderAdapter

API_URL = "https://api.search.tinyfish.ai"
ENV_VAR = "TINYFISH_API_KEY"


class TinyFishAdapter(ProviderAdapter):
    """TinySearch (`GET /`) with only a query, as an agent sends it.

    The API has no result-count parameter; one call returns up to ten
    results, the number every other web-search adapter here asks for. No
    `language` or `location` is forwarded, as in every other adapter, so the
    API's US/English default applies. `fetch` (page content) stays off: no
    other web-search adapter here pulls whole pages.
    """

    name = "tinyfish"
    cost_per_unit_usd = 0.005  # $5.00 / 1K calls
    pricing_ref = "https://www.tinyfish.ai/pricing, read 2026-12-27 — TinySearch $5.00/1K searches"
    # Not checked: the rate limit on the pricing page above against the
    # runner's eight in flight. Not measured from the benchmark host. Two in
    # flight is a placeholder until both are.
    max_concurrency = 2

    def __init__(self) -> None:
        self._api_key = self.require_env(self.name, ENV_VAR)

    def config(self) -> dict:
        return {**super().config(), "endpoint": API_URL, "params": {}}

    async def run_task(self, task: Task, *, timeout_s: float) -> ProviderResponse:
        params = {"query": task.input["query"]}
        request = {"method": "GET", "url": API_URL, "params": params}
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.get(API_URL, params=params, headers={"X-API-Key": self._api_key})
            resp.raise_for_status()
            body = resp.json()

        # The reference documents errors as 4xx/5xx, which raise_for_status
        # catches. It does not rule out an error in a 200, so a body with an
        # `error` key or no `results` list is a failure, not an empty answer
        # the judge would score.
        if (
            not isinstance(body, dict)
            or "error" in body
            or not isinstance(body.get("results"), list)
        ):
            raise RuntimeError(f"{self.name} returned no results list: {str(body)[:200]}")
        results = [
            SearchResult(
                title=r.get("title") or "",
                url=r.get("url") or "",
                snippet=r.get("snippet") or "",
            )
            for r in body["results"]
        ]
        return ProviderResponse(request=request, raw_response=body, results=results)
