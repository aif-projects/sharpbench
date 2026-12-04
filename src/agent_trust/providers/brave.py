from __future__ import annotations

import httpx

from agent_trust.harness.models import ProviderResponse, SearchResult, Task
from agent_trust.providers.base import ProviderAdapter

API_URL = "https://api.search.brave.com/res/v1/web/search"


class BraveAdapter(ProviderAdapter):
    name = "brave"
    cost_per_unit_usd = 0.005  # Base plan, $5.00 per 1k requests
    pricing_ref = "https://brave.com/search/api/, verified 2026-08-05 — $5/1k requests"

    def __init__(self) -> None:
        self._api_key = self.require_env(self.name, "BRAVE_API_KEY")

    def config(self) -> dict:
        return {**super().config(), "endpoint": API_URL, "params": {"count": 10}}

    async def run_task(self, task: Task, *, timeout_s: float) -> ProviderResponse:
        params = {"q": task.input["query"], "count": 10}
        request = {"method": "GET", "url": API_URL, "params": params}
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.get(
                API_URL,
                params=params,
                headers={
                    "X-Subscription-Token": self._api_key,
                    "Accept": "application/json",
                },
            )
            resp.raise_for_status()
            body = resp.json()

        results = [
            SearchResult(
                title=r.get("title", ""),
                url=r.get("url", ""),
                snippet=r.get("description", ""),
            )
            for r in body.get("web", {}).get("results", [])
        ]
        return ProviderResponse(request=request, raw_response=body, results=results)
