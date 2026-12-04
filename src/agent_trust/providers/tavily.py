from __future__ import annotations

import httpx

from agent_trust.harness.models import ProviderResponse, SearchResult, Task
from agent_trust.providers.base import ProviderAdapter

API_URL = "https://api.tavily.com/search"


class TavilyAdapter(ProviderAdapter):
    name = "tavily"
    cost_per_unit_usd = 0.008  # 1 credit per basic search, $0.008/credit pay-as-you-go
    pricing_ref = "https://www.tavily.com/pricing, verified 2026-08-05 — $0.008/credit pay-as-you-go, 1 credit per basic search"

    def __init__(self) -> None:
        self._api_key = self.require_env(self.name, "TAVILY_API_KEY")

    def config(self) -> dict:
        return {
            **super().config(),
            "endpoint": API_URL,
            "params": {"search_depth": "basic", "max_results": 10},
        }

    async def run_task(self, task: Task, *, timeout_s: float) -> ProviderResponse:
        payload = {"query": task.input["query"], "search_depth": "basic", "max_results": 10}
        request = {"method": "POST", "url": API_URL, "json": payload}
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.post(
                API_URL,
                json=payload,
                headers={"Authorization": f"Bearer {self._api_key}"},
            )
            resp.raise_for_status()
            body = resp.json()

        results = [
            SearchResult(
                title=r.get("title", ""),
                url=r.get("url", ""),
                snippet=r.get("content", ""),
            )
            for r in body.get("results", [])
        ]
        return ProviderResponse(request=request, raw_response=body, results=results)
