from __future__ import annotations

import httpx

from agent_trust.harness.models import ProviderResponse, SearchResult, Task
from agent_trust.providers.base import ProviderAdapter

API_URL = "https://google.serper.dev/search"


class SerperAdapter(ProviderAdapter):
    name = "serper"
    cost_per_unit_usd = 0.001  # $50 / 50k credits tier
    pricing_ref = "https://serper.dev, verified 2026-08-05 — $50/50k credits, 1 credit per <=10-result query"

    def __init__(self) -> None:
        self._api_key = self.require_env(self.name, "SERPER_API_KEY")

    def config(self) -> dict:
        return {**super().config(), "endpoint": API_URL, "params": {"num": 10}}

    async def run_task(self, task: Task, *, timeout_s: float) -> ProviderResponse:
        payload = {"q": task.input["query"], "num": 10}
        request = {"method": "POST", "url": API_URL, "json": payload}
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.post(
                API_URL,
                json=payload,
                headers={"X-API-KEY": self._api_key, "Content-Type": "application/json"},
            )
            resp.raise_for_status()
            body = resp.json()

        results = [
            SearchResult(
                title=r.get("title", ""),
                url=r.get("link", ""),
                snippet=r.get("snippet", ""),
            )
            for r in body.get("organic", [])
        ]
        return ProviderResponse(request=request, raw_response=body, results=results)
