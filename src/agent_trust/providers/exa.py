from __future__ import annotations

import httpx

from agent_trust.harness.models import ProviderResponse, SearchResult, Task
from agent_trust.providers.base import ProviderAdapter

API_URL = "https://api.exa.ai/search"


class ExaAdapter(ProviderAdapter):
    name = "exa"
    # $7/1k per search (up to 10 results) + $1/1k pages per content type — our
    # config requests highlights for 10 results, so one call bills ~$0.017.
    # The prior snapshot (0.005) predated verification and understated 3.4x.
    cost_per_unit_usd = 0.017
    pricing_ref = "https://exa.ai/docs/reference/pricing, verified 2026-08-05 — $7/1k search + 10 x $1/1k highlights pages for this adapter's config"

    def __init__(self) -> None:
        self._api_key = self.require_env(self.name, "EXA_API_KEY")

    def config(self) -> dict:
        return {
            **super().config(),
            "endpoint": API_URL,
            "params": {"numResults": 10, "contents": {"highlights": True}},
        }

    async def run_task(self, task: Task, *, timeout_s: float) -> ProviderResponse:
        payload = {
            "query": task.input["query"],
            "numResults": 10,
            "contents": {"highlights": True},
        }
        request = {"method": "POST", "url": API_URL, "json": payload}
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.post(
                API_URL,
                json=payload,
                headers={"x-api-key": self._api_key, "Content-Type": "application/json"},
            )
            resp.raise_for_status()
            body = resp.json()

        results = [
            SearchResult(
                title=r.get("title") or "",
                url=r.get("url", ""),
                snippet=" … ".join(r.get("highlights") or []),
            )
            for r in body.get("results", [])
        ]
        return ProviderResponse(request=request, raw_response=body, results=results)
