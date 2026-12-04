from __future__ import annotations

import httpx

from agent_trust.harness.models import Document, ProviderResponse, Task
from agent_trust.providers.base import ProviderAdapter

API_BASE = "https://r.jina.ai/"


class JinaAdapter(ProviderAdapter):
    """Jina Reader: prefix a URL with r.jina.ai and get clean markdown back.

    Billed per token rather than per page, so the per-call figure is a typical
    page rather than a published per-call rate — flagged in `pricing_ref` the
    same way perplexity's is.
    """

    name = "jina"
    cost_per_unit_usd = 0.0002  # token-billed; ~a typical article at published rates
    pricing_ref = "https://jina.ai/reader, verified 2026-08-05 — approximate: $0.02/M output tokens, ~a 5-10k-token article per call"

    def __init__(self) -> None:
        self._api_key = self.require_env(self.name, "JINA_API_KEY")

    def config(self) -> dict:
        return {**super().config(), "endpoint": API_BASE, "params": {"accept": "application/json"}}

    async def run_task(self, task: Task, *, timeout_s: float) -> ProviderResponse:
        url = task.input["url"]
        target = f"{API_BASE}{url}"
        request = {"method": "GET", "url": target}
        async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=True) as client:
            resp = await client.get(
                target,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Accept": "application/json",
                },
            )
            resp.raise_for_status()
            body = resp.json()

        data = body.get("data") or {}
        document = Document(
            url=data.get("url") or url,
            content=data.get("content") or "",
            title=data.get("title") or "",
            status_code=body.get("status"),
        )
        return ProviderResponse(request=request, raw_response=body, results=[document])
