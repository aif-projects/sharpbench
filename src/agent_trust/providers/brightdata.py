from __future__ import annotations

import httpx

from agent_trust.harness.models import Document, ProviderResponse, Task
from agent_trust.providers.base import ProviderAdapter

API_URL = "https://api.brightdata.com/request"


class BrightDataAdapter(ProviderAdapter):
    """Bright Data Web Unlocker, asked for markdown rather than raw HTML.

    Unlike every other adapter this needs a second piece of configuration: a
    *zone* name, created in the Bright Data dashboard and specific to the
    account. It is read from BRIGHTDATA_ZONE and is not a secret, but it is
    required, so it goes through the same missing-config path as a key.
    """

    name = "brightdata"
    cost_per_unit_usd = 0.0015  # ~$1.50/1k requests on the standard unlocker tier
    pricing_ref = "https://brightdata.com/pricing/web-unlocker, verified 2026-08-05 — $1.5/1k pay-as-you-go"

    def __init__(self) -> None:
        self._api_key = self.require_env(self.name, "BRIGHTDATA_API_KEY")
        self._zone = self.require_env(self.name, "BRIGHTDATA_ZONE")

    def config(self) -> dict:
        # the zone name is account configuration, not a secret — persisting it
        # keeps the run reproducible
        return {
            **super().config(),
            "endpoint": API_URL,
            "params": {"zone": self._zone, "data_format": "markdown"},
        }

    async def run_task(self, task: Task, *, timeout_s: float) -> ProviderResponse:
        url = task.input["url"]
        payload = {
            "zone": self._zone,
            "url": url,
            "format": "raw",
            "data_format": "markdown",
        }
        request = {"method": "POST", "url": API_URL, "json": payload}
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.post(
                API_URL, json=payload, headers={"Authorization": f"Bearer {self._api_key}"}
            )
            resp.raise_for_status()
            markdown = resp.text

        document = Document(
            url=url, content=markdown, title="", status_code=resp.status_code
        )
        return ProviderResponse(request=request, raw_response=markdown, results=[document])
