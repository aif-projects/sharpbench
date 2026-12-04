from __future__ import annotations

import httpx

from agent_trust.harness.models import Document, ProviderResponse, Task
from agent_trust.providers.base import ProviderAdapter

API_URL = "https://app.scrapingbee.com/api/v1/"


class ScrapingBeeAdapter(ProviderAdapter):
    """ScrapingBee renders a page and can return it as markdown directly.

    `return_page_markdown=true` is what makes it comparable to the extraction
    providers rather than a raw-HTML fetcher — without it we would be scoring
    our own HTML-to-text conversion instead of theirs.
    """

    name = "scrapingbee"
    cost_per_unit_usd = 0.00127  # $19/mo for 75k credits; 5 credits per JS render
    pricing_ref = "https://www.scrapingbee.com/pricing/, verified 2026-11-29 — approximate, derived from the Hobby plan's credit allowance, 5 credits per render_js request"
    # No `max_concurrency`. One was declared (4) from 2026-08-14 to 2026-11-29,
    # when the account's plan enforced 5 concurrent requests and the runner's
    # 8-way burst manufactured 429s. The account is now on Hobby, which allows
    # 25 (the usage endpoint reports `max_concurrency: 25`), so the runner's
    # burst no longer reaches the limit and there is nothing to declare.
    # Re-check that endpoint before re-adding a cap: declare one only if the
    # plan's limit drops back under the runner's global 8.

    def __init__(self) -> None:
        self._api_key = self.require_env(self.name, "SCRAPINGBEE_API_KEY")

    def config(self) -> dict:
        return {
            **super().config(),
            "endpoint": API_URL,
            "params": {"render_js": "true", "return_page_markdown": "true"},
        }

    async def run_task(self, task: Task, *, timeout_s: float) -> ProviderResponse:
        url = task.input["url"]
        params = {"url": url, "render_js": "true", "return_page_markdown": "true"}
        request = {"method": "GET", "url": API_URL, "params": params}
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.get(
                API_URL, params=params, headers={"Authorization": f"Bearer {self._api_key}"}
            )
            resp.raise_for_status()
            markdown = resp.text

        document = Document(
            url=url, content=markdown, title="", status_code=resp.status_code
        )
        return ProviderResponse(request=request, raw_response=markdown, results=[document])
