"""Deterministic fake providers for tests and no-key smoke runs.

Each profile has a distinct latency/failure signature so the harness's
latency and reliability capture can be exercised meaningfully:

- mock-fast:  ~20-60 ms, never fails
- mock-slow:  ~300-800 ms, never fails
- mock-flaky: ~50-150 ms, fails deterministically on ~30% of tasks

Behavior is seeded from (profile, task id) so repeated batches are identical.
"""

from __future__ import annotations

import asyncio
import hashlib

from agent_trust.harness.models import Document, ProviderResponse, SearchResult, Task
from agent_trust.providers.base import ProviderAdapter

_PROFILES = {
    "mock-fast": {"latency_range_ms": (20, 60), "failure_rate": 0.0},
    "mock-slow": {"latency_range_ms": (300, 800), "failure_rate": 0.0},
    "mock-flaky": {"latency_range_ms": (50, 150), "failure_rate": 0.3},
}


class MockAdapter(ProviderAdapter):
    cost_per_unit_usd = 0.0
    pricing_ref = "mock provider, no cost"

    def __init__(self, profile: str) -> None:
        if profile not in _PROFILES:
            raise KeyError(f"Unknown mock profile {profile!r}")
        self.name = profile
        self._spec = _PROFILES[profile]

    def config(self) -> dict:
        return {**super().config(), "profile": self._spec}

    def _hash01(self, task: Task, salt: str) -> float:
        digest = hashlib.sha256(f"{self.name}:{task.id}:{salt}".encode()).digest()
        return int.from_bytes(digest[:8], "big") / 2**64

    async def run_task(self, task: Task, *, timeout_s: float) -> ProviderResponse:
        lo, hi = self._spec["latency_range_ms"]
        await asyncio.sleep((lo + (hi - lo) * self._hash01(task, "latency")) / 1000)

        if self._hash01(task, "fail") < self._spec["failure_rate"]:
            raise RuntimeError(f"{self.name}: simulated provider error for task {task.id}")

        # A task carrying code is an execution-shaped task: return a simulated
        # run matching the code-execution result schema.
        if task.input.get("code") is not None:
            return ProviderResponse(
                request={"provider": self.name, "language": task.input.get("language", "python")},
                raw_response={"mock": True, "task_id": task.id},
                results=[
                    {
                        "stdout": f"Simulated execution of task {task.id}.",
                        "stderr": "",
                        "exit_code": 0,
                    }
                ],
            )

        # A task carrying a url is a fetch-shaped task, so return a document;
        # otherwise return search hits. Without this the mocks only ever
        # satisfied web-search's result schema, and a keyless smoke run of any
        # fetch-shaped category recorded four validation errors.
        url = task.input.get("url")
        if url:
            return ProviderResponse(
                request={"provider": self.name, "url": url},
                raw_response={"mock": True, "task_id": task.id},
                results=[
                    Document(
                        url=url,
                        content=f"Simulated extraction of {url} for task {task.id}.",
                        title=f"Mock document for {task.id}",
                        status_code=200,
                    )
                ],
            )

        return ProviderResponse(
            request={"provider": self.name, **task.input},
            raw_response={"mock": True, "task_id": task.id},
            results=[
                SearchResult(
                    title=f"Mock result {i + 1} for {task.id}",
                    url=f"https://example.com/{task.id}/{i + 1}",
                    snippet=f"Simulated snippet {i + 1} for: {task.query}",
                )
                for i in range(3)
            ],
        )
