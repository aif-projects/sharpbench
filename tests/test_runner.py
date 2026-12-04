import json
from pathlib import Path

import pytest

from agent_trust.harness.category import load_category
from agent_trust.harness.runner import run_batch
from agent_trust.harness.store import RunStore
from agent_trust.providers import build_adapter

REPO_ROOT = Path(__file__).parent.parent


@pytest.fixture
def category():
    return load_category(REPO_ROOT / "categories" / "web-search.yaml")


async def test_batch_persists_every_provider_task_pair(category, tmp_path):
    adapters = [build_adapter(n) for n in ("mock-fast", "mock-slow", "mock-flaky")]
    with RunStore(tmp_path / "runs.db") as store:
        result = await run_batch(category, adapters, store, timeout_s=5)
        runs = store.runs_for_batch(result.batch_id)

    assert len(runs) == 3 * len(category.tasks)
    pairs = {(r["provider"], r["task_id"]) for r in runs}
    assert len(pairs) == 3 * len(category.tasks)


async def test_failures_recorded_as_runs(category, tmp_path):
    adapters = [build_adapter("mock-flaky")]
    with RunStore(tmp_path / "runs.db") as store:
        result = await run_batch(category, adapters, store, timeout_s=5)
        runs = store.runs_for_batch(result.batch_id)

    errors = [r for r in runs if r["status"] == "error"]
    assert errors, "mock-flaky should produce at least one failure over the suite"
    for run in errors:
        assert run["error"]
        assert run["response"] is None


async def test_raw_run_rows_are_reproducible_records(category, tmp_path):
    adapters = [build_adapter("mock-fast")]
    with RunStore(tmp_path / "runs.db") as store:
        result = await run_batch(category, adapters, store, timeout_s=5)
        runs = store.runs_for_batch(result.batch_id)

    for run in runs:
        # every row must carry enough to re-derive scores later
        config = json.loads(run["provider_config"])
        assert "cost_per_unit_usd" in config and "pricing_ref" in config
        assert config["unit"] == "call"
        assert run["units_consumed"] == 1.0 and run["unit"] == "call"
        assert run["latency_ms"] > 0
        assert run["started_at"]
        assert json.loads(run["results"]), "ok runs must have normalized results"
        assert json.loads(run["response"]) is not None


async def test_batch_summary_aggregates(category, tmp_path):
    adapters = [build_adapter(n) for n in ("mock-fast", "mock-slow")]
    with RunStore(tmp_path / "runs.db") as store:
        result = await run_batch(category, adapters, store, timeout_s=5)
        summary = {row["provider"]: row for row in store.batch_summary(result.batch_id)}

    assert summary["mock-fast"]["ok"] == len(category.tasks)
    assert summary["mock-slow"]["ok"] == len(category.tasks)
    assert summary["mock-fast"]["latency_p50_ms"] < summary["mock-slow"]["latency_p50_ms"]


async def test_mock_runs_are_deterministic(category, tmp_path):
    def statuses(runs):
        return sorted((r["task_id"], r["status"]) for r in runs)

    with RunStore(tmp_path / "runs.db") as store:
        first = await run_batch(category, [build_adapter("mock-flaky")], store, timeout_s=5)
        second = await run_batch(category, [build_adapter("mock-flaky")], store, timeout_s=5)
        assert statuses(store.runs_for_batch(first.batch_id)) == statuses(
            store.runs_for_batch(second.batch_id)
        )


class _GaugedAdapter:
    """mock-fast semantics with a fixed service time and an in-flight gauge,
    so a test can observe the concurrency the runner actually granted."""

    def __init__(self, name: str, max_concurrency: int | None = None):
        from agent_trust.providers.mock import MockAdapter

        self._inner = MockAdapter("mock-fast")
        self.name = name
        self.cost_per_unit_usd = 0.0
        self.unit = "call"
        self.pricing_ref = "gauged mock"
        self.max_concurrency = max_concurrency
        self.in_flight = 0
        self.peak = 0

    def config(self):
        from agent_trust.providers.base import ProviderAdapter

        return ProviderAdapter.config(self)

    async def run_task(self, task, *, timeout_s):
        import asyncio

        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            await asyncio.sleep(0.05)  # fixed overlap window
            return await self._inner.run_task(task, timeout_s=timeout_s)
        finally:
            self.in_flight -= 1


async def test_max_concurrency_caps_a_providers_in_flight_calls(category, tmp_path):
    """A declared cap bounds the provider's concurrency; every run still lands.
    Motivating case: perplexity enforces its per-minute tier quota in 1-second
    slices, so the full-batch burst published 429s that were our artifact."""
    capped = _GaugedAdapter("gauged-capped", max_concurrency=2)
    with RunStore(tmp_path / "runs.db") as store:
        result = await run_batch(category, [capped], store, timeout_s=5)
        runs = store.runs_for_batch(result.batch_id)

    assert capped.peak <= 2, f"cap of 2 was exceeded: peak {capped.peak}"
    assert len(runs) == len(category.tasks)
    assert all(r["status"] == "ok" for r in runs)


async def test_uncapped_provider_keeps_the_global_conditions(category, tmp_path):
    """No declared cap -> only the global semaphore bounds the provider, which
    is the measurement condition every batch before the cap existed ran under
    (and proves the gauge can see concurrency the cap test claims to limit)."""
    free = _GaugedAdapter("gauged-free")
    with RunStore(tmp_path / "runs.db") as store:
        await run_batch(category, [free], store, timeout_s=5, concurrency=8)

    assert free.peak > 2, f"expected the global limit to allow >2 in flight, saw {free.peak}"


async def test_capped_provider_does_not_starve_the_pool(category, tmp_path):
    """The provider gate is acquired before a global slot. If that order ever
    flips, a capped provider's waiting workers hold global slots while blocked
    and throttle every other provider down to the narrowest cap."""
    capped = _GaugedAdapter("gauged-capped", max_concurrency=1)
    free = _GaugedAdapter("gauged-free")
    with RunStore(tmp_path / "runs.db") as store:
        await run_batch(category, [capped, free], store, timeout_s=5, concurrency=8)

    assert capped.peak <= 1
    assert free.peak >= 4, (
        f"uncapped provider should use the slots the capped one cannot, saw peak {free.peak}"
    )


def test_config_snapshot_carries_the_cap_only_when_declared():
    """The cap is a measurement condition, so it must be auditable in the
    stored per-run config — and absent for providers that never declared one,
    keeping their snapshots byte-identical across the change."""
    from agent_trust.providers.mock import MockAdapter

    assert "max_concurrency" not in MockAdapter("mock-fast").config()
    assert _GaugedAdapter("gauged", max_concurrency=2).config()["max_concurrency"] == 2

    from agent_trust.providers.perplexity import PerplexityAdapter

    assert PerplexityAdapter.max_concurrency == 2

    # nimble search: a documented 10 req/s account limit the batch burst trips
    from agent_trust.providers.nimble import NimbleExtractAdapter, NimbleSearchAdapter

    assert NimbleSearchAdapter.max_concurrency == 4
    assert NimbleExtractAdapter.max_concurrency is None
