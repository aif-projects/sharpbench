"""Async benchmark runner: executes every (provider, task) pair and persists
each outcome as it completes, so a crash mid-batch loses nothing."""

from __future__ import annotations

import asyncio
import dataclasses
import time
from dataclasses import dataclass, field
from typing import Any

from agent_trust.harness.category import Category, ResultSchema
from agent_trust.harness.models import RunOutcome, Task
from agent_trust.harness.store import RunStore, utcnow
from agent_trust.providers.base import ProviderAdapter


@dataclass
class BatchResult:
    batch_id: str
    outcomes: list[RunOutcome] = field(default_factory=list)


def normalize_results(results: list[Any], schema: ResultSchema) -> list[dict[str, Any]]:
    """Adapter output -> plain dicts matching the category's declared schema.

    Adapters may return dataclasses (`SearchResult`, `Document`) for
    readability; the harness contract is only that `asdict()` of them matches
    the declared fields. Raises ValueError on the first violation, which the
    caller records as an `error` row — an adapter that drifts from its
    category's schema is a failure, not something to pass to the judge.
    """
    normalized = []
    for index, item in enumerate(results):
        if dataclasses.is_dataclass(item) and not isinstance(item, type):
            item = dataclasses.asdict(item)
        if not isinstance(item, dict):
            raise ValueError(f"result {index} is {type(item).__name__}, expected a mapping")
        try:
            schema.validate(item)
        except ValueError as e:
            raise ValueError(f"result {index}: {e}") from e
        normalized.append(item)
    return normalized


async def _execute_one(
    adapter: ProviderAdapter, task: Task, timeout_s: float, schema: ResultSchema
) -> RunOutcome:
    started_at = utcnow()
    t0 = time.perf_counter()
    try:
        response = await asyncio.wait_for(
            adapter.run_task(task, timeout_s=timeout_s), timeout=timeout_s
        )
        return RunOutcome(
            task=task,
            provider=adapter.name,
            provider_config=adapter.config(),
            status="ok",
            latency_ms=(time.perf_counter() - t0) * 1000,
            # per-unit pricing: one call may consume many units (§4.5)
            cost_usd=response.units_consumed * adapter.cost_per_unit_usd,
            units_consumed=response.units_consumed,
            unit=adapter.unit,
            started_at=started_at,
            request=response.request,
            raw_response=response.raw_response,
            results=normalize_results(response.results, schema),
        )
    except asyncio.TimeoutError:
        return RunOutcome(
            task=task,
            provider=adapter.name,
            provider_config=adapter.config(),
            status="timeout",
            latency_ms=(time.perf_counter() - t0) * 1000,
            # A timed-out call is still billed by most providers. Units are
            # unknowable when the call never returned, so charge one.
            cost_usd=adapter.cost_per_unit_usd,
            unit=adapter.unit,
            started_at=started_at,
            error=f"timed out after {timeout_s}s",
        )
    except Exception as e:
        return RunOutcome(
            task=task,
            provider=adapter.name,
            provider_config=adapter.config(),
            status="error",
            latency_ms=(time.perf_counter() - t0) * 1000,
            cost_usd=adapter.cost_per_unit_usd,
            unit=adapter.unit,
            started_at=started_at,
            error=f"{type(e).__name__}: {e}",
        )


async def run_batch(
    category: Category,
    adapters: list[ProviderAdapter],
    store: RunStore,
    *,
    timeout_s: float = 30.0,
    concurrency: int = 8,
    notes: str | None = None,
) -> BatchResult:
    batch_id = store.start_batch(
        category.name, [a.name for a in adapters], len(category.tasks), notes
    )
    result = BatchResult(batch_id=batch_id)
    semaphore = asyncio.Semaphore(concurrency)
    # A provider that declares max_concurrency gets its own gate: some APIs
    # enforce a per-second rate that a full-batch burst trips even though a
    # real agent — one call at selection time — never would, and the 429s
    # then publish as reliability signal that is our artifact, not theirs
    # (perplexity's tier enforcement was the motivating case; PROJECT.md
    # items 12/26). The cap is part of the adapter's persisted config
    # snapshot, so the conditions a batch ran under stay auditable.
    provider_gates = {
        a.name: asyncio.Semaphore(a.max_concurrency)
        for a in adapters
        if a.max_concurrency is not None
    }
    lock = asyncio.Lock()

    async def worker(adapter: ProviderAdapter, task: Task) -> None:
        # Acquire the provider gate BEFORE a global slot: a capped provider's
        # waiting workers must queue outside the pool, or they would hold
        # global slots while blocked and starve every other provider down to
        # the narrowest cap.
        gate = provider_gates.get(adapter.name)
        if gate is not None:
            async with gate, semaphore:
                outcome = await _execute_one(adapter, task, timeout_s, category.result_schema)
        else:
            async with semaphore:
                outcome = await _execute_one(adapter, task, timeout_s, category.result_schema)
        # sqlite connection is not safe for concurrent writes from one process
        async with lock:
            store.record_run(batch_id, category.name, outcome)
            result.outcomes.append(outcome)

    await asyncio.gather(
        *(worker(adapter, task) for adapter in adapters for task in category.tasks)
    )
    store.finish_batch(batch_id)
    return result
