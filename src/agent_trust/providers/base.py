from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any

from agent_trust.harness.models import ProviderResponse, Task


class MissingAPIKeyError(RuntimeError):
    def __init__(self, provider: str, env_var: str):
        super().__init__(
            f"Provider {provider!r} requires the {env_var} environment variable. "
            f"Set it in your shell or in .env (see .env.example)."
        )
        self.provider = provider
        self.env_var = env_var


class ProviderAdapter(ABC):
    """One web-search provider behind the common interface.

    Contract:
    - `run_task` performs a single search call and returns the request
      metadata (secret-free), the raw response body, and normalized results.
    - Adapters raise on HTTP/network failure; the runner records the failure
      as a run with status error/timeout — failures are reliability data.
    - `cost_per_unit_usd` is the published price for one billing unit, and
      `unit` says what that unit is. Search and scraping bill per call; OCR
      bills per page, so one call on a 10-page document costs ten units. An
      adapter reports how many units a call consumed via
      `ProviderResponse.units_consumed` and the runner multiplies. Both the
      price and `pricing_ref` are persisted into every run row, so scores stay
      auditable after prices change.
    - `max_concurrency` caps how many of this provider's calls the runner has
      in flight at once. It is a *declared measurement condition*, not a
      tuning knob: set it when the provider's API enforces a per-second rate
      a full-batch burst would trip (an agent makes one call at selection
      time, so a burst artifact is our artifact, not the provider's — see
      PROJECT.md items 12/26). When set it is persisted in the config
      snapshot with every run, so the conditions a batch was measured under
      stay auditable. `None` means only the runner's global limit applies —
      the conditions every batch before 2026-08-12 ran under.
    """

    name: str
    cost_per_unit_usd: float
    unit: str = "call"  # call | page | credit
    pricing_ref: str  # where/when the price was taken from
    max_concurrency: int | None = None  # per-provider in-flight cap; None = global only

    @abstractmethod
    async def run_task(self, task: Task, *, timeout_s: float) -> ProviderResponse: ...

    def config(self) -> dict[str, Any]:
        """Snapshot persisted with every run. Never include secrets."""
        snapshot = {
            "provider": self.name,
            "cost_per_unit_usd": self.cost_per_unit_usd,
            "unit": self.unit,
            "pricing_ref": self.pricing_ref,
        }
        # only when declared, so unchanged providers keep byte-identical
        # snapshots across the change that introduced this field
        if self.max_concurrency is not None:
            snapshot["max_concurrency"] = self.max_concurrency
        return snapshot

    @staticmethod
    def require_env(provider: str, env_var: str) -> str:
        value = os.environ.get(env_var, "").strip()
        if not value:
            raise MissingAPIKeyError(provider, env_var)
        return value
