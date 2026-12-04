"""Core data types shared by the harness, providers, and store."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Rubric:
    """How a judge (LLM or human) should assess results for a task.

    expected_answer is optional: recency-sensitive tasks are defined only by
    criteria, evaluated against the state of the world at run time.

    `must_contain` / `must_not_contain` are the deterministic half (§4.4):
    plain substrings asserted against the extracted text by the `rubric-checks`
    and `hybrid` quality methods, and ignored entirely by `llm-judge`. They are
    free, instant, and identical on every re-run — but a substring test can only
    say "this string is there", so anything needing judgment stays in
    `criteria` and goes to the LLM.
    """

    criteria: list[str]
    expected_answer: str | None = None
    must_contain: tuple[str, ...] = ()
    must_not_contain: tuple[str, ...] = ()

    @property
    def checks(self) -> tuple[str, ...]:
        """Every deterministic assertion, for "does this task have any?"."""
        return (*self.must_contain, *self.must_not_contain)


@dataclass(frozen=True)
class Task:
    id: str
    task_type: str  # factual | recent | niche | multi-hop | static-docs | ...
    rubric: Rubric
    # Everything a provider needs to execute this task, declared by the
    # category's `task_input` block (§4.2). web-search puts `query` and
    # `language` here; scraping puts `url`; OCR will put whatever it needs.
    # The harness never privileges one category's field names — it validates
    # against what the category declared and hands the dict to the adapter.
    input: dict[str, Any] = field(default_factory=dict)

    @property
    def query(self) -> str:
        """Convenience for display surfaces that want a one-line label. Empty
        for categories that have no query — use `input` for anything that
        needs to be category-agnostic."""
        return str(self.input.get("query", ""))


@dataclass(frozen=True)
class SearchResult:
    """One normalized search hit, provider-agnostic."""

    title: str
    url: str
    snippet: str


@dataclass(frozen=True)
class Document:
    """One scraped page, provider-agnostic.

    A scrape returns a document, not a ranked list of hits — so `results` stays
    a list and a scrape simply returns one element. Keeping the container
    uniform is what lets runner, store, and judge stay branch-free.
    """

    url: str
    content: str
    title: str = ""
    status_code: int | None = None


# A result is whatever the category's `result_schema` declares (§4.1). The
# dataclasses above are adapter-side conveniences, not the harness contract:
# the runner calls `asdict()` on them, validates the result against the
# declared fields, and everything downstream sees plain dicts. Adding a
# category therefore adds a YAML block, not a Python type — which is what the
# Phase 1 `SearchResult | Document` union could not do.
ResultItem = Any


@dataclass
class ProviderResponse:
    """What an adapter returns from a single task execution.

    `request` must never contain secrets — it is persisted verbatim.
    `raw_response` is the provider's full response body, persisted for
    reproducibility and re-judging.
    """

    request: dict[str, Any]
    raw_response: Any
    results: list[ResultItem] = field(default_factory=list)
    # How many billing units this one call consumed. 1.0 for anything billed
    # per call; a 10-page OCR extraction reports 10. The runner multiplies by
    # the adapter's `cost_per_unit_usd` (§4.5).
    units_consumed: float = 1.0


@dataclass
class RunOutcome:
    """One (provider, task) execution as recorded in the store."""

    task: Task
    provider: str
    provider_config: dict[str, Any]
    status: str  # ok | error | timeout
    latency_ms: float
    cost_usd: float  # units_consumed x cost_per_unit_usd
    started_at: str
    units_consumed: float = 1.0
    unit: str = "call"
    request: dict[str, Any] | None = None
    raw_response: Any = None
    results: list[ResultItem] = field(default_factory=list)
    error: str | None = None
