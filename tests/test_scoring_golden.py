"""The Phase 2 gate (docs/design-multi-category.md §7): re-scoring an existing
batch must produce identical numbers.

Everything here is written straight to the store with fixed latencies and fixed
judge scores, so the expected values are exact rather than timing-dependent —
and, deliberately, so the test says nothing about the *shape* of a result. That
shape is what §4.1 changes. If these numbers move during the refactor, scoring
semantics moved with them, which is the thing the refactor promises not to do.
"""

from pathlib import Path

import pytest

from agent_trust.harness.category import load_category
from agent_trust.harness.models import RunOutcome, SearchResult, Task
from agent_trust.harness.store import RunStore, utcnow
from agent_trust.scoring.scores import (
    batch_scores,
    reference_scales_from_category,
    weights_from_category,
)

REPO_ROOT = Path(__file__).parent.parent

# provider -> (latency_ms, cost_usd, status, judge score) per task
FIXTURE = {
    "alpha": (200.0, 0.002, "ok", 0.90),
    "beta": (2000.0, 0.008, "ok", 0.95),
    "gamma": (400.0, 0.001, "error", None),
}
TASK_COUNT = 4

# Computed from the published web-search config: reference_max_ms 5000,
# reference_max_usd_per_1k 20.0 (raised from 10.0 on 2026-08-05 — the
# deliberate methodology edit this file exists to gate), weights quality .5 /
# latency .2 / cost .15 / reliability .15. Written out rather than recomputed
# so a formula change has to be a deliberate edit here.
#
#   alpha: .5(.90) + .2(1 - 200/5000) + .15(1 - 2.0/20) + .15(1.0)
#        = .45 + .192 + .135 + .15                       = 0.927
#   beta:  .5(.95) + .2(1 - 2000/5000) + .15(1 - 8.0/20) + .15(1.0)
#        = .475 + .12 + .09 + .15                        = 0.835
EXPECTED = {
    "alpha": {
        "composite": 0.927,
        "quality": 0.90,
        "p50": 200.0,
        "cost_per_1k": 2.0,
        "reliability": 1.0,
        "judged_runs": TASK_COUNT,
    },
    "beta": {
        "composite": 0.835,
        "quality": 0.95,
        "p50": 2000.0,
        "cost_per_1k": 8.0,
        "reliability": 1.0,
        "judged_runs": TASK_COUNT,
    },
}


@pytest.fixture
def golden_batch(tmp_path):
    category = load_category(REPO_ROOT / "categories" / "web-search.yaml")
    tasks = category.tasks[:TASK_COUNT]
    db = tmp_path / "golden.db"
    with RunStore(db) as store:
        batch_id = store.start_batch(
            category.name, sorted(FIXTURE), len(tasks), notes="golden fixture"
        )
        for provider, (latency, cost, status, score) in FIXTURE.items():
            for task in tasks:
                run_id = store.record_run(
                    batch_id,
                    category.name,
                    RunOutcome(
                        task=task,
                        provider=provider,
                        provider_config={"provider": provider, "price_per_call_usd": cost},
                        status=status,
                        latency_ms=latency,
                        cost_usd=cost,
                        started_at=utcnow(),
                        request={"q": task.query},
                        raw_response={"ok": status == "ok"},
                        results=[SearchResult(title="t", url="https://e.com", snippet="s")],
                        error=None if status == "ok" else "boom",
                    ),
                )
                if score is not None:
                    store.record_judgment(run_id, "fake-judge", "v1", score, "fixed")
        store.finish_batch(batch_id)
    return db, category, batch_id


def _score(db, category, batch_id, **kw):
    with RunStore(db) as store:
        return batch_scores(
            store,
            batch_id,
            weights_from_category(category.scoring),
            reference_scales_from_category(category.scoring),
            **kw,
        )


def test_scores_match_the_published_formula_exactly(golden_batch):
    db, category, batch_id = golden_batch
    scores = {s.provider: s for s in _score(db, category, batch_id)}

    for provider, want in EXPECTED.items():
        got = scores[provider]
        assert got.composite == pytest.approx(want["composite"], abs=1e-9), provider
        assert got.quality == pytest.approx(want["quality"]), provider
        assert got.latency_p50_ms == pytest.approx(want["p50"]), provider
        assert got.cost_per_1k_calls_usd == pytest.approx(want["cost_per_1k"]), provider
        assert got.reliability == pytest.approx(want["reliability"]), provider
        assert got.judged_runs == want["judged_runs"], provider

    # quality alone would rank beta first; latency and cost are what move it
    assert [s.provider for s in _score(db, category, batch_id)][:2] == ["alpha", "beta"]


def test_a_provider_that_only_errored_is_unranked_but_counted(golden_batch):
    """Failures are reliability data, not absences — gamma has runs, no
    judgments, 0% reliability, and must not silently vanish from the batch."""
    db, category, batch_id = golden_batch
    scores = {s.provider: s for s in _score(db, category, batch_id)}
    gamma = scores["gamma"]
    assert gamma.composite is None and gamma.judged_runs == 0
    assert gamma.runs == TASK_COUNT and gamma.reliability == 0.0


def test_rescoring_the_same_batch_is_stable(golden_batch):
    """The refactor's own gate: scoring is a pure function of stored rows, so
    two independent passes over the same batch agree exactly."""
    db, category, batch_id = golden_batch
    first = _score(db, category, batch_id)
    second = _score(db, category, batch_id)
    assert [(s.provider, s.composite, s.quality, s.latency_p50_ms) for s in first] == [
        (s.provider, s.composite, s.quality, s.latency_p50_ms) for s in second
    ]


def test_task_type_filter_narrows_without_changing_the_formula(golden_batch):
    """Per-type scoring must be the same computation over fewer rows."""
    db, category, batch_id = golden_batch
    with RunStore(db) as store:
        types = store.task_types(batch_id)
    scoped = {s.provider: s for s in _score(db, category, batch_id, task_type=types[0])}
    # latency/cost/reliability are constant per provider in the fixture, so a
    # filtered score differs only in how many runs back it
    assert scoped["alpha"].composite == pytest.approx(EXPECTED["alpha"]["composite"], abs=1e-9)
    assert scoped["alpha"].judged_runs < TASK_COUNT


def test_cost_normalizes_per_billing_unit_not_per_run(tmp_path):
    """§4.5, and the reason OCR could not be priced before it. Two providers
    charge the same per page, but one needs three calls where the other needs
    one. Per *run* they look 3x apart; per *page* — what the customer is
    actually billed — they are identical, which is the honest comparison."""
    category = load_category(REPO_ROOT / "categories" / "web-search.yaml")
    task = category.tasks[0]
    db = tmp_path / "units.db"

    with RunStore(db) as store:
        batch_id = store.start_batch(category.name, ["bulk", "single"], 1)
        # bulk: one call, 10 pages, $0.01/page
        store.record_run(
            batch_id,
            category.name,
            RunOutcome(
                task=task, provider="bulk", provider_config={}, status="ok",
                latency_ms=100.0, cost_usd=0.10, units_consumed=10.0, unit="page",
                started_at=utcnow(), request={}, raw_response={}, results=[],
            ),
        )
        # single: one call, 1 page, same $0.01/page
        store.record_run(
            batch_id,
            category.name,
            RunOutcome(
                task=task, provider="single", provider_config={}, status="ok",
                latency_ms=100.0, cost_usd=0.01, units_consumed=1.0, unit="page",
                started_at=utcnow(), request={}, raw_response={}, results=[],
            ),
        )
        summary = {r["provider"]: r for r in store.batch_summary(batch_id)}

    assert summary["bulk"]["units"] == 10.0 and summary["bulk"]["unit"] == "page"
    assert summary["single"]["units"] == 1.0

    scores = {s.provider: s for s in _score(db, category, batch_id)}
    # $0.01/page for both, so $10/1k pages for both — not $100 vs $10
    assert scores["bulk"].cost_per_1k_calls_usd == pytest.approx(10.0)
    assert scores["single"].cost_per_1k_calls_usd == pytest.approx(10.0)
    assert "/1k pages" in scores["bulk"].rationale


def test_call_billed_providers_are_unchanged_by_per_unit_costing(golden_batch):
    """Every provider today bills per call, so §4.5 must move no number."""
    db, category, batch_id = golden_batch
    scores = {s.provider: s for s in _score(db, category, batch_id)}
    assert scores["alpha"].cost_per_1k_calls_usd == pytest.approx(2.0)
    assert scores["alpha"].composite == pytest.approx(0.927, abs=1e-9)
    assert "/1k calls" in scores["alpha"].rationale
