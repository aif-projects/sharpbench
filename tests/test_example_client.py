"""The copy-paste client in examples/ is handed to integrating teams, who have
no way to tell a stale example from a broken service. These tests hold it to
the service's own code: its picks against real `recommend` responses, and its
signatures against the real verifier."""

import asyncio
import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_trust.api.http import create_app
from agent_trust.api.recommender import Constraints, Recommender
from agent_trust.harness.category import load_category
from agent_trust.harness.runner import run_batch
from agent_trust.harness.store import RunStore
from agent_trust.providers import build_adapter
from agent_trust.scoring.judge import judge_batch
from test_scoring import FakeJudge

REPO_ROOT = Path(__file__).parent.parent
CATEGORIES = REPO_ROOT / "categories"

_spec = importlib.util.spec_from_file_location(
    "sharpbench_client", REPO_ROOT / "examples" / "sharpbench_client.py"
)
example = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(example)


@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    """Two judged scraping batches, so results carry a stability window."""
    category = load_category(CATEGORIES / "scraping.yaml")
    db = tmp_path_factory.mktemp("example-client") / "runs.db"
    with RunStore(db) as store:
        for _ in range(2):
            adapters = [build_adapter(n) for n in ("mock-fast", "mock-slow", "mock-flaky")]
            result = asyncio.run(run_batch(category, adapters, store, timeout_s=5))
            judge_batch(store, result.batch_id, {t.id: t for t in category.tasks}, FakeJudge())
    return db


@pytest.fixture(scope="module")
def recommender(db_path):
    return Recommender(db_path=db_path, categories_dir=CATEGORIES)


def test_choose_reads_a_real_response(recommender):
    response = recommender.recommend("scraping")
    ranked = [r["provider"] for r in response["results"]]
    top, last = ranked[0], ranked[-1]
    assert response["results"][0]["stability"]["composite_range"]  # the shape choose() reads

    assert example.choose(response, ranked, top)[0] == top

    provider, reason = example.choose(response, ["not-a-provider"], "my-default")
    assert provider == "my-default" and "no supported provider" in reason

    provider, reason = example.choose(response, ranked, "unmeasured-default")
    assert provider == top and "not a provider SharpBench measures" in reason

    # Restricting `supported` restricts the answer, whatever ranks above it.
    assert example.choose(response, [last], "unmeasured-default")[0] == last


def test_choose_names_the_constraint_that_ruled_the_default_out(recommender):
    response = recommender.recommend("scraping", Constraints(min_reliability=0.9))
    excluded = [e["provider"] for e in response["excluded"]]
    assert excluded, "fixture should rule a provider out"
    survivors = [r["provider"] for r in response["results"]]

    provider, reason = example.choose(response, survivors + excluded, excluded[0])
    assert provider == survivors[0]
    assert "the default was excluded" in reason and "reliability" in reason


def _result(provider, rank, low, high):
    return {
        "provider": provider,
        "rank": rank,
        "rationale": f"{provider} rationale",
        "stability": {"composite_range": {"min": low, "max": high}},
    }


def test_choose_keeps_the_default_when_the_window_does_not_separate_them():
    """The service's rule, applied between the pick and the default rather
    than between adjacent ranks: worst night of one against best of the other."""
    overlapping = {"results": [_result("a", 1, 0.80, 0.95), _result("b", 2, 0.78, 0.90)]}
    provider, reason = example.choose(overlapping, ["a", "b"], "b")
    assert provider == "b" and "overlap" in reason

    separated = {"results": [_result("a", 1, 0.91, 0.95), _result("b", 2, 0.78, 0.90)]}
    assert example.choose(separated, ["a", "b"], "b")[0] == "a"

    # One batch: no window, so `stability` is null and the rank is all there is.
    single = {"results": [{**_result("a", 1, 0, 0), "stability": None},
                          {**_result("b", 2, 0, 0), "stability": None}]}
    assert example.choose(single, ["a", "b"], "b")[0] == "a"


def test_pick_provider_never_raises(monkeypatch):
    monkeypatch.setattr(example, "BASE_URL", "http://127.0.0.1:9")  # nothing listens
    example._cache.clear()
    provider, reason = example.pick_provider("scraping", ["a"], "my-default", timeout=1)
    assert provider == "my-default" and "lookup failed" in reason


def test_signed_outcome_verifies_and_is_single_use(db_path, tmp_path):
    outcomes = tmp_path / "outcomes.db"
    with RunStore(outcomes) as store:
        secret = store.add_reporter("partner-1")
    client = TestClient(
        create_app(
            db_path=db_path,
            categories_dir=CATEGORIES,
            outcomes_db_path=outcomes,
            telemetry_db_path=tmp_path / "telemetry.db",
        )
    )

    # A whole number of milliseconds is the case that goes wrong by hand: the
    # server signs the float it parsed, so the client must sign 640.0, not 640.
    for latency, notes in ((640, None), (812.5, "café — naïve"), (None, None)):
        payload = example.signed_outcome(
            secret, "partner-1", "scraping", "mock-fast", True,
            task_type="article", latency_ms=latency, notes=notes,
        )
        response = client.post("/v1/report_outcome", json=payload)
        assert response.status_code == 200, response.text

    assert response.json()["field_signal"]["reports"] == 3
    replay = client.post("/v1/report_outcome", json=payload)
    assert replay.status_code == 401 and "already used" in replay.json()["detail"]
