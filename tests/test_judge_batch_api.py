"""The Message Batches path of the LLM judge.

A fake client stands in for the Anthropic SDK — no network, no key — but
everything on our side of it is real: the request builder, the parser with its
degenerate-judgment gate, `judge_batch`, and the store.
"""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_trust.harness.category import load_category
from agent_trust.harness.runner import run_batch
from agent_trust.harness.store import RunStore
from agent_trust.providers import build_adapter
from agent_trust.scoring.judge import (
    AnthropicJudge,
    HybridJudge,
    Judgment,
    JudgeUsage,
    RubricCheckJudge,
    judge_batch,
)

REPO_ROOT = Path(__file__).parent.parent

GOOD_REASONING = (
    "The first result states the expected answer directly and the remaining"
    " results corroborate it, so every rubric criterion is met."
)


def _message(score=0.8, reasoning=GOOD_REASONING, stop_reason="end_turn"):
    return SimpleNamespace(
        stop_reason=stop_reason,
        model="claude-opus-5",
        content=[SimpleNamespace(type="text", text=json.dumps(
            {"score": score, "reasoning": reasoning}
        ))],
        usage=SimpleNamespace(input_tokens=1000, output_tokens=200),
    )


class FakeClient:
    """Just enough of `anthropic.Anthropic` for both judge paths.

    `batch_result(index, params)` decides what each batched request returns:
    a message, or a string naming a non-success result type.
    """

    def __init__(self, batch_result=None, polls_until_ended=1, create_error=None):
        self._batch_result = batch_result or (lambda index, params: _message())
        self._polls_left = polls_until_ended
        self._create_error = create_error
        self.batch_requests = None
        self.sync_calls = []
        self.canceled = False
        self.retrieves = 0
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._sync_create))
        self.messages = SimpleNamespace(batches=SimpleNamespace(
            create=self._batch_create,
            retrieve=self._batch_retrieve,
            results=self._batch_results,
            cancel=self._batch_cancel,
        ))

    def _sync_create(self, **kwargs):
        self.sync_calls.append(kwargs)
        return _message(score=0.5)

    def _batch_create(self, requests):
        if self._create_error:
            raise self._create_error
        self.batch_requests = requests
        return SimpleNamespace(id="msgbatch_test", processing_status="in_progress")

    def _batch_retrieve(self, batch_id):
        self.retrieves += 1
        self._polls_left -= 1
        ended = self._polls_left <= 0 or self.canceled
        return SimpleNamespace(
            id=batch_id, processing_status="ended" if ended else "in_progress"
        )

    def _batch_cancel(self, batch_id):
        self.canceled = True

    def _batch_results(self, batch_id):
        # reversed: the API promises no ordering, so nothing may rely on one
        for index, request in reversed(list(enumerate(self.batch_requests))):
            outcome = "canceled" if self.canceled else self._batch_result(index, request["params"])
            if isinstance(outcome, str):
                result = SimpleNamespace(type=outcome, error=None)
            else:
                result = SimpleNamespace(type="succeeded", message=outcome)
            yield SimpleNamespace(custom_id=request["custom_id"], result=result)


@pytest.fixture
def category():
    return load_category(REPO_ROOT / "categories" / "web-search.yaml")


def _judge(client, category):
    return AnthropicJudge(
        model="claude-opus-5",
        prompt_version=category.quality.judge_prompt_version,
        category=category.name,
        result_schema=category.result_schema,
        client=client,
    )


def _items(category, n=3):
    return [(t, [{"title": "x", "url": "https://e.x", "snippet": "y"}], "2026-11-17")
            for t in category.tasks[:n]]


def _no_sleep(_):
    pass


def test_batched_and_synchronous_requests_are_the_same_instrument(category):
    """Both paths record under one (judge_model, prompt_version), which is only
    honest if they send the same thing. The one permitted difference is the
    refusal fallback, which the Batches API rejects."""
    client = FakeClient()
    judge = _judge(client, category)
    items = _items(category, 1)
    judge.judge_many(items, sleep=_no_sleep)
    judge.judge(*items[0])

    batched = client.batch_requests[0]["params"]
    sync = dict(client.sync_calls[0])
    assert sync.pop("betas") == ["server-side-fallback-2026-07-01"]
    assert sync.pop("extra_body") == {"fallbacks": "default"}
    assert batched == sync
    assert "fallbacks" not in json.dumps(batched)


def test_results_are_matched_by_custom_id_not_arrival_order(category):
    client = FakeClient(batch_result=lambda i, params: _message(score=i / 10))
    outcomes = _judge(client, category).judge_many(_items(category, 3), sleep=_no_sleep)
    assert [o.score for o in outcomes] == [0.0, 0.1, 0.2]


def test_a_failed_request_comes_back_as_an_exception_in_its_own_slot(category):
    def result(index, params):
        return {
            0: "errored",
            1: _message(stop_reason="refusal"),
            2: _message(reasoning="..."),  # the degenerate class the gate exists for
        }.get(index, _message())

    outcomes = _judge(FakeClient(batch_result=result), category).judge_many(
        _items(category, 4), sleep=_no_sleep
    )
    assert [type(o) for o in outcomes[:3]] == [RuntimeError] * 3
    assert "errored" in str(outcomes[0])
    assert "refused" in str(outcomes[1])
    assert "degenerate" in str(outcomes[2])
    assert isinstance(outcomes[3], Judgment)


def test_a_batch_that_outlives_its_deadline_is_canceled(category):
    """A slow batch queue may delay a nightly; it must not stall one."""
    client = FakeClient(polls_until_ended=10**6)
    now = [0.0]

    def sleep(seconds):
        now[0] += seconds

    outcomes = _judge(client, category).judge_many(
        _items(category, 2), timeout_s=120, poll_s=30, sleep=sleep, clock=lambda: now[0]
    )
    assert client.canceled
    assert all(isinstance(o, RuntimeError) and "canceled" in str(o) for o in outcomes)


def test_usage_is_counted_per_billing_path(category):
    client = FakeClient(batch_result=lambda i, params: _message() if i else "errored")
    judge = _judge(client, category)
    items = _items(category, 3)
    judge.judge_many(items, sleep=_no_sleep)
    judge.judge(*items[0])

    usage = judge.usage
    assert (usage.batched_requests, usage.requests) == (2, 1)  # the errored one billed nothing
    assert (usage.batched_input_tokens, usage.batched_output_tokens) == (2000, 400)
    # opus-5 list price: $5 in / $25 out per MTok, batched at half
    expected = (1000 * 5 + 200 * 25 + 0.5 * (2000 * 5 + 400 * 25)) / 1e6
    assert usage.estimated_usd("claude-opus-5") == pytest.approx(expected)
    assert "est. $" in usage.summary("claude-opus-5")


def test_an_unpriced_model_reports_tokens_without_inventing_a_cost():
    usage = JudgeUsage()
    usage.add(SimpleNamespace(input_tokens=10, output_tokens=5), batched=False)
    assert usage.estimated_usd("some-future-model") is None
    assert "$" not in usage.summary("some-future-model")


def _run_store(category, tmp_path):
    store = RunStore(tmp_path / "runs.db")
    result = asyncio.run(run_batch(category, [build_adapter("mock-fast")], store, timeout_s=5))
    return store, result.batch_id


def test_judge_batch_records_batched_judgments_and_retries_the_rest_synchronously(
    category, tmp_path
):
    """The batch is attempt 1. What it could not judge gets its one retry
    through the synchronous path — where the refusal fallback lives."""
    client = FakeClient(batch_result=lambda i, params: "errored" if i == 0 else _message())
    judge = _judge(client, category)
    store, batch_id = _run_store(category, tmp_path)
    with store:
        pending = len(store.unjudged_ok_runs(batch_id, judge.model, judge.prompt_version))
        recorded, failures = judge_batch(
            store, batch_id, {t.id: t for t in category.tasks}, judge, use_batch_api=True
        )
        assert (recorded, failures) == (pending, [])
        assert len(client.batch_requests) == pending
        assert len(client.sync_calls) == 1
        scores = sorted(j["score"] for j in store.judgments_for_batch(batch_id))
        assert scores == [0.5] + [0.8] * (pending - 1)  # 0.5 is the sync retry


def test_without_the_flag_nothing_is_batched(category, tmp_path):
    client = FakeClient()
    judge = _judge(client, category)
    store, batch_id = _run_store(category, tmp_path)
    with store:
        recorded, _ = judge_batch(store, batch_id, {t.id: t for t in category.tasks}, judge)
    assert client.batch_requests is None
    assert len(client.sync_calls) == recorded > 0


def test_an_unsubmittable_batch_falls_back_to_synchronous_judging_and_says_so(
    category, tmp_path
):
    client = FakeClient(create_error=RuntimeError("batches are down"))
    judge = _judge(client, category)
    notices = []
    store, batch_id = _run_store(category, tmp_path)
    with store:
        recorded, failures = judge_batch(
            store, batch_id, {t.id: t for t in category.tasks}, judge,
            use_batch_api=True, on_notice=notices.append,
        )
    assert recorded == len(client.sync_calls) > 0 and failures == []
    assert len(notices) == 1 and "full price" in notices[0]


def test_a_judge_with_no_batch_path_ignores_the_flag(category, tmp_path):
    """rubric-checks categories go through the same nightly command."""
    class Plain:
        model, prompt_version = "plain", "v1"

        def judge(self, task, results, run_date):
            return Judgment(score=1.0, reasoning="plain")

    store, batch_id = _run_store(category, tmp_path)
    with store:
        recorded, failures = judge_batch(
            store, batch_id, {t.id: t for t in category.tasks}, Plain(), use_batch_api=True
        )
    assert recorded > 0 and failures == []


def test_hybrid_batches_the_llm_half_and_blends_exactly_as_the_synchronous_path(category):
    scraping = load_category(REPO_ROOT / "categories" / "scraping.yaml")
    task = next(t for t in scraping.tasks if t.rubric.must_contain)
    results = [{"url": "https://e.x", "content": "nothing the task asked for"}]
    items = [(task, results, "2026-11-17")]

    def hybrid(client):
        return HybridJudge(
            AnthropicJudge(
                prompt_version=scraping.quality.judge_prompt_version,
                category=scraping.name,
                result_schema=scraping.result_schema,
                client=client,
            ),
            RubricCheckJudge(scraping.tasks, scraping.result_schema),
            scraping.quality.checks_weight,
        )

    same = lambda i, params: _message(score=0.5)  # what FakeClient's sync path returns
    batched = hybrid(FakeClient(batch_result=same)).judge_many(items, sleep=_no_sleep)[0]
    synchronous = hybrid(FakeClient()).judge(*items[0])
    assert batched == synchronous
    assert batched.reasoning.startswith("Checks ")
