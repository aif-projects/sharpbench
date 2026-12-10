import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_trust.api.http import create_app
from agent_trust.api.recommender import (
    Constraints,
    new_signed_outcome,
    OutcomeAuthError,
    RecommendError,
    Recommender,
    sign_outcome,
    verify_and_record_outcome,
)
from agent_trust.harness.category import load_category
from agent_trust.harness.runner import run_batch
from agent_trust.harness.store import RunStore, _percentile
from agent_trust.providers import build_adapter
from agent_trust.scoring.judge import judge_batch
from test_scoring import FakeJudge

REPO_ROOT = Path(__file__).parent.parent
CATEGORIES = REPO_ROOT / "categories"


@pytest.fixture
def db_path(tmp_path):
    """A db with a judged mock web-search batch, plus a minimal judged
    scraping batch (one adapter) so the bare `/` — which serves the landing
    category, scraping — renders rather than 503ing. code-execution is left
    with no batches on purpose: it is the "known category, no data yet" case."""
    category = load_category(CATEGORIES / "web-search.yaml")
    landing = load_category(CATEGORIES / "scraping.yaml")
    db = tmp_path / "runs.db"
    with RunStore(db) as store:
        adapters = [build_adapter(n) for n in ("mock-fast", "mock-slow", "mock-flaky")]
        result = asyncio.run(run_batch(category, adapters, store, timeout_s=5))
        judge_batch(store, result.batch_id, {t.id: t for t in category.tasks}, FakeJudge())
        landing_result = asyncio.run(
            run_batch(landing, [build_adapter("mock-fast")], store, timeout_s=5)
        )
        judge_batch(
            store, landing_result.batch_id, {t.id: t for t in landing.tasks}, FakeJudge()
        )
    return db


@pytest.fixture
def recommender(db_path):
    return Recommender(db_path=db_path, categories_dir=CATEGORIES)


def test_recommend_ranked_with_rationale(recommender):
    out = recommender.recommend("web-search")
    assert [r["rank"] for r in out["results"]] == list(range(1, len(out["results"]) + 1))
    top = out["results"][0]
    assert top["provider"] == "mock-fast"  # ties on quality, wins latency
    assert top["rationale"] and top["per_axis"]["reliability"] == 1.0
    assert out["last_verified"] and out["batch_id"]
    assert "persisted benchmark runs" in out["methodology"]


def test_constraints_exclude_with_reasons(recommender):
    out = recommender.recommend(
        "web-search", Constraints(max_latency_p50_ms=200, min_reliability=0.9)
    )
    included = {r["provider"] for r in out["results"]}
    assert included == {"mock-fast"}
    excluded = {e["provider"]: e["excluded_because"] for e in out["excluded"]}
    assert any("latency" in r for r in excluded["mock-slow"])
    assert any("reliability" in r for r in excluded["mock-flaky"])


def test_weight_override_changes_ranking(recommender):
    default = recommender.recommend("web-search")
    # crank reliability: mock-flaky should fall to last with certainty;
    # weights are partial overrides, normalized to sum 1
    heavy = recommender.recommend("web-search", Constraints(weights={"reliability": 10}))
    assert abs(sum(heavy["weights_used"].values()) - 1.0) < 1e-9
    assert heavy["weights_used"]["reliability"] > default["weights_used"]["reliability"]
    assert heavy["results"][-1]["provider"] == "mock-flaky"


def test_task_type_filter_narrows_every_axis(recommender, db_path):
    """Not just quality: "best for X" has to mean measured on X, so latency,
    cost and reliability are restricted to those runs too."""
    blended = recommender.recommend("web-search")
    factual = recommender.recommend("web-search", Constraints(task_type="factual"))

    assert blended["task_type"] is None
    assert factual["task_type"] == "factual"
    assert "factual" in factual["available_task_types"]

    top_blended = next(r for r in blended["results"] if r["provider"] == "mock-fast")
    top_factual = next(r for r in factual["results"] if r["provider"] == "mock-fast")
    # the filtered sample is the factual tasks only, not the whole suite
    category = load_category(CATEGORIES / "web-search.yaml")
    n_factual = sum(1 for t in category.tasks if t.task_type == "factual")
    assert 0 < n_factual < len(category.tasks)
    assert top_factual["judged_runs"] == n_factual
    assert top_blended["judged_runs"] == len(category.tasks)
    # latency is per-task in the mocks, so the filtered p50 must be recomputed
    # from the factual runs. Asserted against an independent recomputation from
    # the stored rows, not as inequality with the blend: p50 is a sample value,
    # and the suite's median run can legitimately also be the factual subset's
    # median (it was, on the 2026-08-31 CI run — identical floats).
    with RunStore(db_path) as store:
        runs = store.runs_for_batch(blended["batch_id"])
    factual_latencies = sorted(
        r["latency_ms"]
        for r in runs
        if r["provider"] == "mock-fast" and r["status"] == "ok" and r["task_type"] == "factual"
    )
    assert len(factual_latencies) == n_factual
    assert top_factual["per_axis"]["latency_p50_ms"] == _percentile(factual_latencies, 0.50)


def test_task_type_filter_can_change_the_ranking(tmp_path):
    """The reason this exists — measured on the real scraping suite,
    scrapingbee ranks last blended and first on structured pages. Built
    directly rather than through the mocks: whether the mock-hash quality
    landscape happens to invert depends on which task ids are in the suite,
    and this test must not fail because a task was added."""
    from agent_trust.harness.models import Rubric, RunOutcome, SearchResult, Task
    from agent_trust.harness.store import utcnow

    db = tmp_path / "runs.db"
    quality = {  # (provider, task_type) -> judge score: inverted by construction
        ("alpha", "factual"): 0.95,
        ("alpha", "niche"): 0.2,
        ("beta", "factual"): 0.6,
        ("beta", "niche"): 0.9,
    }
    with RunStore(db) as store:
        batch_id = store.start_batch("web-search", ["alpha", "beta"], 2)
        for (provider, task_type), score in quality.items():
            task = Task(
                id=f"x-{task_type}", task_type=task_type,
                rubric=Rubric(criteria=["c"]), input={"query": "q"},
            )
            run_id = store.record_run(
                batch_id, "web-search",
                RunOutcome(
                    task=task, provider=provider, provider_config={}, status="ok",
                    latency_ms=100.0, cost_usd=0.001, started_at=utcnow(),
                    request={}, raw_response={},
                    results=[SearchResult("t", "u", "s")],
                ),
            )
            store.record_judgment(run_id, "fake-judge", "v1", score, "fixed")

    rec = Recommender(db_path=db, categories_dir=CATEGORIES)
    # identical latency/cost/reliability, so quality alone decides each order
    factual = rec.recommend("web-search", Constraints(task_type="factual"))
    niche = rec.recommend("web-search", Constraints(task_type="niche"))
    assert factual["results"][0]["provider"] == "alpha"
    assert niche["results"][0]["provider"] == "beta"


def test_unknown_task_type_lists_the_valid_ones(recommender):
    with pytest.raises(RecommendError, match="Unknown task_type 'nope'") as exc:
        recommender.recommend("web-search", Constraints(task_type="nope"))
    assert "factual" in str(exc.value)  # tells the caller what it can ask for


def test_task_type_reaches_both_surfaces(db_path, tmp_path):
    """http.py and mcp_server.py are meant to be thin — verify neither drops it."""
    from agent_trust.api.mcp_server import build_server

    app = create_app(db_path=db_path, categories_dir=CATEGORIES)
    with TestClient(app) as client:
        r = client.get("/v1/recommend", params={"task_type": "factual"})
        assert r.status_code == 200 and r.json()["task_type"] == "factual"
        bad = client.get("/v1/recommend", params={"task_type": "nope"})
        assert bad.status_code == 400 and "Unknown task_type" in bad.json()["detail"]

    server = build_server(db_path=db_path, categories_dir=CATEGORIES)
    assert "task_type" in asyncio.run(server.list_tools())[0].input_schema["properties"]


def test_cli_scores_agree_with_the_api_on_published_scales(tmp_path, capsys):
    """`agent-trust scores` is how someone checks a published number, so it has
    to use the category's reference scales rather than the built-in defaults.
    It did not, which stayed invisible only because web-search's published
    scales happen to equal the defaults.
    """
    import shutil

    from agent_trust.cli import main

    categories = tmp_path / "categories"
    categories.mkdir()
    source = (CATEGORIES / "web-search.yaml").read_text()
    # publish scales that differ from DEFAULT_REFERENCE_SCALES
    scaled = source.replace("reference_max_ms: 5000", "reference_max_ms: 30000").replace(
        "reference_max_usd_per_1k: 20.0", "reference_max_usd_per_1k: 40.0"
    )
    (categories / "web-search.yaml").write_text(scaled)
    shutil.copytree(REPO_ROOT / "tasks", tmp_path / "tasks")

    category = load_category(categories / "web-search.yaml")
    db = tmp_path / "runs.db"
    with RunStore(db) as store:
        adapters = [build_adapter(n) for n in ("mock-fast", "mock-slow")]
        result = asyncio.run(run_batch(category, adapters, store, timeout_s=5))
        judge_batch(store, result.batch_id, {t.id: t for t in category.tasks}, FakeJudge())

    assert main(["scores", "--batch", "latest", "--db", str(db),
                 "--category", str(categories / "web-search.yaml")]) == 0
    printed = capsys.readouterr().out

    api = Recommender(db_path=db, categories_dir=categories).recommend("web-search")
    for entry in api["results"]:
        assert f"{entry['score']:.3f}" in printed, (
            f"{entry['provider']} scores {entry['score']:.3f} via the API but that "
            f"number is absent from the CLI output"
        )


def test_cli_rejects_an_explicit_batch_from_another_category(tmp_path):
    """`--batch latest` is category-scoped, but an explicit id used to be
    trusted as-is — `scores --batch <scraping-batch>` with the default category
    quietly ranked scraping runs on web-search's weights and scales."""
    from agent_trust.cli import main

    scraping = load_category(CATEGORIES / "scraping.yaml")
    db = tmp_path / "runs.db"
    with RunStore(db) as store:
        batch = asyncio.run(
            run_batch(scraping, [build_adapter("mock-fast")], store, timeout_s=5)
        )

    with pytest.raises(SystemExit) as exc:
        main(["scores", "--batch", batch.batch_id, "--db", str(db),
              "--category", str(CATEGORIES / "web-search.yaml")])
    assert "belongs to category 'scraping'" in str(exc.value)

    # an id that is nowhere in the database is named, not scored as empty
    with pytest.raises(SystemExit) as exc:
        main(["scores", "--batch", "deadbeef", "--db", str(db),
              "--category", str(CATEGORIES / "scraping.yaml")])
    assert "no batch 'deadbeef'" in str(exc.value)

    # the matching category still resolves the explicit id
    assert main(["scores", "--batch", batch.batch_id, "--db", str(db),
                 "--category", str(CATEGORIES / "scraping.yaml")]) == 0


def test_recommend_picks_the_latest_batch_of_that_category(tmp_path):
    """With two categories in one database, the newest batch overall is often
    not the newest batch of the category being asked about — and nothing
    downstream revalidates it, so scores would silently be computed from the
    wrong category's runs against this category's weights and task suite.
    """
    import shutil

    categories = tmp_path / "categories"
    categories.mkdir()
    for name in ("web-search", "scraping"):
        shutil.copy(CATEGORIES / f"{name}.yaml", categories / f"{name}.yaml")
    shutil.copytree(REPO_ROOT / "tasks", tmp_path / "tasks")

    db = tmp_path / "runs.db"
    web = load_category(categories / "web-search.yaml")
    scraping = load_category(categories / "scraping.yaml")
    with RunStore(db) as store:
        adapters = [build_adapter(n) for n in ("mock-fast", "mock-slow")]
        web_batch = asyncio.run(run_batch(web, adapters, store, timeout_s=5))
        judge_batch(store, web_batch.batch_id, {t.id: t for t in web.tasks}, FakeJudge())
        # a scraping batch lands *after* the web-search one, run by the same
        # mocks so it succeeds without network
        scrape_batch = asyncio.run(run_batch(scraping, adapters, store, timeout_s=5))
        judge_batch(
            store, scrape_batch.batch_id, {t.id: t for t in scraping.tasks}, FakeJudge()
        )
        assert store.latest_batch_id() == scrape_batch.batch_id  # newest overall
        assert store.latest_batch_id("web-search") == web_batch.batch_id

    out = Recommender(db_path=db, categories_dir=categories).recommend("web-search")
    assert out["batch_id"] == web_batch.batch_id
    # the web-search suite's runs, not the 4 scraping ones
    assert out["results"][0]["judged_runs"] == len(web.tasks) > 4
    assert set(out["available_task_types"]) & {"factual", "multi-hop"}


def test_recommend_surfaces_stability_across_batches(tmp_path):
    """Open item 5's confidence signal: a caller about to act on a rank needs
    to know whether it holds across nights or sits inside the noise. Stability
    is recomputed at the request's weights, and the separation verdict is the
    report panel's: separated only when the higher rank's worst batch still
    beats the lower rank's best."""
    category = load_category(CATEGORIES / "web-search.yaml")
    db = tmp_path / "runs.db"
    with RunStore(db) as store:
        for _ in range(3):
            result = asyncio.run(
                run_batch(
                    category,
                    [build_adapter("mock-fast"), build_adapter("mock-slow")],
                    store,
                    timeout_s=5,
                )
            )
            judge_batch(
                store, result.batch_id, {t.id: t for t in category.tasks}, FakeJudge()
            )
        # a scraping batch in the same db must not join web-search's window
        scraping = load_category(CATEGORIES / "scraping.yaml")
        asyncio.run(run_batch(scraping, [build_adapter("mock-fast")], store, timeout_s=5))

    rec = Recommender(db_path=db, categories_dir=CATEGORIES)
    out = rec.recommend("web-search")
    assert out["stability_window"]["batches"] == 3
    top, last = out["results"][0], out["results"][-1]
    assert top["provider"] == "mock-fast"
    st = top["stability"]
    assert st["batches"] == 3
    assert st["composite_range"]["min"] <= st["composite_range"]["max"]
    # the latency gulf between the mocks dwarfs run-to-run jitter
    assert st["separated_from_next"] is True
    # the last rank has nothing below it to separate from
    assert last["stability"]["separated_from_next"] is None
    assert "stability" in out["methodology"]

    # Recomputed at the request's weights, not the published ones: at pure
    # quality the mocks tie exactly (FakeJudge scores by task id alone), so
    # the pair that latency separates must now report overlap.
    pure = rec.recommend(
        "web-search",
        Constraints(weights={"quality": 1, "latency": 0, "cost": 0, "reliability": 0}),
    )
    assert pure["results"][0]["stability"]["separated_from_next"] is False


def test_stability_is_absent_until_history_exists(recommender):
    """One batch proves nothing, and the response should say nothing rather
    than dress a single point up as a range."""
    out = recommender.recommend("web-search")
    assert out["stability_window"] is None
    assert all(r["stability"] is None for r in out["results"])


def test_unknown_category_and_bad_weights(recommender):
    with pytest.raises(RecommendError, match="Unknown category"):
        recommender.recommend("nope")
    with pytest.raises(RecommendError, match="Unknown weight axes"):
        recommender.recommend("web-search", Constraints(weights={"vibes": 1.0}))


def test_outcome_signing_roundtrip(db_path):
    with RunStore(db_path) as store:
        secret = store.add_reporter("portfolio-agent-1")

    payload = new_signed_outcome(
        secret,
        category="web-search",
        provider="mock-fast",
        success=True,
        reporter_id="portfolio-agent-1",
        latency_observed_ms=120.0,
        notes="worked",
    )
    result = verify_and_record_outcome(db_path, payload)
    assert result["recorded"] and result["field_signal"]["reports"] == 1
    assert result["field_signal"]["success_rate"] == 1.0


def test_whole_number_latency_signs_the_same_on_both_sides(db_path):
    """Both surfaces parse `latency_observed_ms` as a float, so the server
    signs 640.0. A report built with the integer 640 — as USAGE.md's example
    is — used to sign `640` and be refused as an invalid signature, on HTTP
    and MCP alike."""
    import json

    from agent_trust.api.mcp_server import build_server

    with RunStore(db_path) as store:
        secret = store.add_reporter("whole-ms")

    def report():
        return new_signed_outcome(
            secret,
            category="web-search",
            provider="mock-fast",
            success=True,
            reporter_id="whole-ms",
            latency_observed_ms=640,
        )

    over_http = TestClient(create_app(db_path=db_path, categories_dir=CATEGORIES)).post(
        "/v1/report_outcome", json=report()
    )
    assert over_http.status_code == 200, over_http.text

    server = build_server(db_path=db_path, categories_dir=CATEGORIES)
    over_mcp = asyncio.run(server.call_tool("report_outcome", report()))
    assert not over_mcp.is_error, over_mcp.content
    assert json.loads(over_mcp.content[0].text)["field_signal"]["reports"] == 2

    # The same value signs to the same string either way; a different value
    # still does not.
    base = {"category": "web-search", "nonce": "n", "signed_at": "t"}
    whole = sign_outcome(secret, {**base, "latency_observed_ms": 640})
    assert whole == sign_outcome(secret, {**base, "latency_observed_ms": 640.0})
    assert whole != sign_outcome(secret, {**base, "latency_observed_ms": 641})
    # bool is an int in Python; the coercion is for numbers only.
    assert sign_outcome(secret, {**base, "latency_observed_ms": True}) != sign_outcome(
        secret, {**base, "latency_observed_ms": 1.0}
    )


def test_outcome_rejects_bad_signature_and_unknown_reporter(db_path):
    with RunStore(db_path) as store:
        secret = store.add_reporter("r1")
    payload = new_signed_outcome(
        secret,
        category="web-search",
        provider="mock-fast",
        success=False,
        reporter_id="r1",
    )
    good = payload["signature"]

    with pytest.raises(OutcomeAuthError, match="Invalid signature"):
        verify_and_record_outcome(db_path, {**payload, "signature": "deadbeef"})
    # tampered payload with a signature from different content
    with pytest.raises(OutcomeAuthError, match="Invalid signature"):
        verify_and_record_outcome(
            db_path, {**payload, "provider": "mock-slow", "signature": good}
        )
    with pytest.raises(OutcomeAuthError, match="Unknown reporter"):
        verify_and_record_outcome(
            db_path, {**payload, "reporter_id": "ghost", "signature": good}
        )


def test_field_signal_surfaces_in_recommend_but_not_score(recommender, db_path):
    baseline = recommender.recommend("web-search")
    with RunStore(db_path) as store:
        secret = store.add_reporter("r2")
    for success in (True, True, False):
        verify_and_record_outcome(
            db_path,
            new_signed_outcome(
                secret,
                category="web-search",
                provider="mock-fast",
                success=success,
                reporter_id="r2",
            ),
        )

    after = recommender.recommend("web-search")
    top = after["results"][0]
    assert top["field_signal"]["reports"] == 3
    assert top["field_signal"]["success_rate"] == pytest.approx(2 / 3)
    # field signal must NOT move the benchmark composite
    assert top["score"] == baseline["results"][0]["score"]


def test_http_api(db_path):
    app = create_app(db_path=db_path, categories_dir=CATEGORIES)
    client = TestClient(app)

    r = client.get("/v1/recommend", params={"category": "web-search"})
    assert r.status_code == 200 and r.json()["results"][0]["rank"] == 1

    # The API default deliberately stays web-search even though the landing
    # page is scraping (2026-11-24) — a published contract existing
    # agents may rely on; changing it is a decision, not a drive-by.
    bare = client.get("/v1/recommend")
    assert bare.status_code == 200 and bare.json()["category"] == "web-search"

    r = client.get(
        "/v1/recommend",
        params={"category": "web-search", "max_latency_p50_ms": 200, "weight_cost": 0.5},
    )
    body = r.json()
    assert r.status_code == 200
    assert {e["provider"] for e in body["excluded"]} >= {"mock-slow"}

    assert client.get("/v1/recommend", params={"category": "nope"}).status_code == 400
    assert "SharpBench" in client.get("/llms.txt").text
    assert client.get("/healthz").json() == {"ok": True}

    index = client.get("/")
    assert index.status_code == 200
    assert "Which scraping provider should your agent use?" in index.text
    assert index.text.startswith("<!doctype html>")

    with RunStore(db_path) as store:
        secret = store.add_reporter("http-agent")
    payload = new_signed_outcome(
        secret,
        category="web-search",
        provider="mock-fast",
        success=True,
        reporter_id="http-agent",
    )
    r = client.post("/v1/report_outcome", json=payload)
    assert r.status_code == 200 and r.json()["recorded"]

    bad = {**payload, "signature": "nope"}
    assert client.post("/v1/report_outcome", json=bad).status_code == 401


def test_outcomes_db_split(db_path, tmp_path):
    """Outcome reports in a separate db survive benchmark-db replacement."""
    outcomes_db = tmp_path / "outcomes.db"
    rec = Recommender(
        db_path=db_path, categories_dir=CATEGORIES, outcomes_db_path=outcomes_db
    )
    with RunStore(outcomes_db) as store:
        secret = store.add_reporter("split-agent")
    payload = new_signed_outcome(
        secret,
        category="web-search",
        provider="mock-fast",
        success=True,
        reporter_id="split-agent",
    )
    verify_and_record_outcome(outcomes_db, payload)

    out = rec.recommend("web-search")
    top = next(r for r in out["results"] if r["provider"] == "mock-fast")
    assert top["field_signal"]["reports"] == 1
    # the benchmark db never saw the outcome
    with RunStore(db_path) as store:
        assert store.field_signal("web-search") == {}


def test_mcp_mounted_over_http(db_path, tmp_path):
    """The /mcp endpoint speaks streamable HTTP on the same service."""
    app = create_app(
        db_path=db_path,
        categories_dir=CATEGORIES,
        outcomes_db_path=tmp_path / "outcomes.db",
    )
    with TestClient(app) as client:  # context manager runs the mounted lifespan
        r = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "0"},
                },
            },
            headers={"Accept": "application/json, text/event-stream"},
            follow_redirects=False,  # MCP clients don't follow redirects
        )
        assert r.status_code == 200, r.text
        assert r.json()["result"]["serverInfo"]["name"] == "agent-trust"


def test_a_callers_mistake_is_explained_over_mcp_as_it_is_over_http(db_path, tmp_path):
    """An agent that gets a call wrong has to be told what was wrong. The MCP
    library forwards only a ToolError's text to the calling model; any other
    exception is treated as a crash and becomes a bare "Error executing tool
    recommend". The tools raised plain exceptions, so on 2026-12-04 the live
    endpoint answered an unknown category with exactly that — no list of the
    categories that exist — while the same request over HTTP got the list.

    The test goes through the mounted endpoint, which is what a client reads,
    and holds each MCP error to the HTTP `detail` for the same input, so the
    two surfaces cannot drift apart again. CI installs the newest library, the
    one that hides the text; an older local install passes either way."""
    app = create_app(
        db_path=db_path,
        categories_dir=CATEGORIES,
        outcomes_db_path=tmp_path / "outcomes.db",
    )
    unsigned = new_signed_outcome(
        "not-a-real-secret",
        category="web-search",
        provider="mock-fast",
        success=True,
        reporter_id="nobody",
    )
    zero = {f"weight_{axis}": 0 for axis in ("quality", "latency", "cost", "reliability")}

    with TestClient(app) as client:

        def over_mcp(tool, arguments):
            r = client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": tool, "arguments": arguments},
                },
                headers={"Accept": "application/json, text/event-stream"},
            )
            assert r.status_code == 200, r.text
            result = r.json()["result"]
            assert result["isError"] is True, result
            return result["content"][0]["text"]

        for arguments in (
            {"category": "ocr"},
            {"category": "web-search", "task_type": "no-such-type"},
            {"category": "web-search", **zero},
            {"category": "code-execution"},  # known, but no batch in this db
        ):
            over_http = client.get("/v1/recommend", params=arguments)
            assert over_http.status_code == 400, over_http.text
            assert over_http.json()["detail"] in over_mcp("recommend", arguments), arguments

        # the one an agent meets first: it names the categories that do exist
        assert "Known categories: code-execution, scraping, web-search" in over_mcp(
            "recommend", {"category": "ocr"}
        )

        over_http = client.post("/v1/report_outcome", json=unsigned)
        assert over_http.status_code == 401, over_http.text
        assert over_http.json()["detail"] in over_mcp("report_outcome", unsigned)


def test_a_crash_in_a_tool_is_still_not_described_to_the_caller(db_path, monkeypatch):
    """The other half of the rule above: only the caller's own mistakes are
    passed back. An unexpected exception may carry a path or a query, so its
    text must not become something a caller can read by provoking it. Asserted
    on what the tool raises, which holds on every library version: the newest
    one then hides the text, and a ToolError is the only thing it never hides."""
    from mcp.server.mcpserver.exceptions import ToolError

    from agent_trust.api import mcp_server

    def crash(self, *args, **kwargs):
        raise RuntimeError("/data/outcomes.db is locked")

    monkeypatch.setattr(mcp_server.Recommender, "recommend", crash)
    server = mcp_server.build_server(db_path=db_path, categories_dir=CATEGORIES)
    with pytest.raises(Exception) as caught:
        asyncio.run(server.call_tool("recommend", {"category": "web-search"}))
    assert not isinstance(caught.value.__cause__, ToolError)
    assert isinstance(caught.value.__cause__, RuntimeError)


def test_mcp_server_tools(db_path):
    import json

    from agent_trust.api.mcp_server import build_server

    server = build_server(db_path=db_path, categories_dir=CATEGORIES)
    tools = asyncio.run(server.list_tools())
    assert {t.name for t in tools} == {"recommend", "report_outcome"}
    # A model reads only this text before choosing arguments: `category` is a
    # free string, so the description names every category the server serves.
    described = {t.name: t.description for t in tools}
    for name in ("code-execution", "scraping", "web-search"):
        assert name in described["recommend"]

    result = asyncio.run(server.call_tool("recommend", {"weight_latency": 0.6}))
    assert not result.is_error
    out = json.loads(result.content[0].text)
    assert out["results"][0]["provider"] == "mock-fast"
    # partial override normalized against untouched defaults: 0.6 / 1.4
    assert out["weights_used"]["latency"] == pytest.approx(0.6 / 1.4)


def test_preview_maturity_travels_with_every_recommendation(tmp_path):
    """The API serves a category the moment its file exists, so 'this is a
    preview' has to be in the response — a 4-task ranking and a 50-task one
    are otherwise indistinguishable to a caller. No shipped category is a
    preview since scraping was published (2026-11-24), so the path is
    exercised on a copy of scraping's config with the declaration flipped
    back: the mechanism has to keep working for the next category that
    starts as one."""
    import shutil

    root = tmp_path / "repo"
    (root / "categories").mkdir(parents=True)
    shutil.copytree(CATEGORIES.parent / "tasks" / "scraping", root / "tasks" / "scraping")
    text = (CATEGORIES / "scraping.yaml").read_text()
    assert text.count("\nmaturity: published\n") == 1
    (root / "categories" / "scraping.yaml").write_text(
        text.replace("\nmaturity: published\n", "\nmaturity: preview\n")
    )
    scraping = load_category(root / "categories" / "scraping.yaml")
    assert scraping.maturity == "preview"
    db = tmp_path / "runs.db"
    with RunStore(db) as store:
        adapters = [build_adapter(n) for n in ("mock-fast", "mock-slow")]
        result = asyncio.run(run_batch(scraping, adapters, store, timeout_s=5))
        judge_batch(store, result.batch_id, {t.id: t for t in scraping.tasks}, FakeJudge())

    out = Recommender(db_path=db, categories_dir=root / "categories").recommend("scraping")
    assert out["maturity"] == "preview"
    assert out["caveats"] and any("noise floor" in c.lower() for c in out["caveats"])
    assert "PREVIEW" in out["methodology"]


def test_published_category_states_its_maturity_and_limits(recommender):
    out = recommender.recommend("web-search")
    assert out["maturity"] == "published"
    assert "PREVIEW" not in out["methodology"]
    assert out["methodology"].startswith("Scores computed")
    # published still means "carries its known limits", not "unqualified"
    assert any("latency" in c.lower() for c in out["caveats"])


def test_root_is_category_aware(db_path):
    """The nightly renders a report per category; the served root used to be
    hardcoded to web-search, which made every other category invisible. The
    landing category is scraping (2026-11-24, the day it was published;
    code-execution held the slot from 2026-09-01); the API default
    deliberately stays web-search, pinned in test_http_api."""
    app = create_app(db_path=db_path, categories_dir=CATEGORIES)
    client = TestClient(app)

    default = client.get("/")
    assert default.status_code == 200
    assert "Which scraping provider should your agent use?" in default.text
    # the root is the landing category's canonical address, and it is a
    # published page: no preview banner, no preview word in the switcher
    assert '<link rel="canonical" href="https://sharpbench.com/">' in default.text
    assert 'class="caveats preview"' not in default.text
    assert '<span class="pv">preview</span>' not in default.text
    # nav exposes the other categories
    assert "?category=code-execution" in default.text

    ws = client.get("/", params={"category": "web-search"})
    assert ws.status_code == 200
    assert "Which web-search provider should your agent use?" in ws.text
    # known category, no batches in this db yet -> not found is wrong, 503 is right
    empty = client.get("/", params={"category": "code-execution"})
    assert empty.status_code == 503
    # and it says where the data is: a database from the keyless demo holds
    # one category, and the bare `/` asks for another
    assert "has data for: /scraping, /web-search" in empty.json()["detail"]
    unknown = client.get("/", params={"category": "nope"})
    assert unknown.status_code == 404 and "Known:" in unknown.json()["detail"]


def test_bare_category_paths_redirect_to_the_report(db_path):
    """/scraping and friends are what a reader retypes from a comment thread;
    a plain-text 404 there was the external tester's first finding
    (docs/site-feedback.md F-10)."""
    app = create_app(db_path=db_path, categories_dir=CATEGORIES)
    client = TestClient(app)

    for name in ("web-search", "scraping", "code-execution"):
        r = client.get(f"/{name}", follow_redirects=False)
        assert r.status_code == 307
        assert r.headers["location"] == f"/?category={name}"
    # following the redirect lands on the report itself
    followed = client.get("/web-search")
    assert followed.status_code == 200
    assert "Which web-search provider should your agent use?" in followed.text
    # only known categories get a path; anything else still falls through
    assert client.get("/nonesuch").status_code == 404


def test_source_redirects_to_the_public_repository(db_path):
    """The address given out for the code is ours, not the git host's, so the
    host or the owner can change without breaking a link somebody wrote
    down. Temporary for the same reason. The target is spelled out here so
    that changing where the public is sent takes a deliberate second edit."""
    app = create_app(db_path=db_path, categories_dir=CATEGORIES)
    client = TestClient(app)
    r = client.get("/source", follow_redirects=False)
    assert r.status_code == 307
    assert r.headers["location"] == "https://github.com/aif-projects/sharpbench"
    assert client.head("/source", follow_redirects=False).status_code == 307
    # agents are told where it is; it is not an API operation
    assert "/source" in client.get("/llms.txt").text
    assert "/source" not in client.get("/openapi.json").text


def test_head_is_answered_like_get(db_path):
    """Uptime monitors, unfurlers, and `curl -I` lead with HEAD; every route
    404'd it via the MCP fallthrough (docs/site-feedback.md F-5). Same status
    and headers as GET, empty body."""
    app = create_app(db_path=db_path, categories_dir=CATEGORIES)
    client = TestClient(app)
    for path in ("/", "/llms.txt", "/v1/recommend?category=web-search", "/healthz"):
        head = client.head(path)
        get = client.get(path)
        assert head.status_code == get.status_code == 200, path
        assert head.content == b"", path
        assert head.headers.get("content-type") == get.headers.get("content-type"), path
    # the redirect answers HEAD too — monitors probe shared links verbatim
    assert client.head("/scraping", follow_redirects=False).status_code == 307


def test_llms_txt_lists_categories_with_maturity(db_path):
    app = create_app(db_path=db_path, categories_dir=CATEGORIES)
    body = TestClient(app).get("/llms.txt").text
    assert "## Categories" in body
    assert "- web-search (6 providers)" in body
    assert "- scraping (5 providers)" in body
    # every shipped category is published, so no line carries the marker
    assert "PREVIEW" not in body


def test_replayed_report_is_rejected(db_path):
    """The whole point of the nonce: one valid signed report must not be
    postable forever to inflate field_signal."""
    with RunStore(db_path) as store:
        secret = store.add_reporter("replayer")
    payload = new_signed_outcome(
        secret, category="web-search", provider="mock-fast", success=True,
        reporter_id="replayer",
    )
    assert verify_and_record_outcome(db_path, payload)["recorded"]

    with pytest.raises(OutcomeAuthError, match="replayed|already used"):
        verify_and_record_outcome(db_path, payload)

    # and the replay left no trace in the aggregate
    with RunStore(db_path) as store:
        assert store.field_signal("web-search")["mock-fast"]["reports"] == 1


def test_outcome_for_an_unknown_category_is_rejected_when_names_are_supplied(db_path):
    """A junk category still verifies — the signature only proves who sent it.
    Unchecked, it sits invisibly in the volume db and surfaces retroactively
    the day a category by that name ships."""
    with RunStore(db_path) as store:
        secret = store.add_reporter("junker")
    payload = new_signed_outcome(
        secret, category="not-a-category", provider="mock-fast", success=True,
        reporter_id="junker",
    )
    with pytest.raises(RecommendError, match="Unknown category 'not-a-category'"):
        verify_and_record_outcome(
            db_path, payload, known_categories=["web-search", "scraping"]
        )
    with RunStore(db_path) as store:
        assert store.field_signal("not-a-category") == {}
    # library callers that pass no list keep the permissive behavior
    assert verify_and_record_outcome(db_path, payload)["recorded"]


def test_report_outcome_rejects_an_unknown_category_over_http(db_path):
    """The HTTP surface passes the served categories through, so the check is
    live where reports actually arrive."""
    app = create_app(db_path=db_path, categories_dir=CATEGORIES)
    client = TestClient(app)
    with RunStore(db_path) as store:
        secret = store.add_reporter("http-junker")
    payload = new_signed_outcome(
        secret, category="not-a-category", provider="mock-fast", success=True,
        reporter_id="http-junker",
    )
    r = client.post("/v1/report_outcome", json=payload)
    assert r.status_code == 400
    assert "Unknown category" in r.json()["detail"]


def test_stale_report_is_rejected(db_path):
    from datetime import datetime, timedelta, timezone

    from agent_trust.api.recommender import sign_outcome

    with RunStore(db_path) as store:
        secret = store.add_reporter("slowpoke")
    stale = {
        "category": "web-search",
        "provider": "mock-fast",
        "success": True,
        "reporter_id": "slowpoke",
        "nonce": "n-1",
        "signed_at": (
            datetime.now(timezone.utc) - timedelta(minutes=30)
        ).isoformat(),
    }
    stale["signature"] = sign_outcome(secret, stale)
    # correctly signed, still refused: the timestamp is what expired
    with pytest.raises(OutcomeAuthError, match="freshness window"):
        verify_and_record_outcome(db_path, stale)


def test_replay_fields_are_covered_by_the_signature(db_path):
    """The actual attack: capture a valid report, then rewrite the nonce and
    timestamp to make it look fresh and single-use again. Both are signed, so
    both edits have to invalidate it."""
    from datetime import datetime, timezone

    with RunStore(db_path) as store:
        secret = store.add_reporter("tamperer")
    payload = new_signed_outcome(
        secret, category="web-search", provider="mock-fast", success=True,
        reporter_id="tamperer",
    )
    # each substitute is individually well-formed and would pass validation —
    # only the signature catches them
    for field, forged in (
        ("nonce", "a-fresh-looking-nonce"),
        ("signed_at", datetime.now(timezone.utc).isoformat()),
    ):
        assert forged != payload[field]
        with pytest.raises(OutcomeAuthError, match="Invalid signature"):
            verify_and_record_outcome(db_path, {**payload, field: forged})


def test_admin_can_provision_a_reporter_over_http(db_path, tmp_path):
    """Without this the hosted feedback loop is a dead end: reporter-add is
    CLI-only, so no identity ever existed on the deployed volume."""
    outcomes_db = tmp_path / "outcomes.db"
    app = create_app(
        db_path=db_path,
        categories_dir=CATEGORIES,
        outcomes_db_path=outcomes_db,
        admin_token="s3cret-token",
    )
    client = TestClient(app)
    auth = {"Authorization": "Bearer s3cret-token"}

    assert client.post("/v1/admin/reporters", json={"reporter_id": "a"}).status_code == 401
    assert client.post(
        "/v1/admin/reporters", json={"reporter_id": "a"},
        headers={"Authorization": "Bearer wrong"},
    ).status_code == 401

    r = client.post("/v1/admin/reporters", json={"reporter_id": "agent-7"}, headers=auth)
    assert r.status_code == 201
    secret = r.json()["secret"]
    assert secret and r.json()["reporter_id"] == "agent-7"

    dupe = client.post("/v1/admin/reporters", json={"reporter_id": "agent-7"}, headers=auth)
    assert dupe.status_code == 409

    # the issued identity actually works end to end, against the outcomes db
    report = new_signed_outcome(
        secret, category="web-search", provider="mock-fast", success=True,
        reporter_id="agent-7",
    )
    posted = client.post("/v1/report_outcome", json=report)
    assert posted.status_code == 200 and posted.json()["field_signal"]["reports"] == 1


def test_reporter_endpoint_is_absent_unless_configured(db_path):
    """No token configured -> 404, not 403: a disabled endpoint should not
    advertise that it exists."""
    app = create_app(db_path=db_path, categories_dir=CATEGORIES, admin_token=None)
    r = TestClient(app).post(
        "/v1/admin/reporters", json={"reporter_id": "x"},
        headers={"Authorization": "Bearer anything"},
    )
    assert r.status_code == 404


def test_about_page_discloses_builder_and_neutrality(db_path):
    """The disclosure page must name who builds this and state the
    neutrality terms. Two sections have been deliberately removed: the
    related-party section (2026-08-24 — the rule itself still governs
    category selection) and the funding section (2026-08-31). Reinstating
    either is a decision, not a drive-by, and a separate check keeps what
    they named out of everything published. The page must stay
    discoverable: linked from the report nav and listed in llms.txt."""
    app = create_app(db_path=db_path, categories_dir=CATEGORIES)
    client = TestClient(app)
    r = client.get("/about")
    assert r.status_code == 200
    assert "Rishabh Singhal" in r.text
    assert "No provider pays" in r.text
    assert 'href="/about"' in client.get("/").text
    assert "/about" in client.get("/llms.txt").text


def test_every_served_page_links_to_the_code(db_path):
    """The public-user review (2026-12-04) found no link to the code on any
    page: only /llms.txt mentioned it, on a site whose argument is that the
    numbers can be reproduced. The masthead carries it now, and /about says
    what the code does and does not let a reader check. The link is the
    /source redirect, never the git host, so moving the copy stays a change
    in one place."""
    client = TestClient(create_app(db_path=db_path, categories_dir=CATEGORIES))
    for path in ("/", "/?category=web-search", "/about"):
        page = client.get(path)
        assert page.status_code == 200, path
        nav = page.text[page.text.index('<nav class="cats">'):page.text.index("</nav>")]
        assert '<a href="/source">source</a>' in nav, path
        assert "github.com/aif-projects" not in page.text, path

    about = " ".join(client.get("/about").text.split())
    assert '<a href="/source">read the source</a>' in about
    # the same limit the README states: the code re-runs the benchmark, and
    # the stored runs behind the live numbers are not out yet
    assert "archived per batch and not published yet" in about
    report = " ".join(client.get("/").text.split())
    assert "that batch's archive, which is not public yet" in report


def test_errata_are_disclosed_and_excluded(db_path, monkeypatch):
    """An erratum on the serving batch removes the provider from the ranking
    and says so in the response. A silent absence reads as "not offered",
    and an exclusion nobody can audit is the manipulation this project
    exists to resist — so the response names the provider and the reason."""
    from agent_trust.errata import EXCLUDED_MEASUREMENTS

    with RunStore(db_path) as store:
        batch_id = store.latest_batch_id("web-search")
    monkeypatch.setitem(
        EXCLUDED_MEASUREMENTS, (batch_id, "mock-fast"), "account artifact (test)"
    )

    out = Recommender(db_path=db_path, categories_dir=CATEGORIES).recommend("web-search")
    named = {r["provider"] for r in out["results"]}
    named |= {e["provider"] for e in out["excluded"]}
    assert "mock-fast" not in named
    assert out["errata"] == [{"provider": "mock-fast", "reason": "account artifact (test)"}]
    assert "errata" in out["methodology"]


def test_no_errata_means_a_null_field(recommender):
    out = recommender.recommend("web-search")
    assert out["errata"] is None
    assert "errata" not in out["methodology"]


def test_social_card_is_served_and_named_in_the_meta(db_path):
    """F-7's last open half: full OG meta shipped 2026-08-04 with no image,
    so every share unfurled as bare text — on exactly the channels the
    go-public plan (PROJECT.md item 27) posts to first. The image URL is
    absolute (the OG spec requires one) and names the canonical domain."""
    app = create_app(db_path=db_path, categories_dir=CATEGORIES)
    client = TestClient(app)

    png = client.get("/og.png")
    assert png.status_code == 200
    assert png.headers["content-type"] == "image/png"
    assert png.content[:8] == b"\x89PNG\r\n\x1a\n"
    assert "max-age" in png.headers.get("cache-control", "")
    # unfurlers and monitors lead with HEAD (F-5's clientele)
    assert client.head("/og.png").status_code == 200

    for path in ("/", "/about"):
        page = client.get(path).text
        assert (
            '<meta property="og:image" '
            'content="https://sharpbench.com/og.png">' in page
        ), path
        assert 'content="summary_large_image"' in page, path


# ---------------------------------------------------------------------------
# Red-team pass, 2026-08-31 (PROJECT.md item 28)


def test_category_resolution_uses_the_allowlist_not_the_filesystem(recommender, db_path):
    """Gating on path existence let "../categories/web-search" walk off the
    categories directory and load a config by disk path; every surface must
    resolve categories through the same allowlist."""
    for name in ("../categories/web-search", "web-search/../web-search"):
        with pytest.raises(RecommendError, match="Unknown category"):
            recommender.recommend(name)
    app = create_app(db_path=db_path, categories_dir=CATEGORIES)
    r = TestClient(app).get("/v1/recommend?category=..%2Fcategories%2Fweb-search")
    assert r.status_code == 400
    assert "Unknown category" in r.json()["detail"]


def test_methodology_names_the_instrument_the_category_declares(tmp_path, recommender):
    """The methodology string claimed an LLM judge on every category —
    including rubric-checks code-execution, whose whole pitch is that no
    judge model runs. Same defect class as site-feedback F-14, on the
    surface agents actually consume."""
    assert (
        "LLM-judged against per-task rubrics"
        in recommender.recommend("web-search")["methodology"]
    )

    scraping = load_category(CATEGORIES / "scraping.yaml")
    db = tmp_path / "hybrid.db"
    with RunStore(db) as store:
        result = asyncio.run(
            run_batch(scraping, [build_adapter("mock-fast")], store, timeout_s=5)
        )
        judge_batch(store, result.batch_id, {t.id: t for t in scraping.tasks}, FakeJudge())
    out = Recommender(db_path=db, categories_dir=CATEGORIES).recommend("scraping")
    assert "blends deterministic rubric checks (50%)" in out["methodology"]
    assert "LLM-judged against per-task rubrics" not in out["methodology"]

    from agent_trust.api.recommender import _quality_clause

    clause = _quality_clause(load_category(CATEGORIES / "code-execution.yaml"))
    assert "no judge model is involved" in clause


def test_admin_endpoint_is_absent_from_the_public_schema(db_path):
    """An admin surface should not advertise itself: it was listed in the
    public /docs and /openapi.json, request schema and all."""
    app = create_app(db_path=db_path, categories_dir=CATEGORIES, admin_token="tok")
    client = TestClient(app)
    spec = client.get("/openapi.json").json()
    assert "/v1/admin/reporters" not in spec["paths"]
    # still live, just unadvertised
    assert client.post("/v1/admin/reporters", json={"reporter_id": "a"}).status_code == 401


def test_baseline_headers_on_every_response(db_path):
    """HSTS and nosniff on every surface — JSON, HTML, health, errors. Their
    absence was the cheapest drive-by critique of a public data API."""
    app = create_app(db_path=db_path, categories_dir=CATEGORIES)
    client = TestClient(app)
    for path in ("/healthz", "/v1/recommend?category=web-search", "/", "/robots.txt"):
        r = client.get(path)
        assert r.headers["strict-transport-security"].startswith("max-age="), path
        assert r.headers["x-content-type-options"] == "nosniff", path
    assert client.get("/v1/recommend?category=nope").headers["x-content-type-options"] == "nosniff"


def test_robots_txt_serves_and_points_at_llms_txt(db_path):
    """A robots.txt 404 reads as neglect on a site whose pitch is that agents
    should read it."""
    r = TestClient(create_app(db_path=db_path, categories_dir=CATEGORIES)).get("/robots.txt")
    assert r.status_code == 200
    assert "User-agent: *" in r.text and "/llms.txt" in r.text


def test_canonical_link_names_the_canonical_domain(db_path):
    """Three hostnames serve byte-identical pages; the canonical link keeps
    indexers on the one URL meant to live in people's prompts. The root is the
    default category's canonical form — declaring /?category=<default>
    canonical would split it in two — and a non-default category's canonical
    is its query form."""
    client = TestClient(create_app(db_path=db_path, categories_dir=CATEGORIES))
    assert '<link rel="canonical" href="https://sharpbench.com/">' in client.get("/").text
    assert (
        '<link rel="canonical" href="https://sharpbench.com/?category=web-search">'
        in client.get("/", params={"category": "web-search"}).text
    )
    assert (
        '<link rel="canonical" href="https://sharpbench.com/about">'
        in client.get("/about").text
    )


def test_smoke_test_reporter_never_serves_as_field_signal(recommender, db_path):
    """The 2026-07-30 loop verification posted one signed report from
    portfolio-agent-1. A success_rate built from our own smoke test, served
    as "signed outcome reports from agents", is the seeding field_signal
    exists to resist — excluded from the served aggregate, stored untouched."""
    with RunStore(db_path) as store:
        smoke = store.add_reporter("portfolio-agent-1")
        real = store.add_reporter("real-agent")
    verify_and_record_outcome(
        db_path,
        new_signed_outcome(
            smoke,
            category="web-search",
            provider="mock-fast",
            success=True,
            reporter_id="portfolio-agent-1",
        ),
    )
    out = recommender.recommend("web-search")
    top = next(r for r in out["results"] if r["provider"] == "mock-fast")
    assert top["field_signal"] is None

    verify_and_record_outcome(
        db_path,
        new_signed_outcome(
            real,
            category="web-search",
            provider="mock-fast",
            success=False,
            reporter_id="real-agent",
        ),
    )
    out = recommender.recommend("web-search")
    top = next(r for r in out["results"] if r["provider"] == "mock-fast")
    assert top["field_signal"] == {
        "reports": 1,
        "success_rate": 0.0,
        "distinct_reporters": 1,
    }
    # the stored reports themselves are untouched
    with RunStore(db_path) as store:
        assert store.field_signal("web-search")["mock-fast"]["reports"] == 2


def test_unresolved_rank_is_named_in_the_rationale(tmp_path):
    """A bare rank integer presents a coin flip as an order; when
    separated_from_next is false, the prose a caller actually reads must say
    so too."""
    category = load_category(CATEGORIES / "web-search.yaml")
    db = tmp_path / "runs.db"
    with RunStore(db) as store:
        for _ in range(2):
            result = asyncio.run(
                run_batch(
                    category,
                    [build_adapter("mock-fast"), build_adapter("mock-slow")],
                    store,
                    timeout_s=5,
                )
            )
            judge_batch(
                store, result.batch_id, {t.id: t for t in category.tasks}, FakeJudge()
            )
    rec = Recommender(db_path=db, categories_dir=CATEGORIES)
    # FakeJudge scores are provider-free, so at quality-only weights the two
    # mocks tie exactly — an ordering the data cannot resolve
    tied = rec.recommend(
        "web-search",
        Constraints(weights={"quality": 1, "latency": 0, "cost": 0, "reliability": 0}),
    )
    top = tied["results"][0]
    assert top["stability"]["separated_from_next"] is False
    assert "treat the pair as a tie" in top["rationale"]
    # which pair: the rationale is quoted by clients, in sentences about a
    # third provider, so an unnamed "the pair" reads as a contradiction there
    assert f"not separated from {tied['results'][1]['provider']}, the next rank" in top["rationale"]
    # and absent when the separation is real (the latency gulf between mocks)
    separated = rec.recommend("web-search")
    assert separated["results"][0]["stability"]["separated_from_next"] is True
    assert "treat the pair as a tie" not in separated["results"][0]["rationale"]


def test_mcp_tools_say_what_they_change_and_who_may_report(db_path, tmp_path):
    """What a client is told before any call. `recommend` is a lookup and is
    marked as one; without the hint a client must treat it as a possible
    write. `report_outcome` only adds a row. And the server no longer tells
    every agent that connects to report: a report needs an identity the
    operator issued, which almost no caller has."""
    app = create_app(
        db_path=db_path, categories_dir=CATEGORIES, outcomes_db_path=tmp_path / "o.db"
    )
    headers = {"Accept": "application/json, text/event-stream"}

    def rpc(method, params):
        body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        return client.post("/mcp", json=body, headers=headers).json()["result"]

    with TestClient(app) as client:
        hello = rpc(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "t", "version": "0"},
            },
        )
        tools = {t["name"]: t for t in rpc("tools/list", {})["tools"]}

    assert tools["recommend"]["annotations"]["readOnlyHint"] is True
    assert tools["report_outcome"]["annotations"]["destructiveHint"] is False
    assert tools["report_outcome"]["annotations"].get("readOnlyHint") is not True
    assert "skip it if you do not" in hello["instructions"]
    assert "issued by the service operator" in tools["report_outcome"]["description"]


def test_an_outcome_report_must_name_a_provider_the_category_measures(db_path, tmp_path):
    """The junk-category hole, one level down. A report about a provider the
    category has never measured verified, was stored, and was shown nowhere —
    until the day a provider by that name is added. Both surfaces refuse it
    and say which providers exist."""
    import json

    from agent_trust.api.mcp_server import build_server

    outcomes = tmp_path / "outcomes.db"
    with RunStore(outcomes) as store:
        secret = store.add_reporter("typo")

    def report(provider):
        return new_signed_outcome(
            secret, category="web-search", provider=provider, success=True,
            reporter_id="typo",
        )

    client = TestClient(
        create_app(db_path=db_path, categories_dir=CATEGORIES, outcomes_db_path=outcomes)
    )
    refused = client.post("/v1/report_outcome", json=report("serpr"))
    assert refused.status_code == 400
    detail = refused.json()["detail"]
    assert "Unknown provider 'serpr' for category 'web-search'" in detail
    # declared by the category, and measured in this database's latest batch
    assert "serper" in detail and "mock-fast" in detail

    server = build_server(
        db_path=db_path, categories_dir=CATEGORIES, outcomes_db_path=outcomes
    )
    with pytest.raises(Exception, match="Unknown provider 'serpr'"):
        asyncio.run(server.call_tool("report_outcome", report("serpr")))

    with RunStore(outcomes) as store:
        assert store.field_signal("web-search") == {}
    # a declared provider this database has no run for is still a real one
    accepted = client.post("/v1/report_outcome", json=report("serper"))
    assert accepted.status_code == 200, accepted.text
    over_mcp = asyncio.run(server.call_tool("report_outcome", report("mock-fast")))
    assert json.loads(over_mcp.content[0].text)["recorded"] is True


def test_cost_names_its_unit_and_shows_a_price_under_ten_cents(tmp_path):
    """`cost_per_1k_calls_usd` is per 1,000 billing units, and for a sandbox
    the unit is a second: about $0.03 per 1,000. The field said calls with
    nothing beside it, and a cap of 0.025 excluded a provider with "cost
    $0.03/1k exceeds max $0.03/1k"."""
    from agent_trust.harness.models import RunOutcome
    from agent_trust.harness.store import utcnow

    category = load_category(CATEGORIES / "web-search.yaml")
    db = tmp_path / "seconds.db"
    with RunStore(db) as store:
        batch_id = store.start_batch(category.name, ["sandbox"], 1)
        run_id = store.record_run(
            batch_id,
            category.name,
            RunOutcome(
                task=category.tasks[0], provider="sandbox", provider_config={},
                status="ok", latency_ms=800.0, cost_usd=0.000028 * 4,
                units_consumed=4.0, unit="second", started_at=utcnow(),
                request={}, raw_response={}, results=[],
            ),
        )
        store.record_judgment(run_id, "judge", "v1", 1.0, "ran")

    rec = Recommender(db_path=db, categories_dir=CATEGORIES)
    row = rec.recommend("web-search")["results"][0]
    assert row["per_axis"]["cost_per_1k_calls_usd"] == pytest.approx(0.028)
    assert row["per_axis"]["cost_unit"] == "second"
    assert "$0.0280/1k seconds" in row["rationale"]

    capped = rec.recommend("web-search", Constraints(max_cost_per_1k=0.025))
    assert capped["excluded"][0]["excluded_because"] == [
        "cost $0.0280/1k seconds exceeds max $0.0250/1k"
    ]
    # every price of ten cents or more reads exactly as it always did
    from agent_trust.scoring.scores import usd_per_1k

    assert [usd_per_1k(v) for v in (17, 1.0, 0.2, 0.1, 0)] == [
        "$17.00", "$1.00", "$0.20", "$0.10", "$0.00",
    ]


def test_judge_with_no_credentials_stops_once_and_says_what_to_do(tmp_path, capsys, monkeypatch):
    """The keyless demo's dead end. `judge` with no API key printed one
    UNJUDGED line per run — 150 of them — and only then that every run had
    failed, with nothing about the key or about what still works without it.
    It now stops at the first run with one message.

    Told by the failure, not by looking for ANTHROPIC_API_KEY: the client
    library also authenticates from a profile or an identity token, and a
    check on the variable would refuse those."""
    from agent_trust import cli
    from agent_trust.scoring import judge as judge_module

    category = load_category(CATEGORIES / "web-search.yaml")
    db = tmp_path / "runs.db"
    with RunStore(db) as store:
        result = asyncio.run(
            run_batch(category, [build_adapter("mock-fast")], store, timeout_s=5)
        )

    class NoCredentials(FakeJudge):
        def judge(self, task, results, run_date):
            self.calls.append(task.id)
            # verbatim from the client library, which raises this before any
            # request is sent when it has nothing to authenticate with
            raise TypeError(
                '"Could not resolve authentication method. Expected one of'
                ' api_key, auth_token, or credentials to be set."'
            )

    keyless = NoCredentials()
    monkeypatch.setattr(judge_module, "build_judge", lambda category: keyless)
    assert cli.main(["judge", "--batch", "latest", "--db", str(db),
                     "--category", str(CATEGORIES / "web-search.yaml")]) == 1
    err = capsys.readouterr().err
    assert len(keyless.calls) == 1
    assert "UNJUDGED" not in err
    assert "ANTHROPIC_API_KEY" in err and "agent-trust scores" in err
    assert "code-execution" in err

    # Once something has been judged, a later failure of the same kind is one
    # run's failure again: the batch keeps what it has, as before.
    class DiesAfterOne(FakeJudge):
        def judge(self, task, results, run_date):
            if self.calls:
                raise TypeError("Could not resolve authentication method.")
            return super().judge(task, results, run_date)

    with RunStore(db) as store:
        recorded, failures = judge_batch(
            store, result.batch_id, {t.id: t for t in category.tasks}, DiesAfterOne()
        )
    assert recorded == 1 and len(failures) == len(category.tasks) - 1


def test_the_cli_reports_its_version(capsys):
    from agent_trust import __version__
    from agent_trust.cli import main

    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out.strip() == f"agent-trust {__version__}"


def test_serve_says_which_pages_this_database_can_render(db_path, tmp_path, capsys):
    """The bare `/` serves the landing category. A database from the keyless
    demo holds only web-search, so the first page a newcomer opened was a 503;
    `serve` now prints the addresses that will work."""
    import argparse

    from agent_trust.cli import _print_served_categories

    args = argparse.Namespace(
        db=str(db_path), categories=str(CATEGORIES), host="127.0.0.1", port=8080
    )
    _print_served_categories(args)
    out = capsys.readouterr().out
    assert "web-search: http://127.0.0.1:8080/web-search" in out
    assert "scraping: http://127.0.0.1:8080/scraping" in out
    assert "code-execution" not in out  # known, but no batch in this database

    args.db = str(tmp_path / "absent.db")
    _print_served_categories(args)
    assert "agent-trust run" in capsys.readouterr().out
    assert not (tmp_path / "absent.db").exists()  # looking must not create it
