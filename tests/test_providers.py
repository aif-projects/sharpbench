import asyncio
from pathlib import Path

import pytest

from agent_trust.harness.category import load_category
from agent_trust.harness.models import Rubric, Task
from agent_trust.harness.runner import run_batch
from agent_trust.harness.store import RunStore
from agent_trust.providers import MOCK_PROFILES, REGISTRY, build_adapter

REPO_ROOT = Path(__file__).parent.parent

TASK = Task(id="t-1", task_type="factual", rubric=Rubric(criteria=["c"]),
            input={"query": "q", "language": "en"})


class _FakeResponse:
    def __init__(self, body=None, text="", status_code=200):
        self._body = body
        self.text = text
        self.status_code = status_code

    def raise_for_status(self):
        pass

    def json(self):
        return self._body


class _FakeClient:
    def __init__(self, body=None, text=""):
        self._body = body
        self._text = text

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass

    async def post(self, *a, **k):
        return _FakeResponse(self._body, self._text)

    async def get(self, *a, **k):
        return _FakeResponse(self._body, self._text)


def _run_with_canned(monkeypatch, module, adapter, body):
    monkeypatch.setattr(module.httpx, "AsyncClient", lambda **k: _FakeClient(body))
    return asyncio.run(adapter.run_task(TASK, timeout_s=5))


@pytest.mark.parametrize("category_name", ["web-search", "scraping", "code-execution"])
def test_registry_covers_category_providers(category_name):
    category = load_category(REPO_ROOT / "categories" / f"{category_name}.yaml")
    for name in category.providers:
        assert name in REGISTRY


SCRAPE_TASK = Task(
    id="sc-1",
    task_type="static-docs",
    rubric=Rubric(criteria=["c"]),
    input={"url": "https://example.org/page"},  # scraping declares url, not query
)


def test_firecrawl_normalization(monkeypatch):
    from agent_trust.providers import firecrawl

    monkeypatch.setenv("FIRECRAWL_API_KEY", "test")
    body = {
        "success": True,
        "data": {
            "markdown": "# Title\n\nbody text",
            "metadata": {
                "title": "Title",
                "sourceURL": "https://example.org/page",
                "statusCode": 200,
            },
        },
    }
    monkeypatch.setattr(firecrawl.httpx, "AsyncClient", lambda **k: _FakeClient(body))
    response = asyncio.run(
        firecrawl.FirecrawlAdapter().run_task(SCRAPE_TASK, timeout_s=5)
    )
    assert len(response.results) == 1  # a scrape is one document, not a ranked list
    doc = response.results[0]
    assert doc.content == "# Title\n\nbody text"
    assert doc.url == "https://example.org/page" and doc.status_code == 200
    assert "test" not in str(response.request)  # no secrets in persisted request
    # v1 returns 410 from 2026-12-10. v2 caches for two days by default, and
    # nightly re-scrapes the same URLs daily: without maxAge 0 every call is a
    # cache hit and the latency axis measures Firecrawl's cache, not a scrape.
    assert response.request["url"] == "https://api.firecrawl.dev/v2/scrape"
    assert response.request["json"]["maxAge"] == 0
    assert firecrawl.FirecrawlAdapter().config()["params"]["maxAge"] == 0


def test_jina_normalization(monkeypatch):
    from agent_trust.providers import jina

    monkeypatch.setenv("JINA_API_KEY", "test")
    body = {
        "code": 200,
        "status": 200,
        "data": {
            "title": "Title",
            "url": "https://example.org/page",
            "content": "extracted body",
        },
    }
    monkeypatch.setattr(jina.httpx, "AsyncClient", lambda **k: _FakeClient(body))
    response = asyncio.run(jina.JinaAdapter().run_task(SCRAPE_TASK, timeout_s=5))
    assert len(response.results) == 1
    assert response.results[0].content == "extracted body"
    assert response.results[0].title == "Title"


def test_scrapingbee_normalization(monkeypatch):
    from agent_trust.providers import scrapingbee

    monkeypatch.setenv("SCRAPINGBEE_API_KEY", "test")
    monkeypatch.setattr(
        scrapingbee.httpx, "AsyncClient", lambda **k: _FakeClient(text="# Page\n\nbody")
    )
    adapter = scrapingbee.ScrapingBeeAdapter()
    response = asyncio.run(adapter.run_task(SCRAPE_TASK, timeout_s=5))
    assert response.results[0].content == "# Page\n\nbody"
    # markdown mode is the whole reason this is comparable to the extraction
    # providers rather than a raw-HTML fetcher — pin it
    assert adapter.config()["params"]["return_page_markdown"] == "true"
    assert "test" not in str(response.request)


def test_scrapingbee_empty_extraction_is_recorded_not_hidden(monkeypatch):
    """ScrapingBee's markdown mode returns nothing for text/plain documents.

    Measured against a real RFC: it fetches 422 KB raw but extracts 0 bytes.
    The adapter must record that faithfully rather than falling back to raw —
    a silent fallback would benchmark our HTML conversion for that one case
    and make the provider comparison inconsistent.
    """
    from agent_trust.providers import scrapingbee

    monkeypatch.setenv("SCRAPINGBEE_API_KEY", "test")
    monkeypatch.setattr(scrapingbee.httpx, "AsyncClient", lambda **k: _FakeClient(text=""))
    response = asyncio.run(scrapingbee.ScrapingBeeAdapter().run_task(SCRAPE_TASK, timeout_s=5))
    assert response.results[0].content == ""  # empty, and still a successful run


def test_brightdata_requires_a_zone(monkeypatch):
    """The zone is account config, not a secret, but it is required — it goes
    through the same missing-config path so `--skip-missing` handles it."""
    from agent_trust.providers import MissingAPIKeyError
    from agent_trust.providers.brightdata import BrightDataAdapter

    monkeypatch.setenv("BRIGHTDATA_API_KEY", "test")
    monkeypatch.delenv("BRIGHTDATA_ZONE", raising=False)
    with pytest.raises(MissingAPIKeyError, match="BRIGHTDATA_ZONE"):
        BrightDataAdapter()


def test_brightdata_normalization(monkeypatch):
    from agent_trust.providers import brightdata

    monkeypatch.setenv("BRIGHTDATA_API_KEY", "test")
    monkeypatch.setenv("BRIGHTDATA_ZONE", "unlocker_zone")
    monkeypatch.setattr(
        brightdata.httpx, "AsyncClient", lambda **k: _FakeClient(text="# Page\n\nbody")
    )
    adapter = brightdata.BrightDataAdapter()
    response = asyncio.run(adapter.run_task(SCRAPE_TASK, timeout_s=5))
    assert response.results[0].content == "# Page\n\nbody"
    # the zone is reproducibility metadata; the key must not be persisted
    assert adapter.config()["params"]["zone"] == "unlocker_zone"
    assert "test" not in str(response.request)


def test_scrape_documents_persist_and_read_back(tmp_path):
    """A Document must survive the store the same way a SearchResult does."""
    import json

    from agent_trust.harness.models import Document, RunOutcome
    from agent_trust.harness.store import utcnow

    with RunStore(tmp_path / "runs.db") as store:
        batch_id = store.start_batch("scraping", ["firecrawl"], task_count=1)
        store.record_run(
            batch_id,
            "scraping",
            RunOutcome(
                task=SCRAPE_TASK,
                provider="firecrawl",
                provider_config={},
                status="ok",
                latency_ms=1.0,
                cost_usd=0.005,
                started_at=utcnow(),
                results=[Document(url="https://example.org/page", content="body", title="T")],
            ),
        )
        stored = json.loads(store.runs_for_batch(batch_id)[0]["results"])
    assert stored == [
        {
            "url": "https://example.org/page",
            "content": "body",
            "title": "T",
            "status_code": None,
        }
    ]


def test_exa_normalization(monkeypatch):
    from agent_trust.providers import exa

    monkeypatch.setenv("EXA_API_KEY", "test")
    body = {
        "results": [
            {"title": "T1", "url": "https://a", "highlights": ["h1", "h2"]},
            {"title": None, "url": "https://b"},
        ]
    }
    response = _run_with_canned(monkeypatch, exa, exa.ExaAdapter(), body)
    assert response.results[0].snippet == "h1 … h2"
    assert response.results[1].title == "" and response.results[1].snippet == ""
    assert response.raw_response == body
    assert "test" not in str(response.request)  # no secrets in persisted request


def test_perplexity_normalization(monkeypatch):
    from agent_trust.providers import perplexity

    monkeypatch.setenv("PERPLEXITY_API_KEY", "test")
    body = {
        "choices": [{"message": {"content": "The answer is 42."}}],
        "search_results": [{"title": "S1", "url": "https://s1", "snippet": "sn"}],
    }
    response = _run_with_canned(monkeypatch, perplexity, perplexity.PerplexityAdapter(), body)
    assert response.results[0].title == "Synthesized answer (sonar)"
    assert response.results[0].snippet == "The answer is 42."
    assert response.results[1].url == "https://s1"
    assert "test" not in str(response.request)


def test_perplexity_citations_fallback(monkeypatch):
    from agent_trust.providers import perplexity

    monkeypatch.setenv("PERPLEXITY_API_KEY", "test")
    body = {"choices": [{"message": {"content": "A."}}], "citations": ["https://c1"]}
    response = _run_with_canned(monkeypatch, perplexity, perplexity.PerplexityAdapter(), body)
    assert [r.url for r in response.results] == ["", "https://c1"]


def test_missing_key_raises(monkeypatch):
    from agent_trust.providers.base import MissingAPIKeyError

    for var in ("EXA_API_KEY", "PERPLEXITY_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(MissingAPIKeyError):
        build_adapter("exa")
    with pytest.raises(MissingAPIKeyError):
        build_adapter("perplexity")


def test_cli_skip_missing_runs_available_providers(monkeypatch, tmp_path):
    from agent_trust.cli import main

    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here, so load_dotenv finds nothing
    db = tmp_path / "runs.db"
    code = main(
        [
            "run",
            "--providers", "mock-fast,brave",
            "--skip-missing",
            "--category", str(REPO_ROOT / "categories" / "web-search.yaml"),
            "--db", str(db),
        ]
    )
    assert code == 0
    with RunStore(db) as store:
        runs = store.runs_for_batch(store.latest_batch_id())
    assert {r["provider"] for r in runs} == {"mock-fast"}


def test_latest_batch_id(tmp_path):
    category = load_category(REPO_ROOT / "categories" / "web-search.yaml")
    with RunStore(tmp_path / "runs.db") as store:
        assert store.latest_batch_id() is None
        first = asyncio.run(run_batch(category, [build_adapter("mock-fast")], store))
        second = asyncio.run(run_batch(category, [build_adapter("mock-slow")], store))
        assert store.latest_batch_id() == second.batch_id != first.batch_id


def test_mock_profiles_still_buildable():
    for name in MOCK_PROFILES:
        assert build_adapter(name).name == name


def test_mock_results_satisfy_each_category_schema():
    """The mocks back every keyless smoke run and the whole test suite, so they
    have to produce results their category actually declares. They returned
    search hits unconditionally, which validated for web-search and recorded
    four errors for scraping."""
    import asyncio
    from pathlib import Path

    from agent_trust.harness.category import load_category
    from agent_trust.harness.runner import normalize_results
    from agent_trust.providers import build_adapter

    repo = Path(__file__).parent.parent
    for name in ("web-search", "scraping", "code-execution"):
        category = load_category(repo / "categories" / f"{name}.yaml")
        adapter = build_adapter("mock-fast")
        for task in category.tasks[:2]:
            response = asyncio.run(adapter.run_task(task, timeout_s=5))
            rows = normalize_results(response.results, category.result_schema)
            assert rows, f"{name}/{task.id} produced nothing"


# --- category 3: code-execution sandboxes ------------------------------------

def test_sandbox_adapters_require_their_keys(monkeypatch):
    """--skip-missing relies on every missing credential surfacing as
    MissingAPIKeyError, SDK-managed or not — including Modal's token pair."""
    from agent_trust.providers import MissingAPIKeyError

    for var in ("E2B_API_KEY", "DAYTONA_API_KEY", "RUNLOOP_API_KEY",
                "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"):
        monkeypatch.delenv(var, raising=False)
    for name in ("e2b", "daytona", "modal", "runloop"):
        with pytest.raises(MissingAPIKeyError):
            build_adapter(name)

    # Modal's secret alone is not enough — both halves of the pair
    monkeypatch.setenv("MODAL_TOKEN_ID", "tid")
    with pytest.raises(MissingAPIKeyError, match="MODAL_TOKEN_SECRET"):
        build_adapter("modal")


def test_sandbox_configs_are_secret_free_and_priced_per_second(monkeypatch):
    import json

    for var, value in (
        ("E2B_API_KEY", "sekret-1"), ("DAYTONA_API_KEY", "sekret-2"),
        ("RUNLOOP_API_KEY", "sekret-3"), ("MODAL_TOKEN_ID", "sekret-4"),
        ("MODAL_TOKEN_SECRET", "sekret-5"),
    ):
        monkeypatch.setenv(var, value)
    for name in ("e2b", "daytona", "modal", "runloop"):
        config = build_adapter(name).config()
        assert "sekret" not in json.dumps(config), f"{name} leaks a secret"
        assert config["unit"] == "second"          # this market bills per compute-time
        assert config["cost_per_unit_usd"] > 0
        assert config["pricing_ref"]


def test_sandbox_sdks_are_capped_below_their_next_major():
    """Nightly installs dependencies fresh, and the adapters call SDK entry
    points directly — so a breaking SDK release is recorded as the provider
    failing every task. daytona 2.0 did exactly that for three nights
    (2026-11-20..22). An upper bound makes the upgrade a deliberate edit."""
    import tomllib
    from pathlib import Path

    pyproject = Path(__file__).parent.parent / "pyproject.toml"
    deps = tomllib.loads(pyproject.read_text())["project"]["dependencies"]
    for sdk in ("e2b", "modal", "daytona"):
        spec = next(d for d in deps if d.split(">")[0].split("<")[0].strip() == sdk)
        assert "<" in spec, f"{sdk} has no upper bound: {spec!r}"
    # Runloop was retired 2026-11-17. Its adapter stays, importing the SDK
    # only if it is run, so the SDK is not installed for a provider nobody
    # benchmarks; the two tests above build the adapter without it.
    assert not [d for d in deps if d.startswith("runloop")]


def test_python_command_survives_quoting_hazards():
    """The base64 wrapper exists so one command string is shell-safe on every
    provider — code full of quotes and newlines must round-trip exactly."""
    import base64
    import re

    from agent_trust.providers.sandboxes import python_command

    code = 'print("it\'s", \'"quoted"\')\nprint(f"{6*7=}")\n'
    command = python_command(code)
    encoded = re.search(r"b64decode\('([A-Za-z0-9+/=]+)'\)", command).group(1)
    assert base64.b64decode(encoded).decode() == code
    # nothing from the raw code leaks into the shell string itself
    assert "it's" not in command and "\n" not in command


def test_nimble_search_normalization(monkeypatch):
    from agent_trust.providers import nimble

    monkeypatch.setenv("NIMBLE_API_KEY", "test")
    body = {
        "total_results": 2,
        "results": [
            {"title": "A", "url": "https://a.example", "description": "desc a", "content": ""},
            {"title": "B", "url": "https://b.example", "description": None, "content": ""},
        ],
    }
    response = _run_with_canned(monkeypatch, nimble, nimble.NimbleSearchAdapter(), body)
    assert [r.snippet for r in response.results] == ["desc a", ""]  # null description is not "None"
    assert response.results[0].url == "https://a.example"
    assert "test" not in str(response.request)


def test_nimble_extract_normalization(monkeypatch):
    from agent_trust.providers import nimble

    monkeypatch.setenv("NIMBLE_API_KEY", "test")
    body = {
        "url": "https://example.org/page",
        "status": "success",
        "data": {"markdown": "# Title\n\nbody"},
        "status_code": 200,
    }
    monkeypatch.setattr(nimble.httpx, "AsyncClient", lambda **k: _FakeClient(body))
    response = asyncio.run(nimble.NimbleExtractAdapter().run_task(SCRAPE_TASK, timeout_s=5))
    assert len(response.results) == 1
    assert response.results[0].content == "# Title\n\nbody"
    assert response.results[0].status_code == 200


def test_nimble_extract_failed_status_raises(monkeypatch):
    """HTTP 200 carrying status=failed is a provider failure — reliability data,
    not an empty document the judge would score 0."""
    from agent_trust.providers import nimble

    monkeypatch.setenv("NIMBLE_API_KEY", "test")
    body = {"url": "https://example.org/page", "status": "failed", "status_code": 403}
    monkeypatch.setattr(nimble.httpx, "AsyncClient", lambda **k: _FakeClient(body))
    with pytest.raises(RuntimeError):
        asyncio.run(nimble.NimbleExtractAdapter().run_task(SCRAPE_TASK, timeout_s=5))


class _RecordingClient(_FakeClient):
    """A fake client that keeps what was posted, for adapters whose request
    is the thing under test."""

    def __init__(self, body=None, calls=None):
        super().__init__(body)
        self.calls = calls if calls is not None else []

    async def post(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        return _FakeResponse(self._body)

    async def get(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        return _FakeResponse(self._body)


_OCTEN_SEARCH_BODY = {
    "code": 0,
    "msg": "success",
    "request_id": "req_1",
    "data": {
        "query": "q",
        "results": [
            {"title": "A", "url": "https://a.example", "highlight": "excerpt a"},
            {"title": "B", "url": "https://b.example", "highlight": None},
        ],
    },
    "meta": {
        "usage": {"num_search_queries": 1, "full_content_extra_count": 0},
        "result_type": "standard",
        "latency": 237,
        "warning": "",
    },
}


def test_octen_search_normalization(monkeypatch):
    from agent_trust.providers import octen

    monkeypatch.setenv("OCTEN_API_KEY", "secret-key")
    calls = []
    monkeypatch.setattr(
        octen.httpx, "AsyncClient", lambda **k: _RecordingClient(_OCTEN_SEARCH_BODY, calls)
    )
    response = asyncio.run(octen.OctenSearchAdapter().run_task(TASK, timeout_s=5))

    assert [r.snippet for r in response.results] == ["excerpt a", ""]  # null is not "None"
    assert response.results[0].url == "https://a.example"
    assert calls[0]["url"] == "https://api.octen.ai/search"
    assert calls[0]["json"] == {"query": "q", "count": 10}
    assert calls[0]["headers"] == {"x-api-key": "secret-key"}
    assert "secret-key" not in str(response.request)


def test_octen_premier_differs_from_search_only_by_endpoint_price_and_cap(monkeypatch):
    """Two rows from one vendor are comparable only if nothing but the endpoint
    separates them: same parameters, same parsing, each at its own price."""
    from agent_trust.providers import octen

    monkeypatch.setenv("OCTEN_API_KEY", "secret-key")
    calls = []
    monkeypatch.setattr(
        octen.httpx, "AsyncClient", lambda **k: _RecordingClient(_OCTEN_SEARCH_BODY, calls)
    )
    response = asyncio.run(octen.OctenPremierAdapter().run_task(TASK, timeout_s=5))
    assert calls[0]["url"] == "https://api.octen.ai/search-premier"
    assert calls[0]["json"] == {"query": "q", "count": 10}
    assert [r.title for r in response.results] == ["A", "B"]

    search = build_adapter("octen").config()
    premier = build_adapter("octen-premier").config()
    assert search["params"] == premier["params"] == {"count": 10}
    assert (search["cost_per_unit_usd"], premier["cost_per_unit_usd"]) == (0.001, 0.00375)
    # each endpoint has its own documented limit (20 QPS and 2 QPS), so each
    # declares its own cap, and a declared cap is persisted with every run
    assert premier["max_concurrency"] == 1
    assert search["max_concurrency"] == 2
    assert "secret-key" not in str(search) + str(premier)


@pytest.mark.parametrize("name, task", [("octen", TASK), ("octen-extract", SCRAPE_TASK)])
def test_octen_error_code_in_a_200_body_raises(monkeypatch, name, task):
    """Octen's status is a `code` in the body. A non-zero one that arrives
    as HTTP 200 is a provider failure, not an empty result to be scored."""
    from agent_trust.providers import octen

    monkeypatch.setenv("OCTEN_API_KEY", "test")
    body = {"code": 403, "msg": "Insufficient balance in account", "request_id": "req_2"}
    monkeypatch.setattr(octen.httpx, "AsyncClient", lambda **k: _FakeClient(body))
    with pytest.raises(RuntimeError, match="Insufficient balance"):
        asyncio.run(build_adapter(name).run_task(task, timeout_s=5))


def _octen_extract_body(item):
    return {
        "code": 0,
        "msg": "success",
        "request_id": "req_3",
        "data": {"results": [item]},
        "meta": {"usage": {"total_urls": 1, "successful_urls": 1}, "latency": 1832, "warning": ""},
    }


def test_octen_extract_normalization(monkeypatch):
    from agent_trust.providers import octen

    monkeypatch.setenv("OCTEN_API_KEY", "secret-key")
    body = _octen_extract_body({
        "url": "https://example.org/page",
        "status": "success",
        "resolved_mode": "standard",
        "title": "Title",
        "full_content": "# Title\n\nbody",
        "highlights": None,
        "time_last_crawled": "2026-12-21T06:00:00Z",
    })
    calls = []
    monkeypatch.setattr(octen.httpx, "AsyncClient", lambda **k: _RecordingClient(body, calls))
    adapter = octen.OctenExtractAdapter()
    response = asyncio.run(adapter.run_task(SCRAPE_TASK, timeout_s=5))

    assert len(response.results) == 1
    assert response.results[0].content == "# Title\n\nbody"
    assert response.results[0].title == "Title"
    assert response.results[0].status_code is None  # Octen reports none for the target
    assert calls[0]["url"] == "https://api.octen.ai/extract"
    # the fixed configuration, fresh fetch included, is what was sent and
    # what the snapshot says was sent
    assert calls[0]["json"] == {
        "urls": ["https://example.org/page"],
        "mode": "standard",
        "format": "markdown",
        "max_age_seconds": 300,
    }
    assert adapter.config()["params"] == {
        "mode": "standard", "format": "markdown", "max_age_seconds": 300,
    }
    assert "secret-key" not in str(response.request) + str(adapter.config())


def test_octen_extract_failed_item_raises(monkeypatch):
    """Extract answers HTTP 200 with code 0 when the one URL failed: the
    failure is on the item. That is reliability data, not an empty document."""
    from agent_trust.providers import octen

    monkeypatch.setenv("OCTEN_API_KEY", "test")
    body = _octen_extract_body({
        "url": "https://example.org/page",
        "status": "failed",
        "error_message": "Extraction timed out after 30s",
    })
    monkeypatch.setattr(octen.httpx, "AsyncClient", lambda **k: _FakeClient(body))
    with pytest.raises(RuntimeError, match="timed out"):
        asyncio.run(octen.OctenExtractAdapter().run_task(SCRAPE_TASK, timeout_s=5))

    monkeypatch.setattr(
        octen.httpx, "AsyncClient",
        lambda **k: _FakeClient({"code": 0, "msg": "success", "data": {"results": []}}),
    )
    with pytest.raises(RuntimeError, match="no result"):
        asyncio.run(octen.OctenExtractAdapter().run_task(SCRAPE_TASK, timeout_s=5))


def test_octen_adapters_need_the_key_and_premier_is_listed_nowhere(monkeypatch):
    """One row per provider per category: `/search` is Octen's, by its own
    recommendation. Premier stays registered for trials and out of every
    category, because listing it is what puts it in front of `recommend`, and
    the runner cannot yet pace calls under its 2 QPS limit."""
    from agent_trust.providers.base import MissingAPIKeyError

    monkeypatch.delenv("OCTEN_API_KEY", raising=False)
    for name in ("octen", "octen-premier", "octen-extract"):
        with pytest.raises(MissingAPIKeyError):
            build_adapter(name)

    listed = {
        path.stem: load_category(path).providers
        for path in sorted((REPO_ROOT / "categories").glob("*.yaml"))
    }
    assert "octen" in listed["web-search"]
    assert "octen-extract" in listed["scraping"]
    assert not any("octen-premier" in providers for providers in listed.values())


_TINYFISH_BODY = {
    "query": "q",
    "results": [
        {"position": 1, "site_name": "a.example", "title": "A",
         "url": "https://a.example", "snippet": "excerpt a"},
        {"position": 2, "site_name": "b.example", "title": None,
         "url": "https://b.example", "snippet": None},
    ],
    "total_results": 2,
    "page": 0,
}


def test_tinyfish_normalization(monkeypatch):
    from agent_trust.providers import tinyfish

    monkeypatch.setenv("TINYFISH_API_KEY", "secret-key")
    calls = []
    monkeypatch.setattr(
        tinyfish.httpx, "AsyncClient", lambda **k: _RecordingClient(_TINYFISH_BODY, calls)
    )
    response = asyncio.run(tinyfish.TinyFishAdapter().run_task(TASK, timeout_s=5))

    assert [r.snippet for r in response.results] == ["excerpt a", ""]  # null is not "None"
    assert [r.title for r in response.results] == ["A", ""]
    assert response.results[0].url == "https://a.example"
    assert calls[0]["url"] == "https://api.search.tinyfish.ai"
    assert calls[0]["params"] == {"query": "q"}  # language is not forwarded
    assert calls[0]["headers"] == {"X-API-Key": "secret-key"}
    assert "secret-key" not in str(response.request)
    config = tinyfish.TinyFishAdapter().config()
    assert "secret-key" not in str(config)
    assert config["params"] == {}
    assert config["max_concurrency"] == 2


def test_tinyfish_empty_results_are_an_empty_answer(monkeypatch):
    from agent_trust.providers import tinyfish

    monkeypatch.setenv("TINYFISH_API_KEY", "k")
    monkeypatch.setattr(tinyfish.httpx, "AsyncClient", lambda **k: _FakeClient({"results": []}))
    response = asyncio.run(tinyfish.TinyFishAdapter().run_task(TASK, timeout_s=5))
    assert response.results == []


@pytest.mark.parametrize(
    "body",
    [{"query": "q"}, {"results": None}, {"error": "x"}, {"error": "x", "results": []}, []],
)
def test_tinyfish_body_without_results_list_raises(monkeypatch, body):
    from agent_trust.providers import tinyfish

    monkeypatch.setenv("TINYFISH_API_KEY", "k")
    monkeypatch.setattr(tinyfish.httpx, "AsyncClient", lambda **k: _FakeClient(body))
    with pytest.raises(RuntimeError, match="no results list"):
        asyncio.run(tinyfish.TinyFishAdapter().run_task(TASK, timeout_s=5))


def test_tinyfish_needs_its_key_and_is_listed_nowhere(monkeypatch):
    from agent_trust.providers import MissingAPIKeyError

    monkeypatch.delenv("TINYFISH_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError):
        build_adapter("tinyfish")
    for path in sorted((REPO_ROOT / "categories").glob("*.yaml")):
        assert "tinyfish" not in load_category(path).providers
