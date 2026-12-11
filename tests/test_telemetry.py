"""Request telemetry (GTM workstream A): what is recorded, what is not, and
what the stats endpoint counts.

Run against the real app, like the rest of the API tests. The properties that
matter are the negative ones — nothing outside the whitelist is stored, noise
is counted rather than kept, our own traffic and crawlers do not inflate the
agent number, and a telemetry failure never costs a request.
"""

import json
import re
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_trust.api import telemetry
from agent_trust.api.http import create_app
from agent_trust.api.telemetry import classify_client, parse_mcp_body
from test_api import db_path  # noqa: F401 — the judged mock-batch fixture
from test_reporting import EXTERNAL_REFERENCE

REPO_ROOT = Path(__file__).parent.parent
CATEGORIES = REPO_ROOT / "categories"

CHROME = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
    " (KHTML, like Gecko) Chrome/157.0.0.0 Safari/537.36"
)
BROWSER = {"User-Agent": CHROME, "Sec-Fetch-Mode": "navigate"}
MCP_HEADERS = {
    "Accept": "application/json, text/event-stream",
    "User-Agent": "claude-code/2.1.330 (cli)",
}
AUTH = {"Authorization": "Bearer s3cret-token"}


@pytest.fixture
def served(db_path, tmp_path):  # noqa: F811
    tdb = tmp_path / "vol" / "telemetry.db"
    app = create_app(
        db_path=db_path,
        categories_dir=CATEGORIES,
        outcomes_db_path=tmp_path / "vol" / "outcomes.db",
        admin_token="s3cret-token",
    )
    return app, tdb


def _rows(tdb, where="1=1"):
    conn = sqlite3.connect(tdb)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(f"SELECT * FROM requests WHERE {where} ORDER BY id")]
    finally:
        conn.close()


def _rpc(method, params, id=1):
    return {"jsonrpc": "2.0", "id": id, "method": method, "params": params}


# -- classification ----------------------------------------------------------


@pytest.mark.parametrize(
    "ua, sec_fetch, expected",
    [
        (CHROME, True, ("browser", None)),
        # a browser's User-Agent without a browser's headers is automation
        (CHROME, False, ("browser-like", None)),
        ("curl/8.7.1", False, ("sdk", "curl")),
        ("python-httpx/0.28.1", False, ("sdk", "python-httpx")),
        ("", False, ("sdk", None)),
        ("claude-code/2.1.330 (cli)", False, ("ai-agent", "claude-code")),
        # the assistant fetchers carry "bot" in their info URL; they must not
        # fall through to the generic crawler pattern
        (
            "Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko); compatible;"
            " ChatGPT-User/1.0; +https://openai.com/bot",
            False,
            ("ai-agent", "ChatGPT-User"),
        ),
        (
            "Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko; compatible;"
            " GPTBot/1.4; +https://openai.com/gptbot)",
            False,
            ("ai-crawler", "GPTBot"),
        ),
        ("Twitterbot/1.0", False, ("unfurler", "Twitterbot")),
        (
            "Mozilla/5.0 (compatible; AhrefsBot/7.0; +http://ahrefs.com/robot/)",
            False,
            ("crawler", "AhrefsBot"),
        ),
        ("sharpbench-deploy-verify", False, ("internal", "sharpbench-deploy")),
        ("my-agent/1.0 extra", False, ("other", "my-agent/1.0")),
    ],
)
def test_classify_client(ua, sec_fetch, expected):
    assert classify_client(ua, sec_fetch=sec_fetch) == expected


def test_mcp_body_keeps_only_method_tool_client_and_whitelisted_arguments():
    init = parse_mcp_body(
        json.dumps(_rpc("initialize", {"clientInfo": {"name": "cursor", "version": "1.2"}})).encode()
    )
    assert init == {"mcp_method": "initialize", "client_name": "cursor/1.2"}

    call = parse_mcp_body(
        json.dumps(
            _rpc(
                "tools/call",
                {
                    "name": "report_outcome",
                    "arguments": {
                        "category": "scraping",
                        "provider": "firecrawl",
                        "signature": "deadbeef",
                        "reporter_id": "agent-7",
                        "notes": "free text",
                    },
                },
            )
        ).encode()
    )
    assert call == {
        "mcp_method": "tools/call",
        "mcp_tool": "report_outcome",
        "params": {"category": "scraping"},
    }

    assert parse_mcp_body(b"not json") == {}
    assert parse_mcp_body(b'{"no": "method"}') == {}
    assert parse_mcp_body(b"[]") == {}


# -- recording ---------------------------------------------------------------


def test_recommend_call_is_recorded_with_whitelisted_params_only(served):
    app, tdb = served
    client = TestClient(app)
    r = client.get(
        "/v1/recommend?category=web-search&weight_cost=1&utm_source=hn&token=hunter2",
        headers={"User-Agent": "python-httpx/0.28.1", "Referer": "https://example.com/post"},
    )
    assert r.status_code == 200

    (row,) = _rows(tdb)
    assert row["surface"] == "api" and row["path"] == "/v1/recommend"
    assert row["status"] == 200 and row["method"] == "GET"
    assert (row["client_class"], row["client_name"]) == ("sdk", "python-httpx")
    assert row["category"] == "web-search" and row["task_type"] is None
    assert json.loads(row["params"]) == {
        "category": "web-search",
        "weight_cost": "1",
        "utm_source": "hn",
    }
    assert row["referrer"] == "https://example.com/post"
    # the address is stored as a salted hash, never as itself
    assert row["source"] != "testclient" and len(row["source"]) == 16
    assert "hunter2" not in json.dumps(row)


def test_unserved_paths_are_counted_as_noise_not_stored(served):
    app, tdb = served
    client = TestClient(app)
    for path in ("/wp-admin/install.php", "/.env", "/v1/.env"):
        assert client.get(path).status_code == 404
    client.get("/healthz")

    assert _rows(tdb) == []
    conn = sqlite3.connect(tdb)
    assert conn.execute("SELECT status, count FROM request_noise").fetchall() == [(404, 3)]
    conn.close()


def test_mcp_calls_record_method_tool_and_client(served):
    app, tdb = served
    with TestClient(app) as client:
        init = client.post(
            "/mcp",
            json=_rpc(
                "initialize",
                {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "cursor", "version": "1.2"},
                },
            ),
            headers=MCP_HEADERS,
        )
        assert init.status_code == 200, init.text
        call = client.post(
            "/mcp",
            json=_rpc(
                "tools/call",
                {"name": "recommend", "arguments": {"category": "web-search", "weight_cost": 1}},
                id=2,
            ),
            headers=MCP_HEADERS,
        )
        # the body was teed, not consumed: the tool still ran
        assert call.status_code == 200 and "mock-fast" in call.text

    first, second = _rows(tdb)
    assert first["surface"] == "mcp" and first["mcp_method"] == "initialize"
    assert (first["client_class"], first["client_name"]) == ("mcp-client", "cursor/1.2")
    assert second["mcp_method"] == "tools/call" and second["mcp_tool"] == "recommend"
    # stateless HTTP: a tool call carries no clientInfo, so the UA names it
    assert (second["client_class"], second["client_name"]) == ("mcp-client", "claude-code")
    assert second["category"] == "web-search"
    assert json.loads(second["params"]) == {"category": "web-search", "weight_cost": "1"}


def test_outcome_report_body_is_never_read(served):
    app, tdb = served
    r = TestClient(app).post(
        "/v1/report_outcome",
        json={
            "category": "web-search", "provider": "mock-fast", "success": True,
            "reporter_id": "nobody", "signature": "deadbeef", "nonce": "n1",
            "signed_at": "2026-01-01T00:00:00+00:00", "notes": "private note",
        },
    )
    assert r.status_code == 401

    (row,) = _rows(tdb)
    assert row["path"] == "/v1/report_outcome" and row["status"] == 401
    assert row["params"] is None and row["category"] is None
    assert "deadbeef" not in json.dumps(row) and "private note" not in json.dumps(row)


def test_head_and_rate_limited_requests_are_recorded_as_sent(db_path, tmp_path):  # noqa: F811
    app = create_app(
        db_path=db_path, categories_dir=CATEGORIES, rate_limit_per_minute=1,
        telemetry_db_path=tmp_path / "t.db",
    )
    client = TestClient(app)
    assert client.head("/about").status_code == 200
    assert client.get("/about").status_code == 429

    rows = _rows(tmp_path / "t.db")
    assert [(r["method"], r["status"]) for r in rows] == [("HEAD", 200), ("GET", 429)]


def test_a_failing_telemetry_write_never_costs_a_request(served, monkeypatch):
    app, tdb = served

    def boom(self, row):
        raise sqlite3.OperationalError("disk is full")

    monkeypatch.setattr(telemetry.TelemetryStore, "record", boom)
    client = TestClient(app)
    assert client.get("/v1/recommend").status_code == 200
    assert client.get("/about").status_code == 200
    assert _rows(tdb) == []


def test_an_unopenable_telemetry_path_disables_it_without_breaking_the_app(
    db_path, tmp_path  # noqa: F811
):
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")
    app = create_app(
        db_path=db_path, categories_dir=CATEGORIES,
        telemetry_db_path=blocker / "telemetry.db", admin_token="s3cret-token",
    )
    client = TestClient(app)
    assert client.get("/v1/recommend").status_code == 200
    assert client.get("/v1/admin/stats", headers=AUTH).status_code == 503


def test_telemetry_lives_in_its_own_file_beside_the_outcomes_db(served, db_path):  # noqa: F811
    app, tdb = served
    TestClient(app).get("/about", headers=BROWSER)
    assert tdb.exists()

    # the benchmark db is what ships in the image and on benchmark-data;
    # usage must never be in it
    conn = sqlite3.connect(db_path)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    conn.close()
    assert "requests" not in tables and "request_noise" not in tables


def test_every_served_route_has_a_surface(served):
    """A new endpoint that is not in `surface_map` would be counted as scanner
    noise — shipped unmeasured, and silently."""
    app, _ = served
    surfaces = telemetry.surface_map(["web-search", "scraping", "code-execution"])
    paths = {r.path for r in app.routes if getattr(r, "methods", None)}
    unmapped = paths - set(surfaces) - telemetry.SKIP_PATHS - {"/docs/oauth2-redirect", "/redoc"}
    assert not unmapped, f"routes with no telemetry surface: {sorted(unmapped)}"


# -- stats -------------------------------------------------------------------


def test_stats_endpoint_is_admin_only_and_absent_unless_configured(served, db_path, tmp_path):  # noqa: F811
    app, _ = served
    client = TestClient(app)
    assert client.get("/v1/admin/stats").status_code == 401
    assert client.get("/v1/admin/stats", headers={"Authorization": "Bearer no"}).status_code == 401
    assert client.get("/v1/admin/stats", headers=AUTH).status_code == 200
    assert "/v1/admin/stats" not in client.get("/openapi.json").text

    off = create_app(
        db_path=db_path, categories_dir=CATEGORIES, admin_token=None,
        telemetry_db_path=tmp_path / "off.db",
    )
    assert TestClient(off).get("/v1/admin/stats", headers=AUTH).status_code == 404


def test_stats_count_agents_and_humans_and_nothing_else(served):
    app, _ = served
    with TestClient(app) as client:
        # agent-originated: a script, an assistant fetcher, and an MCP tool call
        client.get(
            "/v1/recommend?category=scraping&task_type=article&max_cost_per_1k=5&ref=skill",
            headers={"User-Agent": "python-httpx/0.28.1"},
        )
        client.get("/v1/recommend", headers={"User-Agent": "ChatGPT-User/1.0"})
        client.post(
            "/mcp",
            json=_rpc("initialize", {
                "protocolVersion": "2025-06-18", "capabilities": {},
                "clientInfo": {"name": "cursor", "version": "1.2"},
            }),
            headers=MCP_HEADERS,
        )
        client.post(
            "/mcp",
            json=_rpc("tools/call", {"name": "recommend", "arguments": {}}, id=2),
            headers=MCP_HEADERS,
        )
        # not agent-originated: our deploy check, a crawler following the
        # link, a person clicking it, and a call that was refused
        client.get("/v1/recommend", headers={"User-Agent": "sharpbench-deploy-verify"})
        client.get("/v1/recommend", headers={"User-Agent": "GPTBot/1.4"})
        client.get("/v1/recommend", headers=BROWSER)
        client.get("/v1/recommend?category=nope", headers={"User-Agent": "curl/8.7.1"})

        # human page views: browser headers, a page that rendered
        client.get("/?utm_source=hn", headers={**BROWSER, "Referer": "https://news.ycombinator.com/item?id=1"})
        client.get("/about", headers={**BROWSER, "Referer": "https://sharpbench.com/"})
        # not human: a browser UA with no browser headers, an unfurler, and
        # a HEAD probe (which would double-count the view it precedes)
        client.get("/", headers={"User-Agent": CHROME})
        client.head("/", headers=BROWSER)
        client.get("/", headers={"User-Agent": "Twitterbot/1.0"})

        client.get("/.env")
        stats = client.get("/v1/admin/stats?days=1", headers=AUTH).json()

    agent = stats["agent_originated"]
    # every test request shares one address, so three calls are one source
    assert (agent["calls"], agent["distinct_sources"]) == (3, 1)
    assert {c["value"]: c["calls"] for c in agent["by_client"]} == {
        "python-httpx": 1, "ChatGPT-User": 1, "claude-code": 1,
    }
    assert {c["value"]: c["calls"] for c in agent["by_surface"]} == {"api": 2, "mcp": 1}
    assert {c["value"]: c["calls"] for c in agent["by_category"]} == {"scraping": 1, "(default)": 2}
    assert agent["with_constraints"] == 1
    # only the call that carried a tag is counted under one
    assert {c["value"]: c["calls"] for c in agent["by_ref"]} == {"skill": 1}

    assert stats["mcp"]["sessions"] == 1
    assert stats["mcp"]["clients"][0]["value"] == "cursor/1.2"
    assert {c["value"]: c["calls"] for c in stats["mcp"]["tool_calls"]} == {"recommend": 1}

    pages = stats["pages"]
    assert (pages["human_views"], pages["human_sources"]) == (2, 1)
    # a click from our own page is navigation, not acquisition
    assert [r["value"] for r in pages["referrers"]] == ["https://news.ycombinator.com/item?id=1"]
    assert [u["value"] for u in pages["utm_sources"]] == ["hn"]

    assert stats["noise"] == {"total": 1, "by_status": {"404": 1}}
    assert stats["outcome_reports"] == {"posts": 0, "accepted": 0}
    (day,) = stats["daily"]
    assert (day["agent_calls"], day["human_page_views"], day["mcp_sessions"], day["noise"]) == (
        3, 2, 1, 1,
    )
    assert stats["window"]["first_recorded"] is not None


# -- what the about page says is logged ---------------------------------------

# The phrase on /about that covers each column of the request log. A column
# missing from this table fails the test below, so the log cannot grow a field
# the page does not name. None marks the row number, which says nothing about
# the caller.
_DISCLOSED = {
    "id": None,
    "ts": "the time",
    "surface": "whether to a page, the API, the MCP endpoint or a file",
    "method": "the request's method, host and path",
    "path": "the request's method, host and path",
    "host": "the request's method, host and path",
    "status": "the response status",
    "duration_ms": "how long it took",
    "client_class": "what kind of client it looks like",
    "client_name": "the name the client declares",
    "source": "stored only as a salted hash",
    "user_agent": "the user agent",
    "referrer": "the referring page",
    "category": "category, task type",
    "task_type": "category, task type",
    "params": "only from a fixed list",
    "mcp_method": "the protocol method",
    "mcp_tool": "the tool name",
}

# The page names the stored parameters as four groups, not key by key.
_DISCLOSED_PARAMS = {
    "category": {"category"},
    "task type": {"task_type"},
    "the constraints and weights": set(telemetry._CONSTRAINT_KEYS),
    "campaign tags": {"utm_source", "utm_medium", "utm_campaign", "ref"},
}


def _about_text(client):
    page = client.get("/about")
    assert page.status_code == 200
    return " ".join(re.sub(r"<[^>]+>", "", page.text).split())


def test_the_about_page_names_everything_the_request_log_keeps(served):
    """The public-user review (2026-12-04) found request logging disclosed
    nowhere a visitor reads, while this module was public and said what it
    kept. The page now says it, and this holds the page to the schema: a new
    column, or a new stored parameter, fails here until the page names it."""
    app, _ = served
    conn = sqlite3.connect(":memory:")
    conn.executescript(telemetry._SCHEMA)
    columns = {row[1] for row in conn.execute("PRAGMA table_info(requests)")}
    conn.close()
    assert columns == set(_DISCLOSED), (
        "the request log's columns changed: say what the new one holds on"
        " /about (reporting/html_report.py) and add it to _DISCLOSED"
    )

    grouped = set().union(*_DISCLOSED_PARAMS.values())
    assert set(telemetry.PARAM_KEYS) == grouped, (
        "the stored parameters changed: /about names them as four groups"
    )

    with TestClient(app) as client:
        text = _about_text(client)
    for column, phrase in _DISCLOSED.items():
        if phrase is not None:
            assert phrase in text, f"/about no longer covers {column!r}: {phrase!r}"
    for phrase in _DISCLOSED_PARAMS:
        assert phrase in text, phrase
    # what the log leaves out, and the two sentences a reader may not like
    assert "health checks are not" in text
    assert telemetry.SKIP_PATHS == {"/health", "/healthz"}
    assert "counted and not stored" in text
    assert "never an input to any score" in text
    assert "pseudonymous, not anonymous" in text
    assert "Nothing deletes it on a schedule" in text


def test_the_service_sets_no_cookies_and_its_pages_fetch_nothing_elsewhere(served):
    """Two sentences on /about that are true only while nobody adds a font,
    an analytics snippet or a session: checked on what is served, not on the
    template. The canonical link names this site's own address and fetches
    nothing, so it is set aside before the scan."""
    app, _ = served
    with TestClient(app) as client:
        pages = [
            client.get(path, headers=BROWSER)
            for path in ("/", "/?category=web-search", "/about")
        ]
        others = [
            client.get("/v1/recommend", headers=BROWSER),
            client.get("/llms.txt", headers=BROWSER),
            client.post(
                "/mcp",
                json=_rpc("tools/call", {"name": "recommend", "arguments": {}}),
                headers=MCP_HEADERS,
            ),
        ]
    for response in pages + others:
        assert response.status_code == 200, response.url
        assert "set-cookie" not in response.headers, response.url
    for page in pages:
        html = re.sub(r'<link rel="canonical"[^>]*>', "", page.text)
        found = EXTERNAL_REFERENCE.search(html)
        assert not found, (
            f"{page.url} references another site:"
            f" {html[found.start() - 40:found.end() + 40]!r}"
            if found
            else ""
        )
