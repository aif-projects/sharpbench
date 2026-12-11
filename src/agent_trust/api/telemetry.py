"""Request telemetry: who calls the service, through which surface, for what.

Success criterion 4 — agent-originated traffic arriving unprompted — could not
be observed before this existed. The only record was the hosting platform's
edge log, which keeps seven days and drops query strings, referrers and
bodies, so it could not say which category anyone asked for, where a visitor
came from, or whether an MCP session ever called a tool.

Three rules shape it:

- **Its own database file.** Usage is not benchmark data and not field signal.
  It lives beside the outcomes db (so on the hosted volume it survives
  redeploys) but in a separate file, which means it cannot be shipped inside
  the image, pushed to `benchmark-data`, or read by anything that scores.
- **Telemetry never costs a request.** Every write is wrapped; a full disk or
  a locked file loses a row, not a response.
- **Stored narrowly.** The client address is kept only as a salted hash —
  enough to count distinct sources, which is the metric, without holding
  addresses. That is pseudonymous, not anonymous: the salt lives in the same
  file. Query parameters are stored from a whitelist, never verbatim, and
  request bodies are read only on `/mcp`, only for the JSON-RPC method, tool
  name, client name and the same whitelisted arguments. An outcome report's
  body — signature included — is never read here.

Requests to paths the service does not serve are scanner noise (85% of all
traffic when this was written: probes for `.env`, `wp-admin`, and the like).
They are counted per day and status, not stored row by row.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import secrets
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import parse_qsl

log = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id           INTEGER PRIMARY KEY,
    ts           TEXT NOT NULL,      -- UTC, ISO-8601
    surface      TEXT NOT NULL,      -- page | api | mcp | meta | admin
    method       TEXT NOT NULL,
    path         TEXT NOT NULL,
    status       INTEGER NOT NULL,
    duration_ms  REAL NOT NULL,
    host         TEXT,
    client_class TEXT NOT NULL,      -- see classify_client
    client_name  TEXT,               -- MCP clientInfo, or the matched UA token
    source       TEXT NOT NULL,      -- salted hash of the client address
    user_agent   TEXT,
    referrer     TEXT,
    category     TEXT,               -- as sent; NULL means the caller took the default
    task_type    TEXT,
    params       TEXT,               -- json, whitelisted keys only
    mcp_method   TEXT,               -- JSON-RPC method, /mcp only
    mcp_tool     TEXT                -- tool name, tools/call only
);

CREATE INDEX IF NOT EXISTS idx_requests_ts ON requests (ts);

-- Requests to paths the service does not serve: counted, not stored.
CREATE TABLE IF NOT EXISTS request_noise (
    day    TEXT NOT NULL,
    status INTEGER NOT NULL,
    count  INTEGER NOT NULL,
    PRIMARY KEY (day, status)
);

CREATE TABLE IF NOT EXISTS telemetry_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

# Railway's healthcheck and uptime pings say nothing about usage.
SKIP_PATHS = frozenset({"/health", "/healthz"})

# The only request parameters ever stored. A whitelist rather than the raw
# query string: a query string is caller-controlled free text, and the point
# of this table is the handful of fields that say what was asked for and where
# the visitor came from.
PARAM_KEYS = (
    "category",
    "task_type",
    "max_cost_per_1k",
    "max_latency_p50_ms",
    "min_reliability",
    "weight_quality",
    "weight_latency",
    "weight_cost",
    "weight_reliability",
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "ref",
)
_CONSTRAINT_KEYS = frozenset(PARAM_KEYS[2:9])

_MAX_VALUE = 80
_MAX_TEXT = 300
_MAX_BODY = 64 * 1024

# What deploy.sh sends when it polls for the batch it just shipped. Without
# the tag those polls were 104 of the 117 `/v1/recommend` calls in the week
# this was built — our own traffic drowning the number we want to read.
INTERNAL_UA_PREFIX = "sharpbench-deploy"

# Order matters: the first match wins, and the assistant fetchers' UAs carry
# "bot" in their info URL, so they must be tested before the generic crawler
# pattern.
_UA_CLASSES: tuple[tuple[str, re.Pattern[str]], ...] = (
    # An assistant acting on one user's request, or an agent runtime.
    (
        "ai-agent",
        re.compile(
            r"ChatGPT-User|Claude-User|Perplexity-User|MistralAI-User|claude-code",
            re.I,
        ),
    ),
    # Indexing for a model or an AI search product; nobody asked just now.
    (
        "ai-crawler",
        re.compile(
            r"GPTBot|OAI-SearchBot|ClaudeBot|Claude-SearchBot|anthropic-ai"
            r"|PerplexityBot|Amazonbot|Bytespider|CCBot|Google-Extended"
            r"|Applebot-Extended|meta-externalagent|ExaSearchBot|cohere-ai"
            r"|Diffbot|KeenableBot",
            re.I,
        ),
    ),
    # A link was pasted somewhere and the platform fetched a preview.
    (
        "unfurler",
        re.compile(
            r"Twitterbot|facebookexternalhit|LinkedInBot|Slackbot|Slack-ImgProxy"
            r"|Discordbot|WhatsApp|TelegramBot|Mastodon|Bluesky|redditbot",
            re.I,
        ),
    ),
    (
        "crawler",
        re.compile(
            r"bot\b|bot/|crawl|spider|slurp|scan|inspect|monitor|archiver"
            r"|Googlebot|bingbot|AhrefsBot|SemrushBot|MJ12bot|DotBot",
            re.I,
        ),
    ),
    # A program calling on its own behalf: scripts, SDKs, HTTP libraries.
    (
        "sdk",
        re.compile(
            r"^curl/|^Wget/|python-requests|python-httpx|httpx|aiohttp|urllib"
            r"|Go-http-client|node-fetch|^node|axios|undici|okhttp|^Java/"
            r"|libwww|^Ruby|^got\b|reqwest",
            re.I,
        ),
    ),
)


_CRAWLER_TOKEN = re.compile(r"[\w.-]*(?:bot|crawl|spider)[\w.-]*", re.I)


def classify_client(user_agent: str, *, sec_fetch: bool) -> tuple[str, str | None]:
    """(client_class, client_name) for a request's User-Agent.

    `sec_fetch` is whether the request carried a `Sec-Fetch-Mode` header. Every
    current browser sends it on navigation and almost no fetcher wearing a
    browser's User-Agent does, so it separates `browser` (a person) from
    `browser-like` (automation that claims to be one) without a script on the
    page — in the week this was built, most "browser" page views were crawlers
    presenting two-year-old Chrome versions.

    A User-Agent is the caller's own claim. Scanners already send
    `ChatGPT-User` while probing for `.env` files, so a class is evidence to
    weigh, not proof — which is also why noise paths are not classified at all.
    """
    ua = user_agent or ""
    if ua.startswith(INTERNAL_UA_PREFIX):
        return "internal", INTERNAL_UA_PREFIX
    for name, pattern in _UA_CLASSES:
        match = pattern.search(ua)
        if match:
            # The generic crawler pattern matches a fragment ("bot/"); the
            # whole product token is what names the caller.
            token = _CRAWLER_TOKEN.search(ua) if name == "crawler" else None
            return name, (token or match).group(0).strip("/ ")[:_MAX_VALUE] or None
    if not ua.strip():
        return "sdk", None
    if ua.startswith("Mozilla/"):
        return ("browser" if sec_fetch else "browser-like"), None
    return "other", ua.split()[0][:_MAX_VALUE]


def surface_map(category_names: Iterable[str]) -> dict[str, str]:
    """Path -> surface for every path the service serves. Anything absent is
    noise. A test walks the app's routes against this, so a new endpoint
    cannot ship unmeasured."""
    surfaces = {
        "/": "page",
        "/about": "page",
        "/source": "meta",
        "/v1/recommend": "api",
        "/v1/report_outcome": "api",
        "/v1/admin/reporters": "admin",
        "/v1/admin/stats": "admin",
        "/mcp": "mcp",
        "/llms.txt": "meta",
        "/robots.txt": "meta",
        "/og.png": "meta",
        "/docs": "meta",
        "/openapi.json": "meta",
    }
    for name in category_names:
        surfaces.setdefault(f"/{name}", "page")
    return surfaces


def _clip(value: Any, limit: int) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text[:limit] or None


def _whitelisted(pairs: Iterable[tuple[str, Any]]) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, value in pairs:
        if key in PARAM_KEYS and key not in out and value is not None:
            clipped = _clip(value, _MAX_VALUE)
            if clipped is not None:
                out[key] = clipped
    return out


def parse_mcp_body(body: bytes) -> dict[str, Any]:
    """The few fields worth keeping from a JSON-RPC request to `/mcp`.

    Returns {} for anything that is not a JSON-RPC call. In stateless mode
    every POST stands alone, so the client's declared name is only visible on
    `initialize` — the User-Agent is what identifies a `tools/call`.
    """
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return {}
    if isinstance(payload, list):  # a JSON-RPC batch: the first call names it
        payload = next((p for p in payload if isinstance(p, dict) and "method" in p), None)
    if not isinstance(payload, dict) or not isinstance(payload.get("method"), str):
        return {}
    out: dict[str, Any] = {"mcp_method": payload["method"][:_MAX_VALUE]}
    params = payload.get("params")
    if not isinstance(params, dict):
        return out
    info = params.get("clientInfo")
    if isinstance(info, dict) and info.get("name"):
        version = info.get("version")
        name = f"{info['name']}/{version}" if version else str(info["name"])
        out["client_name"] = name[:_MAX_VALUE]
    if payload["method"] == "tools/call":
        out["mcp_tool"] = _clip(params.get("name"), _MAX_VALUE)
        arguments = params.get("arguments")
        if isinstance(arguments, dict):
            out["params"] = _whitelisted(arguments.items())
    return out


class TelemetryStore:
    """Writer for the telemetry database. One long-lived connection, guarded
    by a lock: writes come from the event loop, but nothing here assumes it."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(_SCHEMA)
        # INSERT OR IGNORE so two processes opening a fresh file agree on one
        # salt instead of each hashing with its own.
        self._conn.execute(
            "INSERT OR IGNORE INTO telemetry_meta (key, value) VALUES ('salt', ?)",
            (secrets.token_hex(16),),
        )
        self._conn.commit()
        self._salt = self._conn.execute(
            "SELECT value FROM telemetry_meta WHERE key = 'salt'"
        ).fetchone()[0]

    def close(self) -> None:
        self._conn.close()

    def source_id(self, address: str) -> str:
        return hashlib.sha256(f"{self._salt}:{address}".encode()).hexdigest()[:16]

    def record(self, row: dict[str, Any]) -> None:
        params = row.get("params") or {}
        with self._lock:
            self._conn.execute(
                "INSERT INTO requests (ts, surface, method, path, status, duration_ms,"
                " host, client_class, client_name, source, user_agent, referrer,"
                " category, task_type, params, mcp_method, mcp_tool)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    row["ts"],
                    row["surface"],
                    row["method"],
                    row["path"],
                    row["status"],
                    row["duration_ms"],
                    row.get("host"),
                    row["client_class"],
                    row.get("client_name"),
                    row["source"],
                    row.get("user_agent"),
                    row.get("referrer"),
                    params.get("category"),
                    params.get("task_type"),
                    json.dumps(params, sort_keys=True) if params else None,
                    row.get("mcp_method"),
                    row.get("mcp_tool"),
                ),
            )
            self._conn.commit()

    def record_noise(self, day: str, status: int) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO request_noise (day, status, count) VALUES (?, ?, 1)"
                " ON CONFLICT (day, status) DO UPDATE SET count = count + 1",
                (day, status),
            )
            self._conn.commit()


class RequestTelemetry:
    """Pure-ASGI recorder, outermost in the stack so it sees the method the
    client actually sent and every response, 429s included.

    Pure ASGI for the same reason as the rate limiter: a BaseHTTPMiddleware
    would buffer the MCP mount's responses. The request body is teed, not
    consumed, and only on `POST /mcp`.
    """

    def __init__(self, app: Any, *, store: TelemetryStore, surfaces: dict[str, str]):
        self.app = app
        self._store = store
        self._surfaces = surfaces
        self._warned = False

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http" or scope["path"] in SKIP_PATHS:
            await self.app(scope, receive, send)
            return

        surface = self._surfaces.get(scope["path"].rstrip("/") or "/")
        capture = surface == "mcp" and scope["method"] == "POST"
        body = bytearray()
        status: int | None = None
        started = time.perf_counter()

        async def tee_receive() -> dict:
            message = await receive()
            if message["type"] == "http.request" and len(body) < _MAX_BODY:
                body.extend(message.get("body", b"")[: _MAX_BODY - len(body)])
            return message

        async def watch_send(message: dict) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        failed = False
        try:
            await self.app(scope, tee_receive if capture else receive, watch_send)
        except Exception:
            # not BaseException: a cancelled request is the client going
            # away (499 below), not the app failing
            failed = True
            raise
        finally:
            if status is None:
                # no response started: the app raised, or the client went away
                status = 500 if failed else 499
            try:
                self._record(scope, surface, status, started, bytes(body))
            except Exception:  # telemetry never costs a request
                if not self._warned:
                    self._warned = True
                    log.exception("request telemetry write failed; continuing without it")

    def _record(
        self, scope: dict, surface: str | None, status: int, started: float, body: bytes
    ) -> None:
        now = datetime.now(timezone.utc)
        if surface is None:
            self._store.record_noise(now.strftime("%Y-%m-%d"), status)
            return

        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        user_agent = headers.get("user-agent", "")
        client_class, client_name = classify_client(
            user_agent, sec_fetch="sec-fetch-mode" in headers
        )
        params = _whitelisted(
            parse_qsl(scope.get("query_string", b"").decode("latin-1"), keep_blank_values=False)
        )
        row: dict[str, Any] = {
            "ts": now.isoformat(timespec="seconds"),
            "surface": surface,
            "method": scope["method"],
            "path": scope["path"],
            "status": status,
            "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            "host": _clip(headers.get("host"), _MAX_VALUE),
            "client_class": client_class,
            "client_name": client_name,
            "user_agent": _clip(user_agent, _MAX_TEXT),
            "referrer": _clip(headers.get("referer"), _MAX_TEXT),
            "params": params,
        }
        if body:
            mcp = parse_mcp_body(body)
            if mcp:
                # A JSON-RPC call is an MCP client whatever its User-Agent
                # says — unless it is our own tagged traffic.
                if client_class != "internal":
                    row["client_class"] = "mcp-client"
                row["client_name"] = mcp.get("client_name") or client_name or _clip(
                    user_agent.split()[0] if user_agent.split() else None, _MAX_VALUE
                )
                row["mcp_method"] = mcp["mcp_method"]
                row["mcp_tool"] = mcp.get("mcp_tool")
                row["params"] = {**params, **mcp.get("params", {})}
        client = scope.get("client")
        row["source"] = self._store.source_id(client[0] if client else "unknown")
        self._store.record(row)


# ---------------------------------------------------------------------------
# Reading it back

# Criterion 4's number: a program asked for a recommendation. An MCP
# `recommend` tool call, or `/v1/recommend` from something that is neither a
# person's browser, a crawler following the link, nor our own deploy check.
# Refused and failed calls are excluded — a 400 is a caller still working out
# the API, and a 429 got no answer.
_AGENT_CALL = (
    "status < 400 AND client_class != 'internal' AND ("
    " (surface = 'mcp' AND mcp_method = 'tools/call' AND mcp_tool = 'recommend')"
    " OR (path = '/v1/recommend' AND client_class IN ('sdk', 'ai-agent', 'other'))"
    ")"
)

# A person looking at a page: a real browser, and a page that rendered. GET
# only — a HEAD is a probe (an embedding pane checking the URL before it
# loads it), and counting it would double the view.
_HUMAN_VIEW = (
    "surface = 'page' AND client_class = 'browser' AND status = 200 AND method = 'GET'"
)


def stats(db_path: str | Path, days: int = 7, own_hosts: Iterable[str] = ()) -> dict[str, Any]:
    """Usage over the last `days`, from the telemetry db alone.

    Opens its own connection: this runs in FastAPI's thread pool while the
    recorder writes from the event loop, and a reader should never sit inside
    the writer's transaction. `own_hosts` are dropped from the referrer list —
    a click from one of our pages to another is navigation, not acquisition.
    """
    until = datetime.now(timezone.utc)
    since = until - timedelta(days=days)
    since_ts = since.isoformat(timespec="seconds")
    since_day = since.strftime("%Y-%m-%d")

    conn = sqlite3.connect(Path(db_path))
    conn.row_factory = sqlite3.Row
    try:

        def rows(sql: str, *args: Any) -> list[dict[str, Any]]:
            return [dict(r) for r in conn.execute(sql, (since_ts, *args))]

        def one(sql: str) -> dict[str, Any]:
            return dict(conn.execute(sql, (since_ts,)).fetchone())

        def counted(column: str, where: str, limit: int = 20) -> list[dict[str, Any]]:
            return rows(
                f"SELECT COALESCE({column}, '(default)') AS value, COUNT(*) AS calls,"
                f" COUNT(DISTINCT source) AS sources FROM requests"
                f" WHERE ts >= ? AND {where} GROUP BY 1 ORDER BY calls DESC, value LIMIT {limit}"
            )

        first = conn.execute("SELECT MIN(ts) FROM requests").fetchone()[0]
        noise = {
            str(r["status"]): r["n"]
            for r in conn.execute(
                "SELECT status, SUM(count) AS n FROM request_noise WHERE day >= ?"
                " GROUP BY status ORDER BY n DESC",
                (since_day,),
            )
        }
        own = tuple(h.lower() for h in own_hosts)
        referrers = [
            r
            for r in rows(
                "SELECT referrer AS value, COUNT(*) AS views, COUNT(DISTINCT source) AS sources"
                f" FROM requests WHERE ts >= ? AND {_HUMAN_VIEW} AND referrer IS NOT NULL"
                " GROUP BY 1 ORDER BY views DESC, value"
            )
            if not any(f"//{h}" in r["value"].lower() for h in own)
        ][:20]

        daily: dict[str, dict[str, Any]] = {}
        for r in rows(
            "SELECT substr(ts, 1, 10) AS day,"
            f" SUM(CASE WHEN {_HUMAN_VIEW} THEN 1 ELSE 0 END) AS human_page_views,"
            f" COUNT(DISTINCT CASE WHEN {_HUMAN_VIEW} THEN source END) AS human_sources,"
            f" SUM(CASE WHEN {_AGENT_CALL} THEN 1 ELSE 0 END) AS agent_calls,"
            f" COUNT(DISTINCT CASE WHEN {_AGENT_CALL} THEN source END) AS agent_sources,"
            " SUM(CASE WHEN mcp_method = 'initialize' AND client_class != 'internal'"
            "     THEN 1 ELSE 0 END) AS mcp_sessions,"
            " COUNT(*) AS requests"
            " FROM requests WHERE ts >= ? GROUP BY 1 ORDER BY 1"
        ):
            daily[r["day"]] = r
        for r in conn.execute(
            "SELECT day, SUM(count) AS n FROM request_noise WHERE day >= ? GROUP BY day",
            (since_day,),
        ):
            daily.setdefault(r["day"], {"day": r["day"]})["noise"] = r["n"]

        return {
            "window": {
                "days": days,
                "since": since_ts,
                "until": until.isoformat(timespec="seconds"),
                # If this is later than `since`, the window is only partly
                # covered — say so rather than let a short week read as a
                # quiet one.
                "first_recorded": first,
            },
            "definitions": {
                "agent_originated": (
                    "an MCP `recommend` tool call, or GET /v1/recommend from a"
                    " script/SDK or assistant fetcher; excludes browsers,"
                    " crawlers, our own deploy checks, and refused calls"
                ),
                "human_page_view": (
                    "a 200 on a report page from a client that sent browser"
                    " navigation headers (Sec-Fetch-Mode), not merely a browser"
                    " User-Agent"
                ),
                "sources": "distinct salted hashes of the client address",
            },
            "agent_originated": {
                **one(
                    "SELECT COUNT(*) AS calls, COUNT(DISTINCT source) AS distinct_sources"
                    f" FROM requests WHERE ts >= ? AND {_AGENT_CALL}"
                ),
                "by_client": counted("client_name", _AGENT_CALL),
                "by_surface": counted("surface", _AGENT_CALL),
                "by_category": counted("category", _AGENT_CALL),
                "by_task_type": counted("task_type", _AGENT_CALL),
                # The agent skill adds `ref=skill` to its request, which is
                # how a call made through it is told from any other script.
                "by_ref": counted(
                    "json_extract(params, '$.ref')",
                    f"{_AGENT_CALL} AND json_extract(params, '$.ref') IS NOT NULL",
                ),
                "with_constraints": conn.execute(
                    f"SELECT COUNT(*) FROM requests WHERE ts >= ? AND {_AGENT_CALL}"
                    " AND ("
                    + " OR ".join(
                        f"json_extract(params, '$.{k}') IS NOT NULL"
                        for k in sorted(_CONSTRAINT_KEYS)
                    )
                    + ")",
                    (since_ts,),
                ).fetchone()[0],
            },
            "mcp": {
                "sessions": one(
                    "SELECT COUNT(*) AS n FROM requests WHERE ts >= ?"
                    " AND mcp_method = 'initialize' AND client_class != 'internal'"
                )["n"],
                "clients": counted(
                    "client_name", "mcp_method = 'initialize' AND client_class != 'internal'"
                ),
                "tool_calls": counted("mcp_tool", "mcp_method = 'tools/call'"),
                "by_method": counted("mcp_method", "surface = 'mcp'"),
            },
            "pages": {
                **one(
                    "SELECT COUNT(*) AS human_views, COUNT(DISTINCT source) AS human_sources"
                    f" FROM requests WHERE ts >= ? AND {_HUMAN_VIEW}"
                ),
                "by_path": counted("path", _HUMAN_VIEW),
                "by_category": counted("category", f"{_HUMAN_VIEW} AND path = '/'"),
                "referrers": referrers,
                "utm_sources": counted(
                    "json_extract(params, '$.utm_source')",
                    f"{_HUMAN_VIEW} AND json_extract(params, '$.utm_source') IS NOT NULL",
                ),
            },
            "outcome_reports": one(
                "SELECT COUNT(*) AS posts,"
                " COALESCE(SUM(CASE WHEN status < 300 THEN 1 ELSE 0 END), 0) AS accepted"
                " FROM requests WHERE ts >= ? AND path = '/v1/report_outcome'"
                " AND method = 'POST'"
            ),
            "by_client_class": counted("client_class", "1 = 1"),
            "by_surface": counted("surface", "1 = 1"),
            "noise": {"total": sum(noise.values()), "by_status": noise},
            "daily": [daily[d] for d in sorted(daily)],
        }
    finally:
        conn.close()
