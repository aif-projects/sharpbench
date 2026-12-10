"""HTTPS JSON surface for the recommendation API (SPEC Component 3a)."""

from __future__ import annotations

import hmac
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    HTMLResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
)
from pydantic import BaseModel

from agent_trust.api import telemetry
from agent_trust.api.ratelimit import RateLimiter

from agent_trust.api.recommender import (
    Constraints,
    OutcomeAuthError,
    RecommendError,
    Recommender,
    known_category_names,
    verify_and_record_outcome,
)


class _HeadAsGet:
    """Answer HEAD the way GET would, with the body stripped.

    FastAPI routes register only the methods they name, so every HEAD request
    fell through the routing table to the root-mounted MCP app and 404'd —
    and uptime monitors, link unfurlers, and `curl -I` all lead with HEAD
    (docs/site-feedback.md F-5). Pure ASGI, outermost, so the rewritten
    method is what routing, rate limiting, and CORS all see; the response
    keeps the GET headers (Content-Length included), which is what HEAD
    promises.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "HEAD":
            await self.app(scope, receive, send)
            return

        async def strip_body(message):
            if message["type"] == "http.response.body":
                message = {**message, "body": b""}
            await send(message)

        await self.app({**scope, "method": "GET"}, receive, strip_body)


class _BaselineHeaders:
    """Baseline hardening headers on every response.

    Pure ASGI (a BaseHTTPMiddleware would buffer the MCP mount's streaming
    responses), added only when absent so a route that sets its own policy —
    /og.png's Cache-Control, say — wins. Their absence was the cheapest
    drive-by critique of a public data API (red-team 2026-08-31): HSTS is
    meaningful because production only speaks TLS, and nosniff because the
    service hands out both HTML and JSON.
    """

    HEADERS = (
        (b"strict-transport-security", b"max-age=31536000; includeSubDomains"),
        (b"x-content-type-options", b"nosniff"),
        (b"referrer-policy", b"strict-origin-when-cross-origin"),
    )

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def add_headers(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                present = {k.lower() for k, _ in headers}
                headers.extend(
                    (k, v) for k, v in self.HEADERS if k not in present
                )
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, add_headers)


class OutcomeReport(BaseModel):
    category: str
    provider: str
    success: bool
    reporter_id: str
    signature: str
    # Both are covered by the signature; see recommender._SIGNED_FIELDS.
    nonce: str
    signed_at: str
    task_type: str | None = None
    latency_observed_ms: float | None = None
    notes: str | None = None


class ReporterRequest(BaseModel):
    reporter_id: str


# What the bare `/` serves, and whose page the root URL is canonical for.
# Scraping since 2026-11-24, the day it was published; code-execution from
# 2026-09-01 until then. The API default (`/v1/recommend` with no category)
# deliberately stays web-search — that is a published contract agents may
# already rely on.
DEFAULT_CATEGORY = "scraping"

LLMS_TXT = """\
# SharpBench
Benchmarked ratings for services AI agents consume (code execution,
scraping, web search).
Scores have four separable axes: quality (scored by the instrument each
category declares — an LLM judge, deterministic rubric checks, or a blend;
the response's methodology names which), latency, cost, reliability —
computed from persisted benchmark runs, archived in full per batch.

## API
- GET /v1/recommend?category=web-search — ranked providers with per-axis
  scores and rationale. Constraints: max_cost_per_1k, max_latency_p50_ms,
  min_reliability, weight_quality/latency/cost/reliability.
  Cost is dollars per 1,000 billing units; `per_axis.cost_unit` names the
  unit (a call, or a second for code-execution).
  Add task_type=<type> to score only one kind of task; rankings invert per
  type, so the blended answer can be wrong for a specific workload. The
  response lists available_task_types. Each result carries `stability`
  (composite range across the served window at your weights);
  `separated_from_next: false` means that rank is inside night-to-night noise
  — treat the pair as a tie.
- POST /v1/report_outcome — signed outcome reports (field signal). Needs a
  reporter identity issued by the operator; without one, do not call it.
- /mcp — MCP server (streamable HTTP): tools `recommend`, `report_outcome`.
  Agents should prefer this endpoint.
- GET /about — who builds and runs SharpBench, how it stays neutral
  (no provider pays to be listed, ranked, or benchmarked), and what the
  service logs about a request: no address, only a salted hash of it.
- GET /source — the code behind these numbers: harness, task suites and
  judge prompts, Apache-2.0. Redirects to the public repository.
- Rate limits, per client IP: 120 requests/min (12/min for
  POST /v1/report_outcome). A 429 carries Retry-After.

Every response carries `maturity` and `caveats`. A category marked `preview`
has a ranking we would not publish yet — the shape is real, the ordering is
not settled. Weight it accordingly.
"""


def create_app(
    db_path: str | Path = "data/runs.db",
    categories_dir: str | Path = "categories",
    outcomes_db_path: str | Path | None = None,
    admin_token: str | None = None,
    rate_limit_per_minute: int = 120,
    outcome_reports_per_minute: int = 12,
    telemetry_db_path: str | Path | None = None,
) -> FastAPI:
    outcomes_db = outcomes_db_path or db_path
    # Beside the outcomes db by default, so on the hosted volume usage
    # history survives redeploys with no deploy-config change — but its own
    # file, so it can never ride along in the image or onto `benchmark-data`.
    telemetry_db = Path(telemetry_db_path or Path(outcomes_db).parent / "telemetry.db")
    # Reporter issuance is off unless a token is configured. `reporter-add` is
    # CLI-only, so on a hosted deployment there was no way to create the
    # identity a signed report needs — every report_outcome 401'd, and
    # field_signal could never populate.
    admin_token = admin_token or os.environ.get("AGENT_TRUST_ADMIN_TOKEN") or None

    # MCP over streamable HTTP, mounted at /mcp on the same service.
    from agent_trust.api.mcp_server import build_server

    # Serve the MCP endpoint at exactly /mcp (a sub-mount at /mcp with an
    # internal root path 307-redirects to /mcp/, which MCP clients won't
    # follow) — so the app carries the full path and mounts at root, last.
    mcp_app = build_server(
        db_path=db_path, categories_dir=categories_dir, outcomes_db_path=outcomes_db
    ).streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        transport_security=_public_transport_security(),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with mcp_app.router.lifespan_context(mcp_app):
            yield

    app = FastAPI(title="SharpBench", version="0.1.0", lifespan=lifespan)
    # Rate limiter first, CORS second: the last middleware added is the
    # outermost, and a 429 still needs CORS headers on it — otherwise a
    # browser caller sees an opaque CORS failure instead of the actual answer.
    app.add_middleware(
        RateLimiter,
        per_minute=rate_limit_per_minute,
        outcome_reports_per_minute=outcome_reports_per_minute,
    )
    # Wildcard CORS is safe here by construction: a public data API with no
    # cookie auth — outcome reports authenticate by in-body signature and the
    # admin endpoint by bearer token, neither of which a browser attaches on
    # its own. Browser-based agents could not call the API at all without
    # this (PROJECT item 7).
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    # Added last, so it runs outermost: a HEAD becomes the GET it mirrors
    # before the rate limiter buckets it or CORS inspects the method.
    app.add_middleware(_HeadAsGet)
    # Outermost of all, so every response — API, HTML, 429s, the MCP mount —
    # carries the baseline headers.
    app.add_middleware(_BaselineHeaders)
    # Outside everything, so it records the method the client actually sent
    # and every response, the limiter's 429s included. An unwritable path
    # costs the telemetry, never the service.
    try:
        app.add_middleware(
            telemetry.RequestTelemetry,
            store=telemetry.TelemetryStore(telemetry_db),
            surfaces=telemetry.surface_map(known_category_names(categories_dir)),
        )
    except Exception:
        telemetry.log.exception("request telemetry disabled: cannot open %s", telemetry_db)
    recommender = Recommender(
        db_path=db_path, categories_dir=categories_dir, outcomes_db_path=outcomes_db
    )

    @app.get("/v1/recommend")
    def recommend(
        category: str = "web-search",
        task_type: str | None = None,
        max_cost_per_1k: float | None = Query(None, ge=0),
        max_latency_p50_ms: float | None = Query(None, ge=0),
        min_reliability: float | None = Query(None, ge=0, le=1),
        weight_quality: float | None = Query(None, ge=0),
        weight_latency: float | None = Query(None, ge=0),
        weight_cost: float | None = Query(None, ge=0),
        weight_reliability: float | None = Query(None, ge=0),
    ):
        overrides = {
            "quality": weight_quality,
            "latency": weight_latency,
            "cost": weight_cost,
            "reliability": weight_reliability,
        }
        weights = {k: v for k, v in overrides.items() if v is not None} or None
        try:
            return recommender.recommend(
                category,
                Constraints(
                    max_cost_per_1k=max_cost_per_1k,
                    max_latency_p50_ms=max_latency_p50_ms,
                    min_reliability=min_reliability,
                    weights=weights,
                    task_type=task_type,
                ),
            )
        except RecommendError as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/v1/report_outcome")
    def report_outcome(report: OutcomeReport):
        try:
            return verify_and_record_outcome(
                outcomes_db,
                report.model_dump(),
                known_categories=known_category_names(categories_dir),
                providers_in=recommender.known_providers,
            )
        except OutcomeAuthError as e:
            raise HTTPException(status_code=401, detail=str(e))
        except RecommendError as e:
            raise HTTPException(status_code=400, detail=str(e))

    def _require_admin(authorization: str) -> None:
        """404 when no token is configured, 401 on the wrong one — shared by
        every admin route so none of them can forget the first half."""
        if admin_token is None:
            raise HTTPException(status_code=404, detail="Not Found")
        supplied = authorization.removeprefix("Bearer ").strip()
        if not hmac.compare_digest(supplied, admin_token):
            raise HTTPException(status_code=401, detail="Invalid admin token")

    # include_in_schema=False for the same reason the disabled endpoint 404s:
    # an admin surface should not advertise itself — it was listed in the
    # public /docs and /openapi.json, request schema and all (red-team
    # 2026-08-31).
    @app.post("/v1/admin/reporters", status_code=201, include_in_schema=False)
    def add_reporter(req: ReporterRequest, authorization: str = Header(default="")):
        """Issue a reporter identity. Returns the signing secret once.

        Deliberately 404s rather than 403s when no token is configured: an
        endpoint that is switched off should not advertise that it exists.
        """
        _require_admin(authorization)
        if not req.reporter_id.strip():
            raise HTTPException(status_code=400, detail="reporter_id must not be empty")

        import sqlite3

        from agent_trust.harness.store import RunStore

        # Insert and let the primary key arbitrate, rather than check-then-
        # insert: two concurrent creates would both pass the check and the
        # loser would surface as a 500.
        with RunStore(outcomes_db) as store:
            try:
                secret = store.add_reporter(req.reporter_id)
            except sqlite3.IntegrityError:
                raise HTTPException(
                    status_code=409, detail=f"Reporter {req.reporter_id!r} already exists"
                )
        return {
            "reporter_id": req.reporter_id,
            "secret": secret,
            "note": "Store this secret now — it is not returned again.",
        }

    @app.get("/v1/admin/stats", include_in_schema=False)
    def usage_stats(
        days: int = Query(7, ge=1, le=365), authorization: str = Header(default="")
    ):
        """Usage over the last `days`: agent-originated calls and their
        distinct sources (success criterion 4), MCP sessions and tool calls,
        human page views with referrers, and scanner noise. Read from the
        telemetry db only — usage is never an input to a score."""
        _require_admin(authorization)
        if not telemetry_db.exists():
            raise HTTPException(status_code=503, detail="No telemetry recorded yet")
        hosts = {_CANONICAL_ORIGIN.split("//", 1)[1], "providergrade.com"}
        return telemetry.stats(telemetry_db, days=days, own_hosts=hosts)

    @app.get("/robots.txt", response_class=PlainTextResponse, include_in_schema=False)
    def robots_txt():
        """A 404 here reads as neglect on a site whose pitch is that agents
        should read it. Everything served is meant to be read; /llms.txt is
        the agent-shaped front door."""
        return "User-agent: *\nAllow: /\n\n# Agents: start at /llms.txt\n"

    @app.get("/llms.txt", response_class=PlainTextResponse)
    def llms_txt():
        from agent_trust.harness.category import load_category

        lines = ["", "## Categories"]
        for name in known_category_names(categories_dir):
            cfg = load_category(Path(categories_dir) / f"{name}.yaml")
            note = "" if cfg.maturity == "published" else " — PREVIEW, ordering not settled"
            lines.append(f"- {name} ({len(cfg.providers)} providers){note}")
        return LLMS_TXT + "\n".join(lines) + "\n"

    @app.get("/healthz")
    @app.get("/health")
    def healthz():
        return {"ok": True}

    # Read once at startup so a missing asset fails the deploy loudly, not the
    # first unfurl silently. Regenerate with `python scripts/og-card.py`.
    og_png = _OG_IMAGE_PATH.read_bytes()

    @app.get("/og.png", include_in_schema=False)
    def og_image():
        """The social card `og:image` points at. A static brand card, not live
        counts: unfurlers cache aggressively, so anything time-sensitive baked
        in here would go stale the day it shipped."""
        return Response(
            content=og_png,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    report_cache: dict[str, str] = {}

    def _siblings() -> list[dict]:
        """One entry per known category, for the masthead nav and the hero
        directory — the same list whichever page renders it."""
        from agent_trust.harness.category import load_category

        out = []
        for name in known_category_names(categories_dir):
            cfg = load_category(Path(categories_dir) / f"{name}.yaml")
            out.append(
                {
                    "name": name,
                    "maturity": cfg.maturity,
                    "providers": len(cfg.providers),
                }
            )
        return out

    @app.get("/about", response_class=HTMLResponse)
    def about():
        """Who builds and runs this, how the numbers are made, what the
        service logs, how corrections work. The audience that decides whether a ranking is
        trusted asks these questions first — the page exists so the answers
        are stated rather than inferred."""
        from agent_trust.reporting.html_report import render_about

        if "about" not in report_cache:
            report_cache["about"] = _document(
                "SharpBench — who runs this and how it stays neutral",
                "Who builds SharpBench and how it stays neutral: no provider "
                "pays to be listed, ranked, or benchmarked.",
                render_about(_siblings()),
                canonical_path="/about",
            )
        return report_cache["about"]

    @app.get("/", response_class=HTMLResponse)
    def index(category: str = DEFAULT_CATEGORY):
        """The interactive benchmark report, rendered from the shipped db.
        Cached per category — the data only changes on redeploy.

        Category-parameterized rather than hardcoded: the nightly already
        renders one report per category, and a category is meant to be config
        rather than code everywhere else in the pipeline.
        """
        from agent_trust.harness.category import load_category
        from agent_trust.harness.store import RunStore
        from agent_trust.reporting.html_report import render_report

        known = known_category_names(categories_dir)
        if category not in known:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown category {category!r}. Known: {', '.join(known)}",
            )
        if category not in report_cache:
            cfg = load_category(Path(categories_dir) / f"{category}.yaml")
            # The masthead, category nav and caveats are rendered by the report
            # template itself, using its own type and colour tokens — injecting
            # them here left them full-bleed against a centred column, in a
            # different font, reading as another page's furniture.
            siblings = _siblings()
            with RunStore(db_path) as store:
                # scoped to the category, or a scraping batch landing later
                # would be rendered against web-search's config
                batch_id = store.latest_batch_id(cfg.name)
                if batch_id is None:
                    # Say where the data is. A database built by the keyless
                    # demo holds web-search only, and the bare `/` asks for
                    # the landing category, so this was a newcomer's first
                    # page: a 503 naming a category they never ran.
                    elsewhere = [
                        f"/{name}" for name in known if store.latest_batch_id(name)
                    ]
                    hint = (
                        f" This database has data for: {', '.join(elsewhere)}"
                        if elsewhere
                        else " This database has no batches: run `agent-trust run` first"
                    )
                    raise HTTPException(
                        status_code=503,
                        detail=f"No benchmark data yet for {category!r}.{hint}",
                    )
                fragment = render_report(store, batch_id, cfg, siblings=siblings)
            report_cache[category] = _page(category, cfg, fragment)
        return report_cache[category]

    # The code lives on a git host, but the address given out for it is this
    # one. A temporary redirect on purpose: the host or the owner can change
    # in one line without breaking a link somebody already wrote down. An
    # explicit route, ahead of the category redirects and the MCP mount.
    @app.get("/source", include_in_schema=False)
    def source() -> RedirectResponse:
        return RedirectResponse(_SOURCE_URL, status_code=307)

    # Bare category paths (/web-search, /scraping, …) redirect to the
    # query-param report. People retype and share URLs by hand, and a
    # plain-text 404 at /scraping is the first thing a skeptical reader
    # finds. Explicit per-name routes, never a catch-all /{category}: a
    # catch-all registered here would swallow /mcp before the root mount
    # sees it. Registered after the fixed routes above, so a category that
    # ever shadowed a real path (an "about.yaml") loses to the page that
    # already owns that URL.
    def _category_redirect(name: str):
        def go() -> RedirectResponse:
            return RedirectResponse(f"/?category={name}", status_code=307)

        return go

    for name in known_category_names(categories_dir):
        app.get(f"/{name}", include_in_schema=False)(_category_redirect(name))

    # registered last: API routes above match first, everything else
    # (including /mcp) falls through to the MCP app
    app.mount("", mcp_app)

    return app


# The social card served at /og.png and named by every page's `og:image`
# (site-feedback F-7's last open half: full OG meta shipped 2026-08-04, but
# with no image every share unfurled as bare text). The asset is committed —
# regenerate with `python scripts/og-card.py`. The URL is absolute because the
# OG spec requires one, and it names the canonical domain rather than the
# request host: providergrade.com and the Railway URL still resolve, and a
# card fetched through either should carry the one name that is meant to live
# in people's prompts (canonical reverted to sharpbench.com 2026-09-01).
_OG_IMAGE_PATH = Path(__file__).with_name("og.png")
_CANONICAL_ORIGIN = "https://sharpbench.com"
_OG_IMAGE_URL = f"{_CANONICAL_ORIGIN}/og.png"

# Where /source sends people: the public copy of this repository. Link to
# /source, never to this address, so that moving it stays a one-line change.
_SOURCE_URL = "https://github.com/aif-projects/sharpbench"

# A wordmark small enough to inline, so the tab icon costs no request and the
# browser stops asking for a /favicon.ico that does not exist: an ascending
# three-bar mark in the page's accent, on a rounded plate.
_FAVICON = (
    "data:image/svg+xml,"
    "%3Csvg%20xmlns='http%3A//www.w3.org/2000/svg'%20viewBox='0%200%2032%2032'%3E"
    "%3Crect%20width='32'%20height='32'%20rx='7'%20fill='%232a78d6'/%3E"
    "%3Cg%20fill='%23fff'%3E"
    "%3Crect%20x='7'%20y='19'%20width='4'%20height='7'%20rx='1.4'/%3E"
    "%3Crect%20x='14'%20y='13'%20width='4'%20height='13'%20rx='1.4'/%3E"
    "%3Crect%20x='21'%20y='6'%20width='4'%20height='20'%20rx='1.4'/%3E"
    "%3C/g%3E%3C/svg%3E"
)


def _page(name: str, cfg, fragment: str) -> str:
    """Wrap a rendered report as a complete document.

    The URL is meant to live in people's prompts and get pasted into chat, so
    the head carries what an unfurler and a screen reader need: a language, a
    description, and an icon. `render_report` deliberately emits only a
    fragment — `report-html` writes standalone files that are opened directly,
    not linked to — so the document-level metadata belongs here.
    """
    state = "" if cfg.maturity == "published" else " Preview: ordering not settled."
    desc = (
        f"Benchmarked ratings for the {name} services AI agents consume — assessed "
        f"quality, latency, cost and reliability across {len(cfg.providers)} providers, "
        f"scored nightly from persisted benchmark runs.{state}"
    )
    # The root serves the default category, so it is that page's canonical
    # form — declaring "/?category=<default>" canonical would split the one
    # URL meant to live in people's prompts into two.
    canonical = "/" if name == DEFAULT_CATEGORY else f"/?category={name}"
    return _document(
        f"SharpBench — {name} benchmark readout", desc, fragment,
        canonical_path=canonical,
    )


def _document(title: str, desc: str, fragment: str, canonical_path: str) -> str:
    """Document shell shared by every served page; the fragment brings its own
    `<title>` and chrome, this adds only what lives in the head."""
    from html import escape

    d = escape(desc, quote=True)
    # Three hostnames resolve to this service (sharpbench.com,
    # providergrade.com, the Railway URL) and serve byte-identical pages; the
    # canonical link is what keeps indexers — and screenshots of the address
    # bar — on the one name that is meant to live in people's prompts
    # (red-team 2026-08-31).
    canonical = escape(f"{_CANONICAL_ORIGIN}{canonical_path}", quote=True)
    return (
        '<!doctype html>\n<html lang="en">\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f'<link rel="icon" href="{_FAVICON}">\n'
        f'<link rel="canonical" href="{canonical}">\n'
        f'<meta name="description" content="{d}">\n'
        '<meta property="og:type" content="website">\n'
        '<meta property="og:site_name" content="SharpBench">\n'
        f'<meta property="og:title" content="{escape(title, quote=True)}">\n'
        f'<meta property="og:description" content="{d}">\n'
        f'<meta property="og:url" content="{canonical}">\n'
        f'<meta property="og:image" content="{_OG_IMAGE_URL}">\n'
        '<meta property="og:image:width" content="1200">\n'
        '<meta property="og:image:height" content="630">\n'
        '<meta property="og:image:alt" '
        'content="SharpBench — assessed quality, not popularity">\n'
        '<meta name="twitter:card" content="summary_large_image">\n'
        + fragment
        + "\n</html>"
    )


def _public_transport_security():
    """The service runs behind a hosting proxy on a placeholder domain, so
    host-header pinning happens at the platform layer, not here."""
    from mcp.server.transport_security import TransportSecuritySettings

    return TransportSecuritySettings(
        enable_dns_rebinding_protection=False,
        allowed_hosts=["*"],
        allowed_origins=["*"],
    )
