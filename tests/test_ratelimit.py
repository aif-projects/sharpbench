"""CORS + rate limiting on the public HTTP surface (PROJECT item 7).

The limiter is exercised through a fake clock — no sleeps — and then through
the real app, where the interesting properties are the exemptions and the
interplay with CORS: a refused request must still carry CORS headers, or a
browser caller sees an opaque CORS failure instead of the 429.
"""

from pathlib import Path

from fastapi.testclient import TestClient

from agent_trust.api.http import create_app
from agent_trust.api.ratelimit import RateLimiter

REPO_ROOT = Path(__file__).parent.parent
CATEGORIES = REPO_ROOT / "categories"


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_limiter_allows_up_to_the_limit_then_refuses_then_slides():
    clock = Clock()
    limiter = RateLimiter(None, per_minute=3, outcome_reports_per_minute=2, clock=clock)

    assert all(limiter.check("api", "1.2.3.4")[0] for _ in range(3))
    allowed, retry_after = limiter.check("api", "1.2.3.4")
    assert not allowed
    assert 0 < retry_after <= 60

    # a refused request consumes nothing, so the window drains on schedule
    clock.now += 61
    assert limiter.check("api", "1.2.3.4")[0]


def test_limiter_buckets_and_clients_are_independent():
    limiter = RateLimiter(None, per_minute=1, outcome_reports_per_minute=1, clock=Clock())
    assert limiter.check("api", "a")[0]
    assert not limiter.check("api", "a")[0]
    assert limiter.check("api", "b")[0]      # another client is unaffected
    assert limiter.check("report", "a")[0]   # another bucket is unaffected


def test_http_surface_enforces_limits_and_exempts_health(tmp_path):
    app = create_app(
        db_path=tmp_path / "runs.db",
        categories_dir=CATEGORIES,
        rate_limit_per_minute=3,
    )
    client = TestClient(app)

    for _ in range(3):
        assert client.get("/llms.txt").status_code == 200
    refused = client.get("/llms.txt")
    assert refused.status_code == 429
    assert "retry-after" in refused.headers
    assert "Rate limit exceeded" in refused.json()["detail"]

    # Railway's healthcheck must never be refused, whatever the bucket says
    assert client.get("/healthz").status_code == 200
    # the mounted MCP path shares the default bucket — it is the same public
    # surface, just a different door
    assert client.post("/mcp", json={}).status_code == 429
    # the outcome-report bucket is its own: still open (422 is validation,
    # which means the request got through the limiter)
    assert client.post("/v1/report_outcome", json={}).status_code != 429


def test_cors_lets_a_browser_agent_call_the_api(tmp_path):
    app = create_app(db_path=tmp_path / "runs.db", categories_dir=CATEGORIES)
    client = TestClient(app)

    preflight = client.options(
        "/v1/recommend",
        headers={
            "Origin": "https://agent.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == "*"

    simple = client.get("/llms.txt", headers={"Origin": "https://agent.example"})
    assert simple.headers["access-control-allow-origin"] == "*"


def test_a_refused_request_still_carries_cors_headers(tmp_path):
    """CORS is the outermost middleware on purpose: a 429 without
    Access-Control-Allow-Origin reads to a browser as a CORS failure, hiding
    both the refusal and the Retry-After that says when to come back."""
    app = create_app(
        db_path=tmp_path / "runs.db",
        categories_dir=CATEGORIES,
        rate_limit_per_minute=1,
    )
    client = TestClient(app)
    client.get("/llms.txt", headers={"Origin": "https://agent.example"})
    refused = client.get("/llms.txt", headers={"Origin": "https://agent.example"})
    assert refused.status_code == 429
    assert refused.headers["access-control-allow-origin"] == "*"
    # and preflights are never counted against the bucket
    preflight = client.options(
        "/llms.txt",
        headers={
            "Origin": "https://agent.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert preflight.status_code == 200
