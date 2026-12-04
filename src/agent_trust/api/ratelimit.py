"""Per-client rate limiting for the public HTTP surface (PROJECT item 7).

In-process on purpose: the service is one uvicorn process on Railway, so a
shared store (or a limiter dependency wrapping one) would add moving parts to
solve a problem this deployment does not have. If the service ever runs more
than one replica, the counters must move somewhere shared — this middleware
is the seam.

Not in the recommender core: throttling is transport policy, not
recommendation logic, and the stdio MCP surface has exactly one caller and no
place for it.
"""

from __future__ import annotations

import json
import math
import time
from collections import deque
from typing import Any, Callable

WINDOW_S = 60.0

# Railway's healthcheck is the one caller that must never be told to go away.
EXEMPT_PATHS = frozenset({"/health", "/healthz"})


class RateLimiter:
    """Pure-ASGI sliding-window limiter, keyed per client IP.

    Pure ASGI rather than BaseHTTPMiddleware so the MCP mount's responses
    stream through untouched. Two disjoint buckets: `/v1/report_outcome` gets
    its own, stricter one — the signed nonce stops replay, not volume from a
    valid reporter — and every other path shares the default. OPTIONS is
    never counted: preflights are the browser's doing, and refusing one turns
    a clean 429 into an opaque CORS failure.

    Single-threaded by construction — ASGI middleware runs on the event loop,
    so the counters need no lock. FastAPI's sync endpoints run in a thread
    pool, but by then this middleware is done.
    """

    def __init__(
        self,
        app: Any,
        *,
        per_minute: int = 120,
        outcome_reports_per_minute: int = 12,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.app = app
        self._limits = {"api": per_minute, "report": outcome_reports_per_minute}
        self._clock = clock
        self._hits: dict[tuple[str, str], deque[float]] = {}
        self._checks = 0

    def check(self, bucket: str, client: str) -> tuple[bool, int]:
        """One request from `client` against `bucket`: (allowed, retry_after_s)."""
        now = self._clock()
        self._checks += 1
        if self._checks % 1024 == 0:
            self._prune(now)
        hits = self._hits.setdefault((bucket, client), deque())
        while hits and hits[0] <= now - WINDOW_S:
            hits.popleft()
        if len(hits) >= self._limits[bucket]:
            # a refused request consumes nothing — the window drains at the
            # same pace whether or not the client keeps hammering
            return False, max(1, math.ceil(hits[0] + WINDOW_S - now))
        hits.append(now)
        return True, 0

    def _prune(self, now: float) -> None:
        # A caller rotating addresses grows the key space without bound; an
        # idle key carries no information once its whole window has passed.
        stale = [
            key
            for key, hits in self._hits.items()
            if not hits or hits[-1] <= now - WINDOW_S
        ]
        for key in stale:
            del self._hits[key]

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        if scope["method"] == "OPTIONS" or path in EXEMPT_PATHS:
            await self.app(scope, receive, send)
            return

        client = scope.get("client")
        bucket = "report" if path == "/v1/report_outcome" else "api"
        allowed, retry_after = self.check(bucket, client[0] if client else "unknown")
        if allowed:
            await self.app(scope, receive, send)
            return

        detail = (
            f"Rate limit exceeded: {self._limits[bucket]} requests/minute per"
            f" client for this endpoint class — retry in {retry_after}s"
        )
        body = json.dumps({"detail": detail}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 429,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"retry-after", str(retry_after).encode()),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
