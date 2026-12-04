"""SharpBench client: ask before choosing a provider, report after using it.

Standard library only. Copy this file into your agent.

    provider, why = pick_provider(
        "scraping",
        supported=["firecrawl", "jina"],   # providers you hold keys for
        default="firecrawl",               # what you use today
        task_type="structured",
        max_cost_per_1k=5,
    )
    ...call the provider...
    report_outcome("scraping", provider, success=True, latency_ms=812,
                   task_type="structured")

Three rules are built in, and they are the ones worth keeping if you rewrite
this for your own stack:

1. A ratings lookup never blocks an agent run. Any failure returns your
   default, with the reason.
2. A higher rank is not a reason to switch on its own. If the two providers'
   scores overlap across the served window, the data does not separate them
   and you keep your default.
3. Scores change once a night, so responses are cached for hours.

Environment:
    SHARPBENCH_AGENT            a name for your agent, e.g. "acme-research/1.0".
                                It is the only thing that tells your calls apart
                                from anyone else's in our usage log. Avoid "bot",
                                "crawler" and "monitor" in it: names containing
                                them are filed as crawlers and not counted.
    SHARPBENCH_REPORTER_ID      issued to you; needed only to report outcomes
    SHARPBENCH_REPORTER_SECRET  issued once with the id; keep it out of source
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any

BASE_URL = os.environ.get("SHARPBENCH_URL", "https://sharpbench.com").rstrip("/")
USER_AGENT = os.environ.get("SHARPBENCH_AGENT", "unnamed-agent/0")
CACHE_SECONDS = 6 * 3600

_cache: dict[str, tuple[float, dict]] = {}


def recommend(
    category: str, *, task_type: str | None = None, timeout: float = 5.0, **constraints: Any
) -> dict:
    """The full ranking for `category`. Raises if the service cannot be reached.

    `constraints` are the API's own parameters: max_cost_per_1k,
    max_latency_p50_ms, min_reliability, and weight_quality / weight_latency /
    weight_cost / weight_reliability.
    """
    params = {"category": category, "task_type": task_type, **constraints}
    query = urllib.parse.urlencode({k: v for k, v in sorted(params.items()) if v is not None})
    cached = _cache.get(query)
    if cached and time.time() - cached[0] < CACHE_SECONDS:
        return cached[1]
    request = urllib.request.Request(
        f"{BASE_URL}/v1/recommend?{query}", headers={"User-Agent": USER_AGENT}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.load(response)
    except urllib.error.HTTPError as error:
        # A 400 says what was wrong with the question (an unknown category or
        # task_type, with the valid ones listed). Keep that text.
        raise ValueError(f"{error.code}: {_detail(error)}") from error
    _cache[query] = (time.time(), data)
    return data


def _detail(error: urllib.error.HTTPError) -> str:
    body = error.read().decode(errors="replace")
    try:
        return str(json.loads(body).get("detail", body))
    except (json.JSONDecodeError, AttributeError):
        return body


def _separated(better: dict, worse: dict) -> bool:
    """The service's own rule: the better provider's worst night still beat the
    worse provider's best night. With fewer than two batches there is no window
    to judge by, so the rank is all there is."""
    try:
        return (
            better["stability"]["composite_range"]["min"]
            > worse["stability"]["composite_range"]["max"]
        )
    except (KeyError, TypeError):
        return True


def choose(response: dict, supported: list[str], default: str) -> tuple[str, str]:
    """Pick from a `recommend` response. Returns (provider, reason).

    Separate from the network call so the decision can be tested, logged and
    replayed against a saved response.
    """
    ranked = [r for r in response["results"] if r["provider"] in supported]
    ruled_out = next(
        (e for e in response.get("excluded", []) if e["provider"] == default), None
    )
    if not ranked:
        also = (
            f", and neither did the default ({'; '.join(ruled_out['excluded_because'])})"
            if ruled_out
            else ""
        )
        return default, f"no supported provider passed the constraints{also}; kept the default"
    best = ranked[0]
    if best["provider"] == default:
        return default, f"the default is the best supported option: {best['rationale']}"
    current = next((r for r in ranked if r["provider"] == default), None)
    if current is None:
        why = (
            f"the default was excluded ({'; '.join(ruled_out['excluded_because'])})"
            if ruled_out
            else "the default is not a provider SharpBench measures in this category"
        )
        return best["provider"], f"{why}; best supported option: {best['rationale']}"
    if not _separated(best, current):
        return default, (
            f"{best['provider']} ranks above {default} in the latest batch, but their"
            " scores overlap across the served window; kept the default"
        )
    return best["provider"], (
        f"{best['provider']} beat {default} on every night in the served window:"
        f" {best['rationale']}"
    )


def pick_provider(
    category: str, supported: list[str], default: str, **kwargs: Any
) -> tuple[str, str]:
    """The provider to use, and why. Never raises: on any failure the answer is
    `default`. Log the reason; it is what you will want when a choice looks wrong."""
    try:
        return choose(recommend(category, **kwargs), supported, default)
    except Exception as error:
        return default, f"SharpBench lookup failed ({error}); kept the default"


# The fields the signature covers. The server rebuilds this exact string from
# what it receives, so the serialization below is the contract, not a style
# choice: keys sorted, no spaces, absent fields as null, ASCII-only escapes.
_SIGNED_FIELDS = (
    "category",
    "provider",
    "task_type",
    "success",
    "latency_observed_ms",
    "notes",
    "reporter_id",
    "nonce",
    "signed_at",
)


def signed_outcome(
    secret: str,
    reporter_id: str,
    category: str,
    provider: str,
    success: bool,
    *,
    task_type: str | None = None,
    latency_ms: float | None = None,
    notes: str | None = None,
) -> dict:
    """A signed, single-use outcome report, ready to POST.

    Each call mints a fresh nonce and timestamp. A report is accepted once, and
    only within five minutes of being signed, so build it when you send it.
    """
    payload = {
        "category": category,
        "provider": provider,
        "task_type": task_type,
        "success": bool(success),
        # The server reads this as a float and signs it as one, so 640 must be
        # signed as 640.0. Signing the integer is rejected as a bad signature.
        "latency_observed_ms": None if latency_ms is None else float(latency_ms),
        "notes": notes,
        "reporter_id": reporter_id,
        "nonce": secrets.token_hex(16),
        "signed_at": datetime.now(timezone.utc).isoformat(),
    }
    canonical = json.dumps(
        {k: payload[k] for k in _SIGNED_FIELDS}, sort_keys=True, separators=(",", ":")
    )
    payload["signature"] = hmac.new(
        secret.encode(), canonical.encode(), hashlib.sha256
    ).hexdigest()
    return payload


def report_outcome(
    category: str,
    provider: str,
    success: bool,
    *,
    task_type: str | None = None,
    latency_ms: float | None = None,
    notes: str | None = None,
    timeout: float = 5.0,
) -> tuple[bool, str]:
    """Report how the provider actually did. Returns (accepted, detail).

    Never raises. `success` is your call: did the provider do the job your
    agent needed. `notes` is free text and the most useful field when the
    answer is no.
    """
    reporter_id = os.environ.get("SHARPBENCH_REPORTER_ID")
    secret = os.environ.get("SHARPBENCH_REPORTER_SECRET")
    if not reporter_id or not secret:
        return False, "SHARPBENCH_REPORTER_ID / SHARPBENCH_REPORTER_SECRET are not set"
    payload = signed_outcome(
        secret, reporter_id, category, provider, success,
        task_type=task_type, latency_ms=latency_ms, notes=notes,
    )
    request = urllib.request.Request(
        f"{BASE_URL}/v1/report_outcome",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return True, f"recorded as outcome {json.load(response)['outcome_id']}"
    except urllib.error.HTTPError as error:
        return False, f"{error.code}: {_detail(error)}"
    except Exception as error:
        return False, f"could not reach SharpBench ({error})"
