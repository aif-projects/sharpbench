#!/usr/bin/env python3
"""Post a signed outcome report — reference client for the feedback loop.

Reports must carry a unique nonce and a fresh timestamp, both covered by the
signature, so hand-assembling one is easy to get wrong. This is the shape an
integrating agent should copy.

    export SHARPBENCH_REPORTER_SECRET=...       # or omit, and be prompted
    python scripts/post-outcome.py --reporter-id my-agent \
        --category web-search --provider serper --success --latency-ms 640

The variables are the ones the clients in examples/ read: SHARPBENCH_URL,
SHARPBENCH_REPORTER_ID, SHARPBENCH_REPORTER_SECRET. The names this script
used before, AGENT_TRUST_URL and AGENT_TRUST_REPORTER_SECRET, still work.

Running it twice is *not* a replay — each run mints a fresh nonce, so that is
two legitimate reports. A replay is the same signed payload sent again, which
is what --demo-replay does.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import urllib.error
import urllib.request

DEFAULT_URL = "https://sharpbench.com"


def _env(name: str) -> str | None:
    """SHARPBENCH_<name>, or the AGENT_TRUST_<name> this script read first."""
    return os.environ.get(f"SHARPBENCH_{name}") or os.environ.get(f"AGENT_TRUST_{name}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--url", default=_env("URL") or DEFAULT_URL)
    reporter_id = _env("REPORTER_ID")
    p.add_argument("--reporter-id", default=reporter_id, required=reporter_id is None)
    p.add_argument("--category", default="web-search")
    p.add_argument("--provider", required=True)
    outcome = p.add_mutually_exclusive_group(required=True)
    outcome.add_argument("--success", dest="success", action="store_true")
    outcome.add_argument("--failure", dest="success", action="store_false")
    p.add_argument("--task-type")
    p.add_argument("--latency-ms", type=float)
    p.add_argument("--notes")
    p.add_argument(
        "--demo-replay",
        action="store_true",
        help="send the identical signed payload a second time; it must be refused",
    )
    args = p.parse_args()

    try:
        from agent_trust.api.recommender import new_signed_outcome
    except ImportError:
        print(
            "error: agent_trust is not importable. Run this from the repo with the\n"
            "       virtualenv active:  source .venv/bin/activate",
            file=sys.stderr,
        )
        return 1

    # Never as a flag: it would land in shell history.
    secret = _env("REPORTER_SECRET") or getpass.getpass(
        "Reporter secret (input hidden): "
    )
    if not secret.strip():
        print("error: no secret supplied", file=sys.stderr)
        return 1

    payload = new_signed_outcome(
        secret.strip(),
        category=args.category,
        provider=args.provider,
        success=args.success,
        reporter_id=args.reporter_id,
        task_type=args.task_type,
        latency_observed_ms=args.latency_ms,
        notes=args.notes,
    )
    endpoint = f"{args.url.rstrip('/')}/v1/report_outcome"

    def post(body: dict):
        return urllib.request.urlopen(
            urllib.request.Request(
                endpoint,
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            ),
            timeout=30,
        )

    try:
        with post(payload) as response:
            body = json.load(response)
        print(f"{response.status} OK")
        print(json.dumps(body, indent=2))
        signal = body.get("field_signal") or {}
        if signal:
            print(
                f"\nfield_signal for {args.provider}: {signal['reports']} report(s),"
                f" {signal['success_rate']:.0%} success,"
                f" {signal['distinct_reporters']} reporter(s)"
            )
        if args.demo_replay:
            print("\n-- replaying the identical signed payload --")
            try:
                with post(payload):
                    print("REPLAY ACCEPTED — that is a bug, it should be refused")
                    return 1
            except urllib.error.HTTPError as replay:
                detail = replay.read().decode()
                try:
                    detail = json.loads(detail).get("detail", detail)
                except json.JSONDecodeError:
                    pass
                print(f"{replay.code} {replay.reason}: {detail}")
                print("replay refused, as intended")
        return 0
    except urllib.error.HTTPError as e:
        detail = e.read().decode()
        try:
            detail = json.loads(detail).get("detail", detail)
        except json.JSONDecodeError:
            pass
        print(f"{e.code} {e.reason}: {detail}", file=sys.stderr)
        if e.code == 401:
            print(
                "\n401 means one of: unknown reporter_id, wrong secret, a resent\n"
                "payload (each signed report is single-use), or a clock more than\n"
                "5 minutes off UTC. Re-running this script is not a replay — it\n"
                "mints a new nonce each time.",
                file=sys.stderr,
            )
        elif e.code == 404:
            print("\n404 on this path means the service is older than the loop.", file=sys.stderr)
        return 1
    except urllib.error.URLError as e:
        print(f"could not reach {args.url}: {e.reason}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
