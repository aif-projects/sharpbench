"""MCP surface for the recommendation API (SPEC Component 3b).

This is how agents consume the ratings: register the server, then call
`recommend` at provider-selection time and `report_outcome` after using the
chosen provider. Runs over stdio:

    agent-trust mcp [--db data/runs.db]
"""

from __future__ import annotations

from pathlib import Path

from mcp.server.mcpserver import MCPServer

from agent_trust import __version__
from agent_trust.api.recommender import (
    Constraints,
    Recommender,
    known_category_names,
    verify_and_record_outcome,
)


def build_server(
    db_path: str | Path = "data/runs.db",
    categories_dir: str | Path = "categories",
    outcomes_db_path: str | Path | None = None,
) -> MCPServer:
    outcomes_db = outcomes_db_path or db_path
    mcp = MCPServer(
        "agent-trust",
        # An empty serverInfo.version reads as an unfinished server to every
        # client that displays the handshake (site-feedback F-9).
        version=__version__,
        instructions=(
            "Benchmarked ratings for services AI agents consume. Call `recommend`"
            " before choosing a provider (pass your cost/latency/reliability"
            " constraints and optional axis weights); use the top-ranked provider,"
            " then call `report_outcome` with your signed reporter credentials"
            " after the task completes."
        ),
    )
    recommender = Recommender(
        db_path=db_path, categories_dir=categories_dir, outcomes_db_path=outcomes_db
    )

    @mcp.tool()
    def recommend(
        category: str = "web-search",
        task_type: str | None = None,
        max_cost_per_1k: float | None = None,
        max_latency_p50_ms: float | None = None,
        min_reliability: float | None = None,
        weight_quality: float | None = None,
        weight_latency: float | None = None,
        weight_cost: float | None = None,
        weight_reliability: float | None = None,
    ) -> dict:
        """Rank providers in a category for YOUR constraints.

        Returns ranked providers with per-axis scores (quality, latency, cost,
        reliability), a rationale per provider, providers excluded by your
        constraints (with reasons), and score freshness. All axes are absolute
        (latency/cost score against published reference scales, never the
        batch). Weights are partial overrides of the published composite
        weights, normalized to sum to 1 — for a pure single-axis preference,
        set the other three weights to 0.

        Pass `task_type` when your workload is a specific kind of task, and all
        four axes are measured on only that kind. This matters: providers do
        invert per type — one scraping provider ranks last overall and first on
        table-heavy pages — so the blended ranking can be the wrong answer for
        a specific job. The response lists `available_task_types` for the
        category, and `judged_runs` shows how few runs a filtered score rests
        on.

        Each result also carries `stability`: its composite across every batch
        in the served window, recomputed at your weights, with
        `separated_from_next` telling you whether the rank above the next
        provider is real or inside night-to-night noise. Treat an overlapping
        pair as a tie — do not switch providers on the strength of it.
        """
        overrides = {
            "quality": weight_quality,
            "latency": weight_latency,
            "cost": weight_cost,
            "reliability": weight_reliability,
        }
        weights = {k: v for k, v in overrides.items() if v is not None} or None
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

    @mcp.tool()
    def report_outcome(
        category: str,
        provider: str,
        success: bool,
        reporter_id: str,
        signature: str,
        nonce: str,
        signed_at: str,
        task_type: str | None = None,
        latency_observed_ms: float | None = None,
        notes: str | None = None,
    ) -> dict:
        """Report how a recommended provider actually performed.

        Reports must be signed: HMAC-SHA256 of the canonical payload with your
        reporter secret. Reports feed the field-signal column shown alongside
        benchmark scores — they are attributable and never blended into the
        benchmark.

        `nonce` must be unique per report and `signed_at` must be an ISO-8601
        UTC timestamp within 5 minutes of server time; both are covered by the
        signature, so a captured report cannot be replayed. The helper
        `agent_trust.api.recommender.new_signed_outcome(secret, **fields)`
        fills in all three correctly.
        """
        return verify_and_record_outcome(
            outcomes_db,
            {
                "category": category,
                "provider": provider,
                "success": success,
                "reporter_id": reporter_id,
                "signature": signature,
                "nonce": nonce,
                "signed_at": signed_at,
                "task_type": task_type,
                "latency_observed_ms": latency_observed_ms,
                "notes": notes,
            },
            known_categories=known_category_names(categories_dir),
        )

    return mcp
