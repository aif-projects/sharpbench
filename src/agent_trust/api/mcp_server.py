"""MCP surface for the recommendation API (SPEC Component 3b).

This is how agents consume the ratings: register the server, then call
`recommend` at provider-selection time and `report_outcome` after using the
chosen provider. Runs over stdio:

    agent-trust mcp [--db data/runs.db]
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from agent_trust import __version__
from agent_trust.api.recommender import (
    Constraints,
    OutcomeAuthError,
    RecommendError,
    Recommender,
    known_category_names,
    verify_and_record_outcome,
)


@contextmanager
def _caller_mistakes() -> Iterator[None]:
    """Pass a caller's mistake back to the caller, in words.

    `RecommendError` and `OutcomeAuthError` are raised for what the caller got
    wrong — an unknown category, an all-zero weight override, a bad signature —
    and their messages are written for the caller: the unknown-category one
    lists the categories that exist. The HTTP surface returns them as the
    `detail` of a 400 or 401.

    The MCP library forwards only a `ToolError`'s text to the calling model.
    Anything else is treated as a crash and replaced with a bare "Error
    executing tool recommend" (mcp 2.3; 2.0 forwarded every exception's text,
    which is how this went unnoticed), so an agent that misspelled a category
    was told nothing it could act on while the same request over HTTP was
    told the valid names. Real crashes still take the library's path and stay
    hidden from the client.
    """
    try:
        yield
    except (RecommendError, OutcomeAuthError) as e:
        raise ToolError(str(e)) from e


# What a calling model reads about `recommend`. A template, not the function's
# docstring, because it names the categories this server actually serves:
# `category` is a free string, and a model that has to guess one spends a
# call finding out. The task-type sentence makes no claim about a named
# provider on purpose — the one it used to make stopped being true.
_RECOMMEND_DESCRIPTION = """Rank providers in a category for YOUR constraints.

`category` is one of: {categories}. It defaults to web-search.

Returns ranked providers with per-axis scores (quality, latency, cost,
reliability), a rationale per provider, providers excluded by your constraints
(with reasons), and score freshness. All axes are absolute (latency/cost score
against published reference scales, never the batch). Weights are partial
overrides of the published composite weights, normalized to sum to 1 — for a
pure single-axis preference, set the other three weights to 0.

Cost is dollars per 1,000 billing units, and the unit depends on the category:
`per_axis.cost_unit` names it (a call for search and scraping, a
sandbox-second for code-execution). `max_cost_per_1k` is compared in that unit.

Pass `task_type` when your workload is a specific kind of task, and all four
axes are measured on only that kind. This matters: rankings invert per type —
the provider ranked first overall is regularly not first on a given type, and
one has ranked first overall and last on one type on the same night — so the
blended ranking can be the wrong answer for a specific job. The response lists
`available_task_types` for the category, and `judged_runs` shows how few runs
a filtered score rests on.

Each result also carries `stability`: its composite across every batch in the
served window, recomputed at your weights, with `separated_from_next` telling
you whether the rank above the next provider is real or inside night-to-night
noise. Treat an overlapping pair as a tie — do not switch providers on the
strength of it."""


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
            " constraints and optional axis weights) and use the top-ranked"
            " provider. `report_outcome` is only for agents whose operator has"
            " been issued reporter credentials: call it after the task completes"
            " if you hold them, and skip it if you do not."
        ),
    )
    recommender = Recommender(
        db_path=db_path, categories_dir=categories_dir, outcomes_db_path=outcomes_db
    )

    @mcp.tool(
        description=_RECOMMEND_DESCRIPTION.format(
            categories=", ".join(known_category_names(categories_dir))
        ),
        # A lookup in this service's own database. Without the hint a client
        # has to treat the call as one that might change something.
        annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False),
    )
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
        """What the caller reads is `_RECOMMEND_DESCRIPTION`, above."""
        overrides = {
            "quality": weight_quality,
            "latency": weight_latency,
            "cost": weight_cost,
            "reliability": weight_reliability,
        }
        weights = {k: v for k, v in overrides.items() if v is not None} or None
        with _caller_mistakes():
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

    # Adds one row and never changes or removes another: a replayed report is
    # refused rather than applied twice.
    @mcp.tool(annotations=ToolAnnotations(destructive_hint=False, open_world_hint=False))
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

        Only for a caller that holds a reporter identity: a `reporter_id` and
        a signing secret issued by the service operator. Without one, do not
        call this — every unsigned or self-signed report is refused.

        Reports must be signed: HMAC-SHA256 of the canonical payload with your
        reporter secret. Reports feed the field-signal column shown alongside
        benchmark scores — they are attributable and never blended into the
        benchmark. `provider` must be one the category measures.

        `nonce` must be unique per report and `signed_at` must be an ISO-8601
        UTC timestamp within 5 minutes of server time; both are covered by the
        signature, so a captured report cannot be replayed. Two dependency-free
        clients that sign correctly, to copy rather than reimplement, are in
        `examples/` of the public source: https://sharpbench.com/source
        """
        with _caller_mistakes():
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
                providers_in=recommender.known_providers,
            )

    return mcp
