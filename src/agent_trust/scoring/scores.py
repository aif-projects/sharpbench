"""Per-axis scores and a transparent composite, computed from stored runs and
judgments — never ad hoc.

Axes are kept separable (agents weight them by their own constraints at query
time); the composite exists for the human-readable ranking and uses published
weights from the category config.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent_trust.errata import EXCLUDED_MEASUREMENTS
from agent_trust.harness.store import RunStore

DEFAULT_WEIGHTS = {"quality": 0.5, "latency": 0.2, "cost": 0.15, "reliability": 0.15}

# Fixed reference scales for lower-is-better axes. All four axes are absolute:
# a provider's score depends only on its own measurements, never on which other
# providers were in the batch — so weights mean what they say, and scores are
# comparable across batches and provider sets. Published in the category
# config; these are the fallbacks.
DEFAULT_REFERENCE_SCALES = {"latency_max_ms": 5000.0, "cost_max_usd_per_1k": 10.0}


@dataclass
class ProviderScore:
    provider: str
    runs: int
    judged_runs: int
    quality: float | None  # mean judged score over ok runs, 0-1
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    # Dollars per 1,000 billing *units*. The name says calls because every
    # provider was priced per call when it was published, and clients read the
    # field by that name; `cost_unit` says what the unit actually is.
    cost_per_1k_calls_usd: float
    reliability: float  # ok / total runs, 0-1
    composite: float | None
    rationale: str
    # normalized 0-1 per-axis scores that feed the composite (None if unjudged)
    axis_scores: dict[str, float | None] | None = None
    # what one unit of `cost_per_1k_calls_usd` is: call, page, credit, second
    cost_unit: str = "call"


def usd_per_1k(value: float) -> str:
    """A per-1,000 price as text. Two decimals, except below ten cents, where
    two decimals cannot tell prices apart: a sandbox costs about $0.03 per
    1,000 seconds, and a cap of 0.025 once excluded a provider with "cost
    $0.03/1k exceeds max $0.03/1k"."""
    return f"${value:.2f}" if value >= 0.1 or value == 0 else f"${value:.4f}"


def _reference_scaled(value: float, reference_max: float) -> float:
    """Score a lower-is-better value against a fixed published reference:
    1.0 at zero, linearly down to 0.0 at reference_max (floored there)."""
    return max(0.0, 1.0 - value / reference_max)


def batch_scores(
    store: RunStore,
    batch_id: str,
    weights: dict[str, float] | None = None,
    scales: dict[str, float] | None = None,
    task_type: str | None = None,
) -> list[ProviderScore]:
    """Score every provider in a batch.

    `task_type` restricts *all four axes* to runs of that type, not just
    quality — a provider can be slower or fail more on one kind of task, and
    "best for tables" should mean measured on tables.
    """
    weights = weights or DEFAULT_WEIGHTS
    scales = scales or DEFAULT_REFERENCE_SCALES
    summary = store.batch_summary(batch_id, task_type)
    # Published errata: a (batch, provider) pair whose measurement conditions
    # were invalid (account-state failure, not the provider) is skipped here —
    # the single choke point every aggregate consumer reads through — so the
    # ranking, stability window and history all show an honest gap. The
    # underlying rows are untouched; see agent_trust/errata.py for the rules.
    summary = [
        row for row in summary if (batch_id, row["provider"]) not in EXCLUDED_MEASUREMENTS
    ]
    if not summary:
        return []

    judgments = store.judgments_for_batch(batch_id, task_type)
    by_provider_scores: dict[str, list[float]] = {}
    for j in judgments:
        by_provider_scores.setdefault(j["provider"], []).append(j["score"])

    scores = []
    for row in summary:
        provider = row["provider"]
        judged = by_provider_scores.get(provider, [])
        quality = sum(judged) / len(judged) if judged else None
        reliability = row["ok"] / row["runs"] if row["runs"] else 0.0
        # Normalize per billing *unit*, not per run. They are the same number
        # for anything priced per call — which is every provider today, so this
        # changes no published score — and they diverge the moment a category
        # bills per page, where one run can consume many units (§4.5).
        units = row.get("units") or row["runs"]
        unit = row.get("unit") or "call"
        cost_per_1k = row["cost_usd"] / units * 1000 if units else 0.0

        composite = None
        axis_scores = None
        if quality is not None and row["latency_p50_ms"] is not None:
            axis_scores = {
                "quality": quality,
                "latency": _reference_scaled(row["latency_p50_ms"], scales["latency_max_ms"]),
                "cost": _reference_scaled(cost_per_1k, scales["cost_max_usd_per_1k"]),
                "reliability": reliability,
            }
            composite = sum(weights[axis] * axis_scores[axis] for axis in weights)

        rationale = (
            f"quality {_fmt(quality)} over {len(judged)} judged runs; "
            f"p50 latency {_fmt_ms(row['latency_p50_ms'])}; "
            f"{usd_per_1k(cost_per_1k)}/1k {unit}s; "
            f"reliability {reliability:.0%} ({row['ok']}/{row['runs']} ok"
            + (f", {row['error']} errors" if row["error"] else "")
            + (f", {row['timeout']} timeouts" if row["timeout"] else "")
            + ")"
        )

        scores.append(
            ProviderScore(
                provider=provider,
                runs=row["runs"],
                judged_runs=len(judged),
                quality=quality,
                latency_p50_ms=row["latency_p50_ms"],
                latency_p95_ms=row["latency_p95_ms"],
                cost_per_1k_calls_usd=cost_per_1k,
                reliability=reliability,
                composite=composite,
                rationale=rationale,
                axis_scores=axis_scores,
                cost_unit=unit,
            )
        )

    # Ranked: providers with a composite first (descending), unjudged last.
    scores.sort(key=lambda s: (s.composite is None, -(s.composite or 0.0)))
    return scores


def _fmt(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "n/a"


def _fmt_ms(value: float | None) -> str:
    return f"{value:.0f}ms" if value is not None else "n/a"


def reference_scales_from_category(scoring_config: dict[str, Any]) -> dict[str, float]:
    """Published lower-is-better reference scales from the category config."""
    return {
        "latency_max_ms": float(
            scoring_config.get("latency", {}).get(
                "reference_max_ms", DEFAULT_REFERENCE_SCALES["latency_max_ms"]
            )
        ),
        "cost_max_usd_per_1k": float(
            scoring_config.get("cost", {}).get(
                "reference_max_usd_per_1k", DEFAULT_REFERENCE_SCALES["cost_max_usd_per_1k"]
            )
        ),
    }


def weights_from_category(scoring_config: dict[str, Any]) -> dict[str, float]:
    composite = scoring_config.get("composite", {}).get("weights", {})
    weights = {**DEFAULT_WEIGHTS, **composite}
    total = sum(weights.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Composite weights must sum to 1.0, got {total}")
    return weights
