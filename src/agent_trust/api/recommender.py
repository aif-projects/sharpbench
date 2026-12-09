"""Core recommendation + outcome-report logic, shared by the HTTP API and the
MCP server.

Design commitments (see CLAUDE.md / SPEC.md):
- Responses carry reasoning, not just a ranked list — including *why* a
  provider was excluded by the caller's constraints.
- Axes stay separable; callers re-weight them per request.
- Outcome reports are attributable and HMAC-signed from day one. Field signal
  is returned as its own column and never blended into benchmark scores.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from agent_trust.errata import EXCLUDED_MEASUREMENTS
from agent_trust.harness.category import load_category
from agent_trust.harness.store import RunStore
from agent_trust.scoring.scores import (
    batch_scores,
    reference_scales_from_category,
    usd_per_1k,
    weights_from_category,
)

AXES = ("quality", "latency", "cost", "reliability")

# The 2026-07-30 production verification posted one signed report from
# `portfolio-agent-1` to prove the feedback loop end to end. A verification
# artifact must not serve as field signal — a success_rate built from our own
# smoke test, presented as "signed outcome reports from agents", is exactly
# the seeding this column exists to resist — so smoke-test identities are
# excluded from the served aggregate. The stored report itself is untouched.
# Every real reporter gets a fresh identity.
SMOKE_TEST_REPORTERS = frozenset({"portfolio-agent-1"})

# What actually scores quality, per instrument (§4.4). This used to be one
# hardcoded "LLM-judged" sentence — false on rubric-checks categories, where
# no judge model runs at all, and imprecise on hybrid. Same defect class as
# site-feedback F-14, on the surface agents actually consume.
def _quality_clause(category) -> str:
    method = category.quality.method
    if method == "rubric-checks":
        return (
            "quality is scored by deterministic rubric checks declared in each"
            " task — no judge model is involved"
        )
    if method == "hybrid":
        return (
            "quality blends deterministic rubric checks"
            f" ({category.quality.checks_weight:.0%}) with an LLM judge on a"
            " versioned prompt"
        )
    return "quality is LLM-judged against per-task rubrics with a versioned judge prompt"


def known_category_names(categories_dir: str | Path) -> list[str]:
    """Category name == config file stem — the one resolution rule every
    surface shares (Recommender, the HTTP index, llms.txt, outcome reports)."""
    return sorted(p.stem for p in Path(categories_dir).glob("*.yaml"))


# How many batches of history feed the stability signal. The served database
# is pruned to a rolling 14-night window, so this is "everything the served
# db can know" rather than a second, competing window definition.
STABILITY_WINDOW_BATCHES = 14


def _composite_series(
    store: RunStore,
    window: list[dict[str, Any]],
    weights: dict[str, float],
    scales: dict[str, float],
    task_type: str | None,
) -> dict[str, list[tuple[str, float]]]:
    """provider -> [(date, composite)] across the window's batches.

    Recomputed at the caller's weights, not the published ones: a stability
    claim has to be about the ranking this request was actually shown, and a
    re-weighted ranking can separate or overlap differently."""
    series: dict[str, list[tuple[str, float]]] = {}
    for batch in window:
        for s in batch_scores(store, batch["batch_id"], weights, scales, task_type):
            if s.composite is not None:
                series.setdefault(s.provider, []).append(
                    (batch["started_at"][:10], s.composite)
                )
    return series


class RecommendError(Exception):
    """User-correctable request problem (unknown category, bad weights...)."""


class OutcomeAuthError(Exception):
    """Unknown reporter or bad signature."""


@dataclass
class Constraints:
    max_cost_per_1k: float | None = None
    max_latency_p50_ms: float | None = None
    min_reliability: float | None = None
    weights: dict[str, float] | None = None  # partial override of published weights
    # Restrict scoring to one kind of task. Blended rankings can invert per
    # type — a scraping provider has ranked first overall and last on
    # structured pages on the same night — so this is the difference between
    # a useful answer and a misleading one.
    task_type: str | None = None


@dataclass
class Recommender:
    """Reads benchmark scores from db_path and field signal from
    outcomes_db_path (defaults to the same file). Splitting them lets a hosted
    deployment refresh benchmark data nightly while outcome reports persist on
    a volume."""

    db_path: str | Path
    categories_dir: str | Path = "categories"
    outcomes_db_path: str | Path | None = None
    _category_cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if self.outcomes_db_path is None:
            self.outcomes_db_path = self.db_path

    def _load_category(self, name: str):
        if name not in self._category_cache:
            # Resolve through the same allowlist every other surface uses.
            # Gating on `path.exists()` let a name like
            # "../categories/web-search" walk off the categories directory and
            # load a file by disk path (red-team 2026-08-31) — bounded impact,
            # but three surfaces disagreeing on what a valid category is was
            # the actual defect.
            known = known_category_names(self.categories_dir)
            if name not in known:
                raise RecommendError(
                    f"Unknown category {name!r}. Known categories: {', '.join(known)}"
                )
            self._category_cache[name] = load_category(
                Path(self.categories_dir) / f"{name}.yaml"
            )
        return self._category_cache[name]

    def known_providers(self, category_name: str) -> list[str]:
        """Every provider an outcome report in this category can be about:
        the ones the category declares, plus any in its latest batch (a batch
        run with `--providers` can hold others). These are the providers a
        `recommend` response has a row for, which is the only place a report
        is ever shown."""
        names = set(self._load_category(category_name).providers)
        with RunStore(self.db_path) as store:
            batch_id = store.latest_batch_id(category_name)
            if batch_id is not None:
                batch = next(b for b in store.batches() if b["batch_id"] == batch_id)
                names.update(json.loads(batch["providers"]))
        return sorted(names)

    def _resolve_weights(self, category, override: dict[str, float] | None) -> dict[str, float]:
        weights = weights_from_category(category.scoring)
        if override:
            unknown = set(override) - set(AXES)
            if unknown:
                raise RecommendError(f"Unknown weight axes: {sorted(unknown)}. Axes: {AXES}")
            if any(v < 0 for v in override.values()):
                raise RecommendError("Weights must be non-negative")
            weights = {**weights, **override}
            total = sum(weights.values())
            if total <= 0:
                raise RecommendError("At least one weight must be positive")
            weights = {k: v / total for k, v in weights.items()}
        return weights

    def recommend(self, category_name: str, constraints: Constraints | None = None) -> dict:
        constraints = constraints or Constraints()
        category = self._load_category(category_name)

        with RunStore(self.db_path) as store:
            batch_id = store.latest_batch_id(category_name)
            if batch_id is None:
                raise RecommendError(
                    f"No benchmark batches available yet for category {category_name!r}"
                )
            batch = next(b for b in store.batches() if b["batch_id"] == batch_id)
            weights = self._resolve_weights(category, constraints.weights)
            scales = reference_scales_from_category(category.scoring)
            available_task_types = store.task_types(batch_id)
            if constraints.task_type and constraints.task_type not in available_task_types:
                raise RecommendError(
                    f"Unknown task_type {constraints.task_type!r} for category"
                    f" {category_name!r}. Available: {', '.join(available_task_types)}"
                )
            scores = batch_scores(store, batch_id, weights, scales, constraints.task_type)
            # Every batch of this category still in the served window. One
            # batch cannot say whether a gap is real, and answering that is
            # what a caller needs before acting on a rank (open item 5).
            window = [
                b for b in store.batches() if b["category"] == category_name
            ][-STABILITY_WINDOW_BATCHES:]
            series = (
                _composite_series(store, window, weights, scales, constraints.task_type)
                if len(window) >= 2
                else {}
            )
        with RunStore(self.outcomes_db_path) as outcomes_store:
            signal = outcomes_store.field_signal(
                category_name, exclude_reporters=SMOKE_TEST_REPORTERS
            )

        results, excluded = [], []
        for s in scores:
            reasons = []
            if s.quality is None:
                reasons.append("no quality judgments yet")
            if (
                constraints.max_cost_per_1k is not None
                and s.cost_per_1k_calls_usd > constraints.max_cost_per_1k
            ):
                reasons.append(
                    f"cost {usd_per_1k(s.cost_per_1k_calls_usd)}/1k {s.cost_unit}s"
                    f" exceeds max {usd_per_1k(constraints.max_cost_per_1k)}/1k"
                )
            if (
                constraints.max_latency_p50_ms is not None
                and s.latency_p50_ms is not None
                and s.latency_p50_ms > constraints.max_latency_p50_ms
            ):
                reasons.append(
                    f"p50 latency {s.latency_p50_ms:.0f}ms exceeds"
                    f" max {constraints.max_latency_p50_ms:.0f}ms"
                )
            if (
                constraints.min_reliability is not None
                and s.reliability < constraints.min_reliability
            ):
                reasons.append(
                    f"reliability {s.reliability:.0%} below min {constraints.min_reliability:.0%}"
                )

            points = series.get(s.provider, [])
            stability = None
            if len(points) >= 2:
                values = [v for _, v in points]
                stability = {
                    "batches": len(points),
                    "nights": len({d for d, _ in points}),
                    "composite_range": {"min": min(values), "max": max(values)},
                }

            entry = {
                "provider": s.provider,
                "per_axis": {
                    "quality": s.quality,
                    "latency_p50_ms": s.latency_p50_ms,
                    "latency_p95_ms": s.latency_p95_ms,
                    "cost_per_1k_calls_usd": s.cost_per_1k_calls_usd,
                    # The field name says calls; this says what one unit
                    # really is. A sandbox bills per second, so its number is
                    # dollars per 1,000 sandbox-seconds, and a cap passed as
                    # max_cost_per_1k is compared in the same unit.
                    "cost_unit": s.cost_unit,
                    "reliability": s.reliability,
                },
                # normalized 0-1 inputs to the composite, on published scales
                "axis_scores": s.axis_scores,
                "judged_runs": s.judged_runs,
                # composite across the served window at THIS request's weights;
                # None until at least two batches exist
                "stability": stability,
                "field_signal": signal.get(s.provider),  # separate column, never blended
            }
            if reasons:
                excluded.append({**entry, "excluded_because": reasons})
            else:
                results.append({**entry, "score": s.composite, "rationale": s.rationale})

        for rank, r in enumerate(results, 1):
            r["rank"] = rank

        # A rank is only as real as its separation: two adjacent providers
        # count as separated only when the higher one's *worst* batch still
        # beats the lower one's *best* — the same verdict the report's
        # stability panel draws. An overlapping pair is an ordering the data
        # does not resolve, which is exactly what a caller about to switch
        # providers needs to know.
        for index, r in enumerate(results):
            if not r["stability"]:
                continue
            nxt = results[index + 1] if index + 1 < len(results) else None
            if nxt is None or not nxt["stability"]:
                r["stability"]["separated_from_next"] = None
            else:
                mine = [v for _, v in series[r["provider"]]]
                theirs = [v for _, v in series[nxt["provider"]]]
                separated = min(mine) > max(theirs)
                r["stability"]["separated_from_next"] = separated
                if not separated:
                    # The verdict also belongs in the prose a caller actually
                    # reads: a bare `rank` integer presents a coin flip as an
                    # order. It names the other provider, because the
                    # rationale gets quoted: an example client that wrote
                    # "A beat B on every night" in front of an unnamed "treat
                    # the pair as a tie" contradicted itself.
                    r["rationale"] += (
                        f"; not separated from {nxt['provider']}, the next rank,"
                        " across the served window — treat the pair as a tie"
                    )

        # A preview category is one whose ranking we would not publish yet.
        # Callers cannot infer that from the numbers — a four-task ranking and a
        # fifty-task one are the same shape — so it is stated, not implied.
        maturity_note = (
            f"NOTE: category {category_name!r} is a PREVIEW ranking, not a"
            " published one — do not treat the ordering as settled. "
            if category.maturity != "published"
            else ""
        )

        scoped = (
            f" Scores are restricted to {constraints.task_type!r} tasks, so every"
            " axis reflects only runs of that type; check judged_runs, which is"
            " correspondingly smaller."
            if constraints.task_type
            else " Scores are blended across all task types; a provider can rank"
            " differently within one type, so pass task_type when your workload"
            " is specific."
        )
        # Published errata acting on THIS batch are disclosed in the response:
        # a provider silently missing from a ranking reads as "not offered",
        # and an exclusion nobody can see is the manipulation this project
        # exists to resist. Rules and rationale: agent_trust/errata.py.
        errata = [
            {"provider": provider, "reason": reason}
            for (errata_batch, provider), reason in sorted(EXCLUDED_MEASUREMENTS.items())
            if errata_batch == batch_id
        ]

        return {
            "category": category_name,
            "maturity": category.maturity,
            "caveats": category.caveats,
            "results": results,
            "excluded": excluded,
            "errata": errata or None,
            "weights_used": weights,
            "reference_scales": scales,
            "task_type": constraints.task_type,
            "available_task_types": available_task_types,
            "last_verified": batch["started_at"],
            "batch_id": batch_id,
            "stability_window": {
                "batches": len(window),
                "nights": len({b["started_at"][:10] for b in window}),
                "from": window[0]["started_at"][:10],
                "to": window[-1]["started_at"][:10],
            }
            if len(window) >= 2
            else None,
            "methodology": (
                f"{maturity_note}"
                "Scores computed from persisted benchmark runs (latest batch"
                f" {batch_id}, {batch['task_count']} tasks per provider);"
                f" {_quality_clause(category)}."
                f"{scoped}"
                " All axes are absolute: latency and cost are scored against the"
                f" published reference scales (p50 vs {scales['latency_max_ms']:.0f}ms,"
                f" cost vs ${scales['cost_max_usd_per_1k']:.2f}/1k), never relative to"
                " the batch — so scores are comparable across batches and provider"
                " sets, and weights mean what they say. To express a pure single-axis"
                " preference, set the other three weights to 0. field_signal"
                " aggregates signed outcome reports from agents and is never blended"
                " into benchmark scores. Each result's stability is its composite"
                " recomputed for every batch in the served window at this request's"
                " weights; separated_from_next is true only when the provider's worst"
                " batch still beats the next rank's best — an overlapping pair is an"
                " ordering the data does not resolve, so do not switch providers on"
                " the strength of it."
                + (
                    " NOTE: this batch carries published errata — providers listed"
                    " under `errata` are excluded from aggregate scores because the"
                    " measurement conditions were invalid (an account-state failure"
                    " on the benchmark's side, not the provider's service); their"
                    " raw runs are preserved unchanged."
                    if errata
                    else ""
                )
            ),
        }


# ---------------------------------------------------------------------------
# Outcome reports (feedback loop stub — real signing mechanism)

_SIGNED_FIELDS = (
    "category",
    "provider",
    "task_type",
    "success",
    "latency_observed_ms",
    "notes",
    "reporter_id",
    # Replay defense. Both are inside the signature, so neither can be altered
    # to refresh a captured report: `nonce` makes a report single-use and
    # `signed_at` bounds how long one is accepted at all. Without these, one
    # valid signed report could be posted forever to inflate field_signal.
    "nonce",
    "signed_at",
)

# How far a report's `signed_at` may sit from server time. Generous enough for
# ordinary clock skew, short enough that a captured report is useless quickly.
FRESHNESS_WINDOW_S = 300


def canonical_payload(payload: dict[str, Any]) -> str:
    """Stable serialization of the signed fields (missing -> null).

    `latency_observed_ms` is written as a float whatever it arrived as. Both
    API surfaces parse the field as one, so the server always signed `640.0`;
    a client that passed the integer 640 signed `640` instead and was refused
    as an invalid signature — USAGE.md's own example among them. Coercing here
    covers every caller of the Python helpers. A client that builds the string
    itself still has to write the float, which is what examples/ shows.
    """
    fields = {k: payload.get(k) for k in _SIGNED_FIELDS}
    latency = fields["latency_observed_ms"]
    if isinstance(latency, int) and not isinstance(latency, bool):
        fields["latency_observed_ms"] = float(latency)
    return json.dumps(fields, sort_keys=True, separators=(",", ":"))


def sign_outcome(secret: str, payload: dict[str, Any]) -> str:
    """Client-side helper: HMAC-SHA256 over the canonical payload."""
    return hmac.new(
        secret.encode(), canonical_payload(payload).encode(), hashlib.sha256
    ).hexdigest()


def new_signed_outcome(secret: str, **fields: Any) -> dict[str, Any]:
    """Client-side helper: fill in a fresh nonce and timestamp, then sign.

    Reporters should use this rather than assembling a payload by hand — a
    reused nonce is rejected, so generating one is not optional.
    """
    payload = {
        **fields,
        "nonce": secrets.token_hex(16),
        "signed_at": datetime.now(timezone.utc).isoformat(),
    }
    payload["signature"] = sign_outcome(secret, payload)
    return payload


def _check_freshness(signed_at: Any) -> None:
    if not isinstance(signed_at, str):
        raise RecommendError("Field 'signed_at' must be an ISO-8601 timestamp string")
    try:
        stamped = datetime.fromisoformat(signed_at)
    except ValueError as e:
        raise RecommendError(f"Field 'signed_at' is not ISO-8601: {signed_at!r}") from e
    if stamped.tzinfo is None:
        raise RecommendError("Field 'signed_at' must carry a UTC offset")
    drift = abs((datetime.now(timezone.utc) - stamped).total_seconds())
    if drift > FRESHNESS_WINDOW_S:
        # An expired report is a rejection, not a request the caller can fix by
        # editing it — the timestamp is signed.
        raise OutcomeAuthError(
            f"Report is {drift:.0f}s from server time, outside the"
            f" {FRESHNESS_WINDOW_S}s freshness window — sign a fresh report"
        )


def verify_and_record_outcome(
    db_path: str | Path,
    payload: dict[str, Any],
    known_categories: Iterable[str] | None = None,
    providers_in: Callable[[str], Iterable[str]] | None = None,
) -> dict:
    """Verify a signed report and store it.

    `known_categories` and `providers_in` (category name -> its providers) are
    what the service serves; both API surfaces pass them. A report naming
    anything else is refused before it is stored."""
    for req in ("category", "provider", "reporter_id", "signature", "nonce", "signed_at"):
        if not payload.get(req):
            raise RecommendError(f"Missing required field {req!r}")
    if known_categories is not None:
        # A junk category still verifies — the signature only proves who sent
        # it. Unchecked, it sits invisibly in the volume db and surfaces
        # retroactively the day a category by that name ships.
        known = sorted(known_categories)
        if payload["category"] not in known:
            raise RecommendError(
                f"Unknown category {payload['category']!r}."
                f" Known categories: {', '.join(known)}"
            )
    if providers_in is not None:
        # The same hole one level down: a report about a provider the
        # category has never measured was stored and shown nowhere, to
        # surface the day a provider by that name is added.
        measured = sorted(providers_in(payload["category"]))
        if payload["provider"] not in measured:
            raise RecommendError(
                f"Unknown provider {payload['provider']!r} for category"
                f" {payload['category']!r}. Providers: {', '.join(measured)}"
            )
    if not isinstance(payload.get("success"), bool):
        raise RecommendError("Field 'success' must be a boolean")
    _check_freshness(payload["signed_at"])

    with RunStore(db_path) as store:
        secret = store.reporter_secret(payload["reporter_id"])
        if secret is None:
            raise OutcomeAuthError(f"Unknown reporter {payload['reporter_id']!r}")
        expected = sign_outcome(secret, payload)
        if not hmac.compare_digest(expected, payload["signature"]):
            raise OutcomeAuthError("Invalid signature")

        try:
            outcome_id = store.record_outcome(
                category=payload["category"],
                provider=payload["provider"],
                success=payload["success"],
                reporter_id=payload["reporter_id"],
                signature=payload["signature"],
                task_type=payload.get("task_type"),
                latency_observed_ms=payload.get("latency_observed_ms"),
                notes=payload.get("notes"),
                nonce=payload["nonce"],
                signed_at=payload["signed_at"],
            )
        except sqlite3.IntegrityError as e:
            # The unique index did the rejecting, which is what makes this hold
            # under concurrent posts of the same captured report.
            raise OutcomeAuthError(
                f"Nonce {payload['nonce']!r} was already used by this reporter"
                " — replayed reports are rejected"
            ) from e
        signal = store.field_signal(payload["category"]).get(payload["provider"])

    return {"outcome_id": outcome_id, "recorded": True, "field_signal": signal}
