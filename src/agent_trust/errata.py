"""Published measurement errata.

An entry names one (batch_id, provider) pair whose aggregate scores are
excluded because the *measurement conditions* were invalid — an account-state
failure on our side (a trial tier's burst bucket, a balance clamp, a dying
key), not the provider's service. The decision and the investigation behind
the first cohort live in PROJECT.md item 12.

The rules that keep this honest:

- **An entry never deletes or edits data.** Runs, judgments, payloads and
  archives stay exactly as recorded; the About page's "published history is
  never rewritten" holds. `batch_scores` skips the pair, so every aggregate
  consumer — the ranking, the stability window, the report's history panel —
  shows an honest gap instead of an artifact.
- **Evidence is not filtered.** The pair's valid per-run data (stored runs,
  judgments, the embedded report payload) remains available; only aggregates
  derived through `batch_scores` are affected.
- **Every entry carries a one-line reason** and must be logged in PROJECT.md
  when added — an exclusion nobody can audit is exactly the manipulation
  this project exists to resist.
- **Never use an entry to hide honest signal.** A paid-tier provider
  throttling a representative load is real unreliability and stays in; these
  exclusions exist for failures no caller of the provider would experience.
"""

from __future__ import annotations

# (batch_id, provider) -> one-line reason. Batch ids are globally unique, so
# no category key is needed; the affected category and dates are in comments.
EXCLUDED_MEASUREMENTS: dict[tuple[str, str], str] = {
    # web-search, 2026-08-07..12: serper's free-trial burst bucket met the
    # 50-task suite — consecutive-tail 429s that ended the day the account
    # moved to the paid tier (PROJECT.md item 12).
    ("2a80efea6745", "serper"): "trial-tier burst 429s — account artifact",
    ("123ec717c38e", "serper"): "trial-tier burst 429s — account artifact",
    ("e28e9838c0c5", "serper"): "trial-tier burst 429s — account artifact",
    ("0d7d374e897a", "serper"): "trial-tier burst 429s — account artifact",
    ("e4a2c73de028", "serper"): "trial-tier burst 429s — account artifact",
    ("10ceadfa8190", "serper"): "trial-tier burst 429s — account artifact",
    # web-search, 2026-08-12: perplexity's undocumented low-balance clamp
    # (1 req/min) and, on the evening re-run, Tier-1 per-second slicing
    # against the pre-cap burst (PROJECT.md item 12; the per-provider
    # concurrency cap landed the same evening).
    ("10ceadfa8190", "perplexity"): "low-balance clamp, 1 req/min — account artifact",
    ("69062e3dbf45", "perplexity"): "tier per-second slicing vs pre-cap burst — account artifact",
    # web-search, 2026-08-21..24: tavily's free-tier monthly credit cap
    # (1,000) ran out mid-batch on 08-21 — consecutive-tail HTTP 432s from
    # call 33, then three 0/50 nights; the account moved to the Project plan
    # 2026-08-24 (PROJECT.md item 12, 2026-08-24 update).
    ("d71c737e53a3", "tavily"): "monthly credit cap exhausted, 432s — account artifact",
    ("4fdd6c06374c", "tavily"): "monthly credit cap exhausted, 432s — account artifact",
    ("12d7d05c4332", "tavily"): "monthly credit cap exhausted, 432s — account artifact",
    ("b83014062587", "tavily"): "monthly credit cap exhausted, 432s — account artifact",
    # scraping, 2026-08-22..24: jina's account ran out of credits mid-batch
    # on 08-22 — 402 Payment Required on 11 of 16, then two full 0/16 days
    # (incl. the 08-24 manual re-run) until the top-up on 08-24. The single
    # 08-21 error was an honest 503 and is NOT excluded (PROJECT.md item 12,
    # 2026-08-24 update).
    ("2bc391d973b9", "jina"): "credits exhausted, 402s — account artifact",
    ("6ef7aae21ad1", "jina"): "credits exhausted, 402s — account artifact",
    ("2116ea5cff3a", "jina"): "credits exhausted, 402s — account artifact",
    ("c57097cef3c9", "jina"): "credits exhausted, 402s — account artifact",
}
