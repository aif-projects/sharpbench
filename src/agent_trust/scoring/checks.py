"""Deterministic quality checks — the non-LLM half of the quality methods (§4.4).

Search quality is irreducibly subjective, so an LLM judge is the right
instrument for it. Extraction is not: "did the thing that is on the page come
back" is a substring test, and a substring test is free, instant, and identical
on every re-run. OCR makes this sharper still — it has ground truth, and a
judged opinion about a transcription nobody diffed is a weaker claim than the
diff.

What this module does *not* do is decide when to use it. A category declares
`scoring.quality.method`; `judge.py` dispatches on it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from agent_trust.harness.category import ResultSchema
from agent_trust.harness.models import Rubric

_WHITESPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Casefold and collapse whitespace runs to single spaces.

    Extracted text carries the source's line wrapping, so an assertion written
    as one phrase would otherwise fail against the same phrase split across a
    newline — a difference in the *page's* formatting, not in extraction
    quality. Both sides go through this, so the comparison is on words.
    """
    return _WHITESPACE.sub(" ", text).strip().casefold()


def extracted_text(
    results: list[dict[str, Any]], schema: ResultSchema | None = None
) -> str:
    """Everything a check may assert against, from the category's own schema.

    The body field if the category marked one (a scrape, an extraction); every
    string field otherwise, so a search category can still assert against titles
    and snippets. No duck-typing on `content` — that was the Phase 1 cost the
    result schema exists to remove (§4.1).
    """
    if not results:
        return ""

    body_field = schema.body_field if schema else None
    if body_field:
        return "\n\n".join(str(item.get(body_field) or "") for item in results)

    names = (
        [f.name for f in schema.fields] if schema and schema.fields else list(results[0])
    )
    return "\n".join(
        str(item.get(name) or "") for item in results for name in names
    )


@dataclass(frozen=True)
class CheckOutcome:
    score: float  # passed / asserted, 0-1
    reasoning: str
    asserted: int
    passed: int


def run_checks(
    rubric: Rubric,
    results: list[dict[str, Any]],
    schema: ResultSchema | None = None,
) -> CheckOutcome | None:
    """Score a task's deterministic assertions, or None if it declares none.

    None is not zero, and the distinction matters: a task with no assertions has
    produced *no deterministic signal*, so a hybrid category must fall back to
    the LLM score rather than blend in a 0.0 that would silently halve the
    task's quality. `rubric-checks` categories are validated at load time to
    have assertions everywhere, so None there means the task suite changed under
    an already-judged batch — the caller raises.
    """
    if not rubric.checks:
        return None

    asserted = len(rubric.checks)
    haystack = normalize(extracted_text(results, schema))

    if not haystack:
        # Nothing was extracted, so nothing forbidden is present either — and
        # `must_not_contain` would pass vacuously, handing a total failure
        # partial credit on quality. An empty extraction fails everything.
        return CheckOutcome(
            score=0.0,
            # Category-neutral on purpose: this message renders on scraping
            # (empty `content`) and code-execution (empty `stdout`) alike, and
            # "no extractable text" read as scraping jargon on a sandbox task.
            reasoning=(
                f"0/{asserted} deterministic checks passed:"
                " the run returned no checkable output."
            ),
            asserted=asserted,
            passed=0,
        )

    absent = [s for s in rubric.must_contain if normalize(s) not in haystack]
    forbidden = [s for s in rubric.must_not_contain if normalize(s) in haystack]
    passed = asserted - len(absent) - len(forbidden)

    detail = ""
    if absent:
        detail += f" Absent: {_quoted(absent)}."
    if forbidden:
        detail += f" Present but excluded: {_quoted(forbidden)}."

    return CheckOutcome(
        score=passed / asserted,
        reasoning=f"{passed}/{asserted} deterministic checks passed.{detail}",
        asserted=asserted,
        passed=passed,
    )


def _quoted(items: list[str]) -> str:
    return ", ".join(f"{s!r}" for s in items)
