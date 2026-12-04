#!/usr/bin/env python3
"""Build a human-reviewable sample of LLM judgments — open item 9's tooling.

The SPEC requires a human spot-check of the judge before publishing, and the
check recurs with every prompt version bump. This script collapses its cost:
point it at one or more *archive* databases (the served db has no payloads)
and it emits a single self-contained HTML pack — a stratified sample of
judgments, each shown with the task's rubric, the provider's actual results,
and the judge's score and reasoning, plus an annotation line per item so the
reviewer's pass is reading and marking, not db spelunking.

Stratification, per category and task type: the lowest-, median-, and
highest-scored judgment (hard cases, typical cases, and easy agreement all
represented), then a top-up so every provider appears at least once. The
sample is deterministic for a given database, so two reviewers see the same
pack.

    python scripts/judge-spot-check.py archive/<batch>.db [more.db ...] \
        [-o reports/judge-spot-check.html]

Categories are resolved by batch name via categories/<name>.yaml, so run it
from the repo root. Categories judged by rubric-checks are skipped — there is
no model opinion to check.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agent_trust.harness.category import load_category  # noqa: E402
from agent_trust.harness.store import RunStore  # noqa: E402


def sample_batch(db_path: Path) -> list[dict]:
    """Stratified judgment sample for every batch in one archive db."""
    samples = []
    with RunStore(db_path) as store:
        for batch in store.batches():
            category = load_category(Path("categories") / f"{batch['category']}.yaml")
            if category.quality.method == "rubric-checks":
                continue  # deterministic — no model opinion to check
            tasks = {t.id: t for t in category.tasks}
            payloads = {
                r["run_id"]: json.loads(r["results"]) if r["results"] else []
                for r in store.runs_for_batch(batch["batch_id"])
            }
            judgments = store.judgments_for_batch(batch["batch_id"])
            if not judgments:
                continue

            by_type: dict[str, list[dict]] = {}
            for j in judgments:
                by_type.setdefault(j["task_type"], []).append(j)

            picked: dict[str, dict] = {}
            for rows in by_type.values():
                rows = sorted(rows, key=lambda j: (j["score"], j["judgment_id"]))
                for j in (rows[0], rows[len(rows) // 2], rows[-1]):
                    picked[j["judgment_id"]] = j
            # every provider appears at least once, topped up by lowest score
            # (low scores are where disagreement is most informative)
            seen = {j["provider"] for j in picked.values()}
            for j in sorted(judgments, key=lambda j: (j["score"], j["judgment_id"])):
                if j["provider"] not in seen:
                    picked[j["judgment_id"]] = j
                    seen.add(j["provider"])

            for j in picked.values():
                samples.append(
                    {
                        "category": batch["category"],
                        "batch_id": batch["batch_id"],
                        "batch_date": batch["started_at"][:10],
                        "task": tasks.get(j["task_id"]),
                        "task_id": j["task_id"],
                        "judgment": j,
                        "results": payloads.get(j["run_id"], []),
                        "body_field": category.result_schema.body_field,
                    }
                )
    return samples


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n[… {len(text) - limit:,} chars omitted …]\n{text[-half:]}"


def render_results(results: list[dict], body_field: str | None) -> str:
    """Compact, honest rendering of what the judge actually saw."""
    if not results:
        return "<p class='empty'>(provider returned zero results)</p>"
    blocks = []
    for index, item in enumerate(results[:5], 1):
        if body_field:
            head = " · ".join(
                f"{k}: {html.escape(str(v))}"
                for k, v in item.items()
                if k != body_field and v not in (None, "")
            )
            body = html.escape(_clip(str(item.get(body_field) or ""), 900))
            blocks.append(f"<div class='res'><small>{head}</small><pre>{body}</pre></div>")
        else:
            line = " — ".join(
                html.escape(str(item.get(k) or "")) for k in ("title", "url")
            )
            snippet = html.escape(_clip(str(item.get("snippet") or ""), 350))
            blocks.append(
                f"<div class='res'><b>{index}.</b> {line}<br><small>{snippet}</small></div>"
            )
    if len(results) > 5:
        blocks.append(f"<p class='empty'>(… {len(results) - 5} more results not shown)</p>")
    return "\n".join(blocks)


def render(samples: list[dict], out: Path) -> None:
    samples = sorted(
        samples, key=lambda s: (s["category"], s["judgment"]["task_type"], s["judgment"]["score"])
    )
    cards = []
    for n, s in enumerate(samples, 1):
        j, task = s["judgment"], s["task"]
        rubric = ""
        if task:
            criteria = "".join(f"<li>{html.escape(c)}</li>" for c in task.rubric.criteria)
            expected = (
                f"<p><b>Expected:</b> {html.escape(task.rubric.expected_answer)}</p>"
                if task.rubric.expected_answer
                else ""
            )
            inputs = " · ".join(
                f"{k}: <b>{html.escape(str(v))}</b>" for k, v in task.input.items()
            )
            rubric = f"<p>{inputs}</p><ul>{criteria}</ul>{expected}"
        cards.append(f"""
<section class="card">
  <header><b>#{n}</b> · {s['category']} · {html.escape(s['task_id'])}
    ({html.escape(j['task_type'])}) · provider <b>{html.escape(j['provider'])}</b>
    · score <b class="score">{j['score']:.2f}</b>
    <small>{html.escape(j['judge_model'])} / {html.escape(j['prompt_version'])}
    · batch {s['batch_id']} ({s['batch_date']})</small></header>
  <div class="rubric">{rubric}</div>
  <details><summary>What the provider returned</summary>
    {render_results(s['results'], s['body_field'])}</details>
  <blockquote><b>Judge:</b> {html.escape(j['reasoning'])}</blockquote>
  <p class="verdict">Your verdict: ☐ agree &nbsp; ☐ score too high &nbsp;
    ☐ score too low &nbsp; — notes: ______________________________________</p>
</section>""")

    n_cat = {}
    for s in samples:
        n_cat[s["category"]] = n_cat.get(s["category"], 0) + 1
    summary = " · ".join(f"{c}: {n}" for c, n in sorted(n_cat.items()))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"""<!doctype html><meta charset="utf-8">
<title>Judge spot-check — {len(samples)} judgments</title>
<style>
 body {{ font: 15px/1.5 system-ui, sans-serif; max-width: 860px; margin: 2rem auto;
        padding: 0 1rem; color: #111; }}
 .card {{ border: 1px solid #ccc; border-radius: 8px; padding: 14px 16px; margin: 14px 0;
         break-inside: avoid; }}
 header {{ margin-bottom: 8px; }} header small {{ color: #777; display: block; }}
 .score {{ font-size: 1.1em; }}
 .rubric ul {{ margin: 4px 0; }} .rubric p {{ margin: 4px 0; }}
 .res {{ border-left: 3px solid #ddd; padding-left: 10px; margin: 8px 0; }}
 .res pre {{ white-space: pre-wrap; font-size: 12.5px; background: #f6f6f4; padding: 8px;
            border-radius: 6px; }}
 blockquote {{ margin: 10px 0; padding: 8px 12px; background: #f0f4fa; border-radius: 6px; }}
 .verdict {{ color: #444; border-top: 1px dashed #ccc; padding-top: 8px; }}
 .empty {{ color: #888; }}
 details summary {{ cursor: pointer; color: #2a5db0; }}
</style>
<h1>Judge spot-check — {len(samples)} judgments</h1>
<p>Open item 9: the human pass over the LLM judge. Each card shows the task's
rubric, what the provider actually returned, and the judge's score and
reasoning — stratified per task type (lowest / median / highest score) with
every provider represented. Mark a verdict on each card; disagreements are the
finding. Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC
· {summary}.</p>
{''.join(cards)}""")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("archives", nargs="+", help="archive .db files (with payloads)")
    parser.add_argument("-o", "--output", default="reports/judge-spot-check.html")
    args = parser.parse_args()

    samples = []
    for db in args.archives:
        samples.extend(sample_batch(Path(db)))
    if not samples:
        print("error: no LLM judgments found in the given archives", file=sys.stderr)
        return 1
    out = Path(args.output)
    render(samples, out)
    print(f"Wrote {out} — {len(samples)} judgments for review.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
