"""Measure the night-to-night noise floor of a category's suite.

The measurement PROJECT item 3 gates suite expansion on: score every batch
of the requested suite size with the real pipeline (`batch_scores`, the
category's published weights, the current reference scales), then report
per-provider composite ranges, adjacent-rank separability, and per-task-type
quality ranges. Recurs with every suite expansion — re-run after each batch
of tasks lands and compare (`docs/noise-floor-2026-08.md` is the first).

Usage:
    python scripts/noise-floor.py --db data/runs.db            # served db
    python scripts/noise-floor.py --tasks 25 --vantage github-actions

Batches are selected by task count and a substring match on the batch notes
(the nightly stamps `vantage=<host>` there), so off-runner batches and the
previous suite era are excluded rather than silently blended in.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from agent_trust.harness.category import load_category
from agent_trust.harness.store import RunStore
from agent_trust.scoring.scores import (
    batch_scores,
    reference_scales_from_category,
    weights_from_category,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default="data/runs.db")
    ap.add_argument("--category", default="categories/web-search.yaml")
    ap.add_argument("--tasks", type=int, default=25, help="suite size to select")
    ap.add_argument(
        "--vantage",
        default="github-actions",
        help="substring the batch notes must contain ('' to accept every batch)",
    )
    args = ap.parse_args()

    cat = load_category(Path(args.category))
    weights = weights_from_category(cat.scoring)
    scales = reference_scales_from_category(cat.scoring)
    print(f"category={cat.name}  weights={weights}  scales={scales}\n")

    with RunStore(args.db) as store:
        rows = [b for b in store.batches() if b["category"] == cat.name]
        selected = []
        for b in rows:
            runs = store.runs_for_batch(b["batch_id"])
            n_tasks = len({r["task_id"] for r in runs})
            picked = n_tasks == args.tasks and args.vantage in (b["notes"] or "")
            mark = "*" if picked else " "
            print(
                f"{mark} {b['batch_id']}  tasks={n_tasks:>2}  runs={len(runs):>3}  "
                f"notes={b['notes']!r}"
            )
            if picked:
                selected.append(b["batch_id"])
        print(f"\nselected {len(selected)} batches (tasks={args.tasks}, "
              f"vantage~{args.vantage!r})\n")
        if len(selected) < 2:
            print("Need at least two batches to measure a range.")
            return

        composites: dict[str, dict[str, float]] = defaultdict(dict)
        by_type: dict[str, dict[str, dict[str, float]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        for bid in selected:
            for s in batch_scores(store, bid, weights, scales):
                d = s if isinstance(s, dict) else s.__dict__
                # a provider can be present but unjudged (composite None) —
                # e.g. scrapingbee's hybrid-judge misses; record nothing so it
                # renders as a gap, the same way an erratum does, instead of
                # crashing the formatter (first hit: scraping, 2026-08-24)
                if d["composite"] is not None:
                    composites[d["provider"]][bid] = d["composite"]
            for t in store.task_types(bid):
                for s in batch_scores(store, bid, weights, scales, task_type=t):
                    d = s if isinstance(s, dict) else s.__dict__
                    if d.get("quality") is not None:
                        by_type[t][d["provider"]][bid] = d["quality"]

        latest = selected[-1]
        ranked = sorted(
            composites.items(), key=lambda kv: kv[1].get(latest, 0), reverse=True
        )

        print("=== composite per selected batch (published weights, current scales) ===")
        print("provider    " + "  ".join(b[:6] for b in selected))
        for p, per in ranked:
            vals = [per[b] for b in selected if b in per]
            print(
                f"{p:<10}  "
                + "  ".join(f"{per.get(b, float('nan')):.4f}" for b in selected)
                + f"   range={max(vals) - min(vals):.4f}"
            )

        print("\n=== separability (interval overlap across selected batches) ===")
        for (p1, v1), (p2, v2) in zip(ranked, ranked[1:]):
            a, b = list(v1.values()), list(v2.values())
            gap = v1[latest] - v2[latest]
            verdict = (
                "OVERLAP - not separable" if min(a) <= max(b) else "separated"
            )
            print(f"{p1:<10} vs {p2:<10}  latest gap={gap:+.4f}  {verdict}")

        print("\n=== quality by task type (mean judge score per batch) ===")
        for t in sorted(by_type):
            print(f"\n-- {t} --")
            provs = sorted(
                by_type[t].items(), key=lambda kv: kv[1].get(latest, 0), reverse=True
            )
            for p, per in provs:
                vals = list(per.values())
                print(
                    f"{p:<10}  "
                    + "  ".join(f"{per.get(b, float('nan')):.3f}" for b in selected)
                    + f"   range={max(vals) - min(vals):.3f}"
                )
            winners = []
            for bid in selected:
                night = {p: per[bid] for p, per in by_type[t].items() if bid in per}
                if night:
                    winners.append(max(night, key=night.get))
            print(f"winner per batch: {winners}")


if __name__ == "__main__":
    main()
