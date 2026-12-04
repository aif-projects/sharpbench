#!/usr/bin/env python3
"""Second-judge agreement measurement — open item 9's cross-model check.

The LLM judge is the most attackable surface in any announcement ("does a
Claude judge favor Claude-shaped answers?"). The human spot-check answers
whether the judge reads tasks correctly; this script answers whether the
*scores* are an artifact of one model: it double-scores a stratified task
subsample from an archive db under a second judge model and reports the
agreement rate, with every score pair persisted so the quoted numbers are
reproducible.

    python scripts/judge-agreement.py archive/<batch>.db --batch <id> \
        [--category categories/web-search.yaml] [--second-model claude-sonnet-5] \
        [--tasks 20] [-o docs/judge-agreement-<date>.json]

The input db is never written: work happens on a scratch copy, where the
non-subsample runs are deleted so `judge_batch` (with its retry and
degenerate-response gate) judges exactly the subsample under the second
model. Pairing reads the *latest* primary-model judgment per run — the same
row scoring uses — against the second model's row. Requires ANTHROPIC_API_KEY
(loaded from .env like the CLI).
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dotenv import find_dotenv, load_dotenv  # noqa: E402

from agent_trust.harness.category import load_category  # noqa: E402
from agent_trust.harness.store import RunStore  # noqa: E402
from agent_trust.scoring.judge import AnthropicJudge, judge_batch  # noqa: E402


def pick_tasks(task_ids_by_type: dict[str, list[str]], target: int) -> set[str]:
    """Deterministic stratified subsample: drop the lexicographically last
    task from the currently largest type (alphabetical tie-break) until the
    target count is reached — every type keeps proportional representation."""
    chosen = {t: sorted(ids) for t, ids in task_ids_by_type.items()}
    while sum(len(v) for v in chosen.values()) > target:
        largest = max(sorted(chosen), key=lambda t: len(chosen[t]))
        chosen[largest].pop()
    return {tid for ids in chosen.values() for tid in ids}


def _rank(values: list[float]) -> list[float]:
    """Average-tie ranks, for a dependency-free Spearman."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("archive", help="archive .db (with payloads)")
    parser.add_argument("--batch", required=True)
    parser.add_argument("--category", default="categories/web-search.yaml")
    parser.add_argument("--second-model", default="claude-sonnet-5")
    parser.add_argument("--tasks", type=int, default=20, help="subsample size")
    parser.add_argument("-o", "--output", default=None, help="JSON output path")
    args = parser.parse_args()

    load_dotenv(find_dotenv(usecwd=True))
    category = load_category(Path(args.category))
    if category.quality.method == "rubric-checks":
        print("error: category is judged deterministically — nothing to cross-check",
              file=sys.stderr)
        return 1
    primary_model = category.quality.judge_model
    version = category.quality.judge_prompt_version
    if args.second_model == primary_model:
        print(f"error: second model equals the primary judge ({primary_model})",
              file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "work.db"
        shutil.copyfile(args.archive, work)
        with RunStore(work) as store:
            runs = store.runs_for_batch(args.batch)
            if not runs:
                print(f"error: no runs for batch {args.batch} in {args.archive}",
                      file=sys.stderr)
                return 1
            by_type: dict[str, list[str]] = {}
            for r in runs:
                if r["task_id"] not in by_type.get(r["task_type"], []):
                    by_type.setdefault(r["task_type"], []).append(r["task_id"])
            subsample = pick_tasks(by_type, args.tasks)
            dropped = [r["run_id"] for r in runs if r["task_id"] not in subsample]
            # scratch copy only: restrict the batch to the subsample so
            # judge_batch's pending set is exactly the runs to double-score
            store._conn.executemany(
                "DELETE FROM judgments WHERE run_id = ?", [(i,) for i in dropped])
            store._conn.executemany(
                "DELETE FROM runs WHERE run_id = ?", [(i,) for i in dropped])
            store._conn.commit()

            judge = AnthropicJudge(
                model=args.second_model,
                prompt_version=version,
                category=category.name,
                result_schema=category.result_schema,
                server_fallback=False,  # sonnet rejects the fallback beta
            )
            tasks_by_id = {t.id: t for t in category.tasks}
            print(f"Double-scoring {len(subsample)} tasks of batch {args.batch}"
                  f" under {args.second_model} ({version})...")
            recorded, failures = judge_batch(
                store, args.batch, tasks_by_id, judge,
                on_progress=lambda r, j: print(
                    f"  {r['provider']:<12} {r['task_id']:<10} {j.score:.2f}", flush=True),
                on_failure=lambda r, m: print(
                    f"  {r['provider']:<12} {r['task_id']:<10} FAILED: {m}", flush=True),
            )
            print(f"{recorded} judged, {len(failures)} unjudgeable under the gate.")

            # pair latest primary judgment per run (what scoring uses)
            # against the second model's row
            pairs = []
            for row in store._conn.execute(
                "SELECT r.run_id, r.provider, r.task_id, r.task_type FROM runs r"
                " WHERE r.batch_id = ? AND r.status = 'ok' ORDER BY r.provider, r.task_id",
                (args.batch,),
            ).fetchall():
                def latest(model_filter: str, exclude: bool = False):
                    op = "!=" if exclude else "="
                    return store._conn.execute(
                        f"SELECT judge_model, prompt_version, score, reasoning"
                        f" FROM judgments WHERE run_id = ? AND judge_model {op} ?"
                        " ORDER BY created_at DESC, judgment_id DESC LIMIT 1",
                        (row["run_id"], model_filter),
                    ).fetchone()
                primary = latest(args.second_model, exclude=True)
                second = latest(args.second_model)
                if primary is None or second is None:
                    continue
                pairs.append({
                    "run_id": row["run_id"], "provider": row["provider"],
                    "task_id": row["task_id"], "task_type": row["task_type"],
                    "primary": dict(primary), "second": dict(second),
                })

    if len(pairs) < 2:
        print("error: fewer than two score pairs — nothing to correlate", file=sys.stderr)
        return 1

    p = [x["primary"]["score"] for x in pairs]
    s = [x["second"]["score"] for x in pairs]
    deltas = [abs(a - b) for a, b in zip(p, s)]
    providers = sorted({x["provider"] for x in pairs})
    means = {
        prov: {
            "primary": statistics.mean(x["primary"]["score"] for x in pairs
                                       if x["provider"] == prov),
            "second": statistics.mean(x["second"]["score"] for x in pairs
                                      if x["provider"] == prov),
        }
        for prov in providers
    }
    order_primary = sorted(providers, key=lambda v: -means[v]["primary"])
    order_second = sorted(providers, key=lambda v: -means[v]["second"])
    summary = {
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "batch": args.batch,
        "category": category.name,
        "primary_model": primary_model,
        "second_model": args.second_model,
        "prompt_version": version,
        "tasks": len({x["task_id"] for x in pairs}),
        "pairs": len(pairs),
        "unjudgeable_under_second": len(failures),
        "mean_abs_delta": round(statistics.mean(deltas), 4),
        "median_abs_delta": round(statistics.median(deltas), 4),
        "max_abs_delta": round(max(deltas), 4),
        "within_0.05": round(sum(d <= 0.05 for d in deltas) / len(deltas), 4),
        "within_0.10": round(sum(d <= 0.10 for d in deltas) / len(deltas), 4),
        "within_0.20": round(sum(d <= 0.20 for d in deltas) / len(deltas), 4),
        "pearson_r": round(statistics.correlation(p, s), 4) if len(set(p)) > 1
        and len(set(s)) > 1 else None,
        "spearman_r": round(statistics.correlation(_rank(p), _rank(s)), 4)
        if len(set(p)) > 1 and len(set(s)) > 1 else None,
        "provider_mean_quality": {v: {k: round(x, 4) for k, x in m.items()}
                                  for v, m in means.items()},
        "provider_order_primary": order_primary,
        "provider_order_second": order_second,
        "provider_order_identical": order_primary == order_second,
    }

    print(json.dumps(summary, indent=2))
    worst = sorted(pairs, key=lambda x: -abs(x["primary"]["score"] - x["second"]["score"]))
    print("\nLargest disagreements:")
    for x in worst[:5]:
        print(f"  {x['provider']:<12} {x['task_id']:<10} ({x['task_type']})"
              f" {x['primary']['score']:.2f} vs {x['second']['score']:.2f}")

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"summary": summary, "pairs": pairs}, indent=2))
        print(f"\nWrote {out} — summary plus every score pair.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
