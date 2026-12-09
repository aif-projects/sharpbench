"""CLI entry point.

    agent-trust run --category categories/web-search.yaml [--providers a,b,c]
    agent-trust report [--batch BATCH_ID]
    agent-trust judge --batch BATCH_ID [--category ...]
    agent-trust scores --batch BATCH_ID [--category ...]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import sys
from pathlib import Path

from agent_trust import __version__
from agent_trust.harness.category import load_category
from agent_trust.harness.runner import run_batch
from agent_trust.harness.store import RunStore
from agent_trust.providers import MissingAPIKeyError, build_adapter

DEFAULT_DB = "data/runs.db"


def _cmd_run(args: argparse.Namespace) -> int:
    category = load_category(args.category)
    provider_names = args.providers.split(",") if args.providers else category.providers

    adapters = []
    missing = []
    for name in provider_names:
        try:
            adapters.append(build_adapter(name.strip()))
        except MissingAPIKeyError as e:
            missing.append(str(e))
    if missing and args.skip_missing and adapters:
        for msg in missing:
            print(f"warning: skipping — {msg}", file=sys.stderr)
    elif missing:
        for msg in missing:
            print(f"error: {msg}", file=sys.stderr)
        print(
            "\nhint: for a no-key smoke run, use"
            " --providers mock-fast,mock-slow,mock-flaky",
            file=sys.stderr,
        )
        return 1

    print(
        f"Running category {category.name!r}: {len(adapters)} providers x"
        f" {len(category.tasks)} tasks -> {args.db}"
    )
    with RunStore(args.db) as store:
        result = asyncio.run(
            run_batch(
                category,
                adapters,
                store,
                timeout_s=args.timeout,
                notes=args.notes,
            )
        )
        _print_summary(store, result.batch_id)
    print(f"\nbatch_id: {result.batch_id}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    if not Path(args.db).exists():
        print(f"error: no run database at {args.db}", file=sys.stderr)
        return 1
    with RunStore(args.db) as store:
        batches = store.batches()
        if not batches:
            print("No batches recorded.")
            return 0
        if args.batch:
            batches = [b for b in batches if b["batch_id"] == args.batch]
            if not batches:
                print(f"error: no batch {args.batch!r}", file=sys.stderr)
                return 1
        for batch in batches:
            providers = ", ".join(json.loads(batch["providers"]))
            print(
                f"\nbatch {batch['batch_id']}  category={batch['category']}"
                f"  started={batch['started_at']}  tasks={batch['task_count']}"
                f"  providers=[{providers}]"
            )
            _print_summary(store, batch["batch_id"])
    return 0


def _print_summary(store: RunStore, batch_id: str) -> None:
    header = (
        f"  {'provider':<12} {'runs':>4} {'ok':>3} {'err':>3} {'t/o':>3}"
        f" {'p50 ms':>8} {'p95 ms':>8} {'cost $':>8}"
    )
    print(header)
    for row in store.batch_summary(batch_id):
        p50 = f"{row['latency_p50_ms']:.0f}" if row["latency_p50_ms"] is not None else "-"
        p95 = f"{row['latency_p95_ms']:.0f}" if row["latency_p95_ms"] is not None else "-"
        print(
            f"  {row['provider']:<12} {row['runs']:>4} {row['ok']:>3} {row['error']:>3}"
            f" {row['timeout']:>3} {p50:>8} {p95:>8} {row['cost_usd']:>8.4f}"
        )


def _resolve_batch(store: RunStore, batch_arg: str, category: str | None = None) -> str:
    """Support --batch latest so cron jobs don't need to parse batch ids.

    Scoped to the category when one is known: with several categories in one
    database, `judge --batch latest --category scraping` must not pick up a
    web-search batch that happened to run afterwards. An *explicit* id gets the
    same check — scoring a batch against another category's weights and scales
    produces confident nonsense rather than an error, so the mismatch has to be
    caught here.
    """
    if batch_arg != "latest":
        batch = next((b for b in store.batches() if b["batch_id"] == batch_arg), None)
        if batch is None:
            raise SystemExit(f"error: no batch {batch_arg!r} in the database")
        if category and batch["category"] != category:
            raise SystemExit(
                f"error: batch {batch_arg} belongs to category"
                f" {batch['category']!r}, not {category!r} — pass the matching"
                " --category"
            )
        return batch_arg
    latest = store.latest_batch_id(category)
    if latest is None:
        scope = f" for category {category!r}" if category else ""
        raise SystemExit(f"error: no batches in the database yet{scope}")
    return latest


def _cmd_judge(args: argparse.Namespace) -> int:
    from agent_trust.scoring.judge import JudgeUnavailable

    category = load_category(args.category)
    try:
        return _judge(args, category)
    except JudgeUnavailable as e:
        # One message, not one per run. Nothing was judged, so the batch is
        # exactly as it was and a later `judge` picks it up.
        print(
            f"error: the LLM judge could not authenticate ({e}).\n"
            f"  Category {category.name!r} scores quality with"
            f" {category.quality.method}, which calls {category.quality.judge_model}:"
            " set ANTHROPIC_API_KEY in .env and run this again.\n"
            "  Without a key, `agent-trust scores` still reports latency, cost"
            " and reliability for this batch and leaves quality empty.\n"
            "  A category scored by rubric-checks (code-execution) is judged"
            " with no key at all.",
            file=sys.stderr,
        )
        return 1


def _judge(args: argparse.Namespace, category) -> int:
    from agent_trust.scoring.judge import build_judge, judge_batch

    # §4.4: the category picks the instrument — an LLM judge, deterministic
    # assertions, or a declared blend of both.
    judge = build_judge(category)
    tasks_by_id = {t.id: t for t in category.tasks}

    with RunStore(args.db) as store:
        batch_id = _resolve_batch(store, args.batch, category.name)
        pending = store.unjudged_ok_runs(batch_id, judge.model, judge.prompt_version)
        if not pending:
            print(f"No unjudged ok runs in batch {batch_id} for {judge.model}/{judge.prompt_version}.")
            return 0
        print(
            f"Judging {len(pending)} runs in batch {batch_id}"
            f" by {category.quality.method}:"
            f" {judge.model} ({judge.prompt_version})..."
        )
        recorded, failures = judge_batch(
            store,
            batch_id,
            tasks_by_id,
            judge,
            on_progress=lambda run, j: print(
                f"  {run['provider']:<12} {run['task_id']}  score={j.score:.2f}"
            ),
            on_failure=lambda run, msg: print(
                f"  {run['provider']:<12} {run['task_id']}  UNJUDGED — {msg}",
                file=sys.stderr,
            ),
            use_batch_api=args.batch_api,
            on_notice=lambda msg: print(f"warning: {msg}", file=sys.stderr),
        )
    print(f"Recorded {recorded} judgments.")
    # What the judge actually spent, as the API reported it — the only place
    # the nightly's cost is measured rather than estimated. Absent for
    # rubric-checks, which calls no model.
    usage = getattr(judge, "usage", None)
    if usage is not None:
        print(usage.summary(category.quality.judge_model))
    if failures:
        # Loud, but not fatal: the batch is still scoreable and `judged_runs`
        # reports the smaller sample. Re-running `judge` retries these.
        print(
            f"warning: {len(failures)} of {recorded + len(failures)} runs could not be"
            " judged and are left unjudged; re-run `agent-trust judge` to retry them",
            file=sys.stderr,
        )
    if recorded == 0 and failures:
        print("error: every run failed to judge", file=sys.stderr)
        return 1
    return 0


def _cmd_scores(args: argparse.Namespace) -> int:
    from agent_trust.scoring.scores import (
        batch_scores,
        reference_scales_from_category,
        weights_from_category,
    )

    category = load_category(args.category)
    weights = weights_from_category(category.scoring)
    # must come from the category, not the defaults — otherwise this command
    # disagrees with the API for any category that publishes its own scales,
    # and this is the command someone uses to check a published number
    scales = reference_scales_from_category(category.scoring)
    with RunStore(args.db) as store:
        batch_id = _resolve_batch(store, args.batch, category.name)
        if args.task_type and args.task_type not in store.task_types(batch_id):
            print(
                f"error: no {args.task_type!r} tasks in batch {batch_id}."
                f" Available: {', '.join(store.task_types(batch_id))}",
                file=sys.stderr,
            )
            return 1
        scores = batch_scores(store, batch_id, weights, scales, task_type=args.task_type)
    if not scores:
        print(f"error: no runs found for batch {batch_id!r}", file=sys.stderr)
        return 1

    scope = f" · task_type={args.task_type}" if args.task_type else ""
    print(f"Ranking for batch {batch_id} (weights: {weights}){scope}\n")
    header = (
        f"  {'#':<2} {'provider':<12} {'composite':>9} {'quality':>8}"
        f" {'p50 ms':>8} {'$/1k':>7} {'reliab':>7}"
    )
    print(header)
    for rank, s in enumerate(scores, 1):
        comp = f"{s.composite:.3f}" if s.composite is not None else "-"
        qual = f"{s.quality:.2f}" if s.quality is not None else "-"
        p50 = f"{s.latency_p50_ms:.0f}" if s.latency_p50_ms is not None else "-"
        print(
            f"  {rank:<2} {s.provider:<12} {comp:>9} {qual:>8}"
            f" {p50:>8} {s.cost_per_1k_calls_usd:>7.2f} {s.reliability:>6.0%}"
        )
    print("\nRationale:")
    for s in scores:
        print(f"  {s.provider}: {s.rationale}")
    if any(s.judged_runs == 0 for s in scores):
        print(
            "\nnote: providers without judgments are unranked —"
            " run `agent-trust judge --batch ...` first."
        )
    return 0


def _cmd_report_html(args: argparse.Namespace) -> int:
    from agent_trust.reporting.html_report import render_report

    category = load_category(args.category)
    with RunStore(args.db) as store:
        batch_id = _resolve_batch(store, args.batch, category.name)
        html = render_report(store, batch_id, category)
    out = Path(args.output or f"reports/{batch_id}.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    print(f"Wrote {out} ({len(html) // 1024} KB) — self-contained, open it in a browser.")
    return 0


def _cmd_archive(args: argparse.Namespace) -> int:
    category = load_category(args.category)
    with RunStore(args.db) as store:
        batch_id = _resolve_batch(store, args.batch, category.name)
        dest = Path(args.output or f"archive/{batch_id}.db")
        store.export_batch(batch_id, dest)
    size_kb = dest.stat().st_size / 1024
    print(f"Archived batch {batch_id} -> {dest} ({size_kb:.0f} KB)")
    print("This is the permanent record; the served db keeps only a rolling window.")
    return 0


def _cmd_prune(args: argparse.Namespace) -> int:
    if not Path(args.db).exists():
        print(f"error: no run database at {args.db}", file=sys.stderr)
        return 1
    before = Path(args.db).stat().st_size
    with RunStore(args.db) as store:
        if not args.force and store.latest_batch_id() is None:
            print("error: database has no batches — nothing to prune", file=sys.stderr)
            return 1
        stats = store.prune(args.keep_nights)
    # reclaim the freed pages, or the file never actually shrinks
    conn = sqlite3.connect(args.db, isolation_level=None)
    conn.execute("VACUUM")
    conn.close()
    after = Path(args.db).stat().st_size
    print(
        f"Pruned to a {args.keep_nights}-night window:"
        f" dropped {stats['dropped_batches']} batches ({stats['dropped_runs']} runs),"
        f" stripped payloads from {stats['stripped_runs']} runs"
    )
    print(f"{before / 1024:.0f} KB -> {after / 1024:.0f} KB")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from agent_trust.api.http import create_app

    app = create_app(
        db_path=args.db,
        categories_dir=args.categories,
        outcomes_db_path=args.outcomes_db,
        telemetry_db_path=args.telemetry_db,
    )
    print(f"Serving recommendation API on http://{args.host}:{args.port} (db: {args.db})")
    _print_served_categories(args)
    # Production sits behind Railway's proxy. Without trusting
    # X-Forwarded-For, every caller shares the proxy's address and the per-IP
    # rate limit collapses into one global bucket. A direct caller can forge
    # the header, but all that buys is escaping its own bucket.
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="info",
        proxy_headers=True,
        forwarded_allow_ips="*",
    )
    return 0


def _print_served_categories(args: argparse.Namespace) -> None:
    """Say which categories this database can answer for, and where. The bare
    `/` serves one fixed category; a database built by the keyless demo holds
    a different one, and the first page a newcomer opened was a 503."""
    from agent_trust.api.recommender import known_category_names

    if not Path(args.db).exists():
        print(f"  no database at {args.db} yet: run `agent-trust run` first")
        return
    with RunStore(args.db) as store:
        with_data = [
            name
            for name in known_category_names(args.categories)
            if store.latest_batch_id(name) is not None
        ]
    if not with_data:
        print("  the database has no batches yet: run `agent-trust run` first")
    for name in with_data:
        print(f"  {name}: http://{args.host}:{args.port}/{name}")


def _cmd_mcp(args: argparse.Namespace) -> int:
    from agent_trust.api.mcp_server import build_server

    build_server(
        db_path=args.db,
        categories_dir=args.categories,
        outcomes_db_path=args.outcomes_db,
    ).run()
    return 0


def _cmd_reporter_add(args: argparse.Namespace) -> int:
    with RunStore(args.db) as store:
        try:
            secret = store.add_reporter(args.reporter_id)
        except sqlite3.IntegrityError:
            print(f"error: reporter {args.reporter_id!r} already exists", file=sys.stderr)
            return 1
    print(f"reporter_id: {args.reporter_id}")
    print(f"secret:      {secret}")
    print("Store this secret now — it is not shown again. Sign outcome reports with")
    print("agent_trust.api.recommender.new_signed_outcome(secret, **fields), which adds")
    print("the nonce and timestamp the server requires; a report is accepted once.")
    print("On a hosted deployment, POST /v1/admin/reporters issues these instead.")
    return 0


def main(argv: list[str] | None = None) -> int:
    # Load .env from the working directory (searching upward); real env vars
    # take precedence.
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True))

    parser = argparse.ArgumentParser(prog="agent-trust")
    parser.add_argument("--version", action="version", version=f"agent-trust {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="run a benchmark batch for a category")
    run_p.add_argument("--category", default="categories/web-search.yaml")
    run_p.add_argument("--providers", help="comma-separated override of category providers")
    run_p.add_argument("--db", default=DEFAULT_DB)
    run_p.add_argument("--timeout", type=float, default=30.0, help="per-call timeout (s)")
    run_p.add_argument("--notes", help="free-text note stored with the batch")
    run_p.add_argument(
        "--skip-missing",
        action="store_true",
        help="warn and continue when a provider's API key is missing (for cron)",
    )
    run_p.set_defaults(func=_cmd_run)

    report_p = sub.add_parser("report", help="summarize persisted batches")
    report_p.add_argument("--db", default=DEFAULT_DB)
    report_p.add_argument("--batch", help="show only this batch id")
    report_p.set_defaults(func=_cmd_report)

    judge_p = sub.add_parser("judge", help="LLM-judge quality of a batch's stored runs")
    judge_p.add_argument("--batch", required=True)
    judge_p.add_argument("--category", default="categories/web-search.yaml")
    judge_p.add_argument("--db", default=DEFAULT_DB)
    judge_p.add_argument(
        "--batch-api",
        action="store_true",
        help="send LLM judgments through the Message Batches API: half price,"
        " but minutes-to-an-hour slower (what nightly uses). Runs the batch"
        " could not judge are retried synchronously.",
    )
    judge_p.set_defaults(func=_cmd_judge)

    scores_p = sub.add_parser("scores", help="per-axis scores + composite ranking for a batch")
    scores_p.add_argument("--batch", required=True)
    scores_p.add_argument("--category", default="categories/web-search.yaml")
    scores_p.add_argument("--db", default=DEFAULT_DB)
    scores_p.add_argument(
        "--task-type", help="score only this task type (all four axes, not just quality)"
    )
    scores_p.set_defaults(func=_cmd_scores)

    rh_p = sub.add_parser("report-html", help="generate a self-contained HTML demo report")
    rh_p.add_argument("--batch", required=True)
    rh_p.add_argument("--category", default="categories/web-search.yaml")
    rh_p.add_argument("--db", default=DEFAULT_DB)
    rh_p.add_argument("-o", "--output", help="output path (default reports/<batch>.html)")
    rh_p.set_defaults(func=_cmd_report_html)

    arch_p = sub.add_parser("archive", help="export one batch, payloads included, to its own db")
    arch_p.add_argument("--batch", required=True)
    arch_p.add_argument("--category", default="categories/web-search.yaml")
    arch_p.add_argument("--db", default=DEFAULT_DB)
    arch_p.add_argument("-o", "--output", help="output path (default archive/<batch>.db)")
    arch_p.set_defaults(func=_cmd_archive)

    prune_p = sub.add_parser(
        "prune", help="reduce the db to the served window (archive the batch first)"
    )
    prune_p.add_argument("--keep-nights", type=int, default=14)
    prune_p.add_argument("--db", default=DEFAULT_DB)
    prune_p.add_argument(
        "--force", action="store_true", help="prune even an empty database"
    )
    prune_p.set_defaults(func=_cmd_prune)

    serve_p = sub.add_parser("serve", help="run the HTTP recommendation API (+ /mcp)")
    serve_p.add_argument("--db", default=DEFAULT_DB)
    serve_p.add_argument("--categories", default="categories")
    serve_p.add_argument(
        "--outcomes-db",
        default=None,
        help="separate db for reporters/outcomes (default: same as --db)",
    )
    serve_p.add_argument(
        "--telemetry-db",
        default=None,
        help="request-telemetry db (default: telemetry.db beside the outcomes db)",
    )
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8080)
    serve_p.set_defaults(func=_cmd_serve)

    mcp_p = sub.add_parser("mcp", help="run the MCP server (stdio)")
    mcp_p.add_argument("--db", default=DEFAULT_DB)
    mcp_p.add_argument("--categories", default="categories")
    mcp_p.add_argument("--outcomes-db", default=None)
    mcp_p.set_defaults(func=_cmd_mcp)

    rep_p = sub.add_parser("reporter-add", help="register an outcome reporter identity")
    rep_p.add_argument("reporter_id")
    rep_p.add_argument("--db", default=DEFAULT_DB)
    rep_p.set_defaults(func=_cmd_reporter_add)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
