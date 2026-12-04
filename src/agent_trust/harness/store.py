"""SQLite persistence for raw benchmark runs.

Every (provider, task) execution — including failures — becomes one row in
`runs`, written as soon as it completes. Scores are computed FROM these rows,
never ad hoc: this table is the audit trail behind every published number.
"""

from __future__ import annotations

import dataclasses
import json
import sqlite3
import uuid
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

from agent_trust import __version__
from agent_trust.harness.models import RunOutcome

_SCHEMA = """
CREATE TABLE IF NOT EXISTS batches (
    batch_id        TEXT PRIMARY KEY,
    category        TEXT NOT NULL,
    started_at      TEXT NOT NULL,
    finished_at     TEXT,
    harness_version TEXT NOT NULL,
    providers       TEXT NOT NULL,   -- json list
    task_count      INTEGER NOT NULL,
    notes           TEXT
);

CREATE TABLE IF NOT EXISTS runs (
    run_id          TEXT PRIMARY KEY,
    batch_id        TEXT NOT NULL REFERENCES batches(batch_id),
    category        TEXT NOT NULL,
    task_id         TEXT NOT NULL,
    task_type       TEXT NOT NULL,
    provider        TEXT NOT NULL,
    provider_config TEXT NOT NULL,   -- json snapshot (pricing, endpoint, params)
    request         TEXT,            -- json, secret-free
    response        TEXT,            -- raw provider response body, json
    results         TEXT,            -- normalized results, json
    status          TEXT NOT NULL CHECK (status IN ('ok', 'error', 'timeout')),
    error           TEXT,
    latency_ms      REAL NOT NULL,
    cost_usd        REAL NOT NULL,   -- units_consumed x the provider's unit price
    -- Categories do not all bill per call: OCR bills per page, so one call can
    -- consume many units. Recorded per run so cost normalization can say what
    -- a "call" actually was (§4.5).
    units_consumed  REAL NOT NULL DEFAULT 1.0,
    unit            TEXT NOT NULL DEFAULT 'call',
    started_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_batch ON runs (batch_id);
CREATE INDEX IF NOT EXISTS idx_runs_provider_task ON runs (category, provider, task_id);

CREATE TABLE IF NOT EXISTS judgments (
    judgment_id     TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL REFERENCES runs(run_id),
    judge_model     TEXT NOT NULL,
    prompt_version  TEXT NOT NULL,
    score           REAL NOT NULL CHECK (score >= 0.0 AND score <= 1.0),
    reasoning       TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    UNIQUE (run_id, judge_model, prompt_version)
);

CREATE TABLE IF NOT EXISTS reporters (
    reporter_id     TEXT PRIMARY KEY,
    secret          TEXT NOT NULL,
    created_at      TEXT NOT NULL
);

-- Field signal: outcome reports from agents. Attributable + signed from day
-- one; shown as a separate column, never blended into benchmark scores.
CREATE TABLE IF NOT EXISTS outcomes (
    outcome_id          TEXT PRIMARY KEY,
    category            TEXT NOT NULL,
    provider            TEXT NOT NULL,
    task_type           TEXT,
    success             INTEGER NOT NULL CHECK (success IN (0, 1)),
    latency_observed_ms REAL,
    notes               TEXT,
    reporter_id         TEXT NOT NULL REFERENCES reporters(reporter_id),
    signature           TEXT NOT NULL,
    -- Replay defense, both covered by the signature: `nonce` makes each report
    -- single-use, `signed_at` bounds how long one stays valid. Legacy rows
    -- predate both and hold NULL, which the unique index tolerates because
    -- SQLite treats NULLs as distinct.
    nonce               TEXT,
    signed_at           TEXT,
    created_at          TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_outcomes_cat_provider ON outcomes (category, provider);
-- A replayed report is rejected by the database, not only by application code.
CREATE UNIQUE INDEX IF NOT EXISTS idx_outcomes_reporter_nonce
    ON outcomes (reporter_id, nonce);
"""

# ---------------------------------------------------------------------------
# Payload compression
#
# `runs.response` (the provider's full response body) and `runs.results` are by
# far the largest columns, and the database is the accumulated history: it is
# force-pushed to the `benchmark-data` branch as a single file and ships inside
# the Docker image. GitHub hard-blocks files over 100 MB, so unbounded growth
# is a real wall, not a tidiness concern.
#
# Both columns are zlib-compressed at rest. This is invisible to callers: the
# store's contract is still "these columns are JSON text", so `record_run`
# packs and the row readers unpack. Reads sniff the encoding, so rows written
# before this change (plain TEXT) stay readable with no rewrite required.

# Measured on the 100 real web-search responses in the canonical db: zlib-6
# gives 3.3x at 0.26 ms/payload. lzma reaches only 3.5x for 7.6x the CPU, and
# bz2/zlib-9 are no better than zlib-6 — search JSON is high-entropy (URLs and
# snippets), so there is little left on the table. Scrape/OCR payloads are
# prose-heavy and may do better; re-measure when those adapters land.
_COMPRESS_LEVEL = 6


def _pack(text: str | None) -> bytes | None:
    """JSON text -> compressed blob for storage."""
    if text is None:
        return None
    return zlib.compress(text.encode(), _COMPRESS_LEVEL)


def _unpack(value: Any) -> str | None:
    """Stored value -> JSON text. Accepts both encodings: `bytes` is a
    compressed payload, `str` is a legacy row written before compression."""
    if value is None:
        return None
    if isinstance(value, bytes):
        return zlib.decompress(value).decode()
    return value


_PACKED_COLUMNS = ("response", "results")


def _as_result_dict(result: Any) -> dict[str, Any]:
    """Accept either shape. The runner normalizes against the category's
    declared schema and hands down plain dicts; callers that write a run
    directly may still pass an adapter dataclass."""
    if dataclasses.is_dataclass(result) and not isinstance(result, type):
        return dataclasses.asdict(result)
    return result


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Row -> dict with payload columns decompressed, when present."""
    data = dict(row)
    for column in _PACKED_COLUMNS:
        if column in data:
            data[column] = _unpack(data[column])
    return data


# ---------------------------------------------------------------------------
# Schema migrations
#
# `_SCHEMA` always describes the *current* shape, so a brand-new database is
# created correct and stamped at the latest version without running anything.
# Migrations exist only to bring an already-populated database forward — the
# canonical db on `benchmark-data` is the project's history and cannot simply
# be recreated.
#
# Rule for adding one: bump `_SCHEMA_VERSION`, update `_SCHEMA` to the new
# shape, and append a function here that transforms an existing database into
# it. Migrations must be idempotent — two processes opening an unmigrated
# database concurrently will both run them, which is harmless as long as the
# work can be repeated safely.
#
# A migration runs against the database as it actually is, *before* `_SCHEMA`
# is applied — so write it to depend on nothing `_SCHEMA` would have created.
# Test it by opening a database built at the previous version through
# `RunStore`, not by calling the migration function directly: the ordering bug
# this rule exists for is invisible to a direct call.

_SCHEMA_VERSION = 3


def _migrate_v1_compress_payloads(conn: sqlite3.Connection) -> None:
    """v1: compress `response`/`results` at rest.

    Rewriting existing rows is not strictly required — reads handle both
    encodings — but it reclaims the bulk of an existing database. Idempotent:
    `_pack(_unpack(x))` is stable whichever encoding `x` already uses.

    Note this only frees pages inside the file; run `VACUUM` by hand to shrink
    the file itself before pushing it to `benchmark-data`.
    """
    rows = conn.execute("SELECT run_id, response, results FROM runs").fetchall()
    for row in rows:
        if any(isinstance(row[column], str) for column in _PACKED_COLUMNS):
            conn.execute(
                "UPDATE runs SET response = ?, results = ? WHERE run_id = ?",
                (
                    _pack(_unpack(row["response"])),
                    _pack(_unpack(row["results"])),
                    row["run_id"],
                ),
            )


def _migrate_v2_outcome_replay_defense(conn: sqlite3.Connection) -> None:
    """v2: add `outcomes.nonce` / `outcomes.signed_at` plus the unique index
    that makes a replayed report a database-level rejection.

    Idempotent by inspection of `table_info` — `ALTER TABLE ADD COLUMN` has no
    IF NOT EXISTS, and two processes may both attempt this. Existing rows keep
    NULL for both columns; the reports they represent predate the signed-nonce
    contract and there is no way to retrofit one honestly.
    """
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(outcomes)")}
    for column in ("nonce", "signed_at"):
        if column not in existing:
            conn.execute(f"ALTER TABLE outcomes ADD COLUMN {column} TEXT")
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_outcomes_reporter_nonce"
        " ON outcomes (reporter_id, nonce)"
    )


def _migrate_v3_per_unit_cost(conn: sqlite3.Connection) -> None:
    """v3: record how many billing units each run consumed, and of what.

    Existing rows are all call-billed at one unit per run, which is exactly the
    column defaults — so no backfill is needed and none is invented. Idempotent
    via table_info, since ALTER TABLE has no IF NOT EXISTS.
    """
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(runs)")}
    if "units_consumed" not in existing:
        conn.execute("ALTER TABLE runs ADD COLUMN units_consumed REAL NOT NULL DEFAULT 1.0")
    if "unit" not in existing:
        conn.execute("ALTER TABLE runs ADD COLUMN unit TEXT NOT NULL DEFAULT 'call'")


_MIGRATIONS: list[tuple[int, Any]] = [
    (1, _migrate_v1_compress_payloads),
    (2, _migrate_v2_outcome_replay_defense),
    (3, _migrate_v3_per_unit_cost),
]


def _migrate(conn: sqlite3.Connection) -> None:
    current = conn.execute("PRAGMA user_version").fetchone()[0]
    if current >= _SCHEMA_VERSION:
        return
    for version, migration in _MIGRATIONS:
        if current < version:
            migration(conn)
            # PRAGMA does not accept bound parameters; versions are our own ints.
            conn.execute(f"PRAGMA user_version = {version}")
    conn.commit()


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


class RunStore:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        # A database with no `batches` table is new, so `_SCHEMA` creates it at
        # the current shape and it can be stamped without running migrations.
        is_new = (
            self._conn.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'batches'"
            ).fetchone()[0]
            == 0
        )
        if is_new:
            self._conn.executescript(_SCHEMA)
            self._conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
            self._conn.commit()
        else:
            # Migrations run BEFORE _SCHEMA, never after. _SCHEMA describes the
            # current shape, so a statement in it can depend on something an
            # older database does not have yet — an index over a column added
            # by a migration is the case that broke: CREATE TABLE IF NOT EXISTS
            # no-ops on the old table, then the index references a column that
            # is not there. Applying _SCHEMA afterwards is still worth doing:
            # it creates anything new that no migration had to transform.
            _migrate(self._conn)
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "RunStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def start_batch(
        self, category: str, providers: list[str], task_count: int, notes: str | None = None
    ) -> str:
        batch_id = uuid.uuid4().hex[:12]
        self._conn.execute(
            "INSERT INTO batches (batch_id, category, started_at, harness_version,"
            " providers, task_count, notes) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (batch_id, category, utcnow(), __version__, json.dumps(providers), task_count, notes),
        )
        self._conn.commit()
        return batch_id

    def finish_batch(self, batch_id: str) -> None:
        self._conn.execute(
            "UPDATE batches SET finished_at = ? WHERE batch_id = ?", (utcnow(), batch_id)
        )
        self._conn.commit()

    def record_run(self, batch_id: str, category: str, outcome: RunOutcome) -> str:
        run_id = uuid.uuid4().hex
        self._conn.execute(
            "INSERT INTO runs (run_id, batch_id, category, task_id, task_type, provider,"
            " provider_config, request, response, results, status, error, latency_ms,"
            " cost_usd, units_consumed, unit, started_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                run_id,
                batch_id,
                category,
                outcome.task.id,
                outcome.task.task_type,
                outcome.provider,
                json.dumps(outcome.provider_config),
                json.dumps(outcome.request) if outcome.request is not None else None,
                _pack(
                    json.dumps(outcome.raw_response)
                    if outcome.raw_response is not None
                    else None
                ),
                _pack(json.dumps([_as_result_dict(r) for r in outcome.results])),
                outcome.status,
                outcome.error,
                outcome.latency_ms,
                outcome.cost_usd,
                outcome.units_consumed,
                outcome.unit,
                outcome.started_at,
            ),
        )
        self._conn.commit()
        return run_id

    def record_judgment(
        self,
        run_id: str,
        judge_model: str,
        prompt_version: str,
        score: float,
        reasoning: str,
    ) -> str:
        judgment_id = uuid.uuid4().hex
        self._conn.execute(
            "INSERT INTO judgments (judgment_id, run_id, judge_model, prompt_version,"
            " score, reasoning, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (judgment_id, run_id, judge_model, prompt_version, score, reasoning, utcnow()),
        )
        self._conn.commit()
        return judgment_id

    def unjudged_ok_runs(
        self, batch_id: str, judge_model: str, prompt_version: str
    ) -> list[dict[str, Any]]:
        """Successful runs in a batch that this (judge, prompt version) pair has
        not scored yet — makes `judge` re-runnable without double-scoring."""
        rows = self._conn.execute(
            "SELECT r.* FROM runs r WHERE r.batch_id = ? AND r.status = 'ok'"
            " AND NOT EXISTS (SELECT 1 FROM judgments j WHERE j.run_id = r.run_id"
            "   AND j.judge_model = ? AND j.prompt_version = ?)"
            " ORDER BY r.provider, r.task_id",
            (batch_id, judge_model, prompt_version),
        ).fetchall()
        return [_row_to_dict(r) for r in rows]

    def judgments_for_batch(
        self, batch_id: str, task_type: str | None = None
    ) -> list[dict[str, Any]]:
        clause = " AND r.task_type = ?" if task_type else ""
        params = (batch_id, task_type) if task_type else (batch_id,)
        # One judgment per run: the most recent. Re-judging deliberately never
        # overwrites — a run can carry rows from several (judge_model,
        # prompt_version) pairs — but *scoring* one run twice would silently
        # average the old instrument with the new one, so a prompt bump or a
        # switch of quality method (§4.4) would land as a half-applied blend
        # that no config describes. The superseded rows stay in the table,
        # which is what they are for.
        rows = self._conn.execute(
            "SELECT j.*, r.provider, r.task_id, r.task_type FROM judgments j"
            f" JOIN runs r ON r.run_id = j.run_id WHERE r.batch_id = ?{clause}"
            "   AND j.judgment_id = ("
            "     SELECT j2.judgment_id FROM judgments j2 WHERE j2.run_id = j.run_id"
            "     ORDER BY j2.created_at DESC, j2.judgment_id DESC LIMIT 1)"
            " ORDER BY r.provider, r.task_id",
            params,
        ).fetchall()
        return [dict(r) for r in rows]

    def task_types(self, batch_id: str) -> list[str]:
        """Task types present in a batch — the valid values for a task_type
        filter, and what the API offers callers for discoverability."""
        rows = self._conn.execute(
            "SELECT DISTINCT task_type FROM runs WHERE batch_id = ? ORDER BY task_type",
            (batch_id,),
        ).fetchall()
        return [r["task_type"] for r in rows]

    def batches(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM batches ORDER BY started_at").fetchall()
        return [dict(r) for r in rows]

    def add_reporter(self, reporter_id: str) -> str:
        """Register a reporter identity; returns the signing secret (shown once)."""
        import secrets as _secrets

        secret = _secrets.token_hex(32)
        self._conn.execute(
            "INSERT INTO reporters (reporter_id, secret, created_at) VALUES (?, ?, ?)",
            (reporter_id, secret, utcnow()),
        )
        self._conn.commit()
        return secret

    def reporter_secret(self, reporter_id: str) -> str | None:
        row = self._conn.execute(
            "SELECT secret FROM reporters WHERE reporter_id = ?", (reporter_id,)
        ).fetchone()
        return row["secret"] if row else None

    def record_outcome(
        self,
        category: str,
        provider: str,
        success: bool,
        reporter_id: str,
        signature: str,
        task_type: str | None = None,
        latency_observed_ms: float | None = None,
        notes: str | None = None,
        nonce: str | None = None,
        signed_at: str | None = None,
    ) -> str:
        """Raises sqlite3.IntegrityError when (reporter_id, nonce) already
        exists — that is the replay rejection, and callers translate it."""
        outcome_id = uuid.uuid4().hex
        self._conn.execute(
            "INSERT INTO outcomes (outcome_id, category, provider, task_type, success,"
            " latency_observed_ms, notes, reporter_id, signature, nonce, signed_at,"
            " created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                outcome_id,
                category,
                provider,
                task_type,
                int(success),
                latency_observed_ms,
                notes,
                reporter_id,
                signature,
                nonce,
                signed_at,
                utcnow(),
            ),
        )
        self._conn.commit()
        return outcome_id

    def field_signal(
        self, category: str, exclude_reporters: Iterable[str] = ()
    ) -> dict[str, dict[str, Any]]:
        """Per-provider outcome-report aggregates for a category.

        `exclude_reporters` drops named reporter identities from the aggregate
        (the served surface passes the smoke-test identities — see
        `api.recommender.SMOKE_TEST_REPORTERS`); the stored reports themselves
        are never touched."""
        excluded = sorted(set(exclude_reporters))
        clause = (
            f" AND reporter_id NOT IN ({','.join('?' * len(excluded))})"
            if excluded
            else ""
        )
        rows = self._conn.execute(
            "SELECT provider, COUNT(*) AS reports, SUM(success) AS successes,"
            " COUNT(DISTINCT reporter_id) AS reporters"
            f" FROM outcomes WHERE category = ?{clause} GROUP BY provider",
            (category, *excluded),
        ).fetchall()
        return {
            r["provider"]: {
                "reports": r["reports"],
                "success_rate": r["successes"] / r["reports"],
                "distinct_reporters": r["reporters"],
            }
            for r in rows
        }

    # -- two-tier storage ---------------------------------------------------
    #
    # The full history cannot live in the git-tracked database: at three
    # categories it passes GitHub's 100 MB file limit within days (see
    # docs/design-multi-category.md §5.1). So nightly writes each batch to its
    # own archive — which is where "persist every raw run" is actually kept —
    # and then prunes the served database, which only ever needs run metadata
    # and judgments over a rolling window.

    def export_batch(self, batch_id: str, dest_path: str | Path) -> Path:
        """Copy one batch — runs, judgments, payloads and all — to its own
        database file. This is the permanent record; the served db is not."""
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            dest.unlink()
        RunStore(dest).close()  # create the schema and stamp its version

        self._conn.commit()  # ATTACH is not allowed inside a transaction
        self._conn.execute("ATTACH DATABASE ? AS archive", (str(dest),))
        try:
            # Copy by column NAME, never positionally. `SELECT *` matches
            # columns by position, and the two sides genuinely differ: this
            # database may have been migrated (ALTER TABLE appends columns at
            # the end), while the archive was just created from `_SCHEMA`
            # (columns in declared order). The v3 migration did exactly that to
            # `runs` — every archive written positionally from the canonical db
            # carried `started_at`/`units_consumed`/`unit` rotated into each
            # other's columns.
            for table, alias, where in (
                ("batches", "b", "WHERE b.batch_id = ?"),
                ("runs", "r", "WHERE r.batch_id = ?"),
                (
                    "judgments",
                    "j",
                    "JOIN runs r ON r.run_id = j.run_id WHERE r.batch_id = ?",
                ),
            ):
                names = [
                    row[1]
                    for row in self._conn.execute(f"PRAGMA table_info({table})")
                ]
                self._conn.execute(
                    f"INSERT INTO archive.{table} ({', '.join(names)})"
                    f" SELECT {', '.join(f'{alias}.{n}' for n in names)}"
                    f" FROM {table} {alias} {where}",
                    (batch_id,),
                )
            self._conn.commit()
        finally:
            self._conn.execute("DETACH DATABASE archive")
        return dest

    def prune(self, keep_nights: int) -> dict[str, int]:
        """Reduce this database to what the API actually serves: run metadata
        and judgments, over a rolling window.

        Drops batches older than `keep_nights` and strips payload columns from
        everything that remains. Only ever call this once the batch has been
        archived and judged — the judge reads `results`. Reporters and outcome
        reports are untouched; they live on their own volume in production.
        """
        cutoff = (datetime.now(timezone.utc) - timedelta(days=keep_nights)).isoformat()
        stale = "SELECT batch_id FROM batches WHERE started_at < ?"

        dropped_runs = self._conn.execute(
            f"SELECT COUNT(*) FROM runs WHERE batch_id IN ({stale})", (cutoff,)
        ).fetchone()[0]
        self._conn.execute(
            f"DELETE FROM judgments WHERE run_id IN"
            f" (SELECT run_id FROM runs WHERE batch_id IN ({stale}))",
            (cutoff,),
        )
        self._conn.execute(f"DELETE FROM runs WHERE batch_id IN ({stale})", (cutoff,))
        dropped_batches = self._conn.execute(
            "DELETE FROM batches WHERE started_at < ?", (cutoff,)
        ).rowcount
        stripped = self._conn.execute(
            "UPDATE runs SET response = NULL, results = NULL"
            " WHERE response IS NOT NULL OR results IS NOT NULL"
        ).rowcount
        self._conn.commit()
        return {
            "dropped_batches": dropped_batches,
            "dropped_runs": dropped_runs,
            "stripped_runs": stripped,
        }

    def latest_batch_id(self, category: str | None = None) -> str | None:
        """Newest batch, optionally within one category.

        Pass the category whenever the result will be interpreted against a
        category's config. With more than one category in the database, the
        newest batch overall is frequently not the newest batch of the category
        being asked about, and nothing downstream revalidates that — scores
        would be computed for one category's runs using another's weights,
        scales, and task suite, with no error.
        """
        clause = " WHERE category = ?" if category else ""
        params = (category,) if category else ()
        row = self._conn.execute(
            f"SELECT batch_id FROM batches{clause} ORDER BY started_at DESC LIMIT 1",
            params,
        ).fetchone()
        return row["batch_id"] if row else None

    def runs_for_batch(self, batch_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM runs WHERE batch_id = ? ORDER BY provider, task_id", (batch_id,)
        ).fetchall()
        return [_row_to_dict(r) for r in rows]

    def batch_summary(
        self, batch_id: str, task_type: str | None = None
    ) -> list[dict[str, Any]]:
        """Per-provider aggregates for one batch, optionally restricted to one
        task type. Percentiles are computed in Python since SQLite has no
        native percentile function."""
        clause = " AND task_type = ?" if task_type else ""
        params = (batch_id, task_type) if task_type else (batch_id,)
        rows = self._conn.execute(
            "SELECT provider, status, latency_ms, cost_usd, units_consumed, unit FROM runs"
            f" WHERE batch_id = ?{clause}",
            params,
        ).fetchall()
        by_provider: dict[str, list[sqlite3.Row]] = {}
        for row in rows:
            by_provider.setdefault(row["provider"], []).append(row)

        summary = []
        for provider, provider_rows in sorted(by_provider.items()):
            ok_latencies = sorted(
                r["latency_ms"] for r in provider_rows if r["status"] == "ok"
            )
            summary.append(
                {
                    "provider": provider,
                    "runs": len(provider_rows),
                    "ok": sum(1 for r in provider_rows if r["status"] == "ok"),
                    "error": sum(1 for r in provider_rows if r["status"] == "error"),
                    "timeout": sum(1 for r in provider_rows if r["status"] == "timeout"),
                    "latency_p50_ms": _percentile(ok_latencies, 0.50),
                    "latency_p95_ms": _percentile(ok_latencies, 0.95),
                    "cost_usd": sum(r["cost_usd"] for r in provider_rows),
                    # What was actually billed. Equals `runs` for anything
                    # priced per call, and does not for anything priced per
                    # page — which is the difference the cost axis has to see.
                    "units": sum(r["units_consumed"] for r in provider_rows),
                    "unit": provider_rows[0]["unit"],
                }
            )
        return summary


def _percentile(sorted_values: list[float], q: float) -> float | None:
    if not sorted_values:
        return None
    idx = min(len(sorted_values) - 1, round(q * (len(sorted_values) - 1)))
    return sorted_values[idx]
