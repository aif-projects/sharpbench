import json
import sqlite3
import zlib
from datetime import datetime, timedelta

from agent_trust.harness.models import ProviderResponse, Rubric, RunOutcome, SearchResult, Task
from agent_trust.harness.store import (
    _SCHEMA_VERSION,
    RunStore,
    _percentile,
    utcnow,
)


def make_task(task_id="t-1"):
    return Task(
        id=task_id,
        task_type="factual",
        rubric=Rubric(criteria=["c"], expected_answer="a"),
        input={"query": "q", "language": "en"},
    )


def test_record_and_read_back_run(tmp_path):
    with RunStore(tmp_path / "runs.db") as store:
        batch_id = store.start_batch("web-search", ["p1"], task_count=1)
        outcome = RunOutcome(
            task=make_task(),
            provider="p1",
            provider_config={"provider": "p1", "cost_per_unit_usd": 0.005, "pricing_ref": "x"},
            status="ok",
            latency_ms=123.4,
            cost_usd=0.005,
            started_at=utcnow(),
            request={"url": "https://example.com"},
            raw_response={"hits": 1},
            results=[SearchResult(title="t", url="u", snippet="s")],
        )
        store.record_run(batch_id, "web-search", outcome)
        store.finish_batch(batch_id)

        runs = store.runs_for_batch(batch_id)
        assert len(runs) == 1
        assert runs[0]["provider"] == "p1"
        assert runs[0]["status"] == "ok"

        batches = store.batches()
        assert batches[0]["finished_at"] is not None


def test_store_rejects_invalid_status(tmp_path):
    import pytest, sqlite3

    with RunStore(tmp_path / "runs.db") as store:
        batch_id = store.start_batch("web-search", ["p1"], task_count=1)
        outcome = RunOutcome(
            task=make_task(),
            provider="p1",
            provider_config={},
            status="bogus",
            latency_ms=1.0,
            cost_usd=0.0,
            started_at=utcnow(),
        )
        with pytest.raises(sqlite3.IntegrityError):
            store.record_run(batch_id, "web-search", outcome)


def make_outcome(raw_response, results=None, task_id="t-1"):
    return RunOutcome(
        task=make_task(task_id),
        provider="p1",
        provider_config={"provider": "p1"},
        status="ok",
        latency_ms=1.0,
        cost_usd=0.0,
        started_at=utcnow(),
        request={"url": "https://example.com"},
        raw_response=raw_response,
        results=results if results is not None else [SearchResult("t", "u", "s")],
    )


def raw_column(db_path, run_id, column):
    """Read a payload column straight off disk, bypassing the store's codec."""
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(
            f"SELECT {column} FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()[0]
    finally:
        conn.close()


# --- payload compression ---------------------------------------------------

def test_payloads_round_trip_through_compression(tmp_path):
    body = {"pages": [{"n": i, "text": "the quick brown fox " * 40} for i in range(50)]}
    with RunStore(tmp_path / "runs.db") as store:
        batch_id = store.start_batch("web-search", ["p1"], task_count=1)
        run_id = store.record_run(batch_id, "web-search", make_outcome(body))

        run = store.runs_for_batch(batch_id)[0]
        assert json.loads(run["response"]) == body
        assert json.loads(run["results"])[0]["title"] == "t"

    # stored compressed on disk, and materially smaller than the JSON text
    stored = raw_column(tmp_path / "runs.db", run_id, "response")
    assert isinstance(stored, bytes)
    assert zlib.decompress(stored).decode() == json.dumps(body)
    assert len(stored) < len(json.dumps(body)) / 5


def test_null_response_survives_compression(tmp_path):
    """Error/timeout runs carry no response body — None must stay None."""
    with RunStore(tmp_path / "runs.db") as store:
        batch_id = store.start_batch("web-search", ["p1"], task_count=1)
        store.record_run(batch_id, "web-search", make_outcome(None, results=[]))
        run = store.runs_for_batch(batch_id)[0]
        assert run["response"] is None
        assert json.loads(run["results"]) == []


def test_unjudged_ok_runs_also_decompresses(tmp_path):
    """The judge reads through this path, so it must decompress too."""
    with RunStore(tmp_path / "runs.db") as store:
        batch_id = store.start_batch("web-search", ["p1"], task_count=1)
        store.record_run(batch_id, "web-search", make_outcome({"hits": 1}))
        pending = store.unjudged_ok_runs(batch_id, "judge-model", "v1")
        assert json.loads(pending[0]["results"])[0]["url"] == "u"


# --- schema versioning + migration ----------------------------------------

def make_legacy_db(tmp_path, body):
    """A pre-compression database: plain-TEXT payloads, user_version 0."""
    path = tmp_path / "runs.db"
    with RunStore(path) as store:
        batch_id = store.start_batch("web-search", ["p1"], task_count=1)
        run_id = store.record_run(batch_id, "web-search", make_outcome(body))
    conn = sqlite3.connect(path)
    conn.execute(
        "UPDATE runs SET response = ?, results = ?",
        (json.dumps(body), json.dumps([{"title": "t", "url": "u", "snippet": "s"}])),
    )
    conn.execute("PRAGMA user_version = 0")
    conn.commit()
    conn.close()
    return path, batch_id, run_id


def test_new_database_is_stamped_without_migrating(tmp_path):
    with RunStore(tmp_path / "runs.db") as store:
        version = store._conn.execute("PRAGMA user_version").fetchone()[0]
    assert version == _SCHEMA_VERSION


def test_legacy_plain_text_payloads_stay_readable(tmp_path):
    """Reads sniff the encoding, so old rows work even before migration."""
    body = {"hits": ["a", "b"]}
    path, batch_id, run_id = make_legacy_db(tmp_path, body)
    assert isinstance(raw_column(path, run_id, "response"), str)

    conn = sqlite3.connect(path)  # hold the file open in its legacy state
    try:
        with RunStore(path) as store:
            assert json.loads(store.runs_for_batch(batch_id)[0]["response"]) == body
    finally:
        conn.close()


def test_migration_compresses_existing_rows_and_stamps_version(tmp_path):
    body = {"pages": ["lorem ipsum dolor sit amet " * 30]}
    path, batch_id, run_id = make_legacy_db(tmp_path, body)
    plain_size = len(raw_column(path, run_id, "response"))

    with RunStore(path) as store:  # opening an old db migrates it
        assert store._conn.execute("PRAGMA user_version").fetchone()[0] == _SCHEMA_VERSION
        assert json.loads(store.runs_for_batch(batch_id)[0]["response"]) == body

    stored = raw_column(path, run_id, "response")
    assert isinstance(stored, bytes)
    assert len(stored) < plain_size / 5


def test_migration_is_idempotent(tmp_path):
    body = {"hits": ["a" * 500]}
    path, batch_id, _ = make_legacy_db(tmp_path, body)
    with RunStore(path):
        pass
    for _ in range(2):  # reopening must not double-compress or corrupt
        with RunStore(path) as store:
            assert json.loads(store.runs_for_batch(batch_id)[0]["response"]) == body


def test_scoring_reads_only_the_latest_judgment_per_run(tmp_path):
    """Re-judging keeps every row, but scores with one of them.

    A prompt bump or a switch of quality method (§4.4) writes a second row for
    the same run. Averaging both would blend the old instrument with the new
    one at a ratio no config describes — the superseded row is history, not a
    second opinion.
    """
    with RunStore(tmp_path / "runs.db") as store:
        batch_id = store.start_batch("web-search", ["p1"], task_count=1)
        store.record_run(batch_id, "web-search", make_outcome({"body": "x"}))
        run_id = store.runs_for_batch(batch_id)[0]["run_id"]

        store.record_judgment(run_id, "claude-opus-5", "v1", 0.4, "old prompt")
        store.record_judgment(run_id, "hybrid:claude-opus-5+rubric-checks", "v2+checks-abc", 0.9, "new")

        judgments = store.judgments_for_batch(batch_id)
        assert len(judgments) == 1
        assert judgments[0]["score"] == 0.9
        # both rows survive for traceability
        assert store._conn.execute(
            "SELECT COUNT(*) FROM judgments WHERE run_id = ?", (run_id,)
        ).fetchone()[0] == 2


# --- two-tier storage: archive + rolling-window prune -----------------------

def seed(path, batches):
    """Build a store with one batch per (age_in_nights, provider) entry."""
    from agent_trust.harness.store import utcnow

    ids = []
    store = RunStore(path)
    for nights_ago in batches:
        batch_id = store.start_batch("web-search", ["p1"], task_count=1)
        store.record_run(batch_id, "web-search", make_outcome({"body": "x" * 200}))
        run = store.runs_for_batch(batch_id)[0]
        store.record_judgment(run["run_id"], "judge", "v1", 0.9, "because")
        if nights_ago:
            old = (
                datetime.fromisoformat(utcnow()) - timedelta(days=nights_ago)
            ).isoformat()
            store._conn.execute(
                "UPDATE batches SET started_at = ? WHERE batch_id = ?", (old, batch_id)
            )
            store._conn.commit()
        ids.append(batch_id)
    return store, ids


def test_export_batch_captures_runs_judgments_and_payloads(tmp_path):
    store, (batch_id, _) = seed(tmp_path / "runs.db", [0, 0])
    with store:
        store.export_batch(batch_id, tmp_path / "arch.db")

    with RunStore(tmp_path / "arch.db") as archive:
        assert [b["batch_id"] for b in archive.batches()] == [batch_id]  # only that batch
        runs = archive.runs_for_batch(batch_id)
        assert len(runs) == 1
        assert json.loads(runs[0]["response"]) == {"body": "x" * 200}  # payload intact
        assert len(archive.judgments_for_batch(batch_id)) == 1


def test_export_batch_from_a_migrated_db_keeps_columns_aligned(tmp_path):
    """The v3 migration appends units_consumed/unit AFTER started_at (ALTER
    TABLE adds at the end), while a fresh archive db created from _SCHEMA
    declares them before it. `INSERT ... SELECT *` matches by position, so
    every archive exported from the migrated canonical db carried those three
    values rotated into each other's columns — started_at literally held the
    string 'call'. Copies must match by name."""
    path = tmp_path / "canonical.db"
    with RunStore(path) as store:
        batch_id = store.start_batch("web-search", ["p1"], task_count=1)
        store.record_run(batch_id, "web-search", make_outcome({"hits": 1}))

    # rebuild the canonical db's shape: v2 column order, then the v3 migration
    conn = sqlite3.connect(path)
    conn.execute("ALTER TABLE runs DROP COLUMN units_consumed")
    conn.execute("ALTER TABLE runs DROP COLUMN unit")
    conn.execute("PRAGMA user_version = 2")
    conn.commit()
    conn.close()

    with RunStore(path) as store:  # reopening migrates, appending the columns
        store.export_batch(batch_id, tmp_path / "arch.db")

    with RunStore(tmp_path / "arch.db") as archive:
        run = archive.runs_for_batch(batch_id)[0]
        assert run["unit"] == "call"
        assert run["units_consumed"] == 1.0
        assert run["started_at"].startswith("20")  # a timestamp, not 'call'


def test_prune_strips_payloads_but_keeps_scoring_inputs(tmp_path):
    store, (batch_id,) = seed(tmp_path / "runs.db", [0])
    with store:
        stats = store.prune(keep_nights=14)
        assert stats["dropped_batches"] == 0 and stats["stripped_runs"] == 1

        run = store.runs_for_batch(batch_id)[0]
        assert run["response"] is None and run["results"] is None
        # everything scoring reads survives
        assert run["latency_ms"] and run["provider"] == "p1" and run["status"] == "ok"
        assert store.batch_summary(batch_id)[0]["ok"] == 1
        assert len(store.judgments_for_batch(batch_id)) == 1


def test_prune_drops_batches_outside_the_window(tmp_path):
    store, (recent, old) = seed(tmp_path / "runs.db", [1, 20])
    with store:
        stats = store.prune(keep_nights=14)
        assert stats["dropped_batches"] == 1 and stats["dropped_runs"] == 1
        assert [b["batch_id"] for b in store.batches()] == [recent]
        assert store.runs_for_batch(old) == []
        assert store.judgments_for_batch(old) == []  # judgments go with their runs


def test_prune_leaves_reporters_and_outcomes_alone(tmp_path):
    """Outcome reports live on their own volume in production and are not
    benchmark data — pruning must never touch them."""
    store, _ = seed(tmp_path / "runs.db", [20])
    with store:
        store.add_reporter("agent-1")
        store.record_outcome("web-search", "p1", True, "agent-1", "sig")
        store.prune(keep_nights=14)
        assert store.reporter_secret("agent-1") is not None
        assert store.field_signal("web-search")["p1"]["reports"] == 1


def test_prune_is_idempotent(tmp_path):
    store, _ = seed(tmp_path / "runs.db", [0])
    with store:
        store.prune(keep_nights=14)
        second = store.prune(keep_nights=14)
        assert second == {"dropped_batches": 0, "dropped_runs": 0, "stripped_runs": 0}


def test_percentile_edge_cases():
    assert _percentile([], 0.5) is None
    assert _percentile([7.0], 0.95) == 7.0
    assert _percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 3.0


def test_v2_migration_adds_replay_columns_to_an_existing_db(tmp_path):
    """The canonical benchmark-data db is the project's history and cannot be
    recreated, so a schema change has to carry it forward in place."""
    import sqlite3

    import pytest

    from agent_trust.harness.store import _migrate_v2_outcome_replay_defense

    db = tmp_path / "legacy.db"
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    # the v1 shape: outcomes without nonce/signed_at
    conn.executescript(
        """
        CREATE TABLE reporters (reporter_id TEXT PRIMARY KEY, secret TEXT NOT NULL,
                                created_at TEXT NOT NULL);
        CREATE TABLE outcomes (
            outcome_id TEXT PRIMARY KEY, category TEXT NOT NULL, provider TEXT NOT NULL,
            task_type TEXT, success INTEGER NOT NULL, latency_observed_ms REAL,
            notes TEXT, reporter_id TEXT NOT NULL, signature TEXT NOT NULL,
            created_at TEXT NOT NULL);
        INSERT INTO reporters VALUES ('old', 's', '2026-01-01');
        INSERT INTO outcomes VALUES ('o1','web-search','brave',NULL,1,NULL,NULL,
                                     'old','sig','2026-01-01');
        """
    )
    conn.commit()

    _migrate_v2_outcome_replay_defense(conn)
    columns = {r["name"] for r in conn.execute("PRAGMA table_info(outcomes)")}
    assert {"nonce", "signed_at"} <= columns
    # the pre-existing report survives, with NULL for both
    row = conn.execute("SELECT * FROM outcomes WHERE outcome_id = 'o1'").fetchone()
    assert row["nonce"] is None and row["signed_at"] is None

    # idempotent: two processes may both run it
    _migrate_v2_outcome_replay_defense(conn)

    # and legacy NULL nonces do not collide under the unique index
    conn.execute(
        "INSERT INTO outcomes VALUES ('o2','web-search','brave',NULL,1,NULL,NULL,"
        "'old','sig','2026-01-01',NULL,NULL)"
    )
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO outcomes VALUES ('o3','web-search','brave',NULL,1,NULL,NULL,"
            "'old','sig','2026-01-01','dup','2026-01-01T00:00:00+00:00')"
        )
        conn.execute(
            "INSERT INTO outcomes VALUES ('o4','web-search','brave',NULL,1,NULL,NULL,"
            "'old','sig','2026-01-01','dup','2026-01-01T00:00:00+00:00')"
        )
    conn.close()


def test_opening_a_previous_version_database_migrates_it(tmp_path):
    """The regression that broke a production nightly: opening a v1 database
    through RunStore raised "no such column: nonce", because _SCHEMA ran before
    _migrate and contained an index over a column only the migration adds.
    Calling the migration function directly cannot catch this — the database
    has to come in at the older version, through the real constructor."""
    import sqlite3

    from agent_trust.harness.store import _SCHEMA_VERSION, RunStore

    db = tmp_path / "v1.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE batches (batch_id TEXT PRIMARY KEY, category TEXT NOT NULL,
            providers TEXT NOT NULL, task_count INTEGER NOT NULL,
            started_at TEXT NOT NULL, finished_at TEXT, notes TEXT);
        CREATE TABLE runs (run_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL,
            category TEXT NOT NULL, provider TEXT NOT NULL, task_id TEXT NOT NULL,
            task_type TEXT, status TEXT NOT NULL, latency_ms REAL, cost_usd REAL,
            request TEXT, response TEXT, results TEXT, error TEXT,
            provider_config TEXT, started_at TEXT NOT NULL);
        CREATE TABLE judgments (judgment_id TEXT PRIMARY KEY, run_id TEXT NOT NULL,
            judge_model TEXT NOT NULL, prompt_version TEXT NOT NULL, score REAL NOT NULL,
            reasoning TEXT NOT NULL, created_at TEXT NOT NULL,
            UNIQUE (run_id, judge_model, prompt_version));
        CREATE TABLE reporters (reporter_id TEXT PRIMARY KEY, secret TEXT NOT NULL,
            created_at TEXT NOT NULL);
        CREATE TABLE outcomes (outcome_id TEXT PRIMARY KEY, category TEXT NOT NULL,
            provider TEXT NOT NULL, task_type TEXT, success INTEGER NOT NULL,
            latency_observed_ms REAL, notes TEXT, reporter_id TEXT NOT NULL,
            signature TEXT NOT NULL, created_at TEXT NOT NULL);
        INSERT INTO reporters VALUES ('legacy', 'sec', '2026-01-01');
        INSERT INTO outcomes VALUES ('o1','web-search','brave',NULL,1,NULL,NULL,
                                     'legacy','sig','2026-01-01');
        PRAGMA user_version = 1;
        """
    )
    conn.commit()
    conn.close()

    with RunStore(db) as store:  # must not raise
        assert store.field_signal("web-search")["brave"]["reports"] == 1
        columns = {
            r["name"] for r in store._conn.execute("PRAGMA table_info(outcomes)")
        }
        assert {"nonce", "signed_at"} <= columns
        assert store._conn.execute("PRAGMA user_version").fetchone()[0] == _SCHEMA_VERSION

    # reopening a now-current database is a no-op
    with RunStore(db) as store:
        assert store.field_signal("web-search")["brave"]["reports"] == 1


def test_v3_migration_adds_unit_columns_to_an_existing_db(tmp_path):
    """Existing rows are all call-billed at one unit per run, which is exactly
    the column defaults — so the migration backfills nothing and invents
    nothing."""
    import pytest

    from agent_trust.harness.store import _migrate_v3_per_unit_cost

    path = tmp_path / "v2.db"
    with RunStore(path) as store:
        batch_id = store.start_batch("web-search", ["p1"], task_count=1)
        store.record_run("b" if False else batch_id, "web-search", make_outcome({"hits": 1}))

    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("ALTER TABLE runs DROP COLUMN units_consumed")
    conn.execute("ALTER TABLE runs DROP COLUMN unit")
    conn.execute("PRAGMA user_version = 2")
    conn.commit()

    _migrate_v3_per_unit_cost(conn)
    _migrate_v3_per_unit_cost(conn)          # idempotent
    row = conn.execute("SELECT units_consumed, unit FROM runs").fetchone()
    assert row["units_consumed"] == 1.0 and row["unit"] == "call"
    conn.close()

    with RunStore(path) as store:            # reopening completes the stamp
        assert store._conn.execute("PRAGMA user_version").fetchone()[0] == _SCHEMA_VERSION
        assert store.batch_summary(batch_id)[0]["units"] == 1.0
