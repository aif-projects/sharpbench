"""The helper scripts under scripts/ are run by hand, rarely, by someone who
has just cloned the repository. Two things a public reviewer hit."""

import importlib.util
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
LOGOS = REPO_ROOT / "src" / "agent_trust" / "reporting" / "logos.py"


def test_asking_the_logo_script_for_help_does_not_run_it():
    """It parsed no arguments, so `--help` fetched fifteen favicons over the
    network and rewrote a tracked file."""
    before = LOGOS.read_bytes()
    done = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "provider-logos.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert "Takes no options" in done.stdout
    assert "wrote" not in done.stdout
    assert LOGOS.read_bytes() == before


def test_the_report_script_reads_the_variables_the_example_clients_read(monkeypatch):
    """One set of names for a reporter's settings. The script read
    AGENT_TRUST_*, the clients in examples/ read SHARPBENCH_*, and a reader
    who set one found the other empty. The old names still work."""
    spec = importlib.util.spec_from_file_location(
        "post_outcome", REPO_ROOT / "scripts" / "post-outcome.py"
    )
    post_outcome = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(post_outcome)

    for prefix in ("SHARPBENCH", "AGENT_TRUST"):
        monkeypatch.delenv(f"{prefix}_REPORTER_SECRET", raising=False)
    assert post_outcome._env("REPORTER_SECRET") is None
    monkeypatch.setenv("AGENT_TRUST_REPORTER_SECRET", "old")
    assert post_outcome._env("REPORTER_SECRET") == "old"
    monkeypatch.setenv("SHARPBENCH_REPORTER_SECRET", "new")
    assert post_outcome._env("REPORTER_SECRET") == "new"

    for example in ("sharpbench_client.py", "sharpbench.ts"):
        assert "SHARPBENCH_REPORTER_SECRET" in (REPO_ROOT / "examples" / example).read_text()
