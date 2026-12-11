"""skills/sharpbench/SKILL.md is what an agent is told about this service
before it has made a single call: installed into a project, an agent reads it
as instructions. Nothing at runtime reads the file, so nothing but these tests
notices when it names a parameter the API no longer takes, a provider a
category no longer measures, or a field the response no longer carries. Each
claim that can be checked is held here to the code that makes it true, the
way test_server_json.py holds the registry listing.

What cannot be held is the advice: when to ask, how to turn what a user said
into constraints, how to present the answer. That is prose, and a person
reads it.
"""

import asyncio
import inspect
import json
import re
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
import yaml
from fastapi.testclient import TestClient

from agent_trust.api import telemetry
from agent_trust.api.http import _CANONICAL_ORIGIN, _SOURCE_URL, create_app
from agent_trust.api.mcp_server import build_server
from agent_trust.api.recommender import known_category_names
from agent_trust.harness.category import load_category
from agent_trust.harness.runner import run_batch
from agent_trust.harness.store import RunStore
from agent_trust.providers import REGISTRY, build_adapter
from agent_trust.scoring.judge import judge_batch
from agent_trust.scoring.scores import weights_from_category
from test_api import db_path  # noqa: F401 — the judged mock-batch fixture
from test_scoring import FakeJudge

REPO_ROOT = Path(__file__).parent.parent
CATEGORIES = REPO_ROOT / "categories"
SKILL_DIR = REPO_ROOT / "skills" / "sharpbench"
SKILL = (SKILL_DIR / "SKILL.md").read_text()
_, _FRONT, BODY = SKILL.split("---\n", 2)
META = yaml.safe_load(_FRONT)

# Backticked words in "Read the answer" that are values or parameters, not
# response fields. Everything else in backticks there is a claim that the
# response carries a field by that name.
NOT_FIELDS = {"true", "false", "null", "published", "preview", "task_type"}


def _section(title: str) -> str:
    rest = BODY[BODY.index(f"## {title}\n") :].split("\n", 1)[1]
    end = rest.find("\n## ")
    return rest if end == -1 else rest[:end]


def _table(section: str) -> list[list[str]]:
    """The rows of a section's table whose first cell is a backticked name."""
    return [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in section.splitlines()
        if line.startswith("| `")
    ]


@pytest.fixture
def app(db_path, tmp_path):  # noqa: F811
    return create_app(
        db_path=db_path,
        categories_dir=CATEGORIES,
        outcomes_db_path=tmp_path / "vol" / "outcomes.db",
    )


@pytest.fixture
def client(app):
    return TestClient(app)


def _query_parameters(app) -> dict[str, dict]:
    spec = app.openapi()["paths"]["/v1/recommend"]["get"]["parameters"]
    return {p["name"]: p for p in spec if p["in"] == "query"}


def test_the_file_is_a_valid_agent_skill():
    """The limits the Agent Skills specification states (agentskills.io, read
    2026-12-11). A client that validates on install refuses a skill that
    breaks one, and the name is how the skill is addressed, so it has to be
    the directory's."""
    assert set(META) <= {
        "name",
        "description",
        "license",
        "compatibility",
        "metadata",
        "allowed-tools",
    }
    name = META["name"]
    assert name == SKILL_DIR.name
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name) and len(name) <= 64
    assert 1 <= len(META["description"]) <= 1024
    assert 1 <= len(META["compatibility"]) <= 500
    assert len(SKILL.splitlines()) < 500


def test_the_license_is_the_repository_s():
    project = (REPO_ROOT / "pyproject.toml").read_text()
    assert f'license = "{META["license"]}"' in project
    assert "Apache License" in (REPO_ROOT / "LICENSE").read_text()[:200]


def test_the_table_says_what_each_category_measures():
    """Add or retire a provider, add a task type, or publish a category, and
    this fails until the skill follows. A `preview` category stays out of the
    table: the skill tells an agent to act on these rankings, and a preview is
    one we would not defend."""
    rows = {row[0].strip("`"): row[1:] for row in _table(_section("What is measured"))}
    published = {}
    for name in known_category_names(CATEGORIES):
        category = load_category(CATEGORIES / f"{name}.yaml")
        if category.maturity == "published":
            published[name] = category
    assert set(rows) == set(published)
    for name, (providers, task_types, unit) in rows.items():
        category = published[name]
        # alphabetical, which is what lets the skill say the order is no ranking
        assert providers.split(", ") == sorted(category.providers), name
        assert task_types.split(", ") == sorted({t.task_type for t in category.tasks}), name
        assert {REGISTRY[p].unit for p in category.providers} == {unit}, name


def test_the_weights_are_on_the_scale_the_skill_gives():
    """The skill tells an agent to write an override on a scale of 1, which
    is only a usable instruction while every category's published weights
    sum to that. An agent trying the skill had to guess the scale."""
    assert "published weights sum to 1," in " ".join(BODY.split())
    for name in known_category_names(CATEGORIES):
        category = load_category(CATEGORIES / f"{name}.yaml")
        assert sum(weights_from_category(category.scoring).values()) == pytest.approx(1), name


def test_the_parameters_are_exactly_the_ones_the_api_takes(app):
    """Exactly: a parameter the skill invents is a request that silently
    ignores what the agent asked for, and one it leaves out is a constraint
    an agent never learns it can state. The MCP tool is held to the same set
    because the skill says it takes the same parameters."""
    accepted = _query_parameters(app)
    rows = {row[0].strip("`"): row[1] for row in _table(_section("Ask"))}
    assert sorted(rows) == sorted(accepted)
    default = accepted["category"]["schema"]["default"]
    assert f"Defaults to `{default}`" in rows["category"]

    tools = {t.name: t for t in asyncio.run(build_server(categories_dir=CATEGORIES).list_tools())}
    assert sorted(tools["recommend"].input_schema["properties"]) == sorted(accepted)


def test_the_request_the_skill_shows_is_answered(app, client):
    """The one command an agent is most likely to copy. `ref` is not a
    parameter of the API: it is one of the campaign tags the request log
    keeps, which is the only reason sending it does anything."""
    (url,) = re.findall(r'curl -s "([^"]+)"', _section("Ask"))
    parts = urlsplit(url)
    assert f"{parts.scheme}://{parts.netloc}" == _CANONICAL_ORIGIN
    query = parse_qs(parts.query)
    assert query.pop("ref") == ["skill"] and "ref" in telemetry.PARAM_KEYS
    assert set(query) <= set(_query_parameters(app))

    r = client.get(f"{parts.path}?{parts.query}")
    assert r.status_code == 200, r.text
    assert r.json()["category"] == query["category"][0]


def test_every_field_the_skill_explains_is_in_a_response(db_path, client):  # noqa: F811
    """A constrained request, so the response holds both a ranked provider
    and an excluded one, over two nights, because `stability` is null on the
    first. A dotted name is a path inside a result."""
    category = load_category(CATEGORIES / "web-search.yaml")
    with RunStore(db_path) as store:
        adapters = [build_adapter(n) for n in ("mock-fast", "mock-slow")]
        second = asyncio.run(run_batch(category, adapters, store, timeout_s=5))
        judge_batch(store, second.batch_id, {t.id: t for t in category.tasks}, FakeJudge())
    body = client.get("/v1/recommend?category=web-search&max_latency_p50_ms=200").json()
    result, excluded = body["results"][0], body["excluded"][0]
    named = set(re.findall(r"`([^`]+)`", _section("Read the answer"))) - NOT_FIELDS
    assert len(named) > 10
    for name in named:
        head, *rest = name.split(".")
        holders = [h for h in (body, result, excluded) if head in h]
        assert holders, name
        value = holders[0][head]
        for key in rest:
            assert key in value, name
            value = value[key]


def test_every_address_in_the_skill_is_served(client):
    """An agent follows these. Each is on the canonical origin and is a page
    or a redirect this app serves; the MCP endpoint is held to the registry
    listing, whose own test does the handshake."""
    urls = {u.rstrip(".,;") for u in re.findall(r"https://[^\s`\"<>)]+", SKILL)}
    assert len(urls) >= 5
    for url in urls:
        parts = urlsplit(url)
        assert f"{parts.scheme}://{parts.netloc}" == _CANONICAL_ORIGIN, url
        if parts.path == "/mcp":
            (remote,) = json.loads((REPO_ROOT / "server.json").read_text())["remotes"]
            assert url == remote["url"]
            continue
        target = parts.path + (f"?{parts.query}" if parts.query else "")
        r = client.get(target, follow_redirects=False)
        assert r.status_code in (200, 307), url


def test_what_the_skill_says_about_refusals_is_what_the_service_does(client):
    """The skill tells an agent to read `detail` and fix the request. That
    only works while the refusal names what is valid."""
    limit = inspect.signature(create_app).parameters["rate_limit_per_minute"].default
    assert f"{limit} requests a minute" in " ".join(BODY.split())

    r = client.get("/v1/recommend?category=nope")
    assert r.status_code == 400 and "web-search" in r.json()["detail"]
    r = client.get("/v1/recommend?category=web-search&task_type=nope")
    assert r.status_code == 400 and "multi-hop" in r.json()["detail"]


def test_the_install_line_names_the_public_repository():
    """`npx skills add` takes owner/repo, so the documents have to spell the
    repository out rather than point at /source. Held to the address /source
    redirects to: move the public copy and this fails until they follow."""
    repository = urlsplit(_SOURCE_URL).path.strip("/")
    for name in ("README.md", "USAGE.md"):
        named = re.findall(r"npx skills add (\S+)", (REPO_ROOT / name).read_text())
        assert named and set(named) == {repository}, name
