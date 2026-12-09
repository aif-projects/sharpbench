"""server.json is this service's listing in the MCP Registry: what a client,
or a person browsing the registry, is told the server is before connecting.

Nothing at runtime reads the file, so nothing but these tests notices when it
stops describing the service. And a published listing cannot be corrected in
place — the registry freezes each version's metadata, so a wrong one is only
ever superseded by publishing the next version. Hence each claim the file
makes is held here to the code that makes it true.

What these tests do not do is validate against the registry's JSON schema:
that needs the schema, which is fetched, and the suite runs offline. The
publisher runs that check (`mcp-publisher validate`) before every publish.
"""

import json
import re
from pathlib import Path
from urllib.parse import urlsplit

from fastapi.testclient import TestClient

from agent_trust.api.http import _CANONICAL_ORIGIN, _SOURCE_URL, create_app
from agent_trust.harness.category import load_category

REPO_ROOT = Path(__file__).parent.parent
CATEGORIES = REPO_ROOT / "categories"
LISTING = json.loads((REPO_ROOT / "server.json").read_text())

# The categories the description names, as their file names. Spelled out so
# that rewording the description means deciding again which categories it
# claims; a hyphen in a name is a space in prose.
CATEGORIES_THE_DESCRIPTION_NAMES = ("web-search", "scraping", "code-execution")


def test_the_listing_points_at_the_endpoint_this_app_serves(tmp_path):
    """The registry hands a client this URL and nothing else, so it has to be
    the address the MCP app is mounted at, answering without a redirect (MCP
    clients do not follow one) — and the version listed has to be the version
    that endpoint reports, since the registry's `version` is defined as the
    handshake's. Bumping the package version therefore fails here until the
    listing follows, which is the prompt to publish the new version."""
    (remote,) = LISTING["remotes"]
    assert remote["type"] == "streamable-http"
    url = urlsplit(remote["url"])
    assert f"{url.scheme}://{url.netloc}" == _CANONICAL_ORIGIN
    assert not url.query and not url.fragment

    app = create_app(db_path=tmp_path / "runs.db", categories_dir=CATEGORIES)
    with TestClient(app) as client:  # context manager runs the mounted lifespan
        r = client.post(
            url.path,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "0"},
                },
            },
            headers={"Accept": "application/json, text/event-stream"},
            follow_redirects=False,
        )
    assert r.status_code == 200, r.text
    assert r.json()["result"]["serverInfo"]["version"] == LISTING["version"]


def test_the_listing_is_hosted_only():
    """A `packages` entry tells clients there is something to install and
    makes the registry verify that we own it. There is no published package:
    the hosted endpoint is the only way in that the listing may offer."""
    assert "packages" not in LISTING


def test_the_listing_names_the_canonical_site_and_the_public_repository():
    """The namespace is the canonical domain reversed, which is what the
    registry verifies against that domain's DNS before accepting a publish.
    The repository is the one place outside the app that must name the git
    host directly rather than /source: the registry wants the repository
    itself. It is held to the address /source redirects to, so the two cannot
    come apart when the public copy moves."""
    host = urlsplit(_CANONICAL_ORIGIN).hostname
    namespace = ".".join(reversed(host.split(".")))
    assert LISTING["name"].startswith(f"{namespace}/")
    assert LISTING["websiteUrl"] == _CANONICAL_ORIGIN
    assert LISTING["repository"] == {"url": _SOURCE_URL, "source": "github"}


def test_the_description_claims_only_categories_the_service_stands_behind():
    """The description says which kinds of service are benchmarked. A category
    that is removed or renamed fails to load here, and one that drops back to
    `preview` is a ranking we would not defend, so in either case the listing
    is claiming something the service no longer does."""
    for name in CATEGORIES_THE_DESCRIPTION_NAMES:
        assert name.replace("-", " ") in LISTING["description"], name
        assert load_category(CATEGORIES / f"{name}.yaml").maturity == "published", name


def test_the_listing_fits_the_limits_the_registry_enforces():
    """The rules an edit is most likely to trip, checked before a publish
    attempt finds them: the registry refuses a description over 100
    characters and a name that is not `namespace/name`, and its schema does
    not reject unknown keys, so a misspelled field would validate and then
    simply be missing from the listing."""
    assert set(LISTING) <= {
        "$schema",
        "name",
        "title",
        "description",
        "repository",
        "version",
        "websiteUrl",
        "icons",
        "remotes",
        "_meta",
    }
    assert re.fullmatch(
        r"https://static\.modelcontextprotocol\.io/schemas/\d{4}-\d{2}-\d{2}/server\.schema\.json",
        LISTING["$schema"],
    )
    assert re.fullmatch(r"[a-zA-Z0-9.-]+/[a-zA-Z0-9._-]+", LISTING["name"])
    assert 1 <= len(LISTING["description"]) <= 100
    assert 1 <= len(LISTING["title"]) <= 100
    # a version range is refused; a plain semantic version sorts predictably
    assert re.fullmatch(r"\d+\.\d+\.\d+", LISTING["version"])
