"""skills/ is also a Claude plugin. `skills/.claude-plugin/plugin.json` makes
the folder something Claude Code can install and Claude's plugin directory
can list, and `.claude-plugin/marketplace.json` at the repository root is
what `/plugin marketplace add` reads. Nothing at runtime reads either file,
so these tests hold what they claim to the code and to the skill they ship,
the way test_skill.py holds the skill and test_server_json.py the registry
listing.

Two kinds of rule are held here. The first is consistency: the manifest's
addresses, license and declared hosts against the code, the plugin's README
against what the skill sends, the install lines against the names in the two
files. The second is the directory's own published rules for a submission
(its build page and pre-submission checklist, read 2026-12-14): the name
pattern, the README's length, the icon's size, the file limits. Those are a
copy of someone else's rules and can go stale; `claude plugin validate
--strict --profile directory skills` is the authority, and it is not
installed where the suite runs.
"""

import hashlib
import json
import re
import struct
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from agent_trust.api.http import _CANONICAL_ORIGIN, _SOURCE_URL
from test_api import db_path  # noqa: F401 — the judged mock-batch fixture
from test_skill import _query_parameters, app, client  # noqa: F401 — fixtures

REPO_ROOT = Path(__file__).parent.parent
PLUGIN_DIR = REPO_ROOT / "skills"
MANIFEST = json.loads((PLUGIN_DIR / ".claude-plugin" / "plugin.json").read_text())
MARKETPLACE = json.loads((REPO_ROOT / ".claude-plugin" / "marketplace.json").read_text())
README = (PLUGIN_DIR / "README.md").read_text()

# The skills, as the content an installed copy holds, under each version the
# manifest has carried. Claude Code replaces an installed plugin only when
# its version changes, so a skill edited under an old version never reaches
# anyone who has it. To change a skill: raise `version` in plugin.json and
# add the new pair at the end. Earlier pairs stay, so a version is never
# reused for different content.
RELEASED = {
    "1.0.0": "83615ebd7cb7a69b25659b4f9fff38219133864929f9ac463896eaae62de52d7",
}

# Keys of plugin.json the manifest reference defines, of the ones used here.
# An unknown key is dropped when the plugin loads, without an error.
DOCUMENTED_KEYS = {
    "name", "displayName", "version", "description", "author", "homepage",
    "repository", "license", "icon", "keywords", "network", "skills",
}
# Whole names the directory refuses, and the prefixes Claude Code reserves.
RESERVED_NAMES = {
    "claude", "anthropic", "anthropics", "official", "plugin", "mcp", "test",
    "claude-code", "claude-mods",
}
RESERVED_PREFIXES = ("claude-", "anthropic-", "anthropics-", "cc-plugin-")
NAME = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?")
# Files macOS leaves in a folder. `.gitignore` keeps them out of the
# repository, which is what the directory reads.
LOCAL_ONLY = {".DS_Store"}


def _plugin_files() -> list[Path]:
    return sorted(
        p for p in PLUGIN_DIR.rglob("*") if p.is_file() and p.name not in LOCAL_ONLY
    )


def _skill_dirs() -> list[Path]:
    return [(PLUGIN_DIR / entry).resolve() for entry in MANIFEST["skills"]]


def _fingerprint() -> str:
    digest = hashlib.sha256()
    for directory in sorted(_skill_dirs()):
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.name not in LOCAL_ONLY:
                digest.update(path.relative_to(PLUGIN_DIR.resolve()).as_posix().encode())
                digest.update(b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def _section(title: str) -> str:
    rest = README[README.index(f"## {title}\n") :].split("\n", 1)[1]
    end = rest.find("\n## ")
    return rest if end == -1 else rest[:end]


def _urls(text: str) -> set[str]:
    return {u.rstrip(".,;") for u in re.findall(r"https://[^\s`\"<>)]+", text)}


def _skill_text() -> str:
    return "".join((d / "SKILL.md").read_text() for d in _skill_dirs())


def test_the_manifest_is_one_the_directory_accepts():
    assert set(MANIFEST) <= DOCUMENTED_KEYS, set(MANIFEST) - DOCUMENTED_KEYS
    name = MANIFEST["name"]
    assert NAME.fullmatch(name), name
    assert name not in RESERVED_NAMES and not name.startswith(RESERVED_PREFIXES)
    # missing, each of these is a warning there and a failure under --strict
    for key in ("version", "description", "license"):
        assert isinstance(MANIFEST[key], str) and MANIFEST[key].strip(), key
    assert MANIFEST["author"]["name"].strip()
    # one writing system, no look-alike letters
    assert MANIFEST["displayName"].isascii() and MANIFEST["author"]["name"].isascii()
    assert all(isinstance(k, str) and k for k in MANIFEST["keywords"])


def test_the_manifest_says_what_the_repository_says():
    """The site, the public repository and the license are each stated
    somewhere the code or another test already holds. /source is the address
    to give a person; a manifest names the repository itself, as server.json
    does, so moving the public copy fails here too."""
    assert MANIFEST["homepage"] == _CANONICAL_ORIGIN
    assert MANIFEST["author"]["url"] == _CANONICAL_ORIGIN
    assert MANIFEST["repository"] == _SOURCE_URL
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]
    assert MANIFEST["license"] == project["license"]
    assert (REPO_ROOT / "LICENSE").is_file()
    for directory in _skill_dirs():
        front = yaml.safe_load((directory / "SKILL.md").read_text().split("---\n", 2)[1])
        assert front["license"] == MANIFEST["license"], directory.name


def test_the_plugin_provides_every_skill_in_the_folder():
    """The skills sit beside the manifest, not under a `skills/` folder
    inside the plugin, so that `npx skills add` and the plugin read the same
    file. That makes the `skills` key the only thing that lists them: a
    second skill added to the folder and left out of it would install by one
    route and not the other."""
    for entry in MANIFEST["skills"]:
        assert entry.startswith("./"), entry
        assert (PLUGIN_DIR / entry / "SKILL.md").is_file(), entry
    present = {p.parent.resolve() for p in PLUGIN_DIR.rglob("SKILL.md")}
    assert set(_skill_dirs()) == present
    assert not (PLUGIN_DIR / "skills").exists()  # the default scan would add it


def test_the_declared_hosts_are_the_ones_the_skill_names():
    """`network.hosts` is a disclosure: it allows and blocks nothing. The
    validator cannot read a host out of a skill's prose, so the list is held
    to the addresses the skill gives the agent."""
    named = {urlsplit(u).netloc for u in _urls(_skill_text())}
    assert set(MANIFEST["network"]["hosts"]) == named == {urlsplit(_CANONICAL_ORIGIN).netloc}


def test_the_version_moves_when_the_skill_does():
    version = MANIFEST["version"]
    assert version == list(RELEASED)[-1], "plugin.json must carry the newest version in RELEASED"
    assert RELEASED[version] == _fingerprint(), (
        f"a skill changed under version {version}: raise `version` in "
        "skills/.claude-plugin/plugin.json and add the new pair to RELEASED"
    )
    assert len(set(RELEASED.values())) == len(RELEASED)


def test_the_icon_is_one_the_directory_takes():
    """A square PNG, 512 to 2048 px a side, under 2 MB. It is the mark the
    site serves as its tab icon, drawn larger."""
    assert MANIFEST["icon"].startswith("./")
    data = (PLUGIN_DIR / MANIFEST["icon"]).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR"
    width, height = struct.unpack(">II", data[16:24])
    assert width == height and 512 <= width <= 2048
    assert len(data) < 2 * 1024 * 1024


def test_the_plugin_folder_is_within_the_directory_s_limits():
    files = _plugin_files()
    assert len(files) <= 512
    for path in files:
        assert not path.is_symlink(), path
        assert path.suffix in {".md", ".json", ".png"}, path  # text and complete images only
        if path.suffix != ".png":
            assert path.stat().st_size < 256 * 1024, path
        for part in path.relative_to(REPO_ROOT).parts:
            assert re.fullmatch(r"[A-Za-z0-9._-]+", part), path
    # a top-level bin/ stops two of the surfaces from installing the plugin
    assert not (PLUGIN_DIR / "bin").exists()


def test_the_readme_says_what_the_skill_sends(app):  # noqa: F811
    """The directory asks that the README describe everything the plugin
    runs, sends or fetches, and its scan looks for a destination nobody
    mentioned. So the list of parameters is the API's own, and every address
    the skill gives the agent is in the README: add one to the skill and
    this fails until the README names it."""
    prose = re.sub(r"```.*?```", "", README, flags=re.S)
    assert len(prose.split()) >= 40

    disclosed = set()
    for line in _section("What it runs, sends and fetches").splitlines():
        if line.startswith("- `"):
            disclosed |= set(re.findall(r"`([a-z0-9_]+)`", line.split(":", 1)[0]))
    assert disclosed == set(_query_parameters(app)) | {"ref"}

    for url in _urls(_skill_text()):
        assert url.split("?")[0] in README, url

    # three example prompts a reviewer can try
    examples = re.findall(r"(?:^> .*\n)+", _section("Try it"), flags=re.M)
    assert len(examples) >= 3


def test_every_address_in_the_readme_is_served(client):  # noqa: F811
    for url in _urls(README):
        parts = urlsplit(url)
        if f"{parts.scheme}://{parts.netloc}" != _CANONICAL_ORIGIN:
            assert parts.netloc == "agentskills.io", url
            continue
        if parts.path == "/mcp":
            (remote,) = json.loads((REPO_ROOT / "server.json").read_text())["remotes"]
            assert url == remote["url"]
            continue
        r = client.get(parts.path or "/", follow_redirects=False)
        assert r.status_code in (200, 307), url


def test_the_marketplace_offers_this_plugin():
    """One entry, pointing at the plugin folder. The entry's name has to be
    the manifest's, or the install fails with the plugin "not found in
    marketplace"; and it carries no version, since the manifest's wins and
    two would only disagree."""
    name = MARKETPLACE["name"]
    assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name) and ".." not in name
    assert name not in RESERVED_NAMES and not name.startswith(RESERVED_PREFIXES)
    assert MARKETPLACE["owner"]["name"].strip()
    assert MARKETPLACE["description"].strip()
    (entry,) = MARKETPLACE["plugins"]
    assert entry["name"] == MANIFEST["name"]
    assert entry["source"].startswith("./")
    assert (REPO_ROOT / entry["source"]).resolve() == PLUGIN_DIR.resolve()
    assert entry["description"] == MANIFEST["description"]
    assert "version" not in entry


def test_the_install_lines_name_the_repository_and_the_plugin():
    """`/plugin marketplace add` takes owner/repo and `/plugin install` takes
    plugin@marketplace, so the documents spell all three names out. Held to
    the address /source redirects to and to the two files."""
    repository = urlsplit(_SOURCE_URL).path.strip("/")
    install = f"{MANIFEST['name']}@{MARKETPLACE['name']}"
    for document in (REPO_ROOT / "README.md", REPO_ROOT / "USAGE.md", PLUGIN_DIR / "README.md"):
        text = document.read_text()
        added = re.findall(r"/plugin marketplace add (\S+)", text)
        assert added and set(added) == {repository}, document
        installed = re.findall(r"/plugin install (\S+)", text)
        assert installed and set(installed) == {install}, document
    named = re.findall(r"npx skills add (\S+)", README)
    assert named and set(named) == {repository}
