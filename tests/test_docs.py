"""README.md and USAGE.md are what a newcomer acts on before reading any code,
and nothing at runtime reads them, so nothing notices when they stop being
true. A review as a public user found the README giving no Python version
(the install fails on the Python macOS ships) and a status line that had to
be checked by hand against the suites. These hold the claims that can be
checked to the files they describe."""

import re
import tomllib
from pathlib import Path

from agent_trust.harness.category import load_category

REPO_ROOT = Path(__file__).parent.parent
DOCUMENTS = ("README.md", "USAGE.md")


def _text(name: str) -> str:
    return " ".join((REPO_ROOT / name).read_text().split())


def test_setup_states_the_python_version_the_package_requires():
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]
    floor = project["requires-python"].removeprefix(">=")
    assert f"Python {floor} or newer" in _text("README.md")


def test_category_sizes_in_the_documents_match_the_suites():
    sized = re.compile(r"(web-search|scraping|code-execution) \((\d+) providers, (\d+) tasks")
    for name in DOCUMENTS:
        claims = sized.findall(_text(name))
        assert {c[0] for c in claims} == {"web-search", "scraping", "code-execution"}, name
        for category_name, providers, tasks in claims:
            category = load_category(REPO_ROOT / "categories" / f"{category_name}.yaml")
            assert (int(providers), int(tasks)) == (
                len(category.providers),
                len(category.tasks),
            ), f"{name} describes {category_name} as {providers} providers, {tasks} tasks"


def test_the_weight_presets_the_readme_names_are_the_ones_on_the_page():
    # The README once told a reader to press one named preset and watch first
    # place change. Whether it does depends on the night's numbers, so that
    # promise cannot be held and is gone; the names can be, to the page.
    source = (REPO_ROOT / "src/agent_trust/reporting/html_report.py").read_text()
    block = source[source.index("const PRESETS = {") :]
    on_page = set(re.findall(r'"([^"]+)":', block[: block.index("};")]))
    passage = _text("README.md")
    passage = passage[passage.index("**Or just look:**") :]
    named = set(re.findall(r'"([^"]+)"', passage[: passage.index("###")]))
    assert named and named == on_page - {"Published weights"}


def test_the_documents_name_the_judge_model_the_categories_declare():
    declared = set()
    for path in (REPO_ROOT / "categories").glob("*.yaml"):
        quality = load_category(path).quality
        if quality.method != "rubric-checks":
            declared.add(quality.judge_model)
    for name in DOCUMENTS:
        named = set(re.findall(r"`(claude-[a-z0-9.-]+)`", _text(name)))
        assert named and named <= declared, f"{name} names {named}, categories use {declared}"
