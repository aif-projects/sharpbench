from pathlib import Path

from agent_trust.harness.category import load_category

REPO_ROOT = Path(__file__).parent.parent


def test_web_search_category_loads():
    category = load_category(REPO_ROOT / "categories" / "web-search.yaml")
    assert category.name == "web-search"
    assert category.providers == ["brave", "tavily", "serper", "exa", "perplexity", "nimble"]
    assert len(category.tasks) == 50  # deliberate: suite size is published methodology


def test_task_suite_covers_required_types():
    category = load_category(REPO_ROOT / "categories" / "web-search.yaml")
    types = {t.task_type for t in category.tasks}
    assert {"factual", "recent", "niche", "multi-hop", "non-english"} <= types


def test_every_task_has_rubric_criteria():
    category = load_category(REPO_ROOT / "categories" / "web-search.yaml")
    for task in category.tasks:
        assert task.rubric.criteria, f"{task.id} has an empty rubric"
        assert task.input["query"].strip()


def test_task_ids_unique():
    category = load_category(REPO_ROOT / "categories" / "web-search.yaml")
    ids = [t.id for t in category.tasks]
    assert len(ids) == len(set(ids))


# --- category 3: code-execution ----------------------------------------------

def test_code_execution_category_loads():
    category = load_category(REPO_ROOT / "categories" / "code-execution.yaml")
    assert category.name == "code-execution"
    # runloop retired 2026-11-17 (the company wound down); adapter kept for history
    assert category.providers == ["e2b", "daytona", "modal"]
    assert len(category.tasks) == 20
    # published 2026-08-24 on the measured noise floor (PROJECT.md item 4)
    assert category.maturity == "published" and category.caveats
    assert category.quality.method == "rubric-checks"
    assert category.result_schema.body_field == "stdout"
    for task in category.tasks:
        assert task.rubric.checks, f"{task.id} declares no assertions"
        assert task.input["code"].strip(), f"{task.id} carries no code"
        assert not task.query  # code-execution declares code, not query


# --- category 2: scraping ---------------------------------------------------

def test_scraping_category_loads_with_input_blocks():
    category = load_category(REPO_ROOT / "categories" / "scraping.yaml")
    assert category.name == "scraping"
    assert category.providers == ["firecrawl", "jina", "scrapingbee", "brightdata", "nimble-extract"]
    for task in category.tasks:
        assert task.rubric.criteria, f"{task.id} has an empty rubric"
        assert task.input.get("url", "").startswith("http"), f"{task.id} needs a url"
        assert not task.query  # scraping declares url, not query


def test_scraping_targets_match_the_agreed_policy():
    """§6.1: public permissive pages only, no anti-bot commercial sites.

    The allowlist is the vetted-host record: every entry was checked for a
    permissive robots.txt and open licensing before being added (the 16-task
    expansion vetted the 2026-08-14 additions; gnu.org was checked and
    rejected — it 403s non-browser user agents). Extending the suite to a new
    host means vetting it and adding it here, deliberately.
    """
    category = load_category(REPO_ROOT / "categories" / "scraping.yaml")
    allowed = (
        "docs.python.org",
        "en.wikipedia.org",
        "rfc-editor.org",
        # vetted 2026-08-14 with the 16-task expansion:
        "developer.mozilla.org",
        "www.postgresql.org",
        "doc.rust-lang.org",
        "ja.wikipedia.org",
        "en.wikivoyage.org",
        "www.iana.org",
        "raw.githubusercontent.com",
    )
    for task in category.tasks:
        url = task.input["url"]
        assert any(host in url for host in allowed), f"{task.id} scrapes {url}, off-policy"


def test_category_loader_rejects_a_task_with_no_input(tmp_path):
    import pytest

    (tmp_path / "categories").mkdir()
    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks" / "bad.yaml").write_text(
        "id: x-001\ntype: factual\nrubric:\n  criteria: ['c']\n"
    )
    (tmp_path / "categories" / "c.yaml").write_text(
        "name: c\nproviders: [mock-fast]\ntask_glob: tasks/*.yaml\n"
    )
    with pytest.raises(ValueError, match="has no 'input' block"):
        load_category(tmp_path / "categories" / "c.yaml")


def test_maturity_defaults_to_published_and_rejects_unknown_values(tmp_path):
    import pytest

    (tmp_path / "categories").mkdir()
    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks" / "t.yaml").write_text(
        "id: x-001\ntype: factual\ninput:\n  query: q\nrubric:\n  criteria: ['c']\n"
    )
    cfg = tmp_path / "categories" / "c.yaml"
    base = "name: c\nproviders: [mock-fast]\ntask_glob: tasks/*.yaml\n"

    cfg.write_text(base)
    plain = load_category(cfg)
    assert plain.maturity == "published" and plain.caveats == []

    cfg.write_text(base + "maturity: preview\ncaveats: ['too few tasks']\n")
    preview = load_category(cfg)
    assert preview.maturity == "preview" and preview.caveats == ["too few tasks"]

    cfg.write_text(base + "maturity: beta\n")
    with pytest.raises(ValueError, match="unknown maturity"):
        load_category(cfg)


def test_shipped_categories_declare_their_publication_state():
    """Every shipped category is published and still carries its limits.
    scraping was a preview from launch until 2026-11-24 (Rishabh's sign-off
    once both recorded blockers had closed); what is not settled about it —
    the overlapping top pair above all — stays in its caveats."""
    scraping = load_category(REPO_ROOT / "categories" / "scraping.yaml")
    assert scraping.maturity == "published" and scraping.caveats
    assert any("not settled" in c for c in scraping.caveats)
    # firecrawl's latency steps up after the 2026-11-25 batch (cache pinned
    # off); while cached batches are in the window the page must say why
    assert any("cache" in c.lower() and "firecrawl" in c.lower() for c in scraping.caveats)

    web_search = load_category(REPO_ROOT / "categories" / "web-search.yaml")
    assert web_search.maturity == "published"

    # a maturity change is a publication decision, not a drive-by: this pin
    # makes any future flip a deliberate edit here too (published 2026-08-24
    # on the measured noise floor, Rishabh's call)
    code_execution = load_category(REPO_ROOT / "categories" / "code-execution.yaml")
    assert code_execution.maturity == "published" and code_execution.caveats
    # daytona's egress block is its restricted account tiers' policy, not
    # every account's (its documentation, read 2026-12-11); while the
    # network tasks are scored on such an account the page must say so
    assert any(
        "daytona" in c.lower() and "tier" in c.lower()
        for c in code_execution.caveats
    )
    assert any("latency" in c.lower() for c in web_search.caveats)


def test_result_schema_validates_what_adapters_return(tmp_path):
    """§4.1: a category declares its result shape, so adding a category is a
    YAML block rather than a new member of a Python union."""
    import pytest

    from agent_trust.harness.category import ResultSchema
    from agent_trust.harness.runner import normalize_results

    web = load_category(REPO_ROOT / "categories" / "web-search.yaml")
    scrape = load_category(REPO_ROOT / "categories" / "scraping.yaml")

    assert [f.name for f in web.result_schema.fields] == ["title", "url", "snippet"]
    assert web.result_schema.body_field is None       # snippets are short
    assert scrape.result_schema.body_field == "content"

    # adapters may return dataclasses; the contract is asdict() matches
    from agent_trust.harness.models import Document, SearchResult

    hits = normalize_results(
        [SearchResult(title="t", url="u", snippet="s")], web.result_schema
    )
    assert hits == [{"title": "t", "url": "u", "snippet": "s"}]
    docs = normalize_results(
        [Document(url="u", content="body", title="t", status_code=200)],
        scrape.result_schema,
    )
    assert docs[0]["content"] == "body"

    # a missing required field is an adapter bug and must not reach the judge
    with pytest.raises(ValueError, match="missing required field 'snippet'"):
        normalize_results([{"title": "t", "url": "u"}], web.result_schema)
    with pytest.raises(ValueError, match="undeclared fields"):
        normalize_results([{"title": "t", "url": "u", "snippet": "s", "x": 1}], web.result_schema)
    with pytest.raises(ValueError, match="should be integer"):
        normalize_results(
            [{"url": "u", "content": "c", "status_code": "200"}], scrape.result_schema
        )
    # optional fields may be absent or null
    assert normalize_results([{"url": "u", "content": "c"}], scrape.result_schema)

    # no schema declared -> nothing to validate against, anything passes
    assert normalize_results([{"whatever": 1}], ResultSchema()) == [{"whatever": 1}]


def test_result_schema_rejects_a_malformed_declaration(tmp_path):
    import pytest

    (tmp_path / "categories").mkdir()
    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks" / "t.yaml").write_text(
        "id: x-001\ntype: factual\ninput:\n  query: q\nrubric:\n  criteria: ['c']\n"
    )
    cfg = tmp_path / "categories" / "c.yaml"
    base = "name: c\nproviders: [mock-fast]\ntask_glob: tasks/*.yaml\n"

    cfg.write_text(base + "result_schema:\n  fields:\n    - {name: a, type: blob}\n")
    with pytest.raises(ValueError, match="unknown type"):
        load_category(cfg)

    cfg.write_text(
        base + "result_schema:\n  fields:\n"
        "    - {name: a, render: body}\n    - {name: b, render: body}\n"
    )
    with pytest.raises(ValueError, match="at most one field"):
        load_category(cfg)


def test_task_input_is_declared_and_validated(tmp_path):
    """§4.2: the harness stops privileging web-search's field names. A task
    carries `input`, the category says which keys belong in it, and a typo
    fails at load with the task's id rather than as an adapter KeyError
    mid-batch — or a silently empty query the judge scores anyway."""
    import pytest

    web = load_category(REPO_ROOT / "categories" / "web-search.yaml")
    scrape = load_category(REPO_ROOT / "categories" / "scraping.yaml")
    assert web.task_input.required == ("query",)
    assert web.task_input.optional == ("language",)
    assert scrape.task_input.required == ("url",)

    # tasks carry everything in `input`; no category-specific attributes
    assert all(t.input.get("query") for t in web.tasks)
    assert all(t.input["url"].startswith("http") for t in scrape.tasks)
    assert not hasattr(scrape.tasks[0], "language")

    (tmp_path / "categories").mkdir()
    (tmp_path / "tasks").mkdir()
    cfg = tmp_path / "categories" / "c.yaml"
    task = tmp_path / "tasks" / "t.yaml"
    base = (
        "name: c\nproviders: [mock-fast]\ntask_glob: tasks/*.yaml\n"
        "task_input:\n  required: [query]\n  optional: [language]\n"
    )

    task.write_text("id: x-001\ntype: factual\ninput:\n  quesry: typo\nrubric:\n  criteria: ['c']\n")
    cfg.write_text(base)
    with pytest.raises(ValueError, match=r"x-001 is missing required input \['query'\]"):
        load_category(cfg)

    task.write_text(
        "id: x-001\ntype: factual\ninput:\n  query: q\n  langauge: en\nrubric:\n  criteria: ['c']\n"
    )
    with pytest.raises(ValueError, match=r"x-001 has undeclared input \['langauge'\]"):
        load_category(cfg)

    # an empty required value is as broken as an absent one
    task.write_text("id: x-001\ntype: factual\ninput:\n  query: ''\nrubric:\n  criteria: ['c']\n")
    with pytest.raises(ValueError, match="missing required input"):
        load_category(cfg)

    # a category that declares nothing validates nothing
    task.write_text("id: x-001\ntype: factual\ninput:\n  anything: 1\nrubric:\n  criteria: ['c']\n")
    cfg.write_text("name: c\nproviders: [mock-fast]\ntask_glob: tasks/*.yaml\n")
    assert load_category(cfg).tasks[0].input == {"anything": 1}


def test_a_falsy_required_input_is_a_value_not_an_absence(tmp_path):
    """0 and false are values a numeric task input may legitimately carry —
    only absent, null, and blank-string inputs count as missing."""
    (tmp_path / "categories").mkdir()
    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks" / "t.yaml").write_text(
        "id: x-001\ntype: factual\ninput:\n  page: 0\nrubric:\n  criteria: ['c']\n"
    )
    cfg = tmp_path / "categories" / "c.yaml"
    cfg.write_text(
        "name: c\nproviders: [mock-fast]\ntask_glob: tasks/*.yaml\n"
        "task_input:\n  required: [page]\n"
    )
    assert load_category(cfg).tasks[0].input == {"page": 0}
