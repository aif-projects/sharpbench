"""§4.4: quality is measured by the instrument the category declares.

`scoring.quality.method` sat in every category YAML and was read by nothing, so
everything was LLM-judged whatever it said. These pin the dispatch, the
deterministic scorer under it, and the two ways a blend can lie about itself.
"""

from pathlib import Path

import pytest
import yaml

from agent_trust.harness.category import (
    QualityConfig,
    ResultField,
    ResultSchema,
    load_category,
)
from agent_trust.harness.models import Rubric, Task
from agent_trust.scoring.checks import extracted_text, normalize, run_checks
from agent_trust.scoring.judge import (
    HybridJudge,
    Judgment,
    RubricCheckJudge,
    build_judge,
    checks_fingerprint,
)

REPO_ROOT = Path(__file__).parent.parent

PAGE_SCHEMA = ResultSchema(
    fields=(
        ResultField(name="url"),
        ResultField(name="content", render="body"),
    )
)


def _task(task_id="t-1", must_contain=(), must_not_contain=(), **input_kw) -> Task:
    return Task(
        id=task_id,
        task_type="static-docs",
        rubric=Rubric(
            criteria=["something a model has to weigh"],
            must_contain=tuple(must_contain),
            must_not_contain=tuple(must_not_contain),
        ),
        input=input_kw or {"url": "https://example.test/doc"},
    )


def _page(content: str) -> list[dict]:
    return [{"url": "https://example.test/doc", "content": content}]


class StubLLM:
    """Stands in for AnthropicJudge — the suite never calls an API."""

    model = "stub-model"
    prompt_version = "v9"

    def __init__(self, score=0.5, reasoning="stub reasoning"):
        self._judgment = Judgment(score=score, reasoning=reasoning)
        self.calls = 0

    def judge(self, task, results, run_date):
        self.calls += 1
        return self._judgment


# --- the deterministic scorer ----------------------------------------------

def test_all_assertions_pass():
    outcome = run_checks(
        _task(must_contain=["sqlite3.connect", "Cursor objects"]).rubric,
        _page("The sqlite3.connect function returns a Connection. Cursor objects fetch."),
        PAGE_SCHEMA,
    )
    assert outcome.score == 1.0
    assert (outcome.passed, outcome.asserted) == (2, 2)


def test_score_is_the_fraction_that_passed_and_names_what_failed():
    outcome = run_checks(
        _task(must_contain=["sqlite3.connect", "wholly absent phrase"]).rubric,
        _page("The sqlite3.connect function returns a Connection."),
        PAGE_SCHEMA,
    )
    assert outcome.score == 0.5
    assert "wholly absent phrase" in outcome.reasoning
    assert "sqlite3.connect" not in outcome.reasoning  # only failures are named


def test_must_not_contain_catches_navigation_chrome():
    outcome = run_checks(
        _task(must_contain=["real body text"], must_not_contain=["Skip to content"]).rubric,
        _page("Skip to content. real body text follows."),
        PAGE_SCHEMA,
    )
    assert outcome.score == 0.5
    assert "Present but excluded" in outcome.reasoning


def test_line_wrapping_in_the_source_does_not_fail_an_assertion():
    """The page's formatting is not the provider's extraction quality."""
    outcome = run_checks(
        _task(must_contain=["status codes and their names"]).rubric,
        _page("A table of status codes\n   and their names follows."),
        PAGE_SCHEMA,
    )
    assert outcome.score == 1.0


def test_checks_are_case_insensitive():
    outcome = run_checks(
        _task(must_contain=["CONNECT()"]).rubric, _page("connect() opens a db"), PAGE_SCHEMA
    )
    assert outcome.score == 1.0


def test_zero_results_fails_every_assertion_and_says_so():
    outcome = run_checks(_task(must_contain=["anything"]).rubric, [], PAGE_SCHEMA)
    assert outcome.score == 0.0
    assert "no checkable output" in outcome.reasoning


def test_an_empty_extraction_gets_no_credit_for_exclusions():
    """`must_not_contain` passes vacuously on empty text — that would hand a
    total extraction failure partial credit on quality."""
    rubric = _task(must_contain=["body text"], must_not_contain=["nav chrome"]).rubric
    assert run_checks(rubric, [], PAGE_SCHEMA).score == 0.0
    # a result whose body came back empty is the same failure
    assert run_checks(rubric, _page(""), PAGE_SCHEMA).score == 0.0
    assert run_checks(rubric, _page("   \n  "), PAGE_SCHEMA).score == 0.0


def test_a_task_with_no_assertions_yields_none_not_zero():
    """None means 'no deterministic signal' — hybrid must not blend in a 0.0."""
    assert run_checks(_task().rubric, _page("anything at all"), PAGE_SCHEMA) is None


def test_text_comes_from_the_declared_body_field():
    text = extracted_text(_page("the body"), PAGE_SCHEMA)
    assert "the body" in text
    assert "example.test" not in text  # url is not the body


def test_text_falls_back_to_every_string_field_without_a_body():
    """A search category marks no body, so titles and snippets are assertable."""
    schema = ResultSchema(
        fields=(ResultField(name="title"), ResultField(name="snippet"))
    )
    text = extracted_text(
        [{"title": "Eiffel Tower", "snippet": "completed in 1889"}], schema
    )
    assert "eiffel tower" in normalize(text)
    assert "1889" in text


# --- dispatch ---------------------------------------------------------------

def _category(tmp_path: Path, method: str, tasks: list[dict], **quality) -> Path:
    (tmp_path / "categories").mkdir(exist_ok=True)
    (tmp_path / "tasks").mkdir(exist_ok=True)
    for index, task in enumerate(tasks):
        (tmp_path / "tasks" / f"t{index}.yaml").write_text(yaml.safe_dump(task))
    config = tmp_path / "categories" / "c.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "name": "c",
                "providers": ["mock-fast"],
                "task_glob": "tasks/*.yaml",
                "task_input": {"required": ["url"]},
                "result_schema": {
                    "fields": [
                        {"name": "url", "type": "string"},
                        {"name": "content", "type": "string", "render": "body"},
                    ]
                },
                "scoring": {"quality": {"method": method, **quality}},
            }
        )
    )
    return config


def _task_yaml(task_id="t-1", **rubric_extra) -> dict:
    return {
        "id": task_id,
        "type": "static-docs",
        "input": {"url": "https://example.test/doc"},
        "rubric": {"criteria": ["weigh this"], **rubric_extra},
    }


def test_llm_judge_categories_are_untouched(tmp_path):
    config = _category(tmp_path, "llm-judge", [_task_yaml()])
    stub = StubLLM()
    judge = build_judge(load_category(config), llm_factory=lambda q, c: stub)
    assert judge is stub


def test_rubric_checks_builds_a_judge_that_needs_no_model(tmp_path):
    config = _category(tmp_path, "rubric-checks", [_task_yaml(must_contain=["hello"])])
    # no llm_factory: a rubric-checks category must never construct an LLM
    judge = build_judge(load_category(config))
    assert isinstance(judge, RubricCheckJudge)
    assert judge.model == "rubric-checks"
    judgment = judge.judge(_task(must_contain=["hello"]), _page("hello there"), "2026-08-04")
    assert judgment.score == 1.0


def test_hybrid_blends_at_the_declared_weight(tmp_path):
    config = _category(
        tmp_path, "hybrid", [_task_yaml(must_contain=["present"])], checks_weight=0.25
    )
    stub = StubLLM(score=0.0)
    judge = build_judge(load_category(config), llm_factory=lambda q, c: stub)
    assert isinstance(judge, HybridJudge)
    # checks 1.0 at 25%, llm 0.0 at 75%
    judgment = judge.judge(
        _task(must_contain=["present"]), _page("present in the body"), "2026-08-04"
    )
    assert judgment.score == pytest.approx(0.25)
    assert stub.calls == 1
    assert "Checks 1.00 (25% of quality)" in judgment.reasoning
    assert "stub reasoning" in judgment.reasoning


def test_hybrid_falls_back_to_the_llm_when_a_task_has_no_assertions(tmp_path):
    """Blending a 0.0 for an absent check would read as a provider failure."""
    config = _category(
        tmp_path,
        "hybrid",
        [_task_yaml("t-1", must_contain=["x"]), _task_yaml("t-2")],
        checks_weight=0.5,
    )
    stub = StubLLM(score=0.8)
    judge = build_judge(load_category(config), llm_factory=lambda q, c: stub)
    judgment = judge.judge(_task("t-2"), _page("no assertions on this task"), "2026-08-04")
    assert judgment.score == 0.8
    assert "No deterministic checks" in judgment.reasoning


def test_hybrid_records_one_blended_row_not_one_per_component(tmp_path):
    """Two rows would be averaged downstream, silently overriding the weight."""
    config = _category(
        tmp_path, "hybrid", [_task_yaml(must_contain=["present"])], checks_weight=0.25
    )
    judge = build_judge(load_category(config), llm_factory=lambda q, c: StubLLM())
    assert isinstance(judge.judge(_task(must_contain=["present"]), _page("present"), "d"), Judgment)
    assert judge.model == "hybrid:stub-model+rubric-checks"
    assert judge.prompt_version.startswith("v9+checks-")


def test_rubric_checks_tasks_need_no_criteria(tmp_path):
    """Criteria feed only the LLM judge. Demanding placeholder criteria on
    every task of a pure-checks category (OCR's shape) would be dead weight
    that nothing ever reads."""
    task = _task_yaml(must_contain=["hello"])
    task["rubric"].pop("criteria")
    config = _category(tmp_path, "rubric-checks", [task])
    category = load_category(config)
    assert category.tasks[0].rubric.criteria == []
    judge = build_judge(category)
    judgment = judge.judge(category.tasks[0], _page("hello there"), "2026-08-04")
    assert judgment.score == 1.0


@pytest.mark.parametrize("method", ["llm-judge", "hybrid"])
def test_llm_judged_tasks_must_carry_criteria(tmp_path, method):
    """Both methods run the LLM against the rubric criteria, so a task without
    any would be judged against nothing — fail at load, naming the task."""
    task = _task_yaml(must_contain=["x"])
    task["rubric"].pop("criteria")
    quality = {"checks_weight": 0.5} if method == "hybrid" else {}
    config = _category(tmp_path, method, [task], **quality)
    with pytest.raises(ValueError, match=r"needs rubric criteria.*\['t-1'\]"):
        load_category(config)


# --- configuration is validated at load, not mid-batch ----------------------

def test_a_blank_assertion_is_rejected_at_load(tmp_path):
    """It is a substring of everything, so it would pass on every run."""
    config = _category(
        tmp_path, "rubric-checks", [_task_yaml(must_contain=["real thing", "  "])]
    )
    with pytest.raises(ValueError, match="blank"):
        load_category(config)


def test_unknown_method_names_the_known_ones(tmp_path):
    config = _category(tmp_path, "vibes", [_task_yaml()])
    with pytest.raises(ValueError, match="unknown quality method 'vibes'"):
        load_category(config)


def test_rubric_checks_without_assertions_fails_at_load(tmp_path):
    """Otherwise every provider scores 0.0 and it looks like an outage."""
    config = _category(tmp_path, "rubric-checks", [_task_yaml("t-1")])
    with pytest.raises(ValueError, match=r"declare no must_contain.*\['t-1'\]"):
        load_category(config)


def test_hybrid_with_no_assertions_anywhere_fails_at_load(tmp_path):
    config = _category(tmp_path, "hybrid", [_task_yaml()], checks_weight=0.4)
    with pytest.raises(ValueError, match="no task declares"):
        load_category(config)


def test_checks_weight_on_a_method_that_cannot_blend_is_rejected(tmp_path):
    """A declared weight nothing reads is the bug this whole section fixes."""
    config = _category(tmp_path, "llm-judge", [_task_yaml()], checks_weight=0.4)
    with pytest.raises(ValueError, match="does not blend"):
        load_category(config)


@pytest.mark.parametrize("weight", [0.0, 1.0, 1.5])
def test_degenerate_blend_weights_are_rejected(tmp_path, weight):
    config = _category(
        tmp_path, "hybrid", [_task_yaml(must_contain=["x"])], checks_weight=weight
    )
    with pytest.raises(ValueError, match="checks_weight"):
        load_category(config)


# --- versioning -------------------------------------------------------------

def test_editing_an_assertion_changes_the_version():
    """So the affected runs come back as unjudged instead of keeping a stale score."""
    before = checks_fingerprint([_task(must_contain=["one"])])
    after = checks_fingerprint([_task(must_contain=["one", "two"])])
    assert before != after


def test_the_fingerprint_is_order_independent():
    a = checks_fingerprint([_task("t-1", must_contain=["x"]), _task("t-2", must_contain=["y"])])
    b = checks_fingerprint([_task("t-2", must_contain=["y"]), _task("t-1", must_contain=["x"])])
    assert a == b


# --- the shipped categories -------------------------------------------------

def test_shipped_categories_declare_a_known_method():
    for name in ("web-search", "scraping", "code-execution"):
        category = load_category(REPO_ROOT / "categories" / f"{name}.yaml")
        assert category.quality.method in ("llm-judge", "rubric-checks", "hybrid")


def test_code_execution_ships_with_the_deterministic_judge():
    """The first real user of the §4.4 dispatch: no llm_factory is supplied,
    so this fails if the category would construct an LLM judge at all."""
    category = load_category(REPO_ROOT / "categories" / "code-execution.yaml")
    judge = build_judge(category)
    assert isinstance(judge, RubricCheckJudge)
    assert judge.prompt_version.startswith("checks-")


def test_quality_config_defaults_to_the_llm_judge():
    """A category saying nothing keeps today's behavior."""
    assert QualityConfig().method == "llm-judge"
