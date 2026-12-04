"""Category loading: a category is a config file plus a task suite."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from agent_trust.harness.models import Rubric, Task

MATURITIES = ("published", "preview")

# How a category's quality axis is measured (§4.4). The field was in the schema
# from the start and read by nothing, so every category was LLM-judged whatever
# it declared; `build_judge` now dispatches on it.
QUALITY_METHODS = ("llm-judge", "rubric-checks", "hybrid")

_TYPES: dict[str, type | tuple[type, ...]] = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
}


@dataclass(frozen=True)
class TaskInputSchema:
    """Which keys a task of this category must and may carry (§4.2).

    Declaring them means a typo in a task file fails at load time with the
    task's name, rather than surfacing as an adapter KeyError mid-batch or —
    worse — as a silently empty query the judge scores anyway.
    """

    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()

    def validate(self, task_id: str, task_input: dict[str, Any]) -> None:
        if not self.required and not self.optional:
            return

        def blank(value: Any) -> bool:
            # Absent, null, or a blank string is missing; a legitimately falsy
            # value (0, false) that a numeric task input may carry is not.
            return value is None or (isinstance(value, str) and not value.strip())

        missing = [key for key in self.required if blank(task_input.get(key))]
        if missing:
            raise ValueError(f"Task {task_id} is missing required input {missing}")
        unknown = set(task_input) - set(self.required) - set(self.optional)
        if unknown:
            raise ValueError(
                f"Task {task_id} has undeclared input {sorted(unknown)};"
                f" declared: {sorted({*self.required, *self.optional})}"
            )


@dataclass(frozen=True)
class ResultField:
    name: str
    type: str = "string"
    optional: bool = False
    # "body" marks the one long free-text field the judge truncates. Search
    # snippets are short and need no such marking; a scraped page or an OCR
    # extraction is the whole point of the run and can be enormous.
    render: str | None = None


@dataclass(frozen=True)
class ResultSchema:
    """What one element of `results` looks like, declared by the category.

    Replaces the `SearchResult | Document` union: a new category is a new YAML
    block, not a new Python type. Adapters may still build dataclasses for
    readability — the contract is that `asdict()` of what they return matches
    the fields declared here.
    """

    fields: tuple[ResultField, ...] = ()

    @property
    def body_field(self) -> str | None:
        for field_ in self.fields:
            if field_.render == "body":
                return field_.name
        return None

    def validate(self, item: dict[str, Any]) -> None:
        """Raise ValueError describing the first problem. Called once per run in
        the runner, so an adapter bug is recorded as an `error` row rather than
        reaching the judge as silent garbage."""
        if not self.fields:
            return
        declared = {f.name for f in self.fields}
        unknown = set(item) - declared
        if unknown:
            raise ValueError(f"result has undeclared fields {sorted(unknown)}")
        for field_ in self.fields:
            if field_.name not in item or item[field_.name] is None:
                if not field_.optional:
                    raise ValueError(f"result is missing required field {field_.name!r}")
                continue
            expected = _TYPES.get(field_.type)
            if expected and not isinstance(item[field_.name], expected):
                raise ValueError(
                    f"field {field_.name!r} should be {field_.type},"
                    f" got {type(item[field_.name]).__name__}"
                )


def _load_result_schema(data: dict[str, Any]) -> ResultSchema:
    raw = (data.get("result_schema") or {}).get("fields") or []
    fields = []
    for entry in raw:
        if "name" not in entry:
            raise ValueError(f"result_schema field is missing 'name': {entry!r}")
        if entry.get("type", "string") not in _TYPES:
            raise ValueError(
                f"result_schema field {entry['name']!r} has unknown type"
                f" {entry['type']!r}. Known: {', '.join(sorted(_TYPES))}"
            )
        fields.append(
            ResultField(
                name=entry["name"],
                type=entry.get("type", "string"),
                optional=bool(entry.get("optional", False)),
                render=entry.get("render"),
            )
        )
    bodies = [f.name for f in fields if f.render == "body"]
    if len(bodies) > 1:
        raise ValueError(f"at most one field may be render: body, got {bodies}")
    return ResultSchema(fields=tuple(fields))


@dataclass(frozen=True)
class QualityConfig:
    """The `scoring.quality` block, parsed and validated.

    `checks_weight` is the hybrid blend: the share of quality that comes from
    the deterministic assertions, with the remainder from the LLM judge. It is
    rejected outright on the other two methods rather than ignored — a declared
    weight that nothing reads is precisely the failure this section fixes.
    """

    method: str = "llm-judge"
    judge_model: str = "claude-opus-5"
    judge_prompt_version: str = "v1"
    checks_weight: float = 0.5


def _load_quality(data: dict[str, Any], tasks: list[Task], name: str) -> QualityConfig:
    raw = (data.get("scoring") or {}).get("quality") or {}
    method = raw.get("method", "llm-judge")
    if method not in QUALITY_METHODS:
        raise ValueError(
            f"Category {name!r} declares unknown quality method {method!r}."
            f" Known: {', '.join(QUALITY_METHODS)}"
        )

    if "checks_weight" in raw and method != "hybrid":
        raise ValueError(
            f"Category {name!r} sets checks_weight on method {method!r},"
            " which does not blend. Use method: hybrid, or drop the weight."
        )
    weight = float(raw.get("checks_weight", 0.5))
    if not 0.0 < weight < 1.0:
        # 0 or 1 is a different method spelled confusingly; say so.
        raise ValueError(
            f"Category {name!r} has checks_weight {weight}, which must be"
            " between 0 and 1 exclusive — use method llm-judge or rubric-checks"
            " for the endpoints."
        )

    # A method that runs the LLM judge scores against rubric criteria, so every
    # task must declare some — an empty rubric would be judged against nothing
    # and the score would mean nothing. Under rubric-checks no model runs, so
    # criteria are not demanded as dead weight there.
    if method in ("llm-judge", "hybrid"):
        no_criteria = [t.id for t in tasks if not t.rubric.criteria]
        if no_criteria:
            raise ValueError(
                f"Category {name!r} uses method {method!r}, whose LLM judge"
                f" needs rubric criteria, but these tasks declare none:"
                f" {no_criteria}"
            )

    # A method that needs assertions must have them, and the load is where that
    # is cheap to find out: the alternative is a paid batch that scores every
    # provider 0.0 on quality and looks like a provider outage.
    if method == "rubric-checks":
        bare = [t.id for t in tasks if not t.rubric.checks]
        if bare:
            raise ValueError(
                f"Category {name!r} uses method rubric-checks, but these tasks"
                f" declare no must_contain/must_not_contain: {bare}"
            )
    elif method == "hybrid" and not any(t.rubric.checks for t in tasks):
        raise ValueError(
            f"Category {name!r} uses method hybrid, but no task declares"
            " must_contain/must_not_contain — nothing would be blended in."
        )

    return QualityConfig(
        method=method,
        judge_model=raw.get("judge_model", "claude-opus-5"),
        judge_prompt_version=raw.get("judge_prompt_version", "v1"),
        checks_weight=weight,
    )


@dataclass(frozen=True)
class Category:
    name: str
    providers: list[str]
    tasks: list[Task]
    scoring: dict[str, Any]
    # Publication state, declared in the YAML. A category is queryable through
    # the API the moment its file exists, so "preview" has to travel with every
    # response — otherwise a caller gets a four-task ranking that looks exactly
    # like a fifty-task one. Defaults to published: saying nothing means the
    # category has been through the methodology checklist.
    maturity: str = "published"
    caveats: list[str] = field(default_factory=list)
    result_schema: ResultSchema = field(default_factory=ResultSchema)
    task_input: TaskInputSchema = field(default_factory=TaskInputSchema)
    # Parsed `scoring.quality`. The raw `scoring` dict above stays as-is —
    # scores.py still reads weights and reference scales straight out of it.
    quality: QualityConfig = field(default_factory=QualityConfig)


def load_task(path: Path) -> Task:
    data = yaml.safe_load(path.read_text())
    try:
        rubric_data = data["rubric"]
        task = Task(
            id=data["id"],
            task_type=data["type"],
            rubric=Rubric(
                # Optional here, validated per quality method in _load_quality:
                # criteria feed only the LLM judge, so a pure rubric-checks
                # category needs none, while llm-judge/hybrid require them on
                # every task.
                criteria=list(rubric_data.get("criteria", ())),
                expected_answer=rubric_data.get("expected_answer"),
                must_contain=tuple(rubric_data.get("must_contain", ())),
                must_not_contain=tuple(rubric_data.get("must_not_contain", ())),
            ),
            input=dict(data.get("input", {})),
        )
    except KeyError as e:
        raise ValueError(f"Task file {path} is missing required field {e}") from e

    if not task.input:
        raise ValueError(f"Task file {path} has no 'input' block")
    # A blank assertion is a substring of everything, so it would pass on every
    # run and quietly raise the task's score. Typo-shaped, silent, and it
    # inflates a published number — reject it where it is written.
    if any(not str(check).strip() for check in task.rubric.checks):
        raise ValueError(
            f"Task file {path} has a blank must_contain/must_not_contain entry;"
            " a blank assertion matches everything"
        )
    return task


def load_category(config_path: str | Path, repo_root: str | Path | None = None) -> Category:
    config_path = Path(config_path)
    root = Path(repo_root) if repo_root else config_path.parent.parent
    data = yaml.safe_load(config_path.read_text())

    task_paths = sorted(root.glob(data["task_glob"]))
    if not task_paths:
        raise ValueError(f"No task files match {data['task_glob']!r} under {root}")
    tasks = [load_task(p) for p in task_paths]

    task_ids = [t.id for t in tasks]
    dupes = {tid for tid in task_ids if task_ids.count(tid) > 1}
    if dupes:
        raise ValueError(f"Duplicate task ids in suite: {sorted(dupes)}")

    raw_input_schema = data.get("task_input") or {}
    task_input = TaskInputSchema(
        required=tuple(raw_input_schema.get("required", ())),
        optional=tuple(raw_input_schema.get("optional", ())),
    )
    for task in tasks:
        task_input.validate(task.id, task.input)

    maturity = data.get("maturity", "published")
    if maturity not in MATURITIES:
        raise ValueError(
            f"Category {data['name']!r} declares unknown maturity {maturity!r}."
            f" Known: {', '.join(MATURITIES)}"
        )

    return Category(
        name=data["name"],
        providers=list(data["providers"]),
        tasks=tasks,
        scoring=data.get("scoring", {}),
        maturity=maturity,
        caveats=list(data.get("caveats", [])),
        result_schema=_load_result_schema(data),
        task_input=task_input,
        quality=_load_quality(data, tasks, data["name"]),
    )
