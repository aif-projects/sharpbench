import asyncio
import json
import re
from pathlib import Path

import pytest

from agent_trust.harness.category import load_category
from agent_trust.harness.runner import run_batch
from agent_trust.harness.store import RunStore
from agent_trust.providers import build_adapter
from agent_trust.reporting.html_report import build_payload, render_report
from agent_trust.scoring.judge import judge_batch
from test_scoring import FakeJudge

REPO_ROOT = Path(__file__).parent.parent

# "Self-contained" is a claim about *resource references* — the rendered page
# must not pull a script, font, stylesheet or image off a host, and must not
# call back to one. It is not a claim that the characters "https://" never
# appear: the embedded payload carries provider result URLs, and the JS carries
# a scheme-stripping regex plus comments about it. Scanning for the bare scheme
# meant maintaining a growing exemption list ("https://example.com", "https://x")
# and still failing on a *comment* that quoted the scheme, which is a false
# alarm on a page that fetches nothing. So match the constructs that fetch.
_REMOTE = r"""["']?(?:https?:)?//"""
EXTERNAL_REFERENCE = re.compile(
    "|".join(
        (
            rf"\b(?:src|href|data|poster|srcset|action|formaction)\s*=\s*{_REMOTE}",
            rf"url\(\s*{_REMOTE}",
            r"@import\b",
            r"\bfetch\s*\(",
            r"\bXMLHttpRequest\b",
            r"\bimportScripts\s*\(",
            r"\bnew\s+(?:WebSocket|EventSource)\b",
            r"\bnavigator\.sendBeacon\b",
        )
    ),
    re.IGNORECASE,
)


@pytest.fixture
def category():
    return load_category(REPO_ROOT / "categories" / "web-search.yaml")


@pytest.fixture
def store_and_batch(category, tmp_path):
    store = RunStore(tmp_path / "runs.db")
    adapters = [build_adapter(n) for n in ("mock-fast", "mock-slow", "mock-flaky")]
    result = asyncio.run(run_batch(category, adapters, store, timeout_s=5))
    judge_batch(store, result.batch_id, {t.id: t for t in category.tasks}, FakeJudge())
    yield store, result.batch_id
    store.close()


def test_payload_is_complete(category, store_and_batch):
    store, batch_id = store_and_batch
    payload = build_payload(store, batch_id, category)
    assert payload["batch"]["id"] == batch_id
    assert len(payload["providers"]) == 3
    assert len(payload["tasks"]) == len(category.tasks)
    assert payload["weights"]["quality"] == 0.5
    # every judged (task, provider) cell carries score + reasoning
    ok_cells = sum(len(v) for v in payload["grid"].values())
    assert ok_cells == payload["judge"]["judgments"] > 0
    for cells in payload["grid"].values():
        for cell in cells.values():
            assert 0.0 <= cell["score"] <= 1.0
            assert cell["reasoning"]


def test_report_embeds_data_and_is_self_contained(category, store_and_batch):
    store, batch_id = store_and_batch
    html = render_report(store, batch_id, category)

    match = re.search(r"const DATA = (\{.*?\});\n", html, re.DOTALL)
    assert match, "embedded DATA payload not found"
    embedded = json.loads(match.group(1))
    assert embedded["batch"]["id"] == batch_id

    for provider in ("mock-fast", "mock-slow", "mock-flaky"):
        assert provider in html
    # interactive weighting + audit-trail sections present
    assert 'id="weights"' in html and "Cost-sensitive" in html
    assert 'id="heat"' in html and 'id="reasoning"' in html
    # self-contained: nothing on the page causes a network request
    found = EXTERNAL_REFERENCE.search(html)
    assert not found, (
        f"report references an external resource: {html[found.start() - 40:found.end() + 40]!r}"
        if found
        else ""
    )
    # internal links are not external references and must survive the check
    assert 'href="/llms.txt"' in html


def test_hero_carries_the_neutrality_line(category, store_and_batch):
    """The independence argument converts skeptics when spoken (site-feedback
    session 2026-08-20) — the landing view states it where a cold visitor
    lands instead of leaving it to /about and conversation. Since the verdict
    redesign (2026-11-24) it sits directly under the answer it qualifies:
    after the picks and ahead of the ranking — never down in the footer."""
    store, batch_id = store_and_batch
    siblings = [{"name": "web-search", "maturity": "published", "providers": 5}]
    page = render_report(store, batch_id, category, siblings=siblings)
    body = page[page.index('<div class="wrap">'):]
    assert 'class="trust"' in body
    assert "No provider pays" in body
    assert 'href="/about"' in body
    assert body.index('id="picks"') < body.index('class="trust"') < body.index('id="ranking"')
    # the standalone file has no hero and no sibling pages to link to
    solo = render_report(store, batch_id, category)
    assert "No provider pays" not in solo


def test_weights_block_states_the_zero_sum_rule(category, store_and_batch):
    """F-12, second pass: sliders are independent — a drag reads positions and
    normalizes in the math (`readSliders`), never writing the other three
    back; only presets and initial load position the sliders (`setWeights`).
    The rule is stated at the block itself, ahead of the sliders it explains:
    the share beside each label is the effective weight, zero-sum even though
    the positions are not."""
    store, batch_id = store_and_batch
    html = render_report(store, batch_id, category)
    assert "always total 100%" in html
    assert "effective weight" in html
    assert html.index('class="whint"') < html.index('id="weights"')
    # dragging goes through readSliders, which does not reposition sliders;
    # positions are written only by setWeights (presets, initial load)
    assert 'addEventListener("input", readSliders)' in html
    assert html.count('.value = Math.round(') == 1  # setWeights only
    # the all-zero guard input still reaches the panels as all-zero weights
    assert "total ? raw[x] / total : 0" in html


def test_agent_cta_carries_the_plain_prompt_invocation(category, store_and_batch):
    """F-13: next to the MCP install command sits a natural-language line an
    operator can paste into an agent's prompt — the zero-setup path. Like the
    install command it is built client-side (it needs the page's origin), so
    this pins the script, not rendered DOM. Since the declutter pass
    (2026-11-24) both live in the use section only, as cards side by side;
    the landing view reaches them through the masthead button."""
    store, batch_id = store_and_batch
    html = render_report(store, batch_id, category)
    assert "One line in the agent's prompt" in html
    assert "Before choosing a ${DATA.category} provider" in html
    # a prose block, which wraps instead of scrolling — and exactly one of it
    assert html.count('cmd(ask, null, "prose")') == 1
    assert ".cmd.prose pre { white-space: pre-wrap" in html


def test_nothing_but_trust_and_caveats_sits_between_answer_and_ranking(
    category, store_and_batch
):
    """Declutter pass, 2026-11-24 (Rishabh: "why is this text block so high
    on the page?"). The verdict redesign had carried every old hero and
    header element along and stacked them under the picks: the trust line,
    the install command, the prompt disclosure, the instrument sentence, the
    batch line and the caveats — about 300px between the answer and the
    ranking it summarises. Only the trust line and the caveats qualify the
    answer, so only they stay; the command is one click away in the
    masthead, and the instrument sentence and batch line are in the footer."""
    store, batch_id = store_and_batch
    siblings = [{"name": "web-search", "maturity": "published", "providers": 5}]
    page = render_report(store, batch_id, category, siblings=siblings)
    body = page[page.index('<div class="wrap">'):]
    between = body[body.index('id="picks"'):body.index('id="ranking"')]
    assert 'class="trust"' in between and '<details class="caveats' in between
    for moved in ('id="herocta"', 'id="meta"', "quality scored by", "<pre"):
        assert moved not in between, moved
    # where they went: a masthead action that opens the use section...
    nav = body[body.index('<nav class="cats">'):body.index("</nav>")]
    assert '<a class="cta" href="#use">Use from your agent</a>' in nav
    # ...and the footer, which is three labelled columns, not one paragraph
    footer = body[body.index('<footer id="methodology">'):body.index("</footer>")]
    assert 'id="meta"' in footer and "quality scored by a fixed LLM judge." in footer
    assert footer.count('class="lbl"') == 3
    # the about page's masthead points at the default category's use section
    from agent_trust.reporting.html_report import render_about

    assert '<a class="cta" href="/#use">Use from your agent</a>' in render_about(siblings)
    # a standalone file has no masthead nav, hence no button to a section it
    # also does not have
    assert 'class="cta"' not in render_report(store, batch_id, category)


def test_sections_do_not_repeat_what_another_section_shows(category, store_and_batch):
    """Declutter pass, 2026-11-24. Four repetitions went: the verdict
    paragraph re-stating the picks directly under it, the stability legend
    re-listing each composite and range the ranking row already draws, a
    full provider chain printed under every task-type row, and a full-width
    bar spelling out the address the address bar already shows."""
    store, batch_id = store_and_batch
    html = render_report(store, batch_id, category)
    verdict = html[html.index("function renderVerdict()"):html.index("renderVerdict();")]
    # the verdict is one sentence about the lead; picks keep a note only
    # when it is a caveat their stat line does not carry
    assert "el.innerHTML = !second ? head" in verdict
    assert "scores highest" not in verdict and "cheapest provider" not in verdict
    assert 'k.note ? `<div class="pknote">' in verdict
    history = html[html.index("function renderHistory()"):html.index("function renderRanking()")]
    assert "hval" not in history and "hrange" not in history
    by_type = html[html.index("function renderByType()"):html.index("const NIGHTS")]
    assert 'title="${esc(order)}"' in by_type          # the chain is a tooltip
    assert "no scored runs:" in by_type                # absence is still named
    assert 'id="shareurl"' not in html and 'id="sharecopy"' in html


def test_page_leads_with_the_question_and_its_answer(category, store_and_batch):
    """Verdict redesign, 2026-11-24 (competitive review of Arena, Vals and
    Artificial Analysis): the first screen named no provider — the claim was
    the headline and the ranking sat a screen below it. The page's one <h1>
    is now the category's question, and the first things under it are the
    dated answer and the rule-stated picks, both filled client-side from the
    embedded batch. The positioning claim survives as a tagline above the
    headline (one headline scale per page, F-17), on served pages only."""
    store, batch_id = store_and_batch
    siblings = [{"name": "web-search", "maturity": "published", "providers": 5}]
    page = render_report(store, batch_id, category, siblings=siblings)
    body = page[page.index('<div class="wrap">'):]
    assert body.count("<h1>") == 1
    assert "<h1>Which web-search provider should your agent use?</h1>" in body
    # tagline, headline, answer, picks — in that order, ahead of the ranking
    order = ['class="claim"', "<h1>", 'id="verdict"', 'id="picks"', 'id="ranking"']
    positions = [body.index(marker) for marker in order]
    assert positions == sorted(positions), order
    assert "not popularity." in body
    # the answer and the picks exist on the standalone file too — they are
    # readings of the batch, not site chrome — but the tagline does not
    solo = render_report(store, batch_id, category)
    assert 'id="verdict"' in solo and 'id="picks"' in solo
    assert 'class="claim"' not in solo
    # every pick prints the rule that chose it, and the verdict words itself
    # by what the data supports (client-rendered, so the script is pinned)
    assert "function renderVerdict()" in page
    for rule in (
        "Rule: highest composite at published weights.",
        "Rule: highest quality on the task type that separates providers most.",
        "Rule: lowest cost among providers nothing beats on both quality and cost.",
    ):
        assert rule in page
    assert "so first place is not resolved at published weights." in page
    assert "Preview ranking, not yet one we would defend" in page
    # computed once at the published weights: the sliders never rewrite it
    rerender = page[page.index("function rerender()"):page.index("function setWeights")]
    assert "renderVerdict" not in rerender


def test_ranking_rows_carry_range_spread_and_variant(category, store_and_batch):
    """Verdict redesign, 2026-11-24. Three things moved onto the ranking row
    itself: the provider's composite range across the served window (the
    overlap verdicts used to sit two sections below a 3-decimal score), the
    ranks that range overlaps, and which variant of the provider was measured
    — the adapter's own config snapshot, which the payload now carries."""
    store, batch_id = store_and_batch
    payload = build_payload(store, batch_id, category)
    assert payload["maturity"] == "published"
    assert set(payload["configs"]) == {p["provider"] for p in payload["providers"]}
    for summary in payload["configs"].values():
        assert set(summary) == {"variant", "pricing_ref"}

    html = render_report(store, batch_id, category)
    # the spread uses the stability panel's own best-versus-worst rule, so
    # the ranking can never claim more resolution than the verdicts do
    assert "function rankSpread(name, spans)" in html
    assert "others.filter(s => s.min > me.max)" in html
    assert "others.filter(s => s.max < me.min)" in html
    # ranges are recomputed through the shared scorer at the current weights
    spans = html[html.index("function spansAt(w)"):html.index("function rankSpread")]
    assert "score1(n.providers[p.provider], w)" in spans
    assert "if (HIST.length < 2) return out;" in spans  # one batch has no range
    assert 'class="strip"' in html and 'class="pvar"' in html


def test_config_summary_names_the_variant_and_survives_bad_input():
    from agent_trust.reporting.html_report import _config_summary

    assert _config_summary(
        '{"params": {"numResults": 10, "contents": {"highlights": true}},'
        ' "pricing_ref": "https://example.test/pricing"}'
    ) == {
        "variant": "numResults=10, contents.highlights=true",
        "pricing_ref": "https://example.test/pricing",
    }
    assert _config_summary('{"params": {"formats": ["markdown", "html"]}}') == {
        "variant": "formats=markdown,html",
        "pricing_ref": "",
    }
    # a malformed or missing snapshot is no label, never a failed page
    for bad in (None, "", "not json", "[1, 2]", "{}"):
        assert _config_summary(bad) in ({}, {"variant": "", "pricing_ref": ""})


def test_view_state_lives_in_the_url(category, store_and_batch):
    """Competitive review, 2026-11-24: a ranking at someone's constraints —
    the thing this page exists to show — could not be linked. Weights ride
    the query string under the API's own parameter names and are read back
    on load through the same partial-override-then-normalize rule as
    `_resolve_weights`; a judgment gets an anchor of its own."""
    store, batch_id = store_and_batch
    html = render_report(store, batch_id, category)
    assert "function weightsFromUrl()" in html
    assert 'q.get("weight_" + a)' in html
    assert "{ ...DATA.weights, ...over }" in html           # partial overrides merge
    assert "total ? merged[a] / total : 0" in html          # all-zero stays all-zero
    assert "history.replaceState(" in html and "history.pushState(" not in html
    assert 'id="sharecopy"' in html
    assert '"#task-" + encodeURIComponent(c.dataset.task)' in html
    assert 'location.hash.startsWith("#task-")' in html


def test_hardest_tasks_lead_every_per_task_surface(category, store_and_batch):
    """Competitive review, 2026-11-24: the audit trail opened on `factual`
    (alphabetical), the one type where every provider scores near-perfect, so
    the first judgment a skeptic read was the Eiffel Tower's completion year.
    Task types are ordered by quality gap and tasks by mean score."""
    store, batch_id = store_and_batch
    html = render_report(store, batch_id, category)
    assert "const HARD_FIRST = [...DATA.tasks].sort(" in html
    assert ".sort((a, b) => b.gap - a.gap || a.type.localeCompare(b.type))" in html
    assert "? HARD_FIRST.map(t =>" in html                  # the full grid
    assert "HARD_FIRST.forEach(t => {" in html              # the audit trail


def test_long_task_titles_can_wrap(category, store_and_batch):
    """Found in the declutter pass, 2026-11-24: scraping's task titles are
    URLs — one unbreakable string — and at 375px the audit trail pushed the
    whole page to 572px wide. Summaries may break anywhere."""
    store, batch_id = store_and_batch
    html = render_report(store, batch_id, category)
    summary_rule = html[html.index("#reasoning summary { cursor: pointer;"):][:200]
    assert "overflow-wrap: anywhere" in summary_rule


def test_cross_highlight_is_wired(category, store_and_batch):
    """Pointing at a provider dims every other provider on every panel —
    six crossing stability lines are unreadable until one is isolated."""
    store, batch_id = store_and_batch
    html = render_report(store, batch_id, category)
    assert "function setHot(p)" in html
    assert 'document.addEventListener("mouseover", hotFrom)' in html
    assert 'document.addEventListener("focusin", hotFrom)' in html      # keyboard too
    # rebuilt panels re-apply it, or a slider drag would drop the highlight
    rerender = html[html.index("function rerender()"):html.index("function setWeights")]
    assert "setHot(h)" in rerender


def test_subtitle_names_the_instrument_the_category_declares(tmp_path):
    """The subtitle claimed "scored by a fixed LLM judge" on every category —
    false on code-execution, where no judge model runs at all, and imprecise
    on scraping (site-feedback F-14; the F-6 defect class: a display surface
    hardcoding what categories declare)."""
    import asyncio

    from agent_trust.reporting.html_report import _INSTRUMENT

    for name, phrase in (
        ("web-search", "with quality scored by a fixed LLM judge."),
        (
            "scraping",
            "with quality scored by deterministic rubric checks blended "
            "with a fixed LLM judge.",
        ),
    ):
        category = load_category(REPO_ROOT / "categories" / f"{name}.yaml")
        with RunStore(tmp_path / f"{name}.db") as store:
            result = asyncio.run(
                run_batch(category, [build_adapter("mock-fast")], store, timeout_s=5)
            )
            page = render_report(store, result.batch_id, category)
        assert phrase in page, name
        assert "__INSTRUMENT__" not in page
    # every declarable method has a phrase, and the judge-free one says so —
    # code-execution's schema has no mock adapter to run end to end, so the
    # dict is pinned directly
    assert set(_INSTRUMENT) == {"llm-judge", "rubric-checks", "hybrid"}
    assert "no judge model" in _INSTRUMENT["rubric-checks"]


def test_quality_vs_cost_scatter_is_wired(category, store_and_batch):
    """The Pareto scatter draws the trade the composite blends away (the exa
    story: best judged quality on the suite, ranked last on price — prose
    said it, nothing drew it). Client-rendered, so this pins the section and
    the script. It reads raw axis values, never score1, so weight changes
    must not reach it."""
    store, batch_id = store_and_batch
    html = render_report(store, batch_id, category)
    assert 'id="quality-vs-cost"' in html
    assert "Pareto frontier" in html
    assert "function renderTradeoff()" in html
    # rebuilt at container width (its labels are real text), and once on load
    assert 'addEventListener("resize", renderTradeoff)' in html
    assert "\n  renderTradeoff();" in html
    # the sliders rerender the ranking panels, never this chart
    rerender = html[html.index("function rerender()"):html.index("function setWeights")]
    assert "renderTradeoff" not in rerender


def test_jump_nav_and_shareable_anchors(category, store_and_batch):
    """P1 review, 2026-08-24: an ~8,000px page with no way to reach or cite a
    section. The section ids are public URLs once shipped —
    /web-search#stability is how a claim on this page gets cited — so
    renaming one breaks links in the wild; this test pins them."""
    store, batch_id = store_and_batch
    html = render_report(store, batch_id, category)
    for anchor in (
        'id="ranking"', 'id="per-task-type"', 'id="stability"', 'id="axes"',
        'id="quality-vs-cost"', 'id="quality-per-task"', 'id="audit-trail"',
        'id="use"', 'id="methodology"',
    ):
        assert anchor in html, anchor
    # the nav exists, is built from the sections actually shown, and sticks
    assert 'class="secnav"' in html
    assert 'href="#${id}"' in html
    assert ".secnav { position: sticky" in html
    # anchored sections stop below the sticky row, not underneath it
    assert "scroll-margin-top" in html


def test_batch_data_download_is_wired(category, store_and_batch):
    """P1 review, 2026-08-24: the embedded payload is the numbers behind
    every panel, and handing it over as a file is the reproducibility claim
    with a handle on it. Client-side Blob so the standalone report-html file
    can offer it too."""
    store, batch_id = store_and_batch
    html = render_report(store, batch_id, category)
    assert 'id="dljson"' in html
    assert "download the data (JSON)" in html
    assert "new Blob([JSON.stringify(DATA" in html
    assert "sharpbench-${DATA.category}-${DATA.batch.id}.json" in html


def test_mobile_ranking_bar_gets_its_own_row(category, store_and_batch):
    """P1 review, 2026-08-24: at 375px the four-column row left ~25px for
    the bar — magnitude, the one thing a bar encodes, was gone. Below 560px
    the bar takes a full-width second row."""
    store, batch_id = store_and_batch
    html = render_report(store, batch_id, category)
    assert '"pos name val" "bar bar bar"' in html


def test_unjudged_rows_carry_a_reason(category, store_and_batch):
    """P1 review, 2026-08-24: an unexplained "unjudged" gap reads as a data
    bug when it is actually the integrity feature. The ranking appends one
    line naming the unjudged providers and what happens to them — never
    scored as zero, retried on the next judge pass. Client-rendered, so this
    pins the script."""
    store, batch_id = store_and_batch
    html = render_report(store, batch_id, category)
    assert "no valid quality judgments in" in html
    assert "retries them rather than scoring" in html


def test_provider_logos_are_embedded_for_known_providers(
    category, store_and_batch, monkeypatch
):
    """P1 review, 2026-08-24: every comparison surface anchors rows with the
    entity's mark. Logos travel as data URIs inside the payload — the page's
    self-contained guarantee must hold — and only for providers the batch
    ranks. A provider without one renders swatch-only, so an adapter added
    before `scripts/provider-logos.py` is re-run degrades gracefully."""
    import agent_trust.reporting.html_report as hr

    store, batch_id = store_and_batch
    # mocks have no marks: the payload carries an empty map, nothing breaks
    assert build_payload(store, batch_id, category)["logos"] == {}

    fake = "data:image/png;base64,aGk="
    monkeypatch.setattr(hr, "PROVIDER_LOGOS", {"mock-fast": fake, "serper": fake})
    payload = build_payload(store, batch_id, category)
    # only providers actually in the batch — serper is not in the mock batch
    assert payload["logos"] == {"mock-fast": fake}

    html = render_report(store, batch_id, category)
    # the render path exists and rides beside the swatch, never replacing it
    assert 'img class="plogo"' in html
    assert ".plogo {" in html


def test_logo_registry_names_real_providers_with_data_uris():
    """The registry is generated (scripts/provider-logos.py); this pins what
    a bad regeneration would break: keys must be real adapter names (a typo
    would silently never render) and values small embedded PNGs (a remote
    URL would fail the self-contained guard; a huge one would bloat every
    page)."""
    from agent_trust.providers import REGISTRY
    from agent_trust.reporting.logos import PROVIDER_LOGOS

    assert PROVIDER_LOGOS, "registry should not regenerate to empty"
    for name, uri in PROVIDER_LOGOS.items():
        assert name in REGISTRY, f"{name} is not a registered adapter"
        assert uri.startswith("data:image/png;base64,"), name
        assert len(uri) < 8000, f"{name}: a favicon, not a poster"


def test_heatmap_defaults_to_type_summary(category, store_and_batch):
    """P1 review, 2026-08-24: at 50 tasks the full grid is ~2,400px — the
    wall a scrolling visitor gives up in. The summary answers "where does
    quality separate" in one row per type; the full grid is one click away
    and keeps its hover-reasoning and click-to-audit-trail affordances.
    Client-rendered, so this pins the script."""
    store, batch_id = store_and_batch
    html = render_report(store, batch_id, category)
    assert 'id="heattoggle"' in html
    assert "let heatAll = false" in html                    # summary is the default
    assert "Show all ${DATA.tasks.length} tasks" in html
    assert "mean of ${js.length} judged task" in html
    # summary cells carry no task, so the tooltip and the click-to-jump
    # handlers must ignore them rather than throwing on dataset.task
    assert html.count("!c.dataset.task") == 2


def test_errata_are_legible_on_the_page(category, store_and_batch, monkeypatch):
    """P2 review, 2026-08-24: the API disclosed errata and the stability
    chart drew honest gaps, but nothing on the page said *why* — and an
    exclusion nobody can see the reason for reads as manipulation, the exact
    thing published errata exist to resist."""
    from agent_trust.errata import EXCLUDED_MEASUREMENTS

    store, batch_id = store_and_batch
    assert build_payload(store, batch_id, category)["errata"] == []

    monkeypatch.setitem(
        EXCLUDED_MEASUREMENTS, (batch_id, "mock-fast"), "account artifact (test)"
    )
    payload = build_payload(store, batch_id, category)
    assert payload["errata"] == [
        {
            "batch": batch_id,
            "date": payload["batch"]["started_at"][:10],
            "provider": "mock-fast",
            "reason": "account artifact (test)",
        }
    ]
    # the excluded pair carries no aggregate row — batch_scores already skips
    # it; the page's job is only to say so
    assert all(p["provider"] != "mock-fast" for p in payload["providers"])

    html = render_report(store, batch_id, category)
    # both render sites: the stability panel's grouped note and the ranking's
    # serving-batch note (client-rendered, so the script is what's pinned)
    assert "gaps on this chart are published" in html
    assert "excluded by published erratum:" in html


def test_caveat_lead_phrases_are_bolded(category, store_and_batch):
    """P2 review, 2026-08-24: the caveats box read as dense lines. A short
    lead phrase before the first em dash is the bullet's headline and is
    bolded; long leads and dashless caveats render unchanged."""
    from agent_trust.reporting.html_report import _caveat_li

    assert _caveat_li("Latency is vantage-dependent — details here") == (
        "<li><b>Latency is vantage-dependent</b> — details here</li>"
    )
    assert "<b>" not in _caveat_li(
        "This lead phrase is far too long to work as a headline for anyone "
        "scanning the box quickly — rest of the sentence"
    )
    assert "<b>" not in _caveat_li("No dash at all in this caveat.")
    # and the shipped web-search caveats exercise it end to end
    store, batch_id = store_and_batch
    html = render_report(store, batch_id, category)
    assert "<li><b>Latency is vantage-dependent</b> — " in html


def test_stability_chart_dates_and_hover_are_wired(category, store_and_batch):
    """P2 review, 2026-08-24: only the first and last dates were labelled,
    the nights between were anonymous verticals, and the overlap verdicts
    had to be taken on faith. Date ticks sit at each batch's true x position
    and hovering reads out every line's value for the nearest batch.
    Client-rendered; pins the script."""
    store, batch_id = store_and_batch
    html = render_report(store, batch_id, category)
    assert 'class="histdates"' in html
    assert 'class="histscale"' in html
    assert 'chartSvg.addEventListener("mousemove"' in html
    # ticks at the batch's true position — an evenly spread row would lie
    # about spacing whenever the window has a gap
    assert "x(t.i).toFixed(2)" in html


def test_the_self_contained_guard_still_catches_a_real_external_reference():
    """A pattern-based guard can rot into a no-op without anyone noticing, and
    a guard that never fires is worse than none — it reads as proof."""
    for fetches in (
        '<script src="https://cdn.example.com/chart.js"></script>',
        '<link rel="stylesheet" href="//fonts.example.com/x.css">',
        "@import url(https://fonts.example.com/x.css);",
        'body { background: url("https://img.example.com/bg.png") }',
        'fetch("/v1/recommend")',
        "new WebSocket(endpoint)",
    ):
        assert EXTERNAL_REFERENCE.search(fetches), fetches

    for inert in (
        '<a href="/?category=web-search">web-search</a>',
        '<a href="#methodology">methodology</a>',
        # the payload's own data, and the JS that formats it
        '{"url": "https://example.com/a"}',
        r'String(v).replace(/^https?:\/\//, "")',
        '// so the host leads instead of "https://"',
    ):
        assert not EXTERNAL_REFERENCE.search(inert), inert


def test_report_for_unknown_batch_raises(category, store_and_batch):
    store, _ = store_and_batch
    with pytest.raises(KeyError):
        render_report(store, "nope", category)


def test_cli_report_html_writes_file(category, store_and_batch, tmp_path):
    from agent_trust.cli import main

    store, batch_id = store_and_batch
    out = tmp_path / "out" / "demo.html"
    code = main(
        [
            "report-html",
            "--batch", batch_id,
            "--category", str(REPO_ROOT / "categories" / "web-search.yaml"),
            "--db", str(store.db_path),
            "-o", str(out),
        ]
    )
    assert code == 0
    assert out.exists() and out.stat().st_size > 10_000


def test_report_is_titled_from_its_category(tmp_path):
    """A scraping report headed "Web-search providers" shipped to production —
    the heading and <title> were hardcoded."""
    import asyncio

    from agent_trust.harness.category import load_category
    from agent_trust.harness.runner import run_batch
    from agent_trust.harness.store import RunStore
    from agent_trust.providers import build_adapter
    from agent_trust.reporting.html_report import render_report

    REPO = Path(__file__).parent.parent
    for name, expect_h1, expect_title in (
        ("web-search", "Which web-search provider should your agent use?", "web-search benchmark"),
        ("scraping", "Which scraping provider should your agent use?", "scraping benchmark"),
    ):
        category = load_category(REPO / "categories" / f"{name}.yaml")
        db = tmp_path / f"{name}.db"
        with RunStore(db) as store:
            result = asyncio.run(
                run_batch(category, [build_adapter("mock-fast")], store, timeout_s=5)
            )
            page = render_report(store, result.batch_id, category)
        assert f"<h1>{expect_h1}</h1>" in page, f"{name} heading wrong"
        assert expect_title in page.split("</title>")[0]
        # and no other category's name leaks into the headline
        other = "scraping" if name == "web-search" else "web-search"
        assert other not in page.split("</h1>")[0]


def test_masthead_nav_and_caveats_are_part_of_the_report(tmp_path):
    """These three were injected around the template by the HTTP layer, which
    left them full-bleed against a centred column in a different font. They
    belong to the page: the wordmark identifies it, the nav shares its column,
    and the caveats sit *below* the headline — a reader should learn what the
    page is before learning how to qualify it."""
    import asyncio

    from agent_trust.harness.category import load_category
    from agent_trust.harness.runner import run_batch
    from agent_trust.harness.store import RunStore
    from agent_trust.providers import build_adapter
    from agent_trust.reporting.html_report import render_report

    import dataclasses

    REPO = Path(__file__).parent.parent
    # No shipped category is a preview since scraping was published
    # (2026-11-24), so the preview dress is exercised on scraping's config
    # with the declaration flipped back — the banner and the switcher's
    # marker have to keep working for the next category that starts as one.
    category = dataclasses.replace(
        load_category(REPO / "categories" / "scraping.yaml"), maturity="preview"
    )
    db = tmp_path / "s.db"
    with RunStore(db) as store:
        result = asyncio.run(
            run_batch(category, [build_adapter("mock-fast")], store, timeout_s=5)
        )
        page = render_report(
            store, result.batch_id, category,
            siblings=[
                {"name": "scraping", "maturity": "preview", "providers": 4},
                {"name": "web-search", "maturity": "published", "providers": 5},
            ],
        )

    body = page[page.index('<div class="wrap">'):]
    assert "SharpBench" in body                       # identity on the page, not just <title>
    assert 'aria-current="page"' in body              # current category marked
    # The switcher is the only category directory since the hero's card grid
    # went (verdict redesign, 2026-11-24), so it says which rankings are
    # previews — a lowercase word in the status colour on preview categories
    # only, not the uppercase chip F-24 removed.
    nav = body[body.index('<nav class="cats">'):body.index("</nav>")]
    assert nav.count('<span class="pv">preview</span>') == 1
    assert 'scraping <span class="pv">preview</span>' in nav
    assert '<span class="tag">' not in body    # chip stays gone
    assert body.index('class="masthead"') < body.index("<h1>")
    assert body.index("<h1>") < body.index('<details class="caveats')
    # the preview banner folds like the published box (F-24) but keeps its
    # warn class and its full headline visible on the collapsed line
    assert 'class="caveats preview"' in body
    assert "Preview ranking — not published methodology." in body
    # nothing left inlining its own font/border outside the design tokens
    assert "system-ui,sans-serif;padding" not in page

    # a standalone file (CLI `report-html`) has no sibling pages to link to
    with RunStore(db) as store:
        solo = render_report(store, result.batch_id, category)
    assert 'class="cats"' not in solo and "SharpBench" in solo


def _judged_batch(tmp_path, category_name, providers=("mock-fast", "mock-slow"), n=1):
    """n judged batches of one category, oldest first."""
    import asyncio

    from agent_trust.harness.category import load_category
    from agent_trust.harness.runner import run_batch
    from agent_trust.harness.store import RunStore
    from agent_trust.providers import build_adapter
    from agent_trust.scoring.judge import judge_batch
    from test_scoring import FakeJudge

    REPO = Path(__file__).parent.parent
    category = load_category(REPO / "categories" / f"{category_name}.yaml")
    db = tmp_path / "runs.db"
    ids = []
    with RunStore(db) as store:
        for _ in range(n):
            result = asyncio.run(
                run_batch(
                    category, [build_adapter(p) for p in providers], store, timeout_s=5
                )
            )
            judge_batch(
                store, result.batch_id, {t.id: t for t in category.tasks}, FakeJudge()
            )
            ids.append(result.batch_id)
    return db, category, ids


def test_payload_carries_history_and_per_type_axes(tmp_path):
    """Two panels the page needs and a single batch cannot supply: whether an
    ordering holds across nights, and whether it inverts per task type."""
    from agent_trust.harness.store import RunStore, _percentile
    from agent_trust.reporting.html_report import build_payload

    db, category, ids = _judged_batch(tmp_path, "web-search", n=3)
    with RunStore(db) as store:
        payload = build_payload(store, ids[-1], category)
        runs = store.runs_for_batch(ids[-1])

    assert len(payload["history"]) == 3, "every night of this category, not just the latest"
    assert [h["batch"] for h in payload["history"]] == ids, "oldest first"
    # each night carries raw axes so the client can re-score at slider weights
    night = payload["history"][0]["providers"]["mock-fast"]
    assert set(night) == {"quality", "p50", "cost_per_1k", "reliability"}

    assert set(payload["by_type"]) == {"factual", "multi-hop", "niche", "non-english", "recent"}
    per_type = payload["by_type"]["factual"]["mock-fast"]
    assert set(per_type) == {"quality", "p50", "cost_per_1k", "reliability"}
    # a per-type axis is measured on that type only. Asserted against an
    # independent recomputation from the stored rows, not as inequality with
    # the blend: p50 is a sample value, and the suite's median run can also be
    # the factual subset's median — the same assertion shape flaked in
    # test_api on the 2026-08-31 CI run.
    factual_latencies = sorted(
        r["latency_ms"]
        for r in runs
        if r["provider"] == "mock-fast" and r["status"] == "ok" and r["task_type"] == "factual"
    )
    assert per_type["p50"] == _percentile(factual_latencies, 0.50)


def test_history_is_scoped_to_its_own_category(tmp_path):
    """One database holds every category. A scraping night must not appear in
    the web-search stability panel."""
    import asyncio

    from agent_trust.harness.category import load_category
    from agent_trust.harness.runner import run_batch
    from agent_trust.harness.store import RunStore
    from agent_trust.providers import build_adapter
    from agent_trust.reporting.html_report import build_payload

    db, web, ids = _judged_batch(tmp_path, "web-search", n=2)
    REPO = Path(__file__).parent.parent
    scraping = load_category(REPO / "categories" / "scraping.yaml")
    with RunStore(db) as store:
        asyncio.run(run_batch(scraping, [build_adapter("mock-fast")], store, timeout_s=5))
        payload = build_payload(store, ids[-1], web)

    assert len(payload["history"]) == 2
    assert all(h["batch"] in ids for h in payload["history"])


def test_since_last_batch_line_is_wired(tmp_path):
    """The "what changed tonight" line under the ranking. Rendering is
    client-side, so what a test can pin is the wiring: the element, the
    renderer, that it re-renders with the sliders, and that it reads the
    history through the shared scorer (`rankMap`) — the composite formula
    stays mirrored in exactly one place. Its ties rule reuses the ranking's
    displayed-value competition places, so the line can never claim a move
    the ranking renders as a tie."""
    from agent_trust.harness.store import RunStore
    from agent_trust.reporting.html_report import render_report

    db, category, ids = _judged_batch(tmp_path, "web-search", n=2)
    with RunStore(db) as store:
        page = render_report(store, ids[-1], category)

    assert 'id="sincelast"' in page
    assert "Since the previous batch" in page
    body = page[page.index("renderSinceLast()") :]  # the function body
    assert "rankMap" in body, "must score history through the shared scorer"
    assert "not scored in this batch" in page, "absence is named, not dropped"
    # re-renders on every weight change, like the panels it sits between:
    # both weight paths (presets/init and dragging) funnel through rerender()
    rr = page[page.index("function rerender") :][:200]
    assert "renderSinceLast()" in rr
    setw = page[page.index("function setWeights") :][:400]
    assert "rerender()" in setw
    reads = page[page.index("function readSliders") :][:500]
    assert "rerender()" in reads


def test_single_night_payload_still_renders(tmp_path):
    """The panels hide themselves rather than drawing a one-point line."""
    from agent_trust.harness.store import RunStore
    from agent_trust.reporting.html_report import build_payload, render_report

    db, category, ids = _judged_batch(tmp_path, "web-search", n=1)
    with RunStore(db) as store:
        payload = build_payload(store, ids[0], category)
        page = render_report(store, ids[0], category)
    assert len(payload["history"]) == 1
    assert 'id="stability" hidden' in page


def test_hero_orients_a_cold_visitor(tmp_path):
    """`/` is the landing page as well as the readout. Someone arriving from a
    prompt needs to know what this measures, that it is still running, how to
    point an agent at it, and what else is covered — before the numbers mean
    anything."""
    import asyncio

    from agent_trust.harness.category import load_category
    from agent_trust.harness.runner import run_batch
    from agent_trust.harness.store import RunStore
    from agent_trust.providers import build_adapter
    from agent_trust.reporting.html_report import render_report

    REPO = Path(__file__).parent.parent
    category = load_category(REPO / "categories" / "web-search.yaml")
    db = tmp_path / "hero.db"
    siblings = [
        {"name": "scraping", "maturity": "preview", "providers": 4},
        {"name": "web-search", "maturity": "published", "providers": 5},
    ]
    with RunStore(db) as store:
        result = asyncio.run(
            run_batch(category, [build_adapter("mock-fast")], store, timeout_s=5)
        )
        page = render_report(store, result.batch_id, category, siblings=siblings)
        solo = render_report(store, result.batch_id, category)

    body = page[page.index('<div class="wrap">'):]
    assert 'class="hero"' in body
    # the claim, and the word that distinguishes this from a usage leaderboard
    assert "not popularity" in body
    # every category is one click away, from the masthead switcher — the
    # hero's card grid duplicated it and went with the verdict redesign
    assert 'class="catcard"' not in body
    assert 'href="/?category=scraping"' in body
    assert 'href="/?category=web-search" aria-current="page"' in body
    # orientation comes before the category readout it introduces
    assert body.index('class="hero"') < body.index("<h1>")
    # counts are filled client-side from the batch; the setup command is
    # one click away from the masthead rather than a block on the landing view
    assert 'id="herostats"' in body and 'id="herocta"' not in body
    assert 'class="cta" href="#use"' in body

    # a standalone file has no sibling pages, so no directory and no hero
    assert 'class="hero"' not in solo
    assert "SharpBench" in solo          # identity still present


def test_axis_columns_and_stability_follow_the_ranking(tmp_path):
    """The four axes used to be four cards, each re-listing every provider in
    its own order. Since the verdict redesign (2026-11-24) they are columns of
    the ranking: one row per provider carries all four values with a bar
    each, so nothing lists providers in an order its heading does not state.
    Each axis still declares which way it runs, and colour stays keyed to the
    provider."""
    import asyncio
    import re

    from agent_trust.harness.category import load_category
    from agent_trust.harness.runner import run_batch
    from agent_trust.harness.store import RunStore
    from agent_trust.providers import build_adapter
    from agent_trust.reporting.html_report import render_report

    REPO = Path(__file__).parent.parent
    category = load_category(REPO / "categories" / "web-search.yaml")
    db = tmp_path / "order.db"
    with RunStore(db) as store:
        result = asyncio.run(
            run_batch(
                category,
                [build_adapter(n) for n in ("mock-fast", "mock-slow", "mock-flaky")],
                store,
                timeout_s=5,
            )
        )
        page = render_report(store, result.batch_id, category)

    js = page[page.index("const fmt = {"):]
    # every axis declares which way it runs, so "best" is not guessed
    for axis, desc in (("quality", "true"), ("latency", "false"),
                       ("cost", "false"), ("reliability", "true")):
        block = js[js.index(axis + ":"):]
        assert re.search(rf"desc:\s*{desc}", block[:400]), f"{axis} sorts the wrong way"
    # every axis is a column of every ranking row, with a bar drawn against
    # the fixed reference scale — never rescaled to the batch
    assert "AXES.map(a => {" in page and "fmt[a].bar(p)" in page
    assert "DATA.scales.latency_max_ms * 100" in js
    assert "DATA.scales.cost_max_usd_per_1k * 100" in js
    # an axis with no separation says so in its column header
    assert "identical — no separation yet" in page
    # colour assignment still comes from the alphabetical list, so a provider
    # keeps its colour wherever it places
    assert "localeCompare" in page and "slotOf[p.provider]" in page
    # the stability panel follows the ranking it sits under (defined earlier in
    # the script than `fmt`, so check the whole page)
    assert "const series = composites(weights).map" in page


def test_history_shows_a_gap_for_an_erratum_night(tmp_path, monkeypatch):
    """An erratum removes its provider from that night's history point only —
    the stability panel draws a gap, not an artifact, and every other night
    still carries the provider."""
    from agent_trust.errata import EXCLUDED_MEASUREMENTS
    from agent_trust.harness.store import RunStore
    from agent_trust.reporting.html_report import build_payload

    db, category, ids = _judged_batch(tmp_path, "web-search", n=2)
    monkeypatch.setitem(EXCLUDED_MEASUREMENTS, (ids[0], "mock-fast"), "test erratum")

    with RunStore(db) as store:
        payload = build_payload(store, ids[-1], category)

    assert "mock-fast" not in payload["history"][0]["providers"]
    assert "mock-fast" in payload["history"][1]["providers"]
    assert "mock-slow" in payload["history"][0]["providers"]


# ---------------------------------------------------------------------------
# Red-team pass, 2026-08-31 (PROJECT.md item 28)


def test_failed_runs_are_first_class_on_the_page(category, store_and_batch):
    """Errors are first-class reliability data in the scoring, but the page
    dropped them: a provider's reliability drop had no visible cause in the
    payload, the grid, or the audit trail — an invisible cause reads as a
    hidden one."""
    store, batch_id = store_and_batch
    payload = build_payload(store, batch_id, category)

    # mock-flaky fails deterministically on ~30% of tasks
    failing = [(t, p) for t, provs in payload["failures"].items() for p in provs]
    assert failing and all(p == "mock-flaky" for _, p in failing)
    task_id, provider = failing[0]
    entry = payload["failures"][task_id][provider]
    assert entry["status"] in ("error", "timeout")
    assert entry["error"]

    # ok_runs is what lets the page say "N of M ok runs judged" for a
    # partially-judged provider instead of staying silent about the gap
    flaky = next(p for p in payload["providers"] if p["provider"] == "mock-flaky")
    assert flaky["ok_runs"] < flaky["runs"]
    assert flaky["judged_runs"] <= flaky["ok_runs"]

    html = render_report(store, batch_id, category)
    assert "run failed" in html
    assert "counted in reliability, not quality" in html
    assert "partially judged:" in html  # the ranking's in-place note
    assert "never scored as zero" in html
