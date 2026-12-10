"""Self-contained HTML demo report, generated from stored runs + judgments.

Design goals:
- One file, no server, no external assets — email it, Slack it, open locally.
- Every number on the page is computed from the embedded batch data, which is
  itself read from the store: the report demonstrates reproducibility.
- Interactive re-weighting: the composite is recomputed client-side with the
  same formula as scoring/scores.py, so "your constraints change the choice"
  is demonstrable live. Keep the two formulas in sync.
"""

from __future__ import annotations

import html
import json
from typing import Any

from agent_trust.errata import EXCLUDED_MEASUREMENTS
from agent_trust.harness.category import Category
from agent_trust.harness.store import RunStore
from agent_trust.reporting.logos import PROVIDER_LOGOS
from agent_trust.scoring.scores import (
    batch_scores,
    reference_scales_from_category,
    weights_from_category,
)


# How many nights of history the stability panel draws. Long enough to show
# whether an ordering holds, short enough to stay inside the served window.
HISTORY_NIGHTS = 14


def _axis_row(score: Any) -> dict[str, Any]:
    """The raw per-axis measurements the client needs to recompute a composite
    at whatever weights the sliders are on — same shape as `providers`, so one
    JS function serves the ranking, the history and the per-type table."""
    return {
        "quality": score.quality,
        "p50": score.latency_p50_ms,
        "cost_per_1k": score.cost_per_1k_calls_usd,
        "reliability": score.reliability,
    }


def build_payload(store: RunStore, batch_id: str, category: Category) -> dict[str, Any]:
    batch = next((b for b in store.batches() if b["batch_id"] == batch_id), None)
    if batch is None:
        raise KeyError(f"No batch {batch_id!r} in store")

    weights = weights_from_category(category.scoring)
    scales = reference_scales_from_category(category.scoring)
    scores = batch_scores(store, batch_id, weights, scales)
    judgments = store.judgments_for_batch(batch_id)

    # Failed runs are first-class reliability data (CLAUDE.md invariant), but
    # the page used to drop them: a provider at 81% reliability showed no
    # failed run anywhere, and an invisible cause reads as a hidden one
    # (red-team 2026-08-31). Status plus the stored error text, truncated —
    # the full payload lives in the batch archive.
    failures: dict[str, dict[str, Any]] = {}
    ok_counts: dict[str, int] = {}
    # What was actually measured: the adapter's own secret-free config
    # snapshot, persisted with every run. "exa" and "tavily" are each several
    # products at several prices; the row has to say which one this is, and
    # where its price came from (competitive review, 2026-11-24).
    configs: dict[str, dict[str, Any]] = {}
    for run in store.runs_for_batch(batch_id):
        if run["provider"] not in configs:
            configs[run["provider"]] = _config_summary(run.get("provider_config"))
        if run["status"] == "ok":
            ok_counts[run["provider"]] = ok_counts.get(run["provider"], 0) + 1
        else:
            error = (run.get("error") or "").strip()
            failures.setdefault(run["task_id"], {})[run["provider"]] = {
                "status": run["status"],
                "error": error[:280] + ("…" if len(error) > 280 else ""),
            }

    # Every night of this category still in the served window. A single batch
    # cannot show whether an ordering is real or noise, and that distinction is
    # the whole credibility question for a ratings service.
    nights = sorted(
        (b for b in store.batches() if b["category"] == category.name),
        key=lambda b: b["started_at"],
    )[-HISTORY_NIGHTS:]
    history = []
    for night in nights:
        rows = batch_scores(store, night["batch_id"], weights, scales)
        ranked = {s.provider: _axis_row(s) for s in rows if s.quality is not None}
        if ranked:
            history.append(
                {
                    "date": night["started_at"][:10],
                    "batch": night["batch_id"],
                    "providers": ranked,
                }
            )

    # Per task type, all four axes — the blended ranking can be the wrong
    # answer for a specific workload, and that is invisible without this.
    by_type = {}
    for task_type in store.task_types(batch_id):
        rows = batch_scores(store, batch_id, weights, scales, task_type=task_type)
        ranked = {s.provider: _axis_row(s) for s in rows if s.quality is not None}
        if ranked:
            by_type[task_type] = ranked

    grid: dict[str, dict[str, Any]] = {}
    for j in judgments:
        grid.setdefault(j["task_id"], {})[j["provider"]] = {
            "score": j["score"],
            "reasoning": j["reasoning"],
        }

    quality_cfg = category.scoring.get("quality", {})
    return {
        "category": category.name,
        # The verdict at the top of the page words itself differently for a
        # ranking we would not yet defend — nothing in the numbers reveals it.
        "maturity": category.maturity,
        "configs": {s.provider: configs.get(s.provider, {}) for s in scores},
        "batch": {
            "id": batch["batch_id"],
            "started_at": batch["started_at"],
            "task_count": batch["task_count"],
            "notes": batch["notes"],
        },
        "weights": weights,
        "scales": scales,
        "judge": {
            # What actually scored quality, not what the LLM half would have
            # been: under rubric-checks no model runs at all (§4.4), and a
            # methodology footer naming one would be false.
            "method": category.quality.method,
            "model": quality_cfg.get("judge_model"),
            "prompt_version": quality_cfg.get("judge_prompt_version"),
            "checks_weight": category.quality.checks_weight
            if category.quality.method == "hybrid"
            else None,
            "judgments": len(judgments),
        },
        "providers": [
            {
                "provider": s.provider,
                "runs": s.runs,
                "ok_runs": ok_counts.get(s.provider, 0),
                "judged_runs": s.judged_runs,
                "quality": s.quality,
                "p50": s.latency_p50_ms,
                "p95": s.latency_p95_ms,
                "cost_per_1k": s.cost_per_1k_calls_usd,
                "reliability": s.reliability,
            }
            for s in scores
        ],
        # What a task of this category carries, so the display surfaces can
        # label a task from the keys the category declared rather than from a
        # hardcoded `query` — which is empty for every category that has no
        # such key, and left scraping's audit trail showing a task id and no
        # target (`docs/site-feedback.md` F-6).
        "task_input": {
            "required": list(category.task_input.required),
            "optional": list(category.task_input.optional),
        },
        # Provider marks (data-URI PNGs, so the page stays self-contained) for
        # the providers this batch actually ranks. A provider without one —
        # the mocks, or an adapter added before `scripts/provider-logos.py`
        # was re-run — renders swatch-only, which is the pre-logo page.
        "logos": {
            s.provider: PROVIDER_LOGOS[s.provider]
            for s in scores
            if s.provider in PROVIDER_LOGOS
        },
        "tasks": [
            {"id": t.id, "type": t.task_type, "input": t.input} for t in category.tasks
        ],
        "grid": grid,
        "failures": failures,
        "history": history,
        "by_type": by_type,
        # Errata acting anywhere in this window, so the page can say *why* a
        # line has a gap. The API discloses serving-batch errata; the chart
        # shows window-wide gaps, and an exclusion nobody can see the reason
        # for reads as manipulation — the exact thing errata exist to resist.
        "errata": _window_errata(history, batch),
    }


def _flatten_params(params: Any, prefix: str = "") -> list[str]:
    """{'contents': {'highlights': True}} -> ['contents.highlights=true']."""
    if not isinstance(params, dict):
        return []
    out: list[str] = []
    for key, value in params.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.extend(_flatten_params(value, f"{name}."))
        elif isinstance(value, bool):
            out.append(f"{name}={str(value).lower()}")
        elif isinstance(value, (list, tuple)):
            out.append(f"{name}={','.join(str(v) for v in value)}")
        else:
            out.append(f"{name}={value}")
    return out


def _config_summary(raw: Any) -> dict[str, Any]:
    """The two facts a ranking row needs from a run's config snapshot: which
    variant of the provider was called, and where its price was read. Tolerant
    by design — a malformed or missing snapshot renders as no label, never as
    a failed page."""
    try:
        config = json.loads(raw) if isinstance(raw, str) else (raw or {})
    except ValueError:
        return {}
    if not isinstance(config, dict):
        return {}
    return {
        "variant": ", ".join(_flatten_params(config.get("params"))),
        "pricing_ref": config.get("pricing_ref") or "",
    }


def _window_errata(
    history: list[dict[str, Any]], batch: dict[str, Any]
) -> list[dict[str, Any]]:
    dates = {n["batch"]: n["date"] for n in history}
    dates[batch["batch_id"]] = batch["started_at"][:10]
    return sorted(
        (
            {"batch": bid, "date": dates[bid], "provider": provider, "reason": reason}
            for (bid, provider), reason in EXCLUDED_MEASUREMENTS.items()
            if bid in dates
        ),
        key=lambda e: (e["provider"], e["date"], e["batch"]),
    )


def _nav_html(current: str, siblings: list[dict[str, Any]] | None) -> str:
    """Category switcher, or nothing when the report is a standalone file.

    `siblings` is [{name, maturity, providers}]. A file written by `report-html`
    has no sibling pages to link to, so it gets no nav rather than dead links.
    """
    if not siblings:
        return ""
    # The switcher is the page's only category directory since the hero's
    # card grid went (verdict redesign, 2026-11-24), so it carries the one
    # fact a visitor needs before clicking through: whether that ranking is
    # one we would defend. A lowercase word in the status colour, not the
    # uppercase chip F-24 removed — published categories stay unmarked.
    links = []
    for sibling in siblings:
        name = sibling["name"]
        current_attr = ' aria-current="page"' if name == current else ""
        preview = (
            ' <span class="pv">preview</span>'
            if sibling.get("maturity") != "published"
            else ""
        )
        links.append(
            f'<a href="/?category={html.escape(name)}"{current_attr}>'
            f"{html.escape(name)}{preview}</a>"
        )
    about_attr = ' aria-current="page"' if current == "about" else ""
    links.append(f'<a href="/about"{about_attr}>about</a>')
    # The code that produces the numbers, one click from every page: a
    # ranking that says it is reproducible has to show where. `/source`,
    # never the git host, so the redirect stays the one place that address
    # lives. No page linked to it before, which left the claim unbacked.
    links.append('<a href="/source">source</a>')
    # The page's primary action, one click from the top of every page. It
    # replaced a copyable install command on the landing view (declutter
    # pass, 2026-11-24): five blocks had piled up between the answer and the
    # ranking, and the command already lives, with its alternatives, in the
    # section this opens.
    use_href = "/#use" if current == "about" else "#use"
    links.append(f'<a class="cta" href="{use_href}">Use from your agent</a>')
    return '<nav class="cats">' + "".join(links) + "</nav>"


def _hero_html(siblings: list[dict[str, Any]] | None, current: str = "") -> str:
    """The strip above the headline on served pages: the positioning claim and
    the live counts.

    Until 2026-11-24 this was the whole landing view — claim at headline
    scale, lede, trust line, counts, install command, category cards — and
    the first provider name sat a screen below it. The verdict redesign made
    the category's question the page's one headline and its answer the first
    thing under it, so the claim steps down to a tagline (one headline scale
    per page, F-17) and the directory cards moved into the masthead switcher.
    Served-only: a standalone report-html file has no site to introduce.
    """
    if not siblings:
        return ""
    return """
  <section class="hero">
    <p class="claim"><em>Assessed quality</em>, not popularity.</p>
    <div class="stats" id="herostats"></div>
  </section>
"""


def _hero_foot_html(siblings: list[dict[str, Any]] | None) -> str:
    """Under the verdict: why the answer can be trusted. Who pays is the
    first thing a reader of a ranking asks, so the answer stays on the
    landing view — one line, directly after the answer it qualifies. Nothing
    else sits between the picks and the ranking except the caveats: the
    install command moved to the masthead and the batch details to the
    footer (declutter pass, 2026-11-24)."""
    if not siblings:
        return ""
    return """
    <p class="trust">No provider pays to be listed, ranked, or benchmarked ·
      every score traces to archived raw runs ·
      <a href="/about">how this stays neutral</a></p>
"""


def _caveat_li(text: str) -> str:
    """A short lead phrase before the first em dash is the bullet's headline;
    bold it so the box scans instead of reading as dense lines (P2 review,
    2026-08-24). Only a genuinely short lead qualifies — bolding half a
    sentence is noise, and a caveat with no dash renders unchanged."""
    lead, sep, rest = text.partition(" — ")
    if sep and len(lead) <= 60:
        return f"<li><b>{html.escape(lead)}</b> — {html.escape(rest)}</li>"
    return f"<li>{html.escape(text)}</li>"


def _caveats_html(category: Category) -> str:
    if category.maturity == "published" and not category.caveats:
        return ""
    preview = category.maturity != "published"
    items = "".join(_caveat_li(c) for c in category.caveats)
    cls = "caveats preview" if preview else "caveats"
    heading = (
        "Preview ranking — not published methodology."
        if preview
        else "Reading this ranking"
    )
    # The box opens as its own summary: each caveat's lead phrase is the
    # author-written headline (the same leads _caveat_li bolds), so the
    # collapsed line is a strip of leads with the full notes one disclosure
    # away (Rishabh, 2026-09-01: "summarize this long block"; extended to the
    # preview banner the same day, also Rishabh's call — F-24). What must
    # stay loud stays on the collapsed line: a preview box keeps its warn
    # border and its full "not published methodology" headline — only the
    # explanations fold. The API is untouched either way: maturity and
    # caveats travel unabridged in every recommend response.
    leads = " · ".join(html.escape(c.partition(" — ")[0]) for c in category.caveats)
    return (
        f'<details class="{cls}"><summary><b>{heading}</b>'
        f'<span class="cavleads">{leads}</span></summary><ul>{items}</ul></details>'
    )


# The subtitle names the instrument the category declares (§4.4). It used to
# hardcode "scored by a fixed LLM judge", which was false on code-execution —
# no judge model runs there at all — and imprecise on scraping
# (`docs/site-feedback.md` F-14; the same defect class as F-6, a display
# surface hardcoding what categories declare).
_INSTRUMENT = {
    "llm-judge": "a fixed LLM judge",
    "rubric-checks": "deterministic rubric checks (no judge model involved)",
    "hybrid": "deterministic rubric checks blended with a fixed LLM judge",
}


def render_report(
    store: RunStore,
    batch_id: str,
    category: Category,
    siblings: list[dict[str, Any]] | None = None,
) -> str:
    payload = build_payload(store, batch_id, category)
    data_json = json.dumps(payload).replace("</", "<\\/")
    return (
        _TEMPLATE.replace("__DATA__", data_json)
        .replace("__BRAND__", _brand_html(served=bool(siblings)))
        .replace("__TITLE__", html.escape(f"SharpBench — {category.name} benchmark readout"))
        .replace(
            "__HEADING__",
            html.escape(f"Which {category.name} provider should your agent use?"),
        )
        .replace("__INSTRUMENT__", _INSTRUMENT[category.quality.method])
        .replace("__NAV__", _nav_html(category.name, siblings))
        .replace("__HERO__", _hero_html(siblings, category.name))
        .replace("__HEROFOOT__", _hero_foot_html(siblings))
        .replace("__CAVEATS__", _caveats_html(category))
    )


# Chrome shared between the report and the About page: colour tokens, base
# typography, and the masthead/nav. One definition so the pages cannot drift.
_CHROME_CSS = r"""
  :root {
    color-scheme: light;
    --plane: #f9f9f7; --surface: #fcfcfb;
    --ink: #0b0b0b; --ink-2: #52514e; --muted: #898781;
    --grid: #e1e0d9; --baseline: #c3c2b7;
    --border: rgba(11, 11, 11, 0.10);
    /* Series slots 1-5 are the validated categorical theme this page was
       built on (every use site direct-labels, which is what relieves the
       light-mode contrast WARN on 3-5). 6-8 are spares no category uses yet;
       they hold the validated green/violet/red steps rather than the old
       teal/brown, which failed the chroma and lightness gates. */
    --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --s4: #eda100; --s5: #e87ba4;
    --s6: #008300; --s7: #4a3aa7; --s8: #e34948;
    --accent: #2a78d6;
    /* status, not identity: the overlap verdicts and the preview banner used
       to borrow --s2, which is also a provider's colour — a warning should
       not dress as a competitor */
    --warn: #a3520a;
    /* small-caps labels and footnotes: --muted is 3.5:1 on the light plane,
       under AA for 11px text, so labels get their own step */
    --label: #6b6a65;
    --shadow: 0 1px 2px rgba(11, 11, 11, 0.04), 0 2px 10px rgba(11, 11, 11, 0.03);
    --sans: system-ui, -apple-system, "Segoe UI", sans-serif;
    --display: ui-serif, Georgia, "Times New Roman", serif;
    --mono: ui-monospace, SFMono-Regular, Menlo, monospace;
    /* heatmap: one saturated end, mixed toward the surface for lower scores,
       so a cell's shading is a fixed function of its score on every page */
    --heat: #1c5fb0; --heat-ink: #ffffff;
  }
  @media (prefers-color-scheme: dark) {
    :root:where(:not([data-theme="light"])) {
      color-scheme: dark;
      --plane: #0d0d0d; --surface: #1a1a19;
      --ink: #ffffff; --ink-2: #c3c2b7; --muted: #898781;
      --grid: #2c2c2a; --baseline: #383835;
      --border: rgba(255, 255, 255, 0.10);
      --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --s5: #d55181;
      --s6: #008300; --s7: #9085e9; --s8: #e66767;
      --accent: #3987e5;
      --warn: #e0954f; --label: #9a988f;
      --shadow: none;
      --heat: #2f6fc4; --heat-ink: #ffffff;
    }
  }
  :root[data-theme="dark"] {
    color-scheme: dark;
    --plane: #0d0d0d; --surface: #1a1a19;
    --ink: #ffffff; --ink-2: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --baseline: #383835;
    --border: rgba(255, 255, 255, 0.10);
    --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --s5: #d55181;
    --s6: #008300; --s7: #9085e9; --s8: #e66767;
    --accent: #3987e5;
    --warn: #e0954f; --label: #9a988f;
    --shadow: none;
    --heat: #2f6fc4; --heat-ink: #ffffff;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--plane); color: var(--ink);
    font: 15px/1.55 var(--sans);
  }
  .wrap { max-width: 1080px; margin: 0 auto; padding: 28px 24px 72px; }
  /* Content links carry the page's accent rather than the UA's blue/purple,
     which read as a different document pasted into this one. Nav and cards
     opt back out below. */
  a { color: var(--accent); text-underline-offset: 2px; }

  /* masthead: identity first, then where you are. Shares the wrap's column so
     it reads as part of the page rather than furniture bolted above it. */
  .masthead { display: flex; align-items: baseline; gap: 10px 20px; flex-wrap: wrap;
    padding-bottom: 14px; margin-bottom: 26px; border-bottom: 1px solid var(--border); }
  .brand { font-weight: 640; letter-spacing: -0.01em; white-space: nowrap; }
  /* the wordmark links home on served pages; it wears ink, not accent —
     it is identity, not a call-out */
  a.brand { color: inherit; text-decoration: none; }
  /* the tab icon's three ascending bars, echoed at the wordmark so the page
     and its tab read as one thing */
  .brand .mark { width: 15px; height: 15px; margin-right: 7px;
    vertical-align: -2px; }
  .brand .mark rect { fill: var(--accent); }
  .brand .tagline { font-weight: 400; color: var(--muted); font-size: 13px;
    letter-spacing: 0; }
  /* The switcher wears the page's established button vocabulary (the Copy
     button, the category cards): bordered pills on the surface tone, so the
     links read as controls rather than a row of words (Rishabh,
     2026-08-31). Colour and weight still do the you-are-here work; the
     border and hover do the this-is-clickable work. */
  .cats { margin-left: auto; display: flex; align-items: baseline;
    flex-wrap: wrap; gap: 8px; font-size: 13px; }
  .cats a { color: var(--ink-2); text-decoration: none; padding: 6px 13px;
    border: 1px solid var(--border); border-radius: 999px;
    background: var(--surface); transition: border-color 0.15s ease; }
  .cats a:hover { color: var(--ink); border-color: var(--accent); }
  /* you-are-here is an ink fill — a state, like the applied preset on the
     report; the accent stays reserved for hover and links */
  .cats a[aria-current="page"], .cats a[aria-current="page"]:hover {
    color: var(--plane); background: var(--ink); border-color: var(--ink);
    font-weight: 600; }
  /* publication state of a category you are about to open: a lowercase word
     in the status colour, never a series slot */
  .cats .pv { font-family: var(--mono); font-size: 11px; color: var(--warn); }
  .cats a[aria-current="page"] .pv { color: inherit; opacity: 0.8; }
  /* the one action in the masthead: outlined in ink so it reads as a button
     among the switcher's pills without borrowing the accent */
  .cats a.cta { color: var(--ink); border-color: var(--ink-2); font-weight: 600; }
  /* once the masthead wraps, the nav reads better under the wordmark than
     pushed to the far edge on a line of its own */
  @media (max-width: 560px) { .cats { margin-left: 0; } }
"""

# One mark definition for both pages, like the chrome CSS. The mark is the
# favicon's three ascending bars (api/http.py `_FAVICON`), redrawn in page
# tokens so the tab icon and the wordmark read as one identity.
_MARK_SVG = (
    '<svg class="mark" viewBox="0 0 32 32" aria-hidden="true">'
    '<rect x="4" y="19" width="6" height="9" rx="1.8"/>'
    '<rect x="13" y="12" width="6" height="16" rx="1.8"/>'
    '<rect x="22" y="4" width="6" height="24" rx="1.8"/>'
    "</svg>"
)
def _brand_html(served: bool, tagline: bool = False) -> str:
    """The masthead wordmark. On served pages it links home — the wordmark
    is the most-guessed way back to `/` — while the standalone report-html
    file keeps a plain span rather than a dead filesystem link. The tagline
    rides only the About masthead: on the report the hero states what this
    is a centimetre lower, and the landing screen was carrying the pitch
    three times in three type voices (F-17)."""
    inner = _MARK_SVG + "SharpBench"
    if tagline:
        inner += (
            '<br><span class="tagline">Benchmarked ratings for the services '
            "agents consume</span>"
        )
    if served:
        return f'<a class="brand" href="/">{inner}</a>'
    return f'<span class="brand">{inner}</span>'

_TEMPLATE = r"""<title>__TITLE__</title>
<style>""" + _CHROME_CSS + r"""
  /* Type: six sizes, three voices (verdict redesign, 2026-11-24). The page
     had grown to fourteen sizes, seven of them between 10.5 and 13.5px, and
     read as noise where the benchmark sites it competes with read as
     instruments. Serif is for the headline and section titles, sans for
     prose, mono for anything measured; the small-caps mono label names a
     column or a panel and nothing else. */
  :root { --t-xs: 11px; --t-s: 13px; --t-m: 15px; --t-l: 17px;
    --t-h2: 24px; --t-h1: 40px; }
  .lbl { font-family: var(--mono); font-size: var(--t-xs); font-weight: 400;
    text-transform: uppercase; letter-spacing: 0.08em; color: var(--label); }
  /* <small> defaults to 0.83em of whatever it sits in, which minted two
     more sizes (10.8px, 9.2px) the scale does not have */
  small { font-size: var(--t-xs); }

  /* hero strip: the positioning claim as a tagline, then the live counts.
     One headline scale per page (F-17) — the category's question below is
     the headline now, so the claim steps down to a serif line above it. */
  .hero { margin: 0 0 18px; }
  .claim { font-family: var(--display); font-size: var(--t-l); line-height: 1.3;
    margin: 0 0 8px; }
  /* An 18%-alpha inset box-shadow behind the phrase read as a stray text
     selection at a glance (`docs/site-feedback.md` F-9). An underline is
     unmistakably emphasis. */
  .claim em { font-style: normal; text-decoration: underline;
    text-decoration-color: var(--accent); text-decoration-thickness: 0.12em;
    text-underline-offset: 0.18em; }
  /* nowrap per count with literal " · " separators between them, so a wrap
     lands between counts and the dot stays at the line end */
  .stats { margin: 0; font-family: var(--mono); font-size: var(--t-xs);
    text-transform: uppercase; letter-spacing: 0.08em; color: var(--label);
    line-height: 1.7; }
  .stat { white-space: nowrap; }
  .stat b { font-weight: 600; color: var(--ink-2); font-variant-numeric: tabular-nums; }

  /* The headline is the question a visitor arrived with, and the paragraph
     under it answers it by name and date before any chart: the first
     provider name used to sit a full screen down (competitive review,
     2026-11-24). */
  header h1 { font-family: var(--display); font-weight: 600;
    font-size: clamp(28px, 4.6vw, var(--t-h1)); line-height: 1.1;
    letter-spacing: -0.02em; margin: 0 0 18px; text-wrap: balance; }
  .lead { font-size: var(--t-l); line-height: 1.55; color: var(--ink-2);
    margin: 0 0 26px; max-width: 76ch; text-wrap: pretty; }
  .lead b { color: var(--ink); font-weight: 600; }
  /* Three named picks, each with the rule that chose it — a pick without a
     stated rule is an opinion, and this page does not have opinions. */
  .picks { display: grid; grid-template-columns: repeat(var(--n, 3), minmax(0, 1fr));
    border-top: 1px solid var(--border); border-bottom: 1px solid var(--border);
    margin: 0 0 16px; }
  .pick { padding: 20px 24px 20px 0; min-width: 0; }
  .pick + .pick { border-left: 1px solid var(--border); padding-left: 24px; }
  .pkname { display: flex; align-items: center; gap: 9px; margin: 9px 0 8px;
    font-family: var(--display); font-size: var(--t-h2); line-height: 1.15; }
  .pkstat { font-family: var(--mono); font-size: var(--t-s);
    font-variant-numeric: tabular-nums; }
  .pknote { font-size: var(--t-s); color: var(--ink-2); margin-top: 7px; }
  .pkrule { font-size: var(--t-s); color: var(--label); margin-top: 6px; }
  @media (max-width: 760px) {
    .picks { grid-template-columns: 1fr; }
    .pick { padding: 16px 0; }
    .pick + .pick { border-left: 0; padding-left: 0;
      border-top: 1px solid var(--border); }
  }
  /* Who pays is the first thing a reader of a ranking asks, so it is
     answered on the landing view, not only on /about. One quiet line under
     the answer it qualifies. */
  .trust { margin: 0; font-size: var(--t-s); color: var(--label); }
  .trust a { color: var(--ink-2); }
  .meta { color: var(--label); font-size: var(--t-s); margin: 0; }
  .meta code { font-family: var(--mono); font-size: var(--t-s); }

  /* Caveats sit under the headline, not above it: a reader should learn what
     the page is before learning how to qualify it. */
  .caveats { margin: 18px 0 0; padding: 12px 16px; background: var(--surface);
    border: 1px solid var(--border); border-left: 3px solid var(--baseline);
    border-radius: 8px; }
  .caveats.preview { border-left-color: var(--warn); }
  .caveats b { font-size: var(--t-s); }
  details.caveats summary { padding: 0; font-size: var(--t-s); font-weight: 400;
    cursor: pointer; }
  .cavleads { color: var(--ink-2); margin-left: 8px; }
  details.caveats[open] .cavleads { display: none; }
  .caveats ul { margin: 6px 0 0; padding-left: 18px; }
  .caveats li { color: var(--ink-2); font-size: var(--t-s); margin: 3px 0; }
  .caveats li b { color: var(--ink); }

  /* jump nav: one slim sticky row. These anchors are the shareable URLs.
     Opaque plane background, since content scrolls beneath it; the row
     itself scrolls sideways rather than wrapping into a block. */
  .secnav { position: sticky; top: 0; z-index: 5; display: flex;
    align-items: baseline; gap: 4px 16px; margin: 26px 0 0; padding: 10px 0;
    background: var(--plane); border-bottom: 1px solid var(--border);
    overflow-x: auto; font-size: var(--t-s); white-space: nowrap; }
  .secnav a { color: var(--ink-2); text-decoration: underline;
    text-decoration-color: var(--baseline); text-underline-offset: 3px; }
  .secnav a:hover, .secnav a:focus-visible { color: var(--ink);
    text-decoration-color: var(--accent); }
  /* where you are: the section in view, marked as the page scrolls */
  .secnav a[aria-current="true"] { color: var(--ink); font-weight: 600;
    text-decoration-color: var(--accent); text-decoration-thickness: 2px; }
  /* anchored sections stop below the sticky row, not underneath it */
  section, footer, #axes, #reasoning details { scroll-margin-top: 52px; }

  section { margin-top: 56px; }
  h2 { font-family: var(--display); font-weight: 600; font-size: var(--t-h2);
    line-height: 1.2; letter-spacing: -0.01em; margin: 0 0 6px; }
  .hint { color: var(--ink-2); font-size: var(--t-s); margin: 0 0 16px;
    max-width: 80ch; }
  .hint code, footer code { font-family: var(--mono); font-size: var(--t-s); }
  .panel { background: var(--surface); border: 1px solid var(--border);
    border-radius: 8px; padding: 18px 22px; box-shadow: var(--shadow); }
  /* two sections abreast where the column allows; a hidden one leaves the
     other the full width */
  .duo { display: grid; gap: 0 48px;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 420px), 1fr)); }
  .duo > section { min-width: 0; }

  /* Hovering or focusing a provider anywhere dims every other provider on
     every panel: six crossing lines are unreadable until one is isolated. */
  [data-p] { transition: opacity 0.15s ease; }
  .dimmed { opacity: 0.2; }
  [data-hl] { cursor: default; }
  [data-hl]:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

  /* ranking: one row per provider carrying everything the page knows about
     it — place, the ranks it could plausibly hold, composite, its range
     across the window, and all four axes with a bar each. */
  .rhead { display: flex; flex-wrap: wrap; align-items: flex-end;
    justify-content: space-between; gap: 12px 24px; margin-bottom: 14px; }
  .rhead h2 { margin-bottom: 4px; }
  .wline { margin: 0; font-family: var(--mono); font-size: var(--t-s);
    color: var(--ink-2); font-variant-numeric: tabular-nums; }
  #ranking .panel { padding: 8px 22px 14px; }
  .rankhead, .rankrow { display: grid; gap: 18px; align-items: center;
    grid-template-columns: 58px minmax(140px, 1.25fr) 74px minmax(140px, 1.4fr) minmax(0, 3.3fr); }
  .rankhead { align-items: end; padding: 10px 0; border-bottom: 1px solid var(--border); }
  .rankhead small { display: block; text-transform: none; letter-spacing: 0;
    white-space: nowrap; }
  .rax { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; }
  .rankrow { padding: 11px 0; border-bottom: 1px solid var(--grid); }
  .rankpos { font-family: var(--mono); font-size: var(--t-m); color: var(--ink-2);
    line-height: 1.25; font-variant-numeric: tabular-nums; }
  .rankpos small { display: block; font-size: var(--t-xs); color: var(--label);
    white-space: nowrap; }
  .pname { font-weight: 600; display: flex; align-items: center; gap: 8px;
    min-width: 0; }
  .pn { display: flex; flex-direction: column; min-width: 0; }
  /* which variant of the provider was called — the adapter's own config
     snapshot, with the price source one hover away */
  .pvar { font-family: var(--mono); font-size: var(--t-xs); font-weight: 400;
    color: var(--label); overflow: hidden; text-overflow: ellipsis;
    white-space: nowrap; }
  .swatch { width: 10px; height: 10px; border-radius: 3px; flex: none; }
  /* the provider's own mark rides beside the swatch; identity colour still
     belongs to the swatch and the charts, so the mark is never a colour
     source — it is recognition, like the favicon in a browser tab */
  .plogo { width: 14px; height: 14px; border-radius: 3px; flex: none;
    vertical-align: -2px; }
  .rankval { font-family: var(--mono); font-size: var(--t-m); font-weight: 600;
    font-variant-numeric: tabular-nums; line-height: 1.25; }
  .rankval .delta { display: block; font-weight: 400; font-size: var(--t-xs);
    color: var(--label); }
  /* The range strip: a provider's composite across every batch in the
     window, on one shared zoomed scale. Uncertainty drawn on the mark, where
     the eye already is, instead of two sections down — a 0.014 lead inside a
     0.029 range is visibly not a lead. Neutral ink, never a series colour:
     identity stays on the swatch. */
  .strip { position: relative; height: 26px; }
  .strip .sax { position: absolute; left: 0; right: 0; top: 12px; height: 1px;
    background: var(--grid); }
  .strip .rg { position: absolute; top: 8px; height: 9px; border-radius: 2px;
    background: color-mix(in srgb, var(--ink) 24%, transparent); }
  .strip .tk { position: absolute; top: 8px; width: 1px; height: 9px;
    background: color-mix(in srgb, var(--ink) 50%, transparent); }
  .strip .dot { position: absolute; top: 6px; width: 13px; height: 13px;
    border-radius: 50%; background: var(--ink); border: 2px solid var(--surface);
    transform: translateX(-50%); }
  .sticks { position: relative; height: 13px; margin-top: 4px;
    text-transform: none; letter-spacing: 0; font-variant-numeric: tabular-nums; }
  .sticks span { position: absolute; transform: translateX(-50%); }
  .sticks span:first-child { transform: none; }
  .sticks span:last-child { transform: translateX(-100%); }
  /* a single batch has no range to draw; the composite gets a plain bar from
     a true zero instead, so the column never sits empty */
  .zbar { height: 6px; background: var(--grid); }
  .zbar i { display: block; height: 100%; background: var(--ink-2);
    transition: width 0.35s ease; }
  /* an axis cell: the measured value, its unit demoted, and a bar drawn
     against the same fixed scale the score uses */
  .axc { min-width: 0; }
  .axc b { display: block; font-family: var(--mono); font-size: var(--t-s);
    font-weight: 500; font-variant-numeric: tabular-nums; white-space: nowrap; }
  .axc b small { font-size: var(--t-xs); font-weight: 400; color: var(--label); }
  .axc .mb { height: 4px; margin-top: 5px; background: var(--grid); }
  .axc .mb i { display: block; height: 100%; background: var(--ink-2);
    transition: width 0.35s ease; }
  /* an axis where every provider is identical carries no information this
     batch; it says so rather than reading as a real result */
  .axc.flat, .rankhead .flat { opacity: 0.55; }
  .unranked .rankval { color: var(--label); font-weight: 400; }
  /* On a phone the row becomes a card: identity and value, then the range
     across the full width (magnitude is the one thing a bar encodes — P1
     review, 2026-08-24), then the four axes two abreast with their labels. */
  @media (max-width: 760px) {
    .rankhead { display: none; }
    .rankrow { grid-template-columns: 34px 1fr auto; row-gap: 9px;
      grid-template-areas: "pos name val" "bar bar bar" "ax ax ax"; }
    .rankpos { grid-area: pos; }
    .pname { grid-area: name; }
    .rankval { grid-area: val; text-align: right; }
    .rankbar { grid-area: bar; }
    .rax { grid-area: ax; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px 16px; }
    .axc::before { content: attr(data-label); display: block;
      font-family: var(--mono); font-size: var(--t-xs); text-transform: uppercase;
      letter-spacing: 0.08em; color: var(--label); margin-bottom: 2px; }
    #ranking .panel { padding: 4px 14px 12px; }
  }
  .scnote { margin: 12px 0 0; padding-top: 10px;
    border-top: 1px solid var(--grid); color: var(--label); font-size: var(--t-s); }
  .scnote b { color: var(--ink-2); }
  /* what changed tonight: movement between the two newest batches, at the
     current weights. One muted line — a changelog note, not another panel. */
  .since { margin: 12px 0 0; color: var(--label); font-size: var(--t-s); }
  .since b { color: var(--ink-2); }
  /* a panel whose input makes its output meaningless says so rather than
     drawing a ranking out of nothing */
  .void { color: var(--ink-2); font-size: var(--t-m); padding: 14px 0 6px; }
  .void code { font-family: var(--mono); font-size: var(--t-s); color: var(--ink); }

  /* The view you built is a link: weights live in the URL under the API's
     own parameter names, so a ranking at someone's constraints can be cited.
     One small button under the ranking, level with the custom-weights
     disclosure — a full-width bar spelling the address out repeated what
     the address bar already shows. */
  .rtools { display: flex; align-items: flex-start; gap: 8px 16px; margin-top: 12px; }
  .rtools .wcustom { flex: 1; min-width: 0; margin-top: 0; padding-top: 6px; }
  .rtools .copy { flex: none; }
  @media (max-width: 560px) { .rtools { flex-direction: column; } }
  .btn, .presets button, .heattoggle, .copy {
    font: 500 var(--t-s) var(--sans); color: var(--ink-2);
    background: var(--surface); border: 1px solid var(--baseline);
    border-radius: 999px; padding: 7px 13px; cursor: pointer;
    transition: border-color 0.15s ease, background-color 0.15s ease; }
  .btn:hover, .presets button:hover, .heattoggle:hover, .copy:hover {
    color: var(--ink); border-color: var(--accent); }
  .presets { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  /* The applied preset is a state, not a call to action: it wears the same
     ink fill as the masthead's current category, never the accent. No preset
     is marked once the sliders leave all four definitions — custom weights
     are custom. */
  .presets button.active, .presets button.active:hover { color: var(--plane);
    background: var(--ink); border-color: var(--ink); font-weight: 600; }
  .btn:focus-visible, .presets button:focus-visible, .heattoggle:focus-visible,
  .copy:focus-visible, .axcell:focus-visible, summary:focus-visible {
    outline: 2px solid var(--accent); outline-offset: 2px; }
  /* weights. Sliders are independent — a drag never moves the others; the
     effective shares are zero-sum in the math and reported beside each label.
     The rule is stated at the block itself, as its heading (F-12). Folded:
     the presets answer most visitors, and four sliders open under the
     ranking pushed everything else a screen down. */
  .wcustom { margin-top: 12px; }
  .wcustom > summary { font-size: var(--t-s); color: var(--ink-2); cursor: pointer;
    width: fit-content; }
  .whint { margin: 12px 0 0; font-size: var(--t-s); color: var(--label);
    line-height: 1.5; max-width: 80ch; }
  .whint b { color: var(--ink-2); font-weight: 600; }
  .weights { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px;
    margin-top: 12px; }
  /* four abreast leaves each slider ~70px on a phone — too narrow to drag
     with a thumb, and "reliability" ellipsizes its own label */
  @media (max-width: 560px) {
    .weights { grid-template-columns: repeat(2, 1fr); gap: 12px 16px; }
  }
  .weight label { display: flex; justify-content: space-between;
    font-size: var(--t-s); color: var(--ink-2); margin-bottom: 4px; }
  .weight output { font-family: var(--mono); font-size: var(--t-s);
    font-variant-numeric: tabular-nums; color: var(--ink); }
  .weight input { width: 100%; accent-color: var(--accent); }

  /* per task type: one row per type, widest quality gap first, each
     provider a dot on a shared scale — the row where the dots spread is the
     row where the choice matters */
  /* fixed outer columns: each row is its own grid, and an auto column
     would give every row's dots a different width and so a different scale */
  .ttrow { display: grid; grid-template-columns: 104px minmax(0, 1fr) 148px;
    gap: 6px 16px; align-items: center; padding: 10px 0;
    border-top: 1px solid var(--grid); }
  .ttname b { display: block; font-size: var(--t-s); font-weight: 600; }
  .ttname small, .ttwin small { display: block; font-family: var(--mono);
    font-size: var(--t-xs); color: var(--label); }
  .ttdots { position: relative; height: 18px; }
  .ttdots .sax { position: absolute; left: 0; right: 0; top: 8px; height: 1px;
    background: var(--grid); }
  .ttdots .d { position: absolute; top: 3px; width: 11px; height: 11px;
    border-radius: 50%; border: 1.5px solid var(--plane);
    transform: translateX(-50%); }
  .ttwin { text-align: right; font-size: var(--t-s); }
  /* the winner carries its provider swatch — identity rides the mark, the
     text itself stays in ink like every other label on the page */
  .ttwin .win { font-weight: 600; display: inline-flex; align-items: center; gap: 6px; }
  /* a provider with no measured runs of this type is named and marked, not
     dropped: absence from a row reads as "not offered" rather than "failed" */
  .ttmiss { grid-column: 2 / -1; font-size: var(--t-s); color: var(--label);
    font-style: italic; }
  /* the scale sits in the dots' own grid column, so its ends are the ends
     of every strip above it */
  .ttscale { display: flex; justify-content: space-between;
    font-family: var(--mono); font-size: var(--t-xs); color: var(--label); }
  .ttscalerow { padding-top: 6px; }
  @media (max-width: 560px) {
    .ttrow { grid-template-columns: 84px minmax(0, 1fr) 112px; gap: 6px 10px; }
  }

  /* stability: one overlaid chart, then the verdict per adjacent pair.
     Stacked per-provider sparklines shared a y-scale but sat in separate SVGs,
     so a crossover — the thing the panel exists to reveal — was invisible even
     though the data encoded it (`docs/site-feedback.md` F-2). */
  .histchart { position: relative; }
  .histchart svg { display: block; width: 100%; height: 170px; overflow: visible; }
  /* date ticks sit at their batch's true x position — an evenly spread row
     would lie about spacing whenever the window has a gap. First and last
     labels pin to the edges instead of centring past them. */
  .histdates { position: relative; height: 15px; margin-top: 6px;
    color: var(--label); font-family: var(--mono); font-size: var(--t-xs);
    font-variant-numeric: tabular-nums; }
  .histdates span { position: absolute; transform: translateX(-50%);
    white-space: nowrap; }
  .histdates span.start { transform: none; }
  .histdates span.end { transform: translateX(-100%); }
  .histscale { text-align: center; color: var(--label);
    font-family: var(--mono); font-size: var(--t-xs); margin-top: 2px;
    font-variant-numeric: tabular-nums; }
  .hlegend { margin-top: 14px; }
  /* the legend names each line and nothing more: the composite and its
     range are on the ranking row, and repeating both here made the panel a
     second ranking */
  .hrow { padding: 6px 0 2px; border-top: 1px solid var(--grid);
    font-size: var(--t-s); }
  /* the verdict sits *between* the two rows it compares, so the claim attaches
     to the gap rather than to either provider. The word carries the verdict;
     colour only repeats it — status colour, never a series slot. */
  .gap { display: grid; grid-template-columns: 92px 1fr; gap: 12px;
    align-items: baseline; font-size: var(--t-s); color: var(--ink-2);
    padding: 2px 0 8px 18px; }
  .gap .v { font-family: var(--mono); font-size: var(--t-xs);
    text-transform: uppercase; letter-spacing: 0.08em; color: var(--label); }
  .gap.overlap .v { color: var(--warn); }

  /* quality vs cost: two of the four axes plotted raw, one point per
     provider. The frontier is the brightest thing on the plot and the
     providers it beats step back — it wears neutral ink, never a series
     slot: a series colour on that line would dress it as a provider, the
     same rule that keeps --warn off the charts. Text in this SVG is real
     pixel-size text (the chart rebuilds at container width) rather than
     viewBox-scaled, which shrank labels unreadable at phone widths. */
  .sduo { display: grid; gap: 20px 44px; align-items: start;
    grid-template-columns: minmax(0, 0.8fr) minmax(0, 1.2fr); }
  @media (max-width: 860px) { .sduo { grid-template-columns: 1fr; } }
  .find { padding: 11px 0; border-top: 1px solid var(--grid);
    font-size: var(--t-s); color: var(--ink-2); }
  .find b { color: var(--ink); }
  .scatter svg { display: block; width: 100%; }
  .scatter text { font-family: var(--mono); font-size: 11px;
    fill: var(--label); font-variant-numeric: tabular-nums; }
  .scatter text.cap { text-transform: uppercase; letter-spacing: 0.08em; }
  .scatter text.pt { font-family: var(--sans); font-size: 13px;
    font-weight: 600; fill: var(--ink); }
  .scatter text.pt.dom { font-weight: 400; fill: var(--ink-2); }

  /* heatmap. `width: auto` so the label column sizes to its content — at
     width:100% it absorbed every spare pixel and shoved the provider columns
     against the right edge of the panel. */
  table.heat { border-collapse: separate; border-spacing: 2px; width: auto; }
  .heat th { font-size: var(--t-xs); font-weight: 600; color: var(--ink-2);
    text-align: left; padding: 4px 6px; vertical-align: bottom; }
  /* mark above name in every column: side by side, the longer names wrapped
     under their logo while the short ones did not, and one header row read
     as two different layouts */
  .heat th.pcol { text-align: center; }
  .heat th.pcol .plogo { display: block; margin: 0 auto 4px; }
  .heat td.tlabel { font-size: var(--t-s); color: var(--ink-2); padding: 0 18px 0 6px;
    white-space: nowrap; max-width: 46ch; overflow: hidden; text-overflow: ellipsis; }
  /* The table scrolls horizontally inside its own container on narrow
     screens; at 50 tasks the labels are the only way to know which row you
     are on, so they stay pinned while the provider columns scroll under
     them. Opaque background required — sticky cells paint over the ones
     passing beneath. */
  .heat td.tlabel, .heat th:first-child { position: sticky; left: 0;
    background: var(--surface); }
  .heat td.tlabel small { color: var(--label); }
  .axcell { width: 68px; height: 32px; text-align: center; border-radius: 3px;
    font-family: var(--mono); font-variant-numeric: tabular-nums;
    font-size: var(--t-s); font-weight: 500; cursor: pointer; }
  .axcell.empty { background: var(--grid); color: var(--label); font-weight: 400; }
  .heatmode { margin: 0 0 12px; }
  .heatkey { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 10px;
    margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--grid);
    font-size: var(--t-s); color: var(--label); }
  .heatkey .k { display: inline-flex; align-items: center; gap: 5px;
    font-family: var(--mono); font-size: var(--t-xs); }
  .heatkey .ksw { width: 22px; height: 14px; border-radius: 3px;
    border: 1px solid var(--border); }
  #tip { position: fixed; z-index: 10; max-width: 340px; background: var(--surface);
    border: 1px solid var(--baseline); border-radius: 8px; padding: 10px 12px;
    font-size: var(--t-s); color: var(--ink-2); box-shadow: 0 4px 16px rgba(0,0,0,0.18);
    pointer-events: none; display: none; }
  #tip b { color: var(--ink); }

  /* reasoning list: one quiet panel of hairline rows grouped by task type —
     fifty separate bordered accordion cards were the heaviest band left on
     the page (Rishabh, 2026-09-01, F-25). Every row is still a <details>
     with its task id, so the heatmap's click-to-jump lands unchanged. */
  #reasoning { border: 1px solid var(--border); border-radius: 8px;
    background: var(--surface); box-shadow: var(--shadow); padding: 2px 18px 6px; }
  .jgroup { padding: 16px 0 6px; }
  #reasoning details { border-top: 1px solid var(--grid); }
  /* where a category's task titles are URLs — one unbreakable string each
     — they pushed the whole page sideways on a phone, so a summary may
     break anywhere */
  #reasoning summary { cursor: pointer; padding: 9px 0; font-weight: 500;
    font-size: var(--t-s); list-style-position: outside; overflow-wrap: anywhere; }
  #reasoning summary small { font-weight: 400; color: var(--label);
    margin-left: 6px; font-family: var(--mono); font-size: var(--t-xs); }
  #reasoning .body { padding: 0 0 12px; }
  .jrow { padding: 10px 0; border-top: 1px solid var(--grid); font-size: var(--t-s); }
  /* the judgment a heatmap click was about, picked out of the task's six */
  .jrow.hit { background: color-mix(in srgb, var(--accent) 10%, transparent);
    margin: 0 -10px; padding: 10px; border-radius: 6px; }
  .jrow .jhead { display: flex; align-items: center; gap: 8px; font-weight: 600;
    margin-bottom: 3px; }
  .jrow .jscore { font-family: var(--mono); font-size: var(--t-s);
    font-variant-numeric: tabular-nums; color: var(--ink-2); font-weight: 400; }
  .jrow p { margin: 0; color: var(--ink-2); line-height: 1.6; }

  /* agent call-to-action. The install command is the primary action on the
     page and copying it meant scroll-then-select inside a horizontally
     scrolling <pre> on mobile, so each block carries its own copy button. */
  .usegrid { display: grid; gap: 14px;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 280px), 1fr)); }
  .ucard { background: var(--surface); border: 1px solid var(--border);
    border-radius: 8px; padding: 16px 18px 18px; min-width: 0; }
  .cmd { position: relative; margin: 8px 0 0; }
  .cmd pre { margin: 0; padding: 11px 78px 11px 13px; background: var(--plane);
    border: 1px solid var(--border); border-radius: 6px; overflow-x: auto;
    font-family: var(--mono); font-size: var(--t-s); color: var(--ink-2); }
  .cmd pre b { color: var(--ink); font-weight: 600; }
  .cmd .copy { position: absolute; top: 6px; right: 6px; padding: 4px 10px;
    border-radius: 6px; }
  /* inside a card the block is narrow at every width, so commands wrap —
     and the copy button drops to the bottom edge, since reserving a column
     for it down the right side left the text a third of the card */
  .ucard .cmd pre { white-space: pre-wrap; overflow-wrap: anywhere;
    padding: 11px 13px 42px; }
  .ucard .cmd .copy { top: auto; bottom: 6px; }
  /* On a phone the command is wider than the screen either way. Wrapping beats
     scrolling here: the whole of it is readable at once, and the reserved
     right padding keeps every line clear of the copy button instead of running
     underneath it at scroll position 0. */
  @media (max-width: 560px) {
    .cmd pre { white-space: pre-wrap; overflow-wrap: anywhere; }
  }
  /* prose blocks (the "tell your agent" line) are sentences, not commands —
     they wrap at every width; horizontal scroll is for syntax only */
  .cmd.prose pre { white-space: pre-wrap; overflow-wrap: anywhere; }
  .cmd.prose pre { font-family: var(--sans); }
  /* footer: three short columns instead of one 170-word paragraph — how the
     numbers are made, what the weights and scales are, and which batch this
     is. The batch line and its download link moved here from under the
     headline, where they sat between the answer and the ranking. */
  footer { margin-top: 56px; padding-top: 20px; border-top: 1px solid var(--border);
    color: var(--label); font-size: var(--t-s); line-height: 1.6; }
  footer b { color: var(--ink-2); }
  .foot { display: grid; gap: 22px 44px;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 250px), 1fr)); }
  .foot p { margin: 6px 0 0; }
  @media (prefers-reduced-motion: reduce) {
    .zbar i, .axc .mb i, [data-p] { transition: none; }
  }
</style>

<div class="wrap">
  <div class="masthead">
    __BRAND__
    __NAV__
  </div>
__HERO__
  <header>
    <h1>__HEADING__</h1>
    <p class="lead" id="verdict"></p>
    <div class="picks" id="picks" hidden></div>
__HEROFOOT__
    __CAVEATS__
  </header>

  <nav class="secnav" id="secnav" aria-label="Sections" hidden></nav>

  <section id="ranking">
    <div class="rhead">
      <div>
        <h2>Ranking at your weights</h2>
        <p class="wline" id="wline"></p>
      </div>
      <div class="presets" id="presets" role="group" aria-label="Weight presets"></div>
    </div>
    <div class="panel">
      <div id="rankrows" aria-live="polite"></div>
      <p class="since" id="sincelast" hidden></p>
    </div>
    <div class="rtools">
      <details class="wcustom" id="wcustom">
        <summary>Custom weights</summary>
        <p class="whint"><b>Weights, not scores:</b> each slider sets how much its
          axis counts relative to the others; the share beside each label is the
          slider's effective weight, and the four always total 100%.</p>
        <div class="weights" id="weights"></div>
      </details>
      <button class="copy" id="sharecopy" type="button" data-copy="" hidden
        title="Copy a link to this ranking at these weights">Copy link to this view</button>
    </div>
  </section>

  <div class="duo">
    <section id="per-task-type" hidden>
      <h2>Where quality separates</h2>
      <p class="hint" id="bytype-hint"></p>
      <div id="bytype"></div>
    </section>

    <section id="stability" hidden>
      <h2>Does the order hold? <span id="history-count"></span></h2>
      <p class="hint" id="history-hint"></p>
      <div id="history"></div>
    </section>
  </div>

  <section id="quality-vs-cost" hidden>
    <div class="sduo">
      <div>
        <h2>Quality against cost</h2>
        <p class="hint">Judged quality against measured cost on this batch, raw; the
          weights never move this chart. The line is the Pareto frontier: nothing is
          both better and cheaper than a point on it.</p>
        <div id="tradeoff-notes"></div>
      </div>
      <div class="panel">
        <div class="scatter" id="tradeoff"></div>
      </div>
    </div>
  </section>

  <section id="quality-per-task">
    <h2>Quality per task, hardest first</h2>
    <p class="hint" id="heat-hint"></p>
    <div class="panel">
      <p class="heatmode"><button class="heattoggle" id="heattoggle" type="button"></button></p>
      <div style="overflow-x:auto"><table class="heat" id="heat"></table></div>
      <div class="heatkey" id="heatkey"></div>
    </div>
  </section>

  <section id="audit-trail">
    <h2>Judge reasoning — the audit trail</h2>
    <p class="hint">Every quality score links to a stored judgment, and every judgment
      to a raw run kept in that batch's archive, which is not public yet.
      Hardest task types and tasks first.</p>
    <div id="reasoning"></div>
  </section>

  <section id="use" hidden>
    <h2>Use this from your agent</h2>
    <div id="usebody"></div>
  </section>

  <footer id="methodology">
    <div class="foot">
      <div>
        <div class="lbl">Method</div>
        <p>Assessed quality, latency, cost, and reliability — every number computed
          from persisted benchmark runs, with quality scored by __INSTRUMENT__.</p>
        <p id="methodbody"></p>
      </div>
      <div>
        <div class="lbl">Weights and scales</div>
        <p id="scalesbody"></p>
      </div>
      <div>
        <div class="lbl">This batch</div>
        <p class="meta" id="meta"></p>
        <p id="batchbody"></p>
      </div>
    </div>
  </footer>
</div>
<div id="tip" role="tooltip"></div>

<script>
  const DATA = __DATA__;
  // eight slots covers the 5-8 providers a category is expected to carry;
  // beyond that they wrap and two providers share a colour
  const SLOTS = ["--s1", "--s2", "--s3", "--s4", "--s5", "--s6", "--s7", "--s8"];
  const AXES = ["quality", "latency", "cost", "reliability"];
  const PRESETS = {
    "Published weights": DATA.weights,
    "Quality-first":     { quality: 0.85, latency: 0.05, cost: 0.05, reliability: 0.05 },
    "Cost-sensitive":    { quality: 0.25, latency: 0.05, cost: 0.60, reliability: 0.10 },
    "Latency-sensitive": { quality: 0.25, latency: 0.60, cost: 0.05, reliability: 0.10 },
  };

  const esc = s => String(s).replace(/[&<>"]/g, c =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  // A task is labelled from the keys its category declared, never from a
  // hardcoded field: `query` is empty for every category that has no such key,
  // which left scraping's audit trail showing an id and no target.
  const INPUT_KEYS = [...(DATA.task_input?.required || []),
                      ...(DATA.task_input?.optional || [])];
  const PRIMARY = INPUT_KEYS[0];
  // the headline value: the first declared key, with a URL's scheme stripped
  // so the host leads the line rather than seven characters of protocol.
  // Bounded to one line: code-execution's first key is a whole program, and a
  // label is a label — the full input stays in the embedded payload.
  const taskTitle = t => {
    const v = t.input?.[PRIMARY];
    if (v == null) return "";
    const line = String(v).replace(/^https?:\/\//, "").split("\n")[0];
    return line.length > 80 ? line.slice(0, 79) + "…" : line;
  };
  // everything else the task carries, after its type
  const taskMeta = t => [t.type, ...INPUT_KEYS.slice(1)
    .filter(k => t.input?.[k] != null && t.input[k] !== "")
    .map(k => String(t.input[k]))].join(" · ");

  // color follows the entity: slots assigned in alphabetical provider order, never by rank
  const providers = [...DATA.providers].sort((a, b) => a.provider.localeCompare(b.provider));
  const slotOf = {};
  providers.forEach((p, i) => slotOf[p.provider] = `var(${SLOTS[i % SLOTS.length]})`);
  // the provider's own mark, next to — never instead of — its series swatch:
  // colour stays the identity encoding on every chart, the mark makes rows
  // scannable as real companies. Data URIs from the embedded payload, so the
  // self-contained guarantee holds; a provider without one gets swatch only.
  const logoOf = p => DATA.logos && DATA.logos[p]
    ? `<img class="plogo" src="${DATA.logos[p]}" alt="">` : "";

  let weights = { ...DATA.weights };

  // `_resolve_weights` rejects an all-zero override ("At least one weight must
  // be positive"). This page has to mirror the guards, not just the arithmetic:
  // without it, dragging every slider to 0 rendered five identical 0.000 scores
  // as a strict alphabetical 1–5 ranking while the API 400'd on the same input.
  const zeroed = () => AXES.every(a => !weights[a]);
  const VOID_NOTE = `<div class="void">Every weight is zero, so there is no composite
    to rank by — the API rejects the same input with
    <code>At least one weight must be positive</code>. Raise a slider to rank again.</div>`;

  // mirrors scoring/scores.py — keep in sync. All axes are absolute: latency
  // and cost score against the published reference scales, never the batch.
  const ref = (v, max) => Math.max(0, 1 - v / max);
  // one scorer for every panel: the ranking, the per-type table and the
  // history sparklines all take the same {quality,p50,cost_per_1k,reliability}
  const score1 = (p, w) => (p.quality == null || p.p50 == null) ? null :
    w.quality * p.quality + w.reliability * p.reliability +
    w.latency * ref(p.p50, DATA.scales.latency_max_ms) +
    w.cost * ref(p.cost_per_1k, DATA.scales.cost_max_usd_per_1k);

  function composites(w) {
    return providers.map(p => ({ ...p, composite: score1(p, w) }))
      .sort((a, b) => (a.composite == null) - (b.composite == null) ||
                      (b.composite ?? 0) - (a.composite ?? 0));
  }

  // rank a {provider: axes} map at the current weights
  function rankMap(map, w) {
    return Object.entries(map)
      .map(([provider, ax]) => ({ provider, composite: score1(ax, w) }))
      .filter(x => x.composite != null)
      .sort((a, b) => b.composite - a.composite);
  }

  // ---- derived facts shared by the verdict, the ranking and the panels ----
  const HIST = DATA.history || [];
  const listAnd = xs => xs.length < 2 ? xs.join("")
    : xs.slice(0, -1).join(", ") + " and " + xs[xs.length - 1];

  // Every provider's composite across the served window at weights `w`:
  // {provider: {vals, min, max}}. Empty when the window holds one batch — a
  // single batch has no range, and nothing below pretends it does.
  function spansAt(w) {
    const out = {};
    if (HIST.length < 2) return out;
    providers.forEach(p => {
      const vals = HIST.map(n => n.providers[p.provider]
        ? score1(n.providers[p.provider], w) : null).filter(v => v != null);
      if (vals.length) out[p.provider] =
        { vals, min: Math.min(...vals), max: Math.max(...vals) };
    });
    return out;
  }
  // The ranks a provider could plausibly hold: everyone whose worst batch
  // beats its best is certainly above it, everyone whose best batch loses to
  // its worst is certainly below. This is the stability panel's own
  // best-versus-worst rule, read per provider instead of per adjacent pair —
  // so the ranking can never claim more resolution than the verdicts do.
  function rankSpread(name, spans) {
    const me = spans[name];
    if (!me) return null;
    const others = Object.entries(spans).filter(([n]) => n !== name).map(([, s]) => s);
    const above = others.filter(s => s.min > me.max).length;
    const below = others.filter(s => s.max < me.min).length;
    return [above + 1, others.length + 1 - below];
  }

  // Pareto dominance on the two raw axes the scatter plots: a provider is
  // dominated when another is at least as good on both and better on one.
  // Reads measured values, never score1, so no weight reaches it.
  const QC = providers.filter(p => p.quality != null && p.cost_per_1k != null);
  const dominatorsOf = p => QC.filter(o => o !== p &&
    o.quality >= p.quality && o.cost_per_1k <= p.cost_per_1k &&
    (o.quality > p.quality || o.cost_per_1k < p.cost_per_1k));
  const FRONT = QC.filter(p => !dominatorsOf(p).length)
    .sort((a, b) => a.cost_per_1k - b.cost_per_1k);

  // Per task type: judged quality per provider and the gap between best and
  // worst. The widest gap is where the choice of provider matters most, so
  // every per-type surface on the page leads with it instead of with
  // whichever type sorts first alphabetically (which was `factual`, where
  // every provider scores within three hundredths of the next).
  const TYPE_INFO = Object.keys(DATA.by_type || {}).map(t => {
    const qs = Object.entries(DATA.by_type[t])
      .filter(([, a]) => a.quality != null)
      .map(([provider, a]) => ({ provider, q: a.quality }))
      .sort((a, b) => b.q - a.q);
    return { type: t, qs, n: DATA.tasks.filter(x => x.type === t).length,
      gap: qs.length > 1 ? qs[0].q - qs[qs.length - 1].q : 0 };
  }).sort((a, b) => b.gap - a.gap || a.type.localeCompare(b.type));
  const TYPE_ORDER = TYPE_INFO.map(i => i.type);

  // Cross-highlight: pointing at (or focusing) a provider on any surface
  // marked data-hl dims every other provider on every surface marked data-p.
  let hot = null;
  function setHot(p) {
    if (hot === p) return;
    hot = p;
    document.querySelectorAll("[data-p]").forEach(el =>
      el.classList.toggle("dimmed", !!p && el.dataset.p !== p));
  }

  function renderByType() {
    const section = document.getElementById("per-task-type");
    if (TYPE_INFO.length < 2) return;           // nothing to compare
    section.hidden = false;

    if (zeroed()) {
      document.getElementById("bytype").innerHTML = VOID_NOTE;
      document.getElementById("bytype-hint").textContent = "";
      return;
    }

    const blendedWinner = composites(weights)[0]?.provider;
    // one shared scale for every row, floored to a tenth so the axis reads
    const allQ = TYPE_INFO.flatMap(i => i.qs.map(x => x.q));
    const lo = Math.min(0.5, Math.floor(Math.min(...allQ) * 10) / 10);
    const pos = q => ((q - lo) / (1 - lo) * 100).toFixed(1);
    let differing = 0;
    const rows = TYPE_INFO.map(info => {
      const ranked = rankMap(DATA.by_type[info.type], weights);
      const win = ranked[0];
      if (win && win.provider !== blendedWinner) differing++;
      const dots = info.qs.map(x => `<span class="d" data-p="${esc(x.provider)}"
        title="${esc(x.provider)} ${x.q.toFixed(2)}"
        style="left:${pos(x.q)}%;background:${slotOf[x.provider]}"></span>`).join("");
      // the full per-type order rides the winner's tooltip: printed under
      // every row it was thirty provider names nobody was comparing
      const order = ranked.map(r => `${r.provider} ${r.composite.toFixed(3)}`).join(" › ");
      // A provider whose runs of this type all failed has no composite. Naming
      // it and marking it says "measured, no result"; dropping it silently
      // reads as "does not do this kind of task".
      const seen = new Set(ranked.map(r => r.provider));
      const missing = providers.map(p => p.provider).filter(n => !seen.has(n));
      const gap = missing.length
        ? `<div class="ttmiss" title="no scored runs of this task type">no scored runs: ${
            missing.map(esc).join(", ")}</div>`
        : "";
      return `<div class="ttrow">
        <div class="ttname"><b>${esc(info.type)}</b><small>${info.n} task${
          info.n === 1 ? "" : "s"}</small></div>
        <div class="ttdots"><span class="sax"></span>${dots}</div>
        <div class="ttwin">${win ? `<span class="win" title="${esc(order)}"><span class="swatch"
          style="background:${slotOf[win.provider]}"></span>${logoOf(win.provider)}${
          esc(win.provider)}</span>` : "–"}<small>gap ${info.gap.toFixed(2)}</small></div>
        ${gap}
      </div>`;
    }).join("");
    document.getElementById("bytype").innerHTML = rows + `<div class="ttrow ttscalerow">
      <div></div><div class="ttscale"><span>quality ${lo.toFixed(1)}</span><span>1.0</span></div>
      <div></div></div>`;
    document.getElementById("bytype-hint").innerHTML = (differing === 0
      ? `<b>${esc(blendedWinner)}</b> wins every task type at these weights.`
      : `The blended #1 (<b>${esc(blendedWinner)}</b>) is <b>not</b> the best choice for
         ${differing} of ${TYPE_INFO.length} task types.`) + ` Widest quality gap first; each
         dot is a provider's judged quality, and the name wins that type at these weights.`;
  }

  // Batches, and the nights they fall on, are not the same number: a re-run
  // and a night are one point each on this chart, and calling twelve batches
  // over six dates "12 nights" overstates exactly the sample the panel exists
  // to defend.
  const NIGHTS = new Set((DATA.history || []).map(n => n.date)).size;

  function renderHistory() {
    const hist = DATA.history || [];
    const section = document.getElementById("stability");
    if (hist.length < 2) return;                // a single batch proves nothing
    section.hidden = false;
    document.getElementById("history-count").textContent =
      NIGHTS === hist.length ? `${hist.length} nights`
                             : `${hist.length} batches over ${NIGHTS} nights`;

    const box = document.getElementById("history");
    if (zeroed()) { box.innerHTML = VOID_NOTE; return; }
    document.getElementById("history-hint").innerHTML =
      `Each line is a provider's composite per batch, at the weights above. A pair is
       <b>separated</b> only when the lower one's best batch scores below the higher
       one's worst.`;

    // in the ranking's order, not alphabetical: the panel sits directly under
    // the ranking and answers "does *that* order hold", so the rows have to
    // line up with it. Re-sorts with the sliders, as the ranking does.
    const series = composites(weights).map(p => ({
      provider: p.provider,
      points: hist.map(n => n.providers[p.provider] ? score1(n.providers[p.provider], weights) : null),
    })).filter(s => s.points.some(v => v != null));
    series.forEach(s => {
      const vals = s.points.filter(v => v != null);
      s.min = Math.min(...vals); s.max = Math.max(...vals);
      s.last = vals[vals.length - 1];
    });

    const all = series.flatMap(s => s.points).filter(v => v != null);
    const lo = Math.min(...all), hi = Math.max(...all);
    const pad = (hi - lo) * 0.12 || 0.01;
    const y0 = lo - pad, y1 = hi + pad;
    const W = 100, H = 40;                      // viewBox units, scaled by CSS
    const x = i => hist.length === 1 ? W / 2 : (i / (hist.length - 1)) * W;
    const y = v => H - ((v - y0) / (y1 - y0)) * H;

    // One overlaid chart rather than a stack of separate SVGs: the y-scale was
    // already shared, but a crossover between two providers — the whole point
    // of the panel — cannot be seen across two boxes.
    const lines = series.map(s => {
      const pts = s.points.map((v, i) => v == null ? null : `${x(i).toFixed(2)},${y(v).toFixed(2)}`)
        .filter(Boolean).join(" ");
      return `<polyline data-p="${esc(s.provider)}" points="${pts}" fill="none" stroke="${slotOf[s.provider]}"
        stroke-width="2" vector-effect="non-scaling-stroke"
        stroke-linejoin="round" stroke-linecap="round"/>`;
    }).join("");
    // one rule per batch, so the reader can count the sample the panel rests on
    // — a flat line over twelve points and over three is not the same claim
    const ticks = hist.map((_, i) =>
      `<line x1="${x(i).toFixed(2)}" y1="0" x2="${x(i).toFixed(2)}" y2="${H}"
         stroke="var(--grid)" stroke-width="1" vector-effect="non-scaling-stroke"/>`).join("");

    // legend rows in ranking order, with the verdict for each adjacent pair
    // rendered in the gap it describes
    const rows = series.map((s, i) => {
      const row = `
        <div class="hrow" data-p="${esc(s.provider)}" data-hl tabindex="0">
          <div class="pname"><span class="swatch"
            style="background:${slotOf[s.provider]}"></span>${logoOf(s.provider)}${esc(s.provider)}</div>
        </div>`;
      const next = series[i + 1];
      if (!next) return row;
      const clear = s.min > next.max;
      return row + `<div class="gap${clear ? "" : " overlap"}"><span class="v">${
        clear ? "› separated" : "≈ overlap"}</span><span>${clear
        ? `above ${esc(next.provider)} in every batch`
        : `trades places with ${esc(next.provider)}; ranks ${i + 1}–${i + 2} not resolved`}</span></div>`;
    }).join("");

    // Date ticks at their true x positions (x() is in viewBox units of 100,
    // which is also percent): first, last, and up to two between, deduped —
    // several batches can land on one date, and only the first of a date
    // gets a label. In-SVG text is off the table: the chart stretches with
    // preserveAspectRatio="none", which would stretch the glyphs with it.
    const tickAt = [...new Set([0, Math.round((hist.length - 1) / 3),
      Math.round(2 * (hist.length - 1) / 3), hist.length - 1])];
    const dateTicks = [];
    for (const i of tickAt)
      if (!dateTicks.some(t => t.date === hist[i].date))
        dateTicks.push({ i, date: hist[i].date });
    const dateRow = dateTicks.map((t, k) =>
      `<span class="${k === 0 ? "start" : k === dateTicks.length - 1 ? "end" : ""}"
         style="left:${x(t.i).toFixed(2)}%">${esc(t.date)}</span>`).join("");

    // Errata acting in this window, stated where their gaps are drawn: an
    // exclusion nobody can see the reason for reads as manipulation, which
    // is exactly what published errata exist to resist. Grouped by
    // (provider, reason) so four nights of one incident read as one line.
    const errGroups = {};
    (DATA.errata || []).forEach(e => {
      const k = e.provider + "|" + e.reason;
      (errGroups[k] = errGroups[k] || { provider: e.provider, reason: e.reason,
        n: 0, dates: [] }).n++;
      if (!errGroups[k].dates.includes(e.date)) errGroups[k].dates.push(e.date);
    });
    const errNote = Object.keys(errGroups).length === 0 ? "" :
      `<div class="scnote">errata — gaps on this chart are published
        exclusions, not missing data: ${Object.values(errGroups).map(g =>
        `<b>${esc(g.provider)}</b> on ${g.n} batch${g.n === 1 ? "" : "es"}
         (${esc(g.dates[0])}${g.dates.length > 1 ? " → " + esc(g.dates[g.dates.length - 1]) : ""})
         — ${esc(g.reason)}`).join("; ")}. Account-state failures on our side,
        never the provider's service; the stored runs and archives are
        untouched.</div>`;

    box.innerHTML = `
      <div class="histchart">
        <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img"
          aria-label="Composite score per batch, one line per provider">
          ${ticks}${lines}
        </svg>
      </div>
      <div class="histdates">${dateRow}</div>
      <div class="histscale">composite ${y0.toFixed(2)} – ${y1.toFixed(2)}</div>
      <div class="hlegend">${rows}</div>${errNote}`;

    // Hover: the nearest batch's date and every line's value that night, so
    // the per-pair verdicts are checkable against the drawing instead of
    // taken on faith. Listeners die with the svg on re-render — no stacking.
    const chartSvg = box.querySelector(".histchart svg");
    chartSvg.addEventListener("mousemove", e => {
      const r = chartSvg.getBoundingClientRect();
      const i = Math.max(0, Math.min(hist.length - 1,
        Math.round((e.clientX - r.left) / r.width * (hist.length - 1))));
      const vals = series
        .map(s => ({ p: s.provider, v: s.points[i] }))
        .filter(o => o.v != null)
        .sort((a, b) => b.v - a.v)
        .map(o => `${esc(o.p)} ${o.v.toFixed(3)}`).join(" · ");
      tip.innerHTML = `<b>${esc(hist[i].date)} · batch ${esc(hist[i].batch.slice(0, 6))}…</b><br>${
        vals || "no scored providers in this batch"}`;
      tip.style.display = "block";
      const w = tip.offsetWidth, h = tip.offsetHeight;
      tip.style.left = Math.min(e.clientX + 14, innerWidth - w - 8) + "px";
      tip.style.top = (e.clientY + h + 24 > innerHeight ? e.clientY - h - 10 : e.clientY + 14) + "px";
    });
    chartSvg.addEventListener("mouseleave", () => tip.style.display = "none");
  }

  function renderRanking() {
    const box = document.getElementById("rankrows");
    document.getElementById("wline").textContent =
      AXES.map(a => `${a} ${Math.round(weights[a] * 100)}`).join(" · ");
    if (zeroed()) {
      box.innerHTML = VOID_NOTE;
    } else {
      const rows = composites(weights);
      const lead = rows[0]?.composite;
      const spans = spansAt(weights);
      const haveSpans = Object.keys(spans).length > 0;
      // One zoomed scale shared by every strip, recomputed at the current
      // weights and padded so no dot sits on the edge. A dot plot may zoom
      // where a bar may not: it encodes position, not length from zero.
      let lo = 0, hi = 1;
      if (haveSpans) {
        const all = Object.values(spans);
        lo = Math.min(...all.map(s => s.min));
        hi = Math.max(...all.map(s => s.max));
        const pad = (hi - lo) * 0.08 || 0.01;
        lo -= pad; hi += pad;
      }
      const pos = v => (v - lo) / (hi - lo) * 100;
      const head = `<div class="rankhead lbl">
        <div>Rank${haveSpans ? "<small>could be</small>" : ""}</div>
        <div>Provider</div>
        <div>Composite</div>
        <div>${haveSpans ? `${HIST.length}-batch range
          <div class="sticks"><span style="left:0">${lo.toFixed(2)}</span><span
            style="left:50%">${((lo + hi) / 2).toFixed(2)}</span><span
            style="left:100%">${hi.toFixed(2)}</span></div>` : "From zero"}</div>
        <div class="rax" id="axes">${AXES.map(a => `<div class="${flat(a) ? "flat" : ""}"
          title="${flat(a) ? "identical — no separation yet" : fmt[a].better}">${
          fmt[a].title}<small>${flat(a) ? "no separation" : fmt[a].short}</small></div>`).join("")}</div>
      </div>`;
      // Competition ranking: providers whose displayed score is the same share
      // a place. Numbering equal scores 1–5 presents a coin flip as an order.
      let place = 0, prev = null;
      box.innerHTML = head + rows.map((p, i) => {
        const shown = p.composite == null ? null : p.composite.toFixed(3);
        const tied = shown != null && shown === prev;
        if (!tied) place = i + 1;
        prev = shown;
        // Bars run from a true zero and strips are zoomed, so the gap to the
        // leader is printed rather than left to be eyeballed.
        const gap = (p.composite == null || i === 0 || tied && place === 1) ? ""
          : `<span class="delta">−${(lead - p.composite).toFixed(3)}</span>`;
        const sp = p.composite == null ? null : spans[p.provider];
        const spread = sp ? rankSpread(p.provider, spans) : null;
        const could = spread && spread[0] !== spread[1]
          ? `<small title="Its range across ${sp.vals.length} batch${
              sp.vals.length === 1 ? "" : "es"} overlaps ranks ${spread[0]} to ${
              spread[1]}">${spread[0]}–${spread[1]}</small>` : "";
        const cfg = (DATA.configs || {})[p.provider] || {};
        const variant = cfg.variant
          ? `<span class="pvar" title="${esc(cfg.variant)}${cfg.pricing_ref
              ? " — price: " + esc(cfg.pricing_ref) : ""}">${esc(cfg.variant)}</span>` : "";
        const bar = sp
          ? `<div class="strip" role="img" aria-label="composite ${sp.min.toFixed(3)} to ${
              sp.max.toFixed(3)} across ${sp.vals.length} batches"><span class="sax"></span><span
              class="rg" style="left:${pos(sp.min).toFixed(1)}%;width:${
              (pos(sp.max) - pos(sp.min)).toFixed(1)}%"></span>${sp.vals.map(v =>
              `<span class="tk" style="left:${pos(v).toFixed(1)}%"></span>`).join("")}<span
              class="dot" style="left:${pos(p.composite).toFixed(1)}%"></span></div>`
          : `<div class="zbar"><i style="width:${((p.composite ?? 0) * 100).toFixed(1)}%"></i></div>`;
        return `
        <div class="rankrow${p.composite == null ? " unranked" : ""}" data-p="${esc(p.provider)}" data-hl tabindex="0">
          <div class="rankpos">${p.composite == null ? "–" : (tied ? "=" : "") + place}${could}</div>
          <div class="pname"><span class="swatch" style="background:${slotOf[p.provider]}"></span>${logoOf(p.provider)}<span class="pn">${esc(p.provider)}${variant}</span></div>
          <div class="rankval">${shown ?? "unjudged"}${gap}</div>
          <div class="rankbar">${bar}</div>
          <div class="rax">${AXES.map(a => {
            const hint = fmt[a].hint ? fmt[a].hint(p) : "";
            return `<div class="axc${flat(a) ? " flat" : ""}" data-label="${a}"${
              hint ? ` title="${hint}"` : ""}><b>${fmt[a].cell(p)}</b>
              <div class="mb"><i style="width:${fmt[a].bar(p).toFixed(1)}%"></i></div></div>`;
          }).join("")}</div>
        </div>`;
      }).join("")
      + (haveSpans
        ? `<div class="scnote">Ticks are batches; the dot is this one. <b>Could be</b>:
            every rank its range overlaps. ↑ higher is better, ↓ lower.</div>`
        : "")
      // An unexplained gap reads as a data bug when it is actually the
      // integrity feature: a cold user seeing "unjudged" with a dash cannot
      // tell which (P1 review, 2026-08-24). One line says what it means and
      // what happens next — never scored as zero, retried on the next pass.
      + (rows.some(p => p.composite == null)
        ? `<div class="scnote">unjudged: ${rows.filter(p => p.composite == null)
            .map(p => esc(p.provider)).join(", ")} — no valid quality judgments in
            this batch, so no composite. The runs stay recorded as reliability
            data, and the next judge pass retries them rather than scoring
            zero.</div>`
        : "")
      // A provider judged from a subset of its ok runs was silent about it:
      // the page said nothing while the API's judged_runs told the truth
      // (red-team 2026-08-31). Same rule as the wholly-unjudged note, said
      // in place — unjudged runs are retried, never scored as zero.
      + (() => {
          const partial = (DATA.providers || []).filter(p =>
            p.quality != null && p.ok_runs != null && p.judged_runs < p.ok_runs);
          return partial.length
            ? `<div class="scnote">partially judged: ${partial.map(p =>
                `<b>${esc(p.provider)}</b> ${p.judged_runs} of ${p.ok_runs} ok runs`)
                .join(", ")} — the rest carry no valid judgment yet; they are
                retried by the next judge pass, never scored as zero.</div>`
            : "";
        })()
      // A provider errata'd off the serving batch is absent from the rows
      // above; silence there reads as "not offered" or worse, "quietly
      // dropped". Name it and the reason — the API response carries the
      // same disclosure in its errata field.
      + ((DATA.errata || []).some(e => e.batch === DATA.batch.id)
        ? `<div class="scnote">excluded by published erratum: ${
            (DATA.errata || []).filter(e => e.batch === DATA.batch.id).map(e =>
              `<b>${esc(e.provider)}</b> — ${esc(e.reason)}`).join("; ")
          }. An account-state failure on our side, not the provider's service;
          the stored runs are untouched.</div>`
        : "");
    }
    document.querySelectorAll("#presets button").forEach(b => {
      const pw = PRESETS[b.textContent];
      const on = AXES.every(a => Math.abs(pw[a] - weights[a]) < 0.005);
      b.classList.toggle("active", on);
      b.setAttribute("aria-pressed", String(on));
    });
  }

  // Competition places from a rankMap result, keyed by provider — the same
  // ties-share-a-place rule the ranking panel renders with (displayed values,
  // not raw floats), so no other consumer can claim a move the ranking itself
  // shows as a tie.
  const places = ranked => {
    const out = {}; let place = 0, prev = null;
    ranked.forEach((r, i) => {
      const s = r.composite.toFixed(3);
      if (s !== prev) place = i + 1;
      prev = s;
      out[r.provider] = place;
    });
    return out;
  };

  // "What changed tonight": movement between the two newest batches in the
  // window, recomputed at the current weights through the same shared scorer
  // as every other panel. Movement is what makes a nightly instrument worth
  // revisiting, and this is the one line that says whether there was any.
  function renderSinceLast() {
    const el = document.getElementById("sincelast");
    const hist = DATA.history || [];
    el.hidden = true;
    // needs a previous batch, and a history that ends at the batch this page
    // renders (build_payload guarantees that today; defensive if it moves)
    if (zeroed() || hist.length < 2 ||
        hist[hist.length - 1].batch !== DATA.batch.id) return;
    const prevNight = hist[hist.length - 2];
    const now = rankMap(hist[hist.length - 1].providers, weights);
    const before = rankMap(prevNight.providers, weights);
    if (!now.length || !before.length) return;
    const placeNow = places(now), placeBefore = places(before);
    const scoreBefore = Object.fromEntries(before.map(r => [r.provider, r.composite]));

    const moves = now
      .filter(r => placeBefore[r.provider] != null &&
                   placeBefore[r.provider] !== placeNow[r.provider])
      .map(r => `<b>${esc(r.provider)}</b> ${
        placeBefore[r.provider] > placeNow[r.provider] ? "up" : "down"} #${
        placeBefore[r.provider]} → #${placeNow[r.provider]}`);
    let mover = null;
    for (const r of now) {
      const sb = scoreBefore[r.provider];
      if (sb == null) continue;
      const d = r.composite - sb;
      if (!mover || Math.abs(d) > Math.abs(mover.d)) mover = { provider: r.provider, d };
    }
    // a provider in the previous batch but not this one is named, not
    // dropped — same rule as the per-type table: silent absence reads as
    // "not offered" when the honest reading is "not scored"
    const gone = before.map(r => r.provider).filter(p => placeNow[p] == null);

    const parts = [moves.length ? moves.join(", ") : "ordering unchanged"];
    if (mover && Math.abs(mover.d) >= 0.0005)
      parts.push(`largest composite move ${esc(mover.provider)} ${
        mover.d >= 0 ? "+" : "−"}${Math.abs(mover.d).toFixed(3)}`);
    if (gone.length) parts.push(`${gone.map(esc).join(", ")} not scored in this batch`);
    el.innerHTML = `Since the previous batch (${esc(prevNight.date)}): ${parts.join(" · ")}.`;
    el.hidden = false;
  }

  function rerender() {
    renderRanking();
    renderSinceLast();
    renderByType();
    renderHistory();
    renderShare();
    renderUse();
    // the panels were just rebuilt, so a provider under the pointer has to
    // be dimmed-around again
    if (hot) { const h = hot; hot = null; setHot(h); }
  }

  // Applying weights writes positions *and* shares — presets and initial
  // load, where the caller chooses the positions.
  function setWeights(w) {
    weights = { ...w };
    AXES.forEach(a => {
      document.getElementById("sl-" + a).value = Math.round(w[a] * 100);
      document.getElementById("ov-" + a).textContent = Math.round(w[a] * 100) + "%";
    });
    rerender();
  }

  // Dragging never moves the other sliders (site-feedback F-12, second pass):
  // positions stay where the user put them, normalization happens in the
  // math, and the share beside each label reports the effective weight. The
  // all-zero case still yields all-zero weights, so the panels render the
  // API's own guard message rather than a fake ranking (F-3).
  function readSliders() {
    const raw = {};
    AXES.forEach(x => raw[x] = +document.getElementById("sl-" + x).value);
    const total = AXES.reduce((s, x) => s + raw[x], 0);
    weights = Object.fromEntries(AXES.map(x => [x, total ? raw[x] / total : 0]));
    AXES.forEach(a => document.getElementById("ov-" + a).textContent =
      Math.round(weights[a] * 100) + "%");
    rerender();
  }

  document.getElementById("weights").innerHTML = AXES.map(a => `
    <div class="weight">
      <label for="sl-${a}">${a}<output id="ov-${a}"></output></label>
      <input type="range" id="sl-${a}" min="0" max="100" step="5">
    </div>`).join("");
  AXES.forEach(a =>
    document.getElementById("sl-" + a).addEventListener("input", readSliders));
  for (const name of Object.keys(PRESETS)) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = name;
    b.addEventListener("click", () => setWeights(PRESETS[name]));
    document.getElementById("presets").appendChild(b);
  }

  // The four axes, as columns of the ranking. Each provider's row carries
  // the measured value and a bar for every axis, so the axes stay separable
  // (agents weight them by their own constraints) without a second panel
  // repeating the provider list four times.
  // One unit for the latency pair, chosen once for the whole column by
  // magnitude: a column reading "664 / 767 ms" above "2.6 / 3.5 s" is a
  // column you have to convert before you can compare it.
  const LAT_MS = providers.every(p => p.p95 == null || p.p95 < 1000);
  const dur = (a, b) => LAT_MS
    ? `${Math.round(a)} / ${Math.round(b)} <small>ms</small>`
    : `${(a / 1000).toFixed(1)} / ${(b / 1000).toFixed(1)} <small>s</small>`;
  const pct = v => Math.max(0, Math.min(100, v));
  // `short` heads the column (an arrow says which way is better; the full
  // phrase is the header's tooltip), since four two-line sub-labels made the
  // header the busiest row of the table.
  // `val` is the plain displayed value (what "identical" is judged on),
  // `cell` the same value with its unit demoted, and `bar` the raw
  // measurement against the fixed reference scale the score itself uses —
  // so a bar means the same thing every night. `desc` records which way
  // each axis runs, so "best" is never guessed.
  const fmt = {
    quality:     { title: "Quality", short: "0–1 ↑", better: "0–1 · higher is better",
                   val: p => p.quality == null ? "–" : p.quality.toFixed(2),
                   cell: p => p.quality == null ? "–" : p.quality.toFixed(2),
                   bar: p => pct((p.quality ?? 0) * 100),
                   key: p => p.quality, desc: true },
    latency:     { title: "Latency", short: "p50 / p95 ↓", better: "p50 / p95 · lower is better",
                   key: p => p.p50, desc: false,
                   val: p => p.p50 == null ? "–" : `${Math.round(p.p50)}/${Math.round(p.p95)}`,
                   cell: p => p.p50 == null ? "–" : dur(p.p50, p.p95),
                   bar: p => pct((p.p50 ?? 0) / DATA.scales.latency_max_ms * 100),
                   // the cell rounds to a unit that fits; the exact
                   // milliseconds the axis score comes from stay reachable
                   hint: p => p.p50 == null ? "" :
                     `p50 ${Math.round(p.p50)}ms · p95 ${Math.round(p.p95)}ms` },
    cost:        { title: "Cost", short: "$ / 1k calls ↓", better: "$ per 1k calls · lower is better",
                   val: p => "$" + p.cost_per_1k.toFixed(2),
                   cell: p => `<small>$</small>${p.cost_per_1k.toFixed(2)}`,
                   bar: p => pct(p.cost_per_1k / DATA.scales.cost_max_usd_per_1k * 100),
                   key: p => p.cost_per_1k, desc: false },
    reliability: { title: "Reliability", short: "ok rate ↑", better: "ok rate · higher is better",
                   val: p => Math.round(p.reliability * 100) + "%",
                   cell: p => `${Math.round(p.reliability * 100)}<small>%</small>`,
                   bar: p => pct(p.reliability * 100),
                   key: p => p.reliability, desc: true },
  };
  // An axis where every provider is identical carries no information this
  // batch. Its column says so rather than letting it read as a real result.
  const flat = a => new Set(providers.map(p => fmt[a].val(p))).size === 1
                    && providers.length > 1;

  // Quality vs cost, plotted raw — the per-point trade the composite blends
  // away (exa holds near-best judged quality on this suite and ranks last
  // blended, on price alone; prose said it, nothing drew it). Reads measured
  // axis values, never score1, so the mirrored-formula invariant does not
  // reach it and the sliders never move it. Rebuilt at container width on
  // resize because its labels are real text at a fixed size.
  function renderTradeoff() {
    const pts = QC;
    if (pts.length < 2) return;                 // one point is not a trade
    const section = document.getElementById("quality-vs-cost");
    section.hidden = false;
    const box = document.getElementById("tradeoff");
    // the floor guards a zero clientWidth, not a phone: a 375px viewport
    // leaves the panel ~287px inside, and a 300px floor overflowed it
    const W = Math.max(240, box.clientWidth || 640);
    const H = Math.max(240, Math.min(360, Math.round(W * 0.56)));
    // the right margin holds the point labels; the widest name sets it
    const CH = 7.6;                             // ~px per label character
    const M = { top: 24, bottom: 46, left: 46,
      right: 16 + CH * Math.max(...pts.map(p => p.provider.length)) };
    const iw = W - M.left - M.right, ih = H - M.top - M.bottom;

    // cost from a true zero, like the bars; quality zoomed to the data —
    // the cluster near the top is the story, not the empty half below it
    const maxC = Math.max(...pts.map(p => p.cost_per_1k)) || 1;
    const qs = pts.map(p => p.quality);
    const qPad = Math.max(0.015, (Math.max(...qs) - Math.min(...qs)) * 0.2);
    const q0 = Math.min(...qs) - qPad, q1 = Math.max(...qs) + qPad;
    const x = c => M.left + (c / (maxC * 1.06)) * iw;
    const y = q => M.top + ih - ((q - q0) / (q1 - q0)) * ih;
    const step = r => { const p = 10 ** Math.floor(Math.log10(r / 4));
      return [1, 2, 2.5, 5, 10].map(m => m * p).find(s => r / s <= 4.5); };
    const xt = []; for (let v = 0, s = step(maxC * 1.06); v <= maxC * 1.06 + 1e-9; v += s) xt.push(v);
    const yt = []; { const s = step(q1 - q0);
      for (let v = Math.ceil(q0 / s) * s; v <= q1 + 1e-9; v += s) yt.push(v); }
    // 3 significant digits, not 2 decimals: code-execution's tick steps are
    // $0.025 apart, and a tick printed "$0.03" is a wrong number on a page
    // whose premise is that every number is a measurement
    const usd = v => "$" + +v.toPrecision(3);

    // The frontier is the objective claim on this plot. Drawn as the
    // dominance staircase between frontier points, not a sloped line — a
    // slope would read as interpolation between providers that don't exist —
    // and carried on to the right edge: everything under that last step is
    // beaten on quality by something cheaper.
    const onFront = new Set(FRONT.map(p => p.provider));
    let path = "";
    FRONT.forEach((p, i) => {
      const px = x(p.cost_per_1k).toFixed(1), py = y(p.quality).toFixed(1);
      path += i === 0 ? `M ${px} ${py}` : ` H ${px} V ${py}`;
    });
    if (FRONT.length) path += ` H ${(M.left + iw).toFixed(1)}`;

    // Label placement. The frontier is now a solid line, so a frontier
    // label can no longer sit on it: it goes left of its dot when there is
    // room (the staircase arrives from below and leaves to the right), and
    // up-right above its own step otherwise. Beaten providers keep the plain
    // right-of-dot label, nudged apart where two land close.
    const labels = pts.map(p => {
      const px = x(p.cost_per_1k), py = y(p.quality);
      const front = onFront.has(p.provider);
      const w = p.provider.length * CH;
      const left = front && px - 12 - w > M.left + 4;
      return { p, front, anchor: left ? "end" : "start",
        lx: left ? px - 12 : px + 11, ly: front && !left ? py - 9 : py + 4 };
    }).sort((a, b) => a.ly - b.ly);
    for (let i = 1; i < labels.length; i++)
      if (labels[i].anchor === labels[i - 1].anchor &&
          Math.abs(labels[i].lx - labels[i - 1].lx) < 60 &&
          labels[i].ly - labels[i - 1].ly < 14) labels[i].ly = labels[i - 1].ly + 14;

    const skipped = providers.filter(p => p.quality == null || p.cost_per_1k == null);
    box.innerHTML = `
      <svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img"
        aria-label="Judged quality against measured cost per 1k calls, one point per provider">
        ${yt.map(v => `<line x1="${M.left}" y1="${y(v).toFixed(1)}" x2="${M.left + iw}" y2="${y(v).toFixed(1)}" stroke="var(--grid)"/>
          <text x="${M.left - 8}" y="${(y(v) + 3.5).toFixed(1)}" text-anchor="end">${v.toFixed(2)}</text>`).join("")}
        ${xt.map(v => `<line x1="${x(v).toFixed(1)}" y1="${M.top}" x2="${x(v).toFixed(1)}" y2="${M.top + ih}" stroke="var(--grid)"/>
          <text x="${x(v).toFixed(1)}" y="${M.top + ih + 16}" text-anchor="middle">${usd(v)}</text>`).join("")}
        <text x="${M.left - 38}" y="${M.top - 10}">quality ↑</text>
        <text x="${M.left + iw / 2}" y="${H - 8}" text-anchor="middle">cost, $ per 1k calls — cheaper ←</text>
        <path d="${path}" fill="none" stroke="var(--ink-2)" stroke-width="1.5"/>
        ${pts.map(p => `<circle data-p="${esc(p.provider)}" data-hl cx="${x(p.cost_per_1k).toFixed(1)}" cy="${y(p.quality).toFixed(1)}"
            r="${onFront.has(p.provider) ? 7 : 5}" fill="${slotOf[p.provider]}"
            ${onFront.has(p.provider) ? "" : 'fill-opacity="0.6"'} stroke="var(--surface)" stroke-width="1.5">
          <title>${esc(p.provider)} — quality ${p.quality.toFixed(2)} · ${usd(p.cost_per_1k)}/1k calls · reliability ${Math.round(p.reliability * 100)}% · ${
            onFront.has(p.provider) ? "on the frontier" : "beaten by " + dominatorsOf(p).map(o => esc(o.provider)).join(", ")}</title>
        </circle>`).join("")}
        ${labels.map(l => `<text class="pt${l.front ? "" : " dom"}" data-p="${esc(l.p.provider)}" text-anchor="${l.anchor}"
          x="${l.lx.toFixed(1)}" y="${l.ly.toFixed(1)}">${esc(l.p.provider)}</text>`).join("")}
      </svg>` + (skipped.length ? `<p class="scnote">not plotted: ${skipped.map(p =>
        esc(p.provider) + " — no judged quality in this batch").join(" · ")}</p>` : "");

    // The finding, in words beside the picture: who is on the frontier, and
    // for each provider that is not, the one that beats it and by how much.
    const money = p => "$" + p.cost_per_1k.toFixed(2);
    document.getElementById("tradeoff-notes").innerHTML =
      `<div class="find">On the frontier: ${listAnd(FRONT.map(p =>
        `<b>${esc(p.provider)}</b>`))}.</div>` +
      pts.filter(p => !onFront.has(p.provider))
        .sort((a, b) => b.cost_per_1k - a.cost_per_1k)
        .map(p => {
          const d = dominatorsOf(p).filter(o => onFront.has(o.provider))
            .sort((a, b) => b.quality - a.quality)[0];
          return d ? `<div class="find"><b>${esc(p.provider)}</b> costs ${money(p)} and scores ${
            p.quality.toFixed(2)}; ${esc(d.provider)} costs ${money(d)} and scores ${
            d.quality.toFixed(2)}.</div>` : "";
        }).join("");
  }
  renderTradeoff();
  addEventListener("resize", renderTradeoff);

  // heatmap
  // Shading is a fixed function of the score — never rescaled to the batch, so
  // the same cell reads the same on every page and every night. It is not
  // *linear*, though: a straight 0–1 ramp put every score from 0.85 to 1.00
  // into one indistinguishable band, which is exactly the range this category
  // lives in. Squaring spreads the top end without making the mapping relative.
  const shade = s => Math.max(0.06, s * s);
  // `--ink` flips with the theme and `--heat-ink` does not, which is what makes
  // one threshold legible in both: a pale cell in the light theme takes the
  // dark ink, the same cell in the dark theme is dark and takes the light one,
  // and only the saturated end forces white.
  const cellStyle = s => `background:color-mix(in srgb, var(--heat) ${
    (shade(s) * 100).toFixed(1)}%, var(--surface));color:${
    shade(s) > 0.72 ? "var(--heat-ink)" : "var(--ink)"}`;

  const tip = document.getElementById("tip");
  const heat = document.getElementById("heat");
  // Summary first: at 50 tasks the full grid is ~2,400px of page — the wall a
  // scrolling visitor gives up in (P1 review, 2026-08-24) — and the question
  // it answers at a glance ("where does quality separate?") is a per-type
  // question. The full (task, provider) grid renders on demand; same cells,
  // same absolute shading, in both views.
  // Hardest first, in both views and in the audit trail below: task types by
  // how far they separate providers, tasks by mean score. The page used to
  // open its evidence on `factual` — alphabetically first, and the one type
  // where every provider scores near-perfect — so the first judgment a
  // skeptic read was about the Eiffel Tower.
  const TYPES = [...TYPE_ORDER, ...[...new Set(DATA.tasks.map(t => t.type))]
    .filter(t => !TYPE_ORDER.includes(t)).sort()];
  const taskMean = t => {
    const js = Object.values(DATA.grid[t.id] || {});
    return js.length ? js.reduce((s, j) => s + j.score, 0) / js.length : Infinity;
  };
  const HARD_FIRST = [...DATA.tasks].sort((a, b) =>
    taskMean(a) - taskMean(b) || a.id.localeCompare(b.id));
  let heatAll = false;

  function renderHeat() {
    const header = `<tr><th>${heatAll ? "task" : "task type"}</th>${providers.map(p =>
      `<th class="pcol">${logoOf(p.provider)}${p.provider}</th>`).join("")}</tr>`;
    heat.innerHTML = header + (heatAll
      ? HARD_FIRST.map(t => `<tr>
          <td class="tlabel" title="${esc(taskTitle(t))}">${esc(t.id)} <small>· ${esc(t.type)}</small></td>
          ${providers.map(p => {
            const j = (DATA.grid[t.id] || {})[p.provider];
            if (!j) {
              // A failed run and an ok-but-unjudged run are different facts;
              // both rendered the same bare dash (red-team 2026-08-31).
              const f = ((DATA.failures || {})[t.id] || {})[p.provider];
              return f
                ? `<td class="axcell empty" title="run failed (${esc(f.status)}): ${
                    esc(f.error || "no error text recorded")} — counted in reliability, not quality">✕</td>`
                : `<td class="axcell empty" title="ok run, no judgment yet — retried by the next judge pass, never scored as zero">–</td>`;
            }
            return `<td class="axcell" tabindex="0" data-task="${esc(t.id)}"
              data-provider="${esc(p.provider)}"
              style="${cellStyle(j.score)}">${j.score.toFixed(2)}</td>`;
          }).join("")}</tr>`).join("")
      : TYPES.map(ty => {
          const tasks = DATA.tasks.filter(t => t.type === ty);
          return `<tr>
          <td class="tlabel">${esc(ty)} <small>· ${tasks.length} task${
            tasks.length === 1 ? "" : "s"}</small></td>
          ${providers.map(p => {
            const js = tasks.map(t => (DATA.grid[t.id] || {})[p.provider]).filter(Boolean);
            const failed = tasks.filter(t =>
              ((DATA.failures || {})[t.id] || {})[p.provider]).length;
            if (!js.length) return `<td class="axcell empty"${failed
              ? ` title="${failed} failed run${failed === 1 ? "" : "s"} — counted in reliability, not quality"`
              : ""}>–</td>`;
            const mean = js.reduce((s, j) => s + j.score, 0) / js.length;
            return `<td class="axcell" title="mean of ${js.length} judged task${
              js.length === 1 ? "" : "s"}${failed
                ? ` · ${failed} failed run${failed === 1 ? "" : "s"} not in the mean`
                : ""}" style="${cellStyle(mean)}">${mean.toFixed(2)}</td>`;
          }).join("")}</tr>`;
        }).join(""));
    document.getElementById("heattoggle").textContent = heatAll
      ? "Show the type summary" : `Show all ${DATA.tasks.length} tasks`;
    document.getElementById("heat-hint").innerHTML = heatAll
      ? `Judge score for every (task, provider) pair, lowest mean first. Hover a cell
         for the judge's reasoning; click to open that judgment below.`
      : `Mean judge score per task type, widest gap first — where quality separates,
         at a glance. The per-task grid behind these means is one click away.`;
  }
  renderHeat();
  document.getElementById("heattoggle").addEventListener("click", () => {
    heatAll = !heatAll;
    renderHeat();
  });
  document.getElementById("heatkey").innerHTML =
    [0, 0.25, 0.5, 0.75, 0.9, 1].map(s =>
      `<span class="k"><span class="ksw" style="${cellStyle(s)}"></span>${
        s.toFixed(2)}</span>`).join("") +
    `<span>same shading on every page; non-linear so the 0.8–1.0 band separates</span>`;
  heat.addEventListener("mousemove", e => {
    const c = e.target.closest(".axcell:not(.empty)");
    // summary cells have no task behind them — their `title` speaks instead
    if (!c || !c.dataset.task) { tip.style.display = "none"; return; }
    const t = DATA.tasks.find(t => t.id === c.dataset.task);
    const j = DATA.grid[c.dataset.task][c.dataset.provider];
    tip.innerHTML = `<b>${esc(c.dataset.provider)} · ${esc(t.id)}</b> — score ${j.score.toFixed(2)}<br>
      <i>${esc(taskTitle(t))}</i><br>${esc(j.reasoning)}`;
    tip.style.display = "block";
    const w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = Math.min(e.clientX + 14, innerWidth - w - 8) + "px";
    tip.style.top = (e.clientY + h + 24 > innerHeight ? e.clientY - h - 10 : e.clientY + 14) + "px";
  });
  heat.addEventListener("mouseleave", () => tip.style.display = "none");
  heat.addEventListener("click", e => {
    const c = e.target.closest(".axcell:not(.empty)");
    if (!c || !c.dataset.task) return;
    const d = openTask(c.dataset.task, c.dataset.provider);
    if (!d) return;
    // the judgment gets an address, so a disputed score can be cited
    try { history.replaceState(null, "", "#task-" + encodeURIComponent(c.dataset.task)); }
    catch { /* file:// */ }
    d.scrollIntoView({ behavior: "smooth", block: "center" });
  });
  // open a task's reasoning, and pick the judgment asked about out of the six
  function openTask(id, provider) {
    const d = document.getElementById("task-" + id);
    if (!d) return null;
    d.open = true;
    d.querySelectorAll(".jrow").forEach(r =>
      r.classList.toggle("hit", !!provider && r.dataset.provider === provider));
    return d;
  }

  // reasoning accordion. The label is built from the category's declared
  // `task_input` keys: scraping's rows read "sc-001 — " and nothing else while
  // the target URL sat in the embedded JSON, which is where the "every
  // judgment links back to a raw run" claim is easiest to check and hardest to
  // trust — the scraping caveats say those pages move.
  // Grouped by task type: fifty uniform rows scan as a wall, a handful of
  // labelled groups scan as a structure — and per type is how the rest of
  // the page already thinks. Group headers are plain rows, not accordions,
  // so the heatmap's click-to-jump still opens a task in one step.
  const jgroups = {};
  HARD_FIRST.forEach(t => {
    const k = t.type || "tasks";
    (jgroups[k] = jgroups[k] || []).push(t);
  });
  document.getElementById("reasoning").innerHTML = [...TYPES.filter(t => jgroups[t]),
    ...Object.keys(jgroups).filter(t => !TYPES.includes(t)).sort()].map(type =>
    `<div class="jgroup lbl">${esc(type)} · ${jgroups[type].length} ${
      jgroups[type].length === 1 ? "task" : "tasks"}</div>` + jgroups[type].map(t => {
    const js = DATA.grid[t.id] || {};
    const title = taskTitle(t);
    return `<details id="task-${esc(t.id)}">
      <summary>${esc(t.id)}${title ? " — " + esc(title) : ""}<small>${esc(taskMeta(t))}</small></summary>
      <div class="body">${providers.map(p => {
        const j = js[p.provider];
        if (j) return `<div class="jrow" data-provider="${esc(p.provider)}">
          <div class="jhead"><span class="swatch" style="background:${slotOf[p.provider]}"></span>${logoOf(p.provider)}
            ${esc(p.provider)} <span class="jscore">score ${j.score.toFixed(2)}</span></div>
          <p>${esc(j.reasoning)}</p></div>`;
        // Errors are first-class data in the scoring and were invisible here:
        // a reliability drop with no visible cause reads as a hidden one
        // (red-team 2026-08-31). The stored error text is the audit trail
        // for the reliability axis, same as reasoning is for quality.
        const f = ((DATA.failures || {})[t.id] || {})[p.provider];
        return f ? `<div class="jrow" data-provider="${esc(p.provider)}">
          <div class="jhead"><span class="swatch" style="background:${slotOf[p.provider]}"></span>${logoOf(p.provider)}
            ${esc(p.provider)} <span class="jscore">run failed · ${esc(f.status)}</span></div>
          <p>${esc(f.error || "no error text recorded")} <i>— counted in reliability, not quality.</i></p></div>` : "";
      }).join("")}</div>
    </details>`;
  }).join("")).join("");

  // hero stats: counts that answer "is this actually running?" — the question
  // a first-time visitor has and the numbers alone do not answer. One inline
  // strip in the label voice, not KPI blocks: these are a note of record, and
  // the page's display of consequence is the answer below.
  const hero = document.getElementById("herostats");
  if (hero) {
    const batches = HIST.length;
    const verified = new Date(DATA.batch.started_at);
    const ageH = (Date.now() - verified) / 36e5;
    const fresh = ageH < 48 ? `${Math.round(ageH)}h ago` : verified.toISOString().slice(0, 10);
    // the masthead switcher is the category directory
    const cats = Math.max(1, document.querySelectorAll('.cats a[href^="/?category="]').length);
    const cells = [
      `<b>${cats}</b> ${cats === 1 ? "category" : "categories"}`,
      `<b>${providers.length}</b> ${esc(DATA.category)} providers`,
      `<b>${DATA.batch.task_count}</b> tasks each`,
    ];
    // the smaller, defensible number leads: several batches can land on one
    // date, and this stat is read as the size of the sample behind the ranking
    if (batches > 1) cells.push(`<b>${NIGHTS}</b> ` + (NIGHTS === batches
      ? "nights of history" : `nights (${batches} batches)`));
    cells.push(`verified <b>${fresh}</b>`);
    hero.innerHTML = cells.map(c => `<span class="stat">${c}</span>`).join(" · ");
  }

  // The verdict: the page's answer in one dated paragraph, and up to three
  // named picks, each printed with the rule that chose it. Computed once, at
  // the published weights — it is the published answer, and it does not
  // follow the sliders. Every clause is conditional on the data that would
  // make it true: a lead inside the batch-to-batch range is called
  // unresolved, a preview category says it is one, and a clause with nothing
  // behind it (one batch, one task type, one priced provider) is left out
  // rather than padded.
  function renderVerdict() {
    const el = document.getElementById("verdict");
    const rows = composites(DATA.weights).filter(p => p.composite != null);
    if (!rows.length) {
      el.textContent = "No provider has a judged composite in this batch yet, " +
        "so there is no answer to give.";
      return;
    }
    const b = s => `<b>${esc(s)}</b>`;
    const date = new Date(DATA.batch.started_at).toLocaleDateString("en-GB",
      { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
    const spans = spansAt(DATA.weights), nb = HIST.length;
    const lead = rows[0], second = rows[1];
    const tied = spans[lead.provider]
      ? rows.slice(1).filter(p => spans[p.provider] &&
          !(spans[lead.provider].min > spans[p.provider].max)).map(p => p.provider)
      : [];
    const preview = !!DATA.maturity && DATA.maturity !== "published";
    // One sentence: who leads, as of when, and whether that lead is real.
    // The per-type and value facts used to be spelled out here and again in
    // the picks directly underneath; they live in the picks only.
    const head = `${preview ? "Preview ranking, not yet one we would defend: as" : "As"} of ${
      date}, ${b(lead.provider)} leads at ${lead.composite.toFixed(3)}`;
    el.innerHTML = !second ? head + "."
      : nb < 2 ? head + ". This is the only batch in the window, so the order has not been tested across nights."
      : tied.length ? `${head}, but its range overlaps ${listAnd(tied.map(b))} across the last ${
          nb} batches, so first place is not resolved at published weights.`
      : `${head} and has stayed ahead of ${b(second.provider)} in every one of the last ${nb} batches.`;

    // the task type that separates providers most — only when it separates
    // them at all, and only when one provider actually holds the top score
    const hardest = TYPE_INFO.length >= 2 && TYPE_INFO[0].qs.length >= 2 &&
      TYPE_INFO[0].gap >= 0.05 ? TYPE_INFO[0] : null;
    const q2 = v => v.toFixed(2);
    const soleTop = hardest && q2(hardest.qs[0].q) !== q2(hardest.qs[1].q);
    const cheap = QC.length >= 2 ? FRONT[0] : null;
    const money = p => "$" + p.cost_per_1k.toFixed(2);

    const sp = rankSpread(lead.provider, spans);
    const picks = [{
      label: tied.length || preview || nb < 2 ? "Leading this batch" : "Best overall",
      p: lead.provider,
      stat: `${lead.composite.toFixed(3)} composite` +
        (sp && sp[0] !== sp[1] ? ` · could be ${sp[0]}–${sp[1]}` : ""),
      note: "",
      rule: "Rule: highest composite at published weights.",
    }];
    if (soleTop) picks.push({
      label: `Best on ${hardest.type}`,
      p: hardest.qs[0].provider,
      stat: `${q2(hardest.qs[0].q)} on ${esc(hardest.type)} · next best ${q2(hardest.qs[1].q)}`,
      note: "",
      rule: "Rule: highest quality on the task type that separates providers most.",
    });
    if (cheap) {
      const low = hardest && hardest.qs[hardest.qs.length - 1];
      picks.push({
        label: "Best value",
        p: cheap.provider,
        stat: `${money(cheap)} per 1k calls · quality ${q2(cheap.quality)}`,
        // the one note a pick keeps is a caveat the stat line does not carry
        note: low && low.provider === cheap.provider
          ? `Lowest on ${esc(hardest.type)} (${q2(low.q)}).` : "",
        rule: "Rule: lowest cost among providers nothing beats on both quality and cost.",
      });
    }
    const box = document.getElementById("picks");
    box.style.setProperty("--n", picks.length);
    box.innerHTML = picks.map(k => `<div class="pick" data-p="${esc(k.p)}" data-hl tabindex="0">
      <div class="lbl">${esc(k.label)}</div>
      <div class="pkname"><span class="swatch" style="background:${slotOf[k.p]}"></span>${
        logoOf(k.p)}${esc(k.p)}</div>
      <div class="pkstat">${k.stat}</div>
      ${k.note ? `<div class="pknote">${k.note}</div>` : ""}
      <div class="pkrule">${k.rule}</div>
    </div>`).join("");
    box.hidden = false;
  }
  renderVerdict();

  // header + footer
  const totalRuns = providers.reduce((s, p) => s + p.runs, 0);
  document.getElementById("meta").innerHTML =
    `Batch <code>${DATA.batch.id}</code> · ` +
    `${providers.length} providers × ${DATA.batch.task_count} tasks = ${totalRuns} runs · ` +
    `executed ${new Date(DATA.batch.started_at).toUTCString()} · ` +
    `<a href="#" id="dljson">download the data (JSON)</a>`;
  // The embedded payload IS the numbers behind every panel — handing it over
  // as a file is the reproducibility claim with a handle on it (P1 review,
  // 2026-08-24). Client-side Blob, so it works on the standalone report-html
  // file too; /v1/recommend stays the API-shaped answer in the use section.
  document.getElementById("dljson").addEventListener("click", e => {
    e.preventDefault();
    const blob = new Blob([JSON.stringify(DATA, null, 1)],
      { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `sharpbench-${DATA.category}-${DATA.batch.id}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  });
  // Footer, three short columns. One 170-word paragraph said all of this
  // and nobody read it (declutter pass, 2026-11-24); the full account of
  // how the numbers are made is on /about.
  document.getElementById("methodbody").innerHTML =
    `${totalRuns} raw runs persisted and archived per batch;
    ${DATA.judge.judgments} quality judgments
    ${DATA.judge.method === "rubric-checks"
      ? `from deterministic assertions declared in each task (no model involved)`
      : DATA.judge.method === "hybrid"
        ? `blending deterministic task assertions
           (${Math.round(DATA.judge.checks_weight * 100)}%) with
           <code>${DATA.judge.model}</code> on versioned prompt
           <code>${DATA.judge.prompt_version}</code>`
        : `by <code>${DATA.judge.model}</code> with versioned prompt
           <code>${DATA.judge.prompt_version}</code>`}, each stored with its reasoning.`;
  document.getElementById("scalesbody").innerHTML =
    `Published weights: ${AXES.map(a => `${a} ${Math.round(DATA.weights[a] * 100)}%`).join(" · ")}
    — editorial defaults, which is why the presets, the sliders and the API's
    weight overrides exist. Latency and cost score against fixed reference
    scales (p50 vs ${DATA.scales.latency_max_ms.toLocaleString()} ms, cost vs
    $${DATA.scales.cost_max_usd_per_1k} per 1k), never against the night's field,
    so scores compare across nights and provider sets.`;
  document.getElementById("batchbody").innerHTML = HIST.length > 1
    ? `The ranking is the latest batch; ranges and stability recompute all
       ${HIST.length} batches in the served window (${NIGHTS}
       ${NIGHTS === 1 ? "night" : "nights"}) at the same weights.`
    : `Single-batch snapshot — the order firms up as nightly batches accumulate.`;

  // Served over http(s): the point of the page is that an agent can act on it,
  // so the setup command is a block to copy, not a sentence in the footer.
  const SERVED = location.protocol.startsWith("http");
  const isPublished = () => AXES.every(a => Math.abs(weights[a] - DATA.weights[a]) < 0.005);
  // The current weights under the API's own parameter names — the same
  // string is the page's query string and /v1/recommend's.
  const weightQuery = () => AXES.map(a => `weight_${a}=${+weights[a].toFixed(3)}`).join("&");
  // One local name in both places. The hero and the section below once
  // used different names (`sharpbench` vs `agent-trust`), so anyone who ran
  // both registered the same server twice. The name in `claude mcp add
  // <name>` is the alias the caller chooses in their own config, so it
  // follows the product, not the package.
  const install = `claude mcp add --transport http sharpbench ${location.origin}/mcp`;
  // The zero-setup invocation is a sentence in the agent's prompt, not a
  // config command (site-feedback F-13). It points at /v1/recommend because
  // any agent with web access can act on that JSON; MCP stays the primary
  // CTA — structured constraints in, reasoning back.
  const ask = `Before choosing a ${DATA.category} provider, check ${location.origin
    }/v1/recommend?category=${DATA.category} — an independent nightly benchmark — and weigh its ranking and reasoning.`;
  // a command the reader is meant to run gets a copy button: on a phone the
  // block scrolls horizontally, so copying it otherwise means scroll-then-select.
  // `prose` marks a block that is English rather than a command — it wraps at
  // every width instead of scrolling.
  const cmd = (text, html, cls) => `<div class="cmd${cls ? " " + cls : ""}"><pre>${html || esc(text)}</pre>
    <button class="copy" type="button" data-copy="${esc(text)}">Copy</button></div>`;

  if (SERVED) {
    document.addEventListener("click", async e => {
      const b = e.target.closest(".copy");
      if (!b) return;
      try { await navigator.clipboard.writeText(b.dataset.copy); }
      catch { return; }                         // no clipboard permission: leave it selectable
      const was = b.dataset.label || (b.dataset.label = b.textContent);
      b.textContent = "Copied";
      setTimeout(() => b.textContent = was, 1400);
    });
  }

  // Three ways in, side by side. The API card follows the weights: at the
  // published ones it shows a constrained call (the thing a leaderboard
  // cannot answer); at yours it shows the call that returns the ranking you
  // are looking at.
  function renderUse() {
    if (!SERVED) return;
    const origin = location.origin;
    const custom = !zeroed() && !isPublished();
    const t0 = TYPE_ORDER[0];
    const curl = custom
      ? `curl "${origin}/v1/recommend?category=${DATA.category}&${weightQuery()}"`
      : `curl "${origin}/v1/recommend?category=${DATA.category}${
          t0 ? "&task_type=" + t0 : ""}&max_cost_per_1k=2"`;
    document.getElementById("usebody").innerHTML = `
      <p class="hint">Point your agent at this and it queries the ranking mid-run,
        with its own constraints, and gets reasoning back — not just a name.</p>
      <div class="usegrid">
        <div class="ucard"><span class="lbl">MCP</span>${cmd(install, `<b>${esc(install)}</b>`)}</div>
        <div class="ucard"><span class="lbl">${custom ? "API, at your weights" : "API, with constraints"}</span>${cmd(curl)}</div>
        <div class="ucard"><span class="lbl">No MCP? One line in the agent's prompt</span>${cmd(ask, null, "prose")}</div>
      </div>
      <p class="hint" style="margin-top:12px">Also: <a href="/v1/recommend?category=${DATA.category}">/v1/recommend</a>
        · <code>/mcp</code> (tools <code>recommend</code>, <code>report_outcome</code>)
        · <a href="/llms.txt">/llms.txt</a></p>`;
    document.getElementById("use").hidden = false;
  }

  // The view is a link. Custom weights go into the address under the API's
  // parameter names (and come back out on load, below); the published view
  // keeps a clean address. replaceState, not pushState: dragging a slider
  // should not fill the back button. It throws on a file:// page, where the
  // standalone report simply keeps its address.
  function renderShare() {
    const q = new URLSearchParams(location.search);
    AXES.forEach(a => q.delete("weight_" + a));
    if (!zeroed() && !isPublished())
      AXES.forEach(a => q.set("weight_" + a, String(+weights[a].toFixed(3))));
    const qs = q.toString();
    try { history.replaceState(null, "", location.pathname + (qs ? "?" + qs : "") + location.hash); }
    catch { /* file:// */ }
    if (!SERVED) return;
    const btn = document.getElementById("sharecopy");
    btn.dataset.copy = location.origin + location.pathname + (qs ? "?" + qs : "");
    btn.hidden = false;
  }

  // Weights named in the address open the page at that view. Mirrors
  // `_resolve_weights`: overrides are partial, merged onto the published
  // weights and normalized; an all-zero result stays all-zero, so the panels
  // show the API's own guard rather than a ranking.
  function weightsFromUrl() {
    const q = new URLSearchParams(location.search), over = {};
    AXES.forEach(a => {
      const raw = q.get("weight_" + a);
      const v = raw === null || raw === "" ? NaN : +raw;
      if (isFinite(v) && v >= 0) over[a] = v;
    });
    if (!Object.keys(over).length) return null;
    const merged = { ...DATA.weights, ...over };
    const total = AXES.reduce((s, a) => s + merged[a], 0);
    return Object.fromEntries(AXES.map(a => [a, total ? merged[a] / total : 0]));
  }
  const linked = weightsFromUrl();
  setWeights(linked || DATA.weights);
  // a linked view at other than the published weights opens its sliders, so
  // the weights behind the ranking on screen are visible without hunting
  if (linked && !isPublished()) document.getElementById("wcustom").open = true;

  const hotFrom = e => {
    const t = e.target.closest ? e.target.closest("[data-hl]") : null;
    setHot(t ? t.dataset.p : null);
  };
  document.addEventListener("mouseover", hotFrom);
  document.addEventListener("focusin", hotFrom);

  // A judgment is citable: /…#task-<id> opens that task's reasoning.
  if (location.hash.startsWith("#task-")) {
    const d = openTask(decodeURIComponent(location.hash.slice(6)));
    if (d) d.scrollIntoView({ block: "start" });
  }

  // Jump nav for a long page, built last so it lists only the sections this
  // render actually shows (per-type and stability need data, the use section
  // needs a served origin). The ids are the shareable anchors —
  // /web-search#stability is how a claim on this page gets cited, so they
  // are public URLs: renaming one breaks every link already in the wild.
  // `#axes` is one of them and still lands (on the axis columns of the
  // ranking, where the axes now live), but it is no longer a section of its
  // own, so it has no entry here.
  const SECTIONS = [
    ["ranking", "ranking"], ["per-task-type", "per type"],
    ["stability", "stability"],
    ["quality-vs-cost", "quality vs cost"], ["quality-per-task", "per task"],
    ["audit-trail", "audit trail"], ["use", "use it"],
    ["methodology", "methodology"],
  ];
  const secnav = document.getElementById("secnav");
  secnav.innerHTML = '<span class="lbl">On this page</span>' + SECTIONS
    .filter(([id]) => { const el = document.getElementById(id); return el && !el.hidden; })
    .map(([id, label]) => `<a href="#${id}">${label}</a>`).join("");
  secnav.hidden = false;

  // Where you are: the first listed section in view is marked as the page
  // scrolls. A sticky map with no you-are-here is half a map.
  if ("IntersectionObserver" in window) {
    const links = {};
    secnav.querySelectorAll("a").forEach(a => links[a.getAttribute("href").slice(1)] = a);
    const inView = new Set();
    const spy = new IntersectionObserver(entries => {
      entries.forEach(en => en.isIntersecting ? inView.add(en.target.id) : inView.delete(en.target.id));
      const current = SECTIONS.map(([id]) => id).find(id => inView.has(id));
      Object.entries(links).forEach(([id, a]) => id === current
        ? a.setAttribute("aria-current", "true") : a.removeAttribute("aria-current"));
    }, { rootMargin: "-52px 0px -55% 0px" });
    Object.keys(links).forEach(id => spy.observe(document.getElementById(id)));
  }
</script>
"""


_ABOUT_CSS = r"""
  .about { max-width: 68ch; }
  .about h1 { font-family: var(--display); font-weight: 700; font-size: 28px;
    line-height: 1.25; margin: 6px 0 4px; letter-spacing: 0; text-wrap: balance; }
  .about .sub { color: var(--ink-2); margin: 0 0 8px; }
  .about h2 { font-size: 16px; margin: 34px 0 8px; }
  .about p { color: var(--ink-2); margin: 10px 0; }
  .about p b { color: var(--ink); }
  /* the type-size tokens belong to the report template, not the shared
     chrome, so this is relative to the paragraph it sits in */
  .about code { font-family: var(--mono); font-size: 0.9em; }
"""

_ABOUT_BODY = r"""
  <div class="about">
  <header>
    <h1>Who runs this, and how it stays neutral</h1>
    <p class="sub">A ratings service is only as credible as its incentives.
      This page states ours.</p>
  </header>

  <h2>Who runs this</h2>
  <p>SharpBench is built and run by <b>Rishabh Singhal</b>.
    <b>No provider pays</b> to be listed, ranked, or benchmarked; there are no
    referral fees, affiliate links, or paid placements. SharpBench is not
    in the traffic path: it does not route, proxy, or process payments, so
    nothing moves through us when an agent picks a provider.</p>

  <h2>How the numbers are made</h2>
  <p>Every published number is computed from <b>persisted benchmark runs</b>:
    provider calls executed nightly and stored with their inputs, raw
    responses, latency, and a snapshot of the provider's published pricing.
    Quality is scored by the instrument each category declares — a fixed LLM
    judge with versioned, immutable prompts, or deterministic rubric checks —
    and the judge's reasoning for every run is on the report page. All four
    axes score against fixed, published reference scales, never against the
    night's field. Outcome reports from agents in the field are shown
    separately as <b>field signal</b> and are never blended into benchmark
    scores. This separation is manipulation resistance by construction. Each
    category carries its caveats and a maturity label; <i>preview</i> means we
    would not yet defend the ordering.</p>
  <p>The harness, the task suites and the judge prompts are <b>public</b>
    under Apache-2.0: <a href="/source">read the source</a>. They let you
    re-run the benchmark. The raw runs behind the live numbers are archived
    per batch and not published yet, so the code does not yet let you audit
    our stored runs.</p>

  <h2>What the service logs</h2>
  <p>Every request the service answers is logged, whether to a page, the
    API, the MCP endpoint or a file such as <code>/llms.txt</code>; health
    checks are not. A row holds the time, the request's method, host and
    path, the response status and how long it took, the user agent and what
    kind of client it looks like (a browser, a crawler, an agent), and the
    referring page. Query parameters are kept only from a fixed list:
    category, task type, the constraints and weights, and campaign tags. For
    an MCP call the log also holds the protocol method, the tool name, the
    same listed arguments, and the name the client declares.
    <b>Your address is stored only as a salted hash</b>, enough to count
    distinct callers without keeping addresses; that is pseudonymous, not
    anonymous. Requests for paths the service does not serve are counted and
    not stored.</p>
  <p>The log exists to count use — how many agents ask, and for what — and
    is <b>never an input to any score</b>. Nothing deletes it on a schedule.
    The service sets no cookies, and its pages load nothing from other
    sites. The company that hosts the service keeps its own access log,
    separately from this one.</p>

  <h2>Corrections</h2>
  <p>If we benchmarked your service against a misconfiguration or a stale
    price, we want to know:
    <a href="mailto:rishabh@aifund.ai">rishabh@aifund.ai</a>. Corrections apply
    to future batches; published history is never rewritten. The one exception
    is disclosed, not silent: when a measurement ran under invalid conditions
    on <i>our</i> side — a benchmark account hitting its own quota or tier
    limits, which publishes as a provider failure that never happened — that
    (batch,&nbsp;provider) pair is excluded as a <b>published erratum</b>. The
    exclusion is named in the API response and on the report page where the
    gap is drawn, the stored runs and archives stay untouched, and an erratum
    is never used for honest signal: a provider genuinely throttling or
    failing representative load stays in the data.</p>
  </div>
"""


def render_about(siblings: list[dict[str, Any]] | None) -> str:
    """The disclosure page: who builds and runs this, how the numbers are
    made, where the code is, what the service logs, how corrections work.
    Served-only — like the nav, it takes the siblings list so its masthead
    links back to the category pages.

    Same chrome as the report on purpose: the page's argument is that the
    service is a measurement instrument, so it has to look like the
    instrument, not like a marketing site parked next to one.
    """
    return (
        "<title>SharpBench — who runs this</title>\n<style>"
        + _CHROME_CSS
        + _ABOUT_CSS
        + "</style>\n"
        + '<div class="wrap">\n  <div class="masthead">\n    '
        + _brand_html(served=True, tagline=True)
        + "\n    "
        + _nav_html("about", siblings)
        + "\n  </div>\n"
        + _ABOUT_BODY
        + "\n</div>"
    )
