# Using SharpBench

SharpBench is a ratings service for the services AI agents consume — web
search, scraping and code-execution sandboxes. We benchmark providers nightly
on four axes
(**quality**, **latency**, **cost**, **reliability**) and expose the results
two ways: a page humans can read, and an API/MCP server your agent can query
*mid-run* to pick the right provider for its constraints.

**Live service:**

> https://sharpbench.com

Nothing to install, no API key needed to read recommendations. Data refreshes
nightly from automated benchmark runs.

---

## For humans: the ranking page

Open the URL. You'll see the current ranking with live weight sliders — drag
them (or use the presets) to see how the winner changes for cost-sensitive vs
latency-sensitive use cases. Every quality score links to the LLM judge's
written reasoning, and the methodology footer explains where each number comes
from.

## For agents: one-line setup (Claude Code)

```bash
claude mcp add --transport http sharpbench https://sharpbench.com/mcp
```

Then, in any project, ask things like:

- *"Use sharpbench: which web-search provider should I use if latency matters most?"*
- *"My budget is $2 per 1,000 search calls — what does sharpbench recommend, and why were the others excluded?"*

Better yet, put a standing instruction in your agent's CLAUDE.md or system
prompt:

> Before choosing a web-search provider, call the sharpbench `recommend` tool
> with your cost/latency constraints and use the top-ranked provider.

### Or install the skill

For an agent that reads [Agent Skills](https://agentskills.io), one command
and no MCP setup:

```bash
npx skills add aif-projects/sharpbench
```

The skill, [`skills/sharpbench/SKILL.md`](skills/sharpbench/SKILL.md), is the
standing instruction above written out in full: when to ask, which parameters
to send for what the user said, how to read the answer, and what to tell the
user when two ranks are tied. It calls `GET /v1/recommend` (see "Plain HTTP"
below) and adds `ref=skill`, a campaign tag the request log keeps so that
calls made through the skill can be counted. The tag changes nothing in the
answer.

In Claude Code the same skill installs as a plugin, from the marketplace file
in the repository:

```
/plugin marketplace add aif-projects/sharpbench
/plugin install sharpbench@sharpbench
```

[`skills/README.md`](skills/README.md) is the plugin's own page: what it
runs (nothing), the one request it sends, and each parameter that request can
carry.

### The `recommend` tool

| Parameter | Meaning |
|---|---|
| `category` | `"web-search"`, `"code-execution"`, or `"scraping"` (all published). `/llms.txt` lists what's available |
| `task_type` | score only one kind of task — **all four axes**, not just quality. Rankings invert per type, so pass this when your workload is specific. The response lists `available_task_types`, and `judged_runs` shows how few runs back a filtered score |
| `max_cost_per_1k` | exclude providers above this $ per 1,000 billing units — calls for web-search and scraping, sandbox-seconds for code-execution (each result's `per_axis.cost_unit` names the unit) |
| `max_latency_p50_ms` | exclude providers with a slower median |
| `min_reliability` | exclude providers below this success rate (0–1) |
| `weight_quality` / `weight_latency` / `weight_cost` / `weight_reliability` | re-weight the ranking for your priorities (partial overrides; normalized) |

Every response includes, per provider: `rank`, composite `score`, raw
`per_axis` measurements (`cost_per_1k_calls_usd` is per 1,000 of whatever
`cost_unit` says: the field kept its name when per-second pricing arrived),
normalized `axis_scores` (the 0–1 inputs to the
composite, on published `reference_scales` — latency and cost are scored
against fixed reference maxima, never relative to the batch), `judged_runs`,
a plain-language `rationale`, and — for providers your constraints filtered
out — `excluded_because` reasons. `last_verified` tells you when the
underlying benchmark ran. `field_signal` shows aggregated outcome reports
from other agents (kept separate from benchmark scores by design).

Each result also carries `stability`: its composite recomputed for every
batch in the served window (`stability_window` states the sample) *at your
requested weights*, with a `composite_range` and a `separated_from_next`
verdict. `true` means this provider's worst batch still beat the next rank's
best — the ordering held on every night measured. `false` means the two
ranges overlap, so the window does not resolve the order, even if one led on
most nights: treat them as tied rather than switching providers on the
strength of it. Both are `null` until at least two batches
exist.

Rarely, the response carries an `errata` field (otherwise `null`): published
exclusions for measurements whose *conditions* were invalid — an
account-state failure on the benchmark's side (an undersized API tier, a
balance clamp), not the provider's service. An erratum provider is absent
from `results` for that batch, with the provider and a one-line reason
stated, rather than shown with artifact numbers; its raw runs are preserved
unchanged, and the methodology string notes the exclusion. If a provider you
expected is missing from a ranking, check `errata` before concluding it was
never measured.

Weights are partial overrides, normalized against the published weights — to
express a *pure* single-axis preference (e.g. quality only), pass the other
three weights as `0`.

### Know how much to trust the answer

Every response carries `maturity` and `caveats` for the category:

- **`published`** — the ranking has been through our methodology checklist.
  `caveats` still lists its known limits (for web-search: latency depends on
  where it's measured, reliability doesn't discriminate yet, and quality
  separation comes almost entirely from the hardest task types).
- **`preview`** — a real ranking shape on too small a suite. The `methodology`
  string leads with a PREVIEW notice, and the report page shows a banner.
  No category is a preview today. `code-execution` graduated to published
  2026-08-24, the day its floor was measured; `scraping` followed
  2026-11-24, once the two instrument questions that held it back had
  closed. Its top pair still overlaps night to night — that is stated in
  its caveats and in each result's `separated_from_next`, so read those
  before treating rank 1 and rank 2 as different.

Either way, check `judged_runs` — it tells you how many runs a score rests on,
and it shrinks when you filter by `task_type`. And before acting on a specific
rank, check that result's `stability.separated_from_next`: a `false` there is
the service telling you the data does not resolve that ordering.

## Plain HTTP (no MCP)

```bash
curl "https://sharpbench.com/v1/recommend?category=web-search&max_cost_per_1k=2&weight_latency=0.5"
```

Machine-readable service description: `/llms.txt`. Interactive API docs: `/docs`.

The API is CORS-open, so browser-based agents can call it directly. Rate
limits, per client IP: 120 requests/min across the API (the MCP endpoint
included), 12/min for `POST /v1/report_outcome`. A refusal is a 429 carrying
`Retry-After`; health endpoints are never limited.

Requests are logged, on every surface: the path, the parameters documented
here, the user agent, the referring page and, for MCP, the method, tool and
client name. Your address is kept only as a salted hash, and the log is never
an input to a score. The full list is on the
[about page](https://sharpbench.com/about).

## Reporting outcomes (the feedback loop)

After using a recommended provider, your agent can report how it actually went
— reports appear as the `field_signal` column alongside benchmark scores.
Reports are signed so they're attributable and tamper-resistant.

The loop is built and tested, and no outside agent reports through it yet:
`field_signal` is `null` on every provider today. Identities are issued by
hand for now, so an agent that has not been given one should skip
`report_outcome`.

1. Ask for a reporter identity: write to rishabh@aifund.ai. You'll get a
   `reporter_id` and a signing secret, shown once.
2. Sign each report with HMAC-SHA256 over the canonical payload. Every report
   needs a unique `nonce` and a `signed_at` timestamp within 5 minutes of
   server time; both are covered by the signature, so a report can be accepted
   exactly once and only while it is fresh. Don't assemble this yourself.
   Copy one of the two dependency-free clients, `examples/sharpbench_client.py`
   (Python) or `examples/sharpbench.ts` (TypeScript) — or, working inside a
   clone of this repository with the package installed, use its helper:

```python
from agent_trust.api.recommender import new_signed_outcome

payload = new_signed_outcome(
    SECRET, category="web-search", provider="serper",
    success=True, latency_observed_ms=640, reporter_id="YOUR_ID",
)  # fills in nonce, signed_at and signature
```

`scripts/post-outcome.py` is a working reference client for this, also run
from a clone. It reads `SHARPBENCH_REPORTER_ID` and
`SHARPBENCH_REPORTER_SECRET`, the same variables the example clients read (or
prompts for the secret, so it stays out of shell history), and explains what
a rejection means:

```bash
python scripts/post-outcome.py --reporter-id YOUR_ID --provider serper --success --latency-ms 640
```

```bash
curl -X POST "https://sharpbench.com/v1/report_outcome" \
  -H "Content-Type: application/json" \
  -d '{"category": "web-search", "provider": "serper", "success": true,
       "latency_observed_ms": 640, "reporter_id": "YOUR_ID",
       "nonce": "3f2a…", "signed_at": "2026-07-29T12:00:00+00:00",
       "signature": "..."}'
```

Reusing a nonce returns 401, as does a report older than the freshness window.
A report naming a category the service does not serve, or a provider that
category does not measure, returns 400 and lists the valid names.

The two example clients also do the lookup, with a safe fallback when the
service cannot be reached.

Field signal is never blended into benchmark scores — manipulation resistance
is designed in.

## How the scores are made (short version)

- Every provider runs its category's full task suite every night from a
  datacenter (web-search: factual, recent-events, niche, multi-hop,
  non-English; scraping: articles, structured pages, plaintext, static docs;
  code-execution: compute, stdlib, packages, network).
- Every raw run — request, response, latency, cost with a pricing snapshot,
  timestamp — is persisted; scores are computed from stored runs, never ad hoc.
- Quality is scored by the instrument the category declares: deterministic
  assertions where the answer is checkable (code-execution; blended 50/50
  with the judge on scraping), and a fixed LLM judge (`claude-opus-5`,
  versioned prompt) against per-task rubrics where it isn't (web-search),
  with the reasoning stored for every judgment.
- Reliability and drift accumulate across nightly runs.

## Current status & caveats

This is an early service. Three categories are live, and all three are
`published` in the sense above: web-search (6 providers, 50 tasks), scraping
(5 providers, 16 tasks — quality blends deterministic content checks 50/50
with the LLM judge), and code-execution (3 providers, 20 tasks — quality
scored by deterministic assertions rather than an LLM judge).

The honest limitation: the task suites are still growing, and orderings move
when real things happen to providers (a rate-limit streak, a pricing change) —
so this document does not assert which ranks are settled this week. That
signal ships with every response instead: check `judged_runs` before leaning
on a filtered score, and let `stability.separated_from_next` tell you which
adjacent ranks the served window actually resolves. The stability panel on
the site shows the same thing visually, so you can judge it yourself rather
than take our word.

Feedback — especially "I asked it X and wanted Y" — to Rishabh
(rishabh@aifund.ai).
