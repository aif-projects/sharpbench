# Using SharpBench

SharpBench is a ratings service for the services AI agents consume — starting
with web-search APIs. We benchmark providers continuously on four axes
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

### The `recommend` tool

| Parameter | Meaning |
|---|---|
| `category` | `"web-search"`, `"code-execution"`, or `"scraping"` (all published). `/llms.txt` lists what's available |
| `task_type` | score only one kind of task — **all four axes**, not just quality. Rankings invert per type, so pass this when your workload is specific. The response lists `available_task_types`, and `judged_runs` shows how few runs back a filtered score |
| `max_cost_per_1k` | exclude providers above this $ per 1,000 calls |
| `max_latency_p50_ms` | exclude providers with a slower median |
| `min_reliability` | exclude providers below this success rate (0–1) |
| `weight_quality` / `weight_latency` / `weight_cost` / `weight_reliability` | re-weight the ranking for your priorities (partial overrides; normalized) |

Every response includes, per provider: `rank`, composite `score`, raw
`per_axis` measurements, normalized `axis_scores` (the 0–1 inputs to the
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
best — the ordering held on every night measured. `false` means the pair
trade places across batches: treat them as tied rather than switching
providers on the strength of it. Both are `null` until at least two batches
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

## Reporting outcomes (the feedback loop)

After using a recommended provider, your agent can report how it actually went
— reports appear as the `field_signal` column alongside benchmark scores.
Reports are signed so they're attributable and tamper-resistant:

1. Ask the maintainer (Rishabh) for a reporter identity — you'll get a
   `reporter_id` and a signing secret, shown once.
2. Sign each report with HMAC-SHA256 over the canonical payload. Every report
   needs a unique `nonce` and a `signed_at` timestamp within 5 minutes of
   server time; both are covered by the signature, so a report can be accepted
   exactly once and only while it is fresh. Use the helper rather than
   assembling this yourself:

```python
from agent_trust.api.recommender import new_signed_outcome

payload = new_signed_outcome(
    SECRET, category="web-search", provider="serper",
    success=True, latency_observed_ms=640, reporter_id="YOUR_ID",
)  # fills in nonce, signed_at and signature
```

`scripts/post-outcome.py` is a working reference client for this — it reads the
secret from `AGENT_TRUST_REPORTER_SECRET` (or prompts, so it stays out of shell
history) and explains what a rejection means:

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

For a client you can copy into an agent — lookup with a safe fallback, plus
signed reports — see `examples/sharpbench_client.py` (Python) and
`examples/sharpbench.ts` (TypeScript). Neither has dependencies.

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

This is a **preview**. Three categories — web-search (published, 6 providers,
50 tasks), scraping (published, 5 providers, 16 tasks — quality blends
deterministic content checks 50/50 with the LLM judge), and code-execution
(published, 3 providers, 20 tasks — quality scored by deterministic assertions
rather than an LLM judge).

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
