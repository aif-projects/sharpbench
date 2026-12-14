# SharpBench

**Benchmarked provider ratings your agent can act on — at selection time.**

Your agent picks a web-search API the way most of us pick a wifi network:
whatever's default, whatever's popular. Popularity leaderboards measure usage,
not quality — and they give every agent the same answer, no matter what that
agent actually needs.

SharpBench benchmarks the services agents consume — web search, scraping and
code-execution sandboxes — on four separable axes: **quality** (scored by the
instrument each category declares: deterministic assertions where the answer
is checkable, an LLM judge against per-task rubrics where it isn't, or a
blend), **latency**, **cost**, and **reliability**. Then it does the thing a
leaderboard can't: your agent queries the scores *mid-run*, with its own
constraints, and gets a ranked answer with reasoning.

> **Live:** https://sharpbench.com

## Try it in 60 seconds

**Give your agent the tool** (Claude Code, one line — no clone, no API key):

```bash
claude mcp add --transport http sharpbench https://sharpbench.com/mcp
```

Then ask, in any project:

> *"Use sharpbench: which web-search provider should I use if I care most
> about latency? My budget is $2 per 1,000 calls."*

**Or install the skill** (any agent that reads
[Agent Skills](https://agentskills.io); no MCP setup):

```bash
npx skills add aif-projects/sharpbench
```

The skill, [`skills/sharpbench/SKILL.md`](skills/sharpbench/SKILL.md), tells
the agent when to ask, which constraints to send for what you said, and how
to read the answer, including when two ranks are a tie.

In Claude Code the same skill installs as a plugin:

```
/plugin marketplace add aif-projects/sharpbench
/plugin install sharpbench@sharpbench
```

**Or hit the API directly** (CORS-open, so browser-based agents can call it
too; rate limited at 120 req/min per IP):

```bash
curl "https://sharpbench.com/v1/recommend?max_cost_per_1k=2&weight_latency=0.5"
```

**Or just look:** the [live ranking](https://sharpbench.com)
has weight sliders and three presets beside the published weights:
"Quality-first", "Cost-sensitive" and "Latency-sensitive". Pick one and the
page re-scores every provider at those weights. Which preset moves the #1
spot depends on the night's numbers; on 2026-12-09 at least one did in each
of the three categories. That's the whole thesis in one interaction: *the
right provider depends on your constraints, and we can tell you which one it
is.*

### Ask for your workload, not the average one

Rankings invert by task type, and it isn't subtle. Night after night, the
blended #1 in a category is not the best choice for some of its task types —
the live report's per-type panel counts exactly how many types disagree with
the blended winner, and providers that sit mid-table overall win the types
they win. A blended ranking is the wrong answer for a specific job, so ask
for the specific job:

```bash
curl "https://sharpbench.com/v1/recommend?category=scraping&task_type=structured"
```

`task_type` restricts **all four axes**, not just quality. Every response lists
the `available_task_types` for the category.

## What you get back

Not just a ranked list — reasoning you can audit:

```jsonc
// real response, trimmed — the curl above, on 2026-12-04. The numbers move nightly.
{
  "category": "web-search",
  "maturity": "published",          // "preview" means we would not defend the ordering yet
  "caveats": [
    "Latency is vantage-dependent — measured from the benchmark host …",
    "Reliability rarely discriminates here — most providers run clean most nights …"
  ],
  "results": [
    {
      "rank": 1,
      "provider": "serper",
      "score": 0.857,
      "per_axis": { "quality": 0.852, "latency_p50_ms": 1050, "cost_per_1k_calls_usd": 1.0, "cost_unit": "call", "reliability": 1.0 },
      "axis_scores": { "quality": 0.852, "latency": 0.79, "cost": 0.95, "reliability": 1.0 },
      "judged_runs": 50,
      "rationale": "quality 0.85 over 50 judged runs; p50 latency 1050ms; $1.00/1k calls; reliability 100% (50/50 ok)",
      "stability": {
        "batches": 14, "nights": 14,
        "composite_range": { "min": 0.823, "max": 0.871 },
        "separated_from_next": null    // true = held on every night; false = inside night-to-night noise, treat as a tie; null = no next rank
      },
      "field_signal": null             // outcome reports from other agents — none yet, see "Close the loop"
    }
  ],
  "excluded": [                        // five here; the $2 cap leaves one provider standing
    { "provider": "tavily", "excluded_because": ["cost $8.00/1k calls exceeds max $2.00/1k"] }
  ],
  "available_task_types": ["factual", "multi-hop", "niche", "non-english", "recent"],
  "reference_scales": { "latency_max_ms": 5000, "cost_max_usd_per_1k": 20.0 },
  "errata": null,                      // set when a measurement was excluded as invalid on our side — names the provider and reason
  "last_verified": "2026-12-04T14:31:22Z"
}
```

Providers your constraints rule out come back with the *why*. Scores come with
freshness. Categories carry their own `maturity` and `caveats`, so a young
ranking says so instead of looking like a mature one. `stability` recomputes
every provider's composite across the served window *at your weights* and says
outright whether each rank is real (`separated_from_next`) or inside
night-to-night noise — a ratings service that tells you when *not* to act on
it. `cost_per_1k_calls_usd` is dollars per 1,000 billing units, and
`cost_unit` names the unit: a call for search and scraping, a sandbox-second
for code-execution. Field signal — outcome reports from other agents — is
shown separately and never blended into benchmark scores, so it can't be
gamed into the ranking. And when a measurement turns out to have been invalid
on *our* side (a benchmark account's API tier throttling a burst no real agent
would send), it is excluded through a published erratum the response
discloses — named provider, stated reason — never silently edited: raw runs
are preserved unchanged, and published history is never rewritten.

## Why trust these numbers

Every score is reproducible, end to end:

- **Persisted raw runs.** Every benchmark call stores its request, response,
  latency, cost with a pricing snapshot, and timestamp. Scores are computed
  from stored runs — never ad hoc.
- **A fixed, versioned instrument per category.** Where quality is checkable
  it is scored by deterministic assertions — free, exact, identical on every
  re-run (all of code-execution; blended 50/50 with the judge on scraping).
  Where it is irreducibly subjective (search), it is scored by
  `claude-opus-5` with a versioned prompt against per-task rubrics, and every
  judgment stores its written reasoning. Re-judging never overwrites history.
- **Nightly, from a datacenter.** An automated benchmark runs every night, so
  reliability and drift are measured across days — and the service redeploys
  itself with fresh data.
- **Axes stay separable — and absolute.** Latency and cost are scored against
  published fixed reference scales, never relative to the batch, so a
  provider's score depends only on its own measurements: comparable across
  batches and provider sets, and weights mean exactly what they say. We
  publish composite weights for the human-readable ranking; your agent
  re-weights per request (set three weights to 0 for a pure single-axis
  preference). Your constraints, your answer.
- **The task suites are in this repository, rubrics and assertions
  included.** A provider could tune for them, and the task inputs are
  already visible on the live page. What limits the gain: for sandboxes
  and scraping the assertions check that the program ran or that the page's
  own text came back, so the way to pass is to do the job; the assertions
  are fingerprinted into the scoring version, so a suite can change without
  rewriting history; and every night's raw responses are archived, so a
  provider that special-cases a query has to keep doing it under inspection.
  A held-out slice of unpublished tasks is the structural answer. It does
  not exist yet.
- **What is not public yet.** The raw runs behind the live numbers are
  archived per batch but not published. The harness, suites and judge
  prompts here let you re-run the benchmark; they do not yet let you audit
  our stored runs.

**web-search** (published): Brave, Tavily, Serper, Exa, Perplexity, Nimble, on a suite
spanning factual lookup, recent events, niche/long-tail, multi-hop and
non-English queries.

**scraping** (published): Firecrawl, Jina Reader, ScrapingBee, Bright Data, Nimble Extract, on
sixteen tasks across articles, structured/table-heavy pages, plaintext
documents and static docs — robots-clean public pages, content pinned
wherever the live web allows. Quality blends deterministic content checks
(did the page's actual text come back) 50/50 with the LLM judge (structure,
chrome exclusion, fidelity). The top pair (firecrawl vs jina) still overlaps
night to night, and the response says so rather than looking settled.

**code-execution** (published): E2B, Daytona, Modal — the sandboxes
agents run generated code in. (Runloop was benchmarked until it wound down
in November 2026.) Quality is scored by deterministic assertions
(did the program's expected output come back), latency covers the full
create→execute→teardown lifecycle an agent pays for, and cost is per measured
sandbox-second. Twenty tasks separate the field in ways a usage leaderboard
can't express — and the separating findings are deterministic, reproduced
nightly: on the account tier measured, one provider's egress is an
*allowlist* (PyPI and GitHub reachable, the open web blocked; its
documentation gives higher tiers full internet access, which is not
measured here), and a stdlib multiprocessing pool hangs outright on the
same provider. Environment facts like this — not marketed cold-start
numbers — are what decide assessed quality here.

## Close the loop

After your agent uses a recommended provider, it can report how things
actually went:

```
report_outcome(category, provider, success, latency_observed_ms?, notes?, reporter_id, signature, nonce, signed_at)
```

Reports are HMAC-signed and attributable. The signature covers a `nonce` and a
`signed_at` timestamp, so each report is accepted exactly once and only while
it's fresh — a captured report can't be replayed to inflate anyone's standing.
`scripts/post-outcome.py` is a working reference client, and `examples/` has
two dependency-free ones to copy into an agent.

They surface as the `field_signal` column beside benchmark scores — visible,
useful, and deliberately never mixed into the benchmark itself.

**Where this stands:** the loop is built and tested, and nobody outside the
project has reported through it yet — `field_signal` is `null` on every
provider today. A report needs a reporter identity, and identities are issued
by hand for now: write to rishabh@aifund.ai and you will get a `reporter_id`
and a signing secret. An agent without one should not call `report_outcome`.

Full user guide — parameters, response fields, signing, caveats: **[USAGE.md](USAGE.md)**.

## Status

Early, and running. Three categories are live and all three are `published`
— web-search (6 providers, 50 tasks), scraping (5 providers, 16 tasks) and
code-execution (3 providers, 20 tasks) — benchmarked nightly from a
datacenter. The outcome-report loop is built and has no outside reporters yet
(see "Close the loop").

Being straight about the limits: each category's night-to-night noise floor
was last measured in August 2026, and orderings still move when real things
happen to providers — so this document does not assert which ranks are
settled this week. The API says it in-band instead:
`stability.separated_from_next: false` marks a rank the data does not
resolve, and treat an overlapping pair as a tie. Every number traces to a
stored run.

Feedback and "I asked it X and wanted Y" reports: rishabh@aifund.ai.

---

## Running it yourself

Everything above is powered by this repo — a category-generic benchmark
harness where a category is a task suite plus a scoring config, not custom
code.

**Names.** The product is SharpBench. The code is older than the name, so the
Python package is `agent_trust`, the command is `agent-trust`, and the MCP
server reports itself as `agent-trust` in its handshake. `sharpbench` in the
`claude mcp add` line above is only the label you give the server on your own
machine, and `com.sharpbench/sharpbench` is its name in the MCP Registry.
Settings the server reads are `AGENT_TRUST_*`; settings a client reads are
`SHARPBENCH_*`.

### Setup

Needs **Python 3.11 or newer**. Check `python3 --version` first: macOS ships
3.9, where the install below fails with a "setup.py or setup.cfg not found"
error that does not mention the Python version. Name the interpreter if you have several
(`python3.13 -m venv .venv`).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # add provider API keys (only needed to run benchmarks)
```

### Try it with no keys

Three mock providers stand in for real ones, so the whole pipeline runs
offline:

```bash
agent-trust run --providers mock-fast,mock-slow,mock-flaky
agent-trust report                       # runs, errors, timeouts, latency, cost
agent-trust scores --batch latest        # latency, cost and reliability; quality stays empty
agent-trust report-html --batch latest   # self-contained interactive HTML report
agent-trust serve                        # prints the page to open: /web-search
```

Two things to expect. Quality needs a judge, and web-search is judged by an
LLM, so without `ANTHROPIC_API_KEY` the mock run has no quality scores:
`scores` leaves the column empty and `/v1/recommend` lists every provider
under `excluded` with "no quality judgments yet". And the bare `/` serves the
scraping page, which a database holding only this web-search run cannot
render — open `/web-search`, as `serve` tells you.

### Run a benchmark

```bash
agent-trust run                          # real providers (needs keys in .env)
agent-trust report                       # summarize persisted batches
```

Every (provider, task) execution — including errors and timeouts — is one row
in SQLite, written as it completes.

### Judge, score, and render

```bash
agent-trust judge --batch latest         # LLM-judge quality (needs ANTHROPIC_API_KEY)
agent-trust judge --batch latest --batch-api   # same, via the Batches API: half price, slower
agent-trust scores --batch latest        # per-axis scores + composite ranking
agent-trust report-html --batch latest   # self-contained interactive HTML report
```

`judge` needs the key for web-search and scraping. code-execution is scored
by deterministic checks, so `judge --category categories/code-execution.yaml`
runs free, with no key.

### Serve

```bash
agent-trust serve                        # HTTP API + MCP at /mcp
agent-trust mcp                          # stdio MCP server for local agents
agent-trust reporter-add my-agent        # issue a signed-outcome reporter identity
```

### Tests

```bash
pytest                                   # the full suite, offline; about 8 minutes
pytest tests/test_scoring.py             # one file, a few seconds
```

### Reading the code

Some comments cite `PROJECT.md`, files under `docs/`, or tags such as
"site-feedback F-3". Those are the project's private working log and are not
in this repository. Each comment is meant to carry its reason on its own; the
citation only says where the longer history is kept.

## License

Apache-2.0 — see [LICENSE](LICENSE). It covers everything in this repository:
the harness, the task suites and the judge prompts.
