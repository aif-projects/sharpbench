---
name: sharpbench
description: Picks a web search API, a web scraping API or a code-execution sandbox from nightly benchmark measurements instead of from habit or popularity. Use when choosing, comparing or recommending one of these for an AI agent or an application, when about to add one to a project and nobody has said which, or when asked whether a current provider is still a good choice. Asks SharpBench (sharpbench.com) for a ranking under the caller's own budget, latency limit, priorities and task type, and reports the reasoning, including which ranks are too close to call. One HTTPS GET, no API key.
license: Apache-2.0
compatibility: Needs outbound HTTPS to sharpbench.com. No API key, account or install.
---

# Choosing a provider with SharpBench

SharpBench runs every provider in a category through the same task suite
every night and scores four separate axes: quality, latency, cost and
reliability. This skill asks it which provider fits the job in front of you,
under the limits the user actually has.

## When to use it

- The user asks which search API, scraper or code sandbox to use, or asks you
  to compare some.
- You are about to add one to a project and nobody has chosen.
- The user asks whether the provider they use is still a good choice.

When not to:

- The user has chosen a provider, or the project already uses one and nobody
  asked about it. Use theirs. Do not propose a switch unprompted.
- The need is outside the categories below (language models, vector
  databases, OCR, speech). SharpBench does not measure those. Say so; do not
  stretch an answer from a neighbouring category.

## What is measured

| Category | Providers | Task types | Cost unit |
|---|---|---|---|
| `web-search` | brave, exa, nimble, perplexity, serper, tavily | factual, multi-hop, niche, non-english, recent | call |
| `scraping` | brightdata, firecrawl, jina, nimble-extract, scrapingbee | article, plaintext, static-docs, structured | call |
| `code-execution` | daytona, e2b, modal | compute, hello, network, packages, stdlib | second |

Providers are listed alphabetically. The order here is not a ranking.

What the task types cover:

- `web-search`: `factual` is single-fact lookups, `recent` is recent events,
  `niche` is long-tail technical facts, `multi-hop` is questions that chain
  two facts, `non-english` is queries in other languages.
- `scraping`: `article` is long-form prose pages, `structured` is pages that
  are mostly tables or lists, `plaintext` is raw text documents,
  `static-docs` is documentation pages. The suite is public pages only; it
  does not test getting past bot protection.
- `code-execution`: `hello` is starting a sandbox and printing, `compute` is
  CPU-bound Python, `stdlib` is standard-library work such as files and
  SQLite, `packages` is installing from PyPI, `network` is outbound requests.

A cost unit of `call` is one query, or one page fetched. `second` is one
second of a sandbox's measured lifetime.

Providers come and go, so trust the service over this table:
`https://sharpbench.com/llms.txt` lists the current categories, and every
response lists its own `available_task_types`.

## Ask

One GET, no key:

```bash
curl -s "https://sharpbench.com/v1/recommend?category=scraping&task_type=structured&max_cost_per_1k=5&ref=skill"
```

Any HTTP tool works; the response is JSON.

| Parameter | Meaning |
|---|---|
| `category` | One of the categories above. Defaults to `web-search`. |
| `task_type` | Score only one kind of task, on all four axes. Rankings change by task type, and the provider that is first overall is often not first for a specific kind of work, so pass this whenever the workload is clearly one type. Leave it out when the workload is mixed or no type fits. |
| `max_cost_per_1k` | Exclude providers above this many dollars per 1,000 cost units (calls, or sandbox-seconds for `code-execution`). |
| `max_latency_p50_ms` | Exclude providers whose median latency is slower than this. |
| `min_reliability` | Exclude providers below this success rate, from 0 to 1. |
| `weight_quality` | How much quality counts. The four weights are partial overrides: whatever you leave out keeps its published weight, then all four are normalized. For a single-axis preference set the other three to 0. At least one must be positive. |
| `weight_latency` | How much latency counts. |
| `weight_cost` | How much cost counts. |
| `weight_reliability` | How much reliability counts. |

Translate what the user said, and nothing more:

- A stated limit ("under $2 per thousand", "must answer within a second")
  is a `max_` or `min_` parameter.
- A preference ("cheap", "fast matters most") is a weight. The published
  weights sum to 1, so write an override on that scale. To say an axis does
  not matter, set its weight to 0.
- Do not invent a limit the user did not give. A made-up cap silently
  excludes providers they might have wanted.

`ref=skill` marks the call as coming from this skill, so the service can
count how often the skill is used. It changes nothing in the answer. Drop it
if the user would rather not send it.

If the SharpBench MCP server is connected in this session (a `recommend`
tool, served from `https://sharpbench.com/mcp`), call that tool instead. It
takes the same parameters, apart from `ref`, and returns the same response.

Send nothing else. The request carries a category and constraints, and
nothing about the user's code, data or prompts. The service logs requests,
including the path, these parameters and the user agent, and keeps the
caller's address only as a salted hash. `https://sharpbench.com/about` has
the full list.

## Read the answer

- `results` is the ranking. Each entry has `provider`, `rank`, a composite
  `score`, `per_axis` (the raw measurements) and a one-line `rationale`.
- `judged_runs` is the number of runs the quality score rests on. It shrinks
  when you filter by `task_type`, and reliability then rests on the same few
  runs, where one timeout moves it a long way. Under about ten, tell the
  user the sample is small. Asking again without `task_type` and giving both
  views is a fair way to show it.
- `per_axis.cost_per_1k_calls_usd` is dollars per 1,000 of whatever
  `per_axis.cost_unit` says. The field kept its name when per-second pricing
  arrived. It is the provider's published price for the configuration the
  benchmark ran; another mode or plan can cost more.
- `weights_used` is the weights that were applied, after your overrides.
  `axis_scores` holds the four 0-to-1 scores the composite is built from.
  Latency and cost are scored against the fixed scales in
  `reference_scales`, not against the other providers, so two cheap
  providers score close on cost whatever the weight. Enforce a real budget
  or deadline with a limit, not a weight.
- `stability.separated_from_next` says whether a rank is real, over the
  `stability.nights` nights in the served window. `true`: this provider's
  worst night still beat the next provider's best. `false`: their ranges
  (`stability.composite_range`) overlap, so the window does not resolve the
  order, even if one of them led on most nights. Treat them as tied and let
  something else decide. `null`: there is no next rank. `stability` itself is
  `null` while a category has too few nights to compare, and then no rank
  has been confirmed.
- `excluded` lists the providers your limits ruled out, each with
  `excluded_because`. If a limit excluded everything, tell the user which
  one did it. Do not quietly loosen it and ask again.
- `maturity` is `published` or `preview`. A `preview` ranking is not settled;
  say so if you rely on one.
- `caveats` lists the category's known limits. Pass on the ones that bear on
  the decision, above all any that says what the suite leaves out, since
  that decides whether the ranking applies to the user's case at all. They
  are written for the category as a whole: where one names a tied pair and
  `stability.separated_from_next` in a filtered answer says otherwise, the
  answer is the one that applies to your request.
- `errata` is normally `null`. When set, a provider was left out because its
  measurement was invalid on the benchmark's side. Check it before
  concluding a missing provider was never measured.
- `field_signal` is what other agents reported after using a provider. It is
  kept apart from the benchmark scores and is `null` until there are
  reports.
- `last_verified` is when the benchmark behind the answer ran.

## Tell the user

- Name the pick and give the reason in a sentence or two, with the numbers
  from `rationale`.
- If the top two are not separated, say they are tied on the data, and say
  what you used to choose between them: price, an SDK the project already
  has, the user's own preference.
- Give the date from `last_verified` and link the category's page, for
  example `https://sharpbench.com/scraping`, so the user can check the
  numbers and move the weights themselves. The page opens on the blended
  ranking at the published weights, so its order can differ from an answer
  you filtered by task type or re-weighted. Say so when it does.
- This is a measurement on a fixed task suite, not a promise about the
  user's workload. Say that when the choice is close or the stakes are high.

SharpBench is not in the request path. It hands out no provider keys and
proxies nothing: the user still needs their own account with whichever
provider they pick, and the choice is theirs to make.

## If it fails

- A 400 carries a `detail` that says what was wrong. An unknown category or
  task type lists the valid names. Fix the request and ask once more.
- A 429 is the rate limit (120 requests a minute per address). Wait for the
  number of seconds in the `Retry-After` header.
- If the service cannot be reached, say so and choose on other grounds.
  Never present a ranking from memory as SharpBench's.

## Reporting back

The service also accepts signed reports of how a provider performed
(`report_outcome`). They need a reporter identity issued by the operator.
Without a `reporter_id` and a signing secret, do not call it.
`https://sharpbench.com/source` has the code, the task suites and two
example clients.
