# SharpBench plugin

A plugin with one skill. When you ask your agent which web search API, web
scraping API or code-execution sandbox to use, the skill has it ask
[SharpBench](https://sharpbench.com) for a ranking from nightly benchmark
runs, under the limits you gave, and report the reasoning, including which
ranks are too close to call.

This folder is the plugin: this file, the manifest in `.claude-plugin/`, and
the skill in [`sharpbench/SKILL.md`](sharpbench/SKILL.md).

## Install

In Claude Code:

```
/plugin marketplace add aif-projects/sharpbench
/plugin install sharpbench@sharpbench
```

In any other agent that reads [Agent Skills](https://agentskills.io):

```bash
npx skills add aif-projects/sharpbench
```

## Try it

> Which web search API should I use for an agent that answers questions about
> recent news? I can spend $2 per 1,000 calls.

> I need to pull pricing tables out of documentation sites. Which scraping API
> is best at structured pages, and how sure is that ranking?

> We run generated Python in a hosted sandbox and it installs packages on
> every run. Which sandbox handles that best if speed matters most?

## What it runs, sends and fetches

It runs nothing. The plugin has no hooks, no scripts, no MCP server and no
packages to install. The skill is instructions the agent reads.

When the skill is used, the agent makes one HTTPS GET to
`https://sharpbench.com/v1/recommend`. The request carries only these
parameters, and only the ones that follow from what you said:

- `category`: which of the measured categories you are choosing in.
- `task_type`: the kind of work, when your workload is clearly one kind.
- `max_cost_per_1k`, `max_latency_p50_ms`, `min_reliability`: limits you
  stated.
- `weight_quality`, `weight_latency`, `weight_cost`, `weight_reliability`:
  priorities you stated.
- `ref`: always `skill`, a tag that lets the service count calls made through
  the skill. It changes nothing in the answer, and the skill tells the agent
  to drop it if you would rather not send it.

Nothing about your code, files, data or prompts is sent, and no API key or
account is needed.

The service also accepts signed reports of how a provider performed. The
skill tells the agent not to send one unless you hold a reporter identity
issued by the operator, so without one nothing is reported.

The skill names four more addresses on the same site. The agent may read
`https://sharpbench.com/llms.txt` for the current list of categories. It
links you to the category's report page, such as
`https://sharpbench.com/scraping`, so you can check the numbers yourself. If
the SharpBench MCP server at `https://sharpbench.com/mcp` is already
connected, the skill uses its `recommend` tool in place of the GET; the
plugin does not add that server. `https://sharpbench.com/source` has the
code.

The service logs the requests it serves, including the path, the parameters
above and the user agent, and keeps the caller's address only as a salted
hash. `https://sharpbench.com/about` lists everything it keeps.

SharpBench is not in the path of the calls you go on to make. The skill
recommends a provider and you call that provider yourself.

## Source and license

The skill, the benchmark harness, the task suites and the tests that hold
this plugin to the code are at `https://sharpbench.com/source`. Apache-2.0.
