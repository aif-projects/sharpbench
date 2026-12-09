/**
 * SharpBench client: ask before choosing a provider, report after using it.
 *
 * No dependencies. Node 18+ (global fetch, node:crypto). Copy this file into
 * your agent. Same behaviour as sharpbench_client.py:
 *
 *   const [provider, why] = await pickProvider("scraping", {
 *     supported: ["firecrawl", "jina"],  // providers you hold keys for
 *     fallback: "firecrawl",             // what you use today
 *     task_type: "structured",
 *     max_cost_per_1k: 5,
 *   });
 *   // ...call the provider...
 *   await reportOutcome("scraping", provider, true, { latencyMs: 812, taskType: "structured" });
 *
 * Three rules are built in:
 *   1. A ratings lookup never blocks an agent run: any failure returns your fallback.
 *   2. A higher rank alone is not a reason to switch. If the two providers' scores
 *      overlap across the served window, the data does not separate them.
 *   3. Scores change once a night, so responses are cached for hours.
 *
 * Environment:
 *   SHARPBENCH_AGENT            a name for your agent, e.g. "acme-research/1.0". It is
 *                               the only thing that tells your calls apart in our usage
 *                               log. Avoid "bot", "crawler" and "monitor" in it: names
 *                               containing them are filed as crawlers and not counted.
 *   SHARPBENCH_REPORTER_ID      issued to you; needed only to report outcomes
 *   SHARPBENCH_REPORTER_SECRET  issued once with the id; keep it out of source
 */
import { createHmac, randomBytes } from "node:crypto";

const BASE_URL = (process.env.SHARPBENCH_URL ?? "https://sharpbench.com").replace(/\/+$/, "");
const USER_AGENT = process.env.SHARPBENCH_AGENT ?? "unnamed-agent/0";
const CACHE_MS = 6 * 3600 * 1000;

export interface Ranked {
  provider: string;
  rank: number;
  score: number;
  rationale: string;
  stability: { composite_range: { min: number; max: number } } | null;
}
export interface Excluded {
  provider: string;
  excluded_because: string[];
}
export interface Recommendation {
  results: Ranked[];
  excluded: Excluded[];
  [key: string]: unknown;
}
export interface Constraints {
  task_type?: string;
  max_cost_per_1k?: number;
  max_latency_p50_ms?: number;
  min_reliability?: number;
  weight_quality?: number;
  weight_latency?: number;
  weight_cost?: number;
  weight_reliability?: number;
}

const cache = new Map<string, { at: number; data: Recommendation }>();

/** The full ranking for `category`. Throws if the service cannot be reached. */
export async function recommend(
  category: string,
  constraints: Constraints = {},
  timeoutMs = 5000,
): Promise<Recommendation> {
  const params = new URLSearchParams({ category });
  for (const [key, value] of Object.entries(constraints).sort()) {
    if (value !== undefined && value !== null) params.set(key, String(value));
  }
  const query = params.toString();
  const hit = cache.get(query);
  if (hit && Date.now() - hit.at < CACHE_MS) return hit.data;
  const response = await fetch(`${BASE_URL}/v1/recommend?${query}`, {
    headers: { "User-Agent": USER_AGENT },
    signal: AbortSignal.timeout(timeoutMs),
  });
  // A 400 says what was wrong with the question (an unknown category or
  // task_type, with the valid ones listed). Keep that text.
  if (!response.ok) throw new Error(`${response.status}: ${await detail(response)}`);
  const data = (await response.json()) as Recommendation;
  cache.set(query, { at: Date.now(), data });
  return data;
}

async function detail(response: Response): Promise<string> {
  const body = await response.text();
  try {
    return String(JSON.parse(body).detail ?? body);
  } catch {
    return body;
  }
}

/** The service's own rule: the better provider's worst night still beat the
 * worse provider's best night. With fewer than two batches there is no window
 * to judge by, so the rank is all there is. */
function separated(better: Ranked, worse: Ranked): boolean {
  if (!better.stability || !worse.stability) return true;
  return better.stability.composite_range.min > worse.stability.composite_range.max;
}

/** Pick from a `recommend` response. Separate from the network call so the
 * decision can be tested, logged and replayed against a saved response. */
export function choose(
  response: Recommendation,
  supported: string[],
  fallback: string,
): [provider: string, reason: string] {
  const ranked = response.results.filter((r) => supported.includes(r.provider));
  const ruledOut = (response.excluded ?? []).find((e) => e.provider === fallback);
  if (ranked.length === 0) {
    const also = ruledOut
      ? `, and neither did the default (${ruledOut.excluded_because.join("; ")})`
      : "";
    return [fallback, `no supported provider passed the constraints${also}; kept the default`];
  }
  const best = ranked[0];
  if (best.provider === fallback) {
    return [fallback, `the default is the best supported option: ${best.rationale}`];
  }
  const current = ranked.find((r) => r.provider === fallback);
  if (!current) {
    const why = ruledOut
      ? `the default was excluded (${ruledOut.excluded_because.join("; ")})`
      : "the default is not a provider SharpBench measures in this category";
    return [best.provider, `${why}; best supported option: ${best.rationale}`];
  }
  if (!separated(best, current)) {
    return [
      fallback,
      `${best.provider} ranks above ${fallback} in the latest batch, but their scores` +
        " overlap across the served window; kept the default",
    ];
  }
  return [
    best.provider,
    `${best.provider} beat ${fallback} on every night in the served window: ${best.rationale}`,
  ];
}

/** The provider to use, and why. Never throws: on any failure the answer is
 * `fallback`. Log the reason; it is what you will want when a choice looks wrong. */
export async function pickProvider(
  category: string,
  options: { supported: string[]; fallback: string } & Constraints,
): Promise<[provider: string, reason: string]> {
  const { supported, fallback, ...constraints } = options;
  try {
    return choose(await recommend(category, constraints), supported, fallback);
  } catch (error) {
    return [fallback, `SharpBench lookup failed (${(error as Error).message}); kept the default`];
  }
}

// --- Outcome reports ---------------------------------------------------------
//
// The server rebuilds the signed string from what it receives, in Python, so
// this must reproduce Python's serialization byte for byte: keys sorted, no
// spaces, absent fields as null, non-ASCII characters escaped, and a number
// written the way Python writes a float. JSON.stringify alone gets the last
// two wrong, and the only symptom is "401: Invalid signature".

function pythonString(value: string): string {
  return JSON.stringify(value).replace(
    /[\u007f-\uffff]/g,
    (c) => "\\u" + c.charCodeAt(0).toString(16).padStart(4, "0"),
  );
}

function pythonFloat(value: number): string {
  return Number.isInteger(value) ? value.toFixed(1) : String(value);
}

function canonical(fields: Record<string, string | number | boolean | null>): string {
  const parts = Object.keys(fields)
    .sort()
    .map((key) => {
      const value = fields[key];
      const text =
        value === null
          ? "null"
          : typeof value === "string"
            ? pythonString(value)
            : typeof value === "number"
              ? pythonFloat(value)
              : String(value);
      return `${JSON.stringify(key)}:${text}`;
    });
  return `{${parts.join(",")}}`;
}

export interface OutcomeDetails {
  taskType?: string;
  latencyMs?: number;
  notes?: string;
}

/** A signed, single-use outcome report, ready to POST. Each call mints a fresh
 * nonce and timestamp; a report is accepted once, and only within five minutes
 * of being signed, so build it when you send it. */
export function signedOutcome(
  secret: string,
  reporterId: string,
  category: string,
  provider: string,
  success: boolean,
  details: OutcomeDetails = {},
): Record<string, string | number | boolean | null> {
  const latency = details.latencyMs;
  if (latency !== undefined && !(Number.isFinite(latency) && latency >= 0)) {
    throw new Error("latencyMs must be a non-negative number");
  }
  const fields = {
    category,
    provider,
    task_type: details.taskType ?? null,
    success,
    // Whole microseconds: enough precision, and it keeps the number inside
    // the range where JavaScript and Python print a float the same way.
    latency_observed_ms: latency === undefined ? null : Math.round(latency * 1000) / 1000,
    notes: details.notes ?? null,
    reporter_id: reporterId,
    nonce: randomBytes(16).toString("hex"),
    signed_at: new Date().toISOString(),
  };
  const signature = createHmac("sha256", secret).update(canonical(fields)).digest("hex");
  return { ...fields, signature };
}

/** Report how the provider actually did. Never throws. `success` is your call:
 * did the provider do the job your agent needed. `notes` is free text and the
 * most useful field when the answer is no. */
export async function reportOutcome(
  category: string,
  provider: string,
  success: boolean,
  details: OutcomeDetails = {},
  timeoutMs = 5000,
): Promise<[accepted: boolean, detail: string]> {
  const reporterId = process.env.SHARPBENCH_REPORTER_ID;
  const secret = process.env.SHARPBENCH_REPORTER_SECRET;
  if (!reporterId || !secret) {
    return [false, "SHARPBENCH_REPORTER_ID / SHARPBENCH_REPORTER_SECRET are not set"];
  }
  try {
    const response = await fetch(`${BASE_URL}/v1/report_outcome`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "User-Agent": USER_AGENT },
      body: JSON.stringify(signedOutcome(secret, reporterId, category, provider, success, details)),
      signal: AbortSignal.timeout(timeoutMs),
    });
    if (!response.ok) return [false, `${response.status}: ${await detail(response)}`];
    return [true, `recorded as outcome ${(await response.json()).outcome_id}`];
  } catch (error) {
    return [false, `could not reach SharpBench (${(error as Error).message})`];
  }
}
