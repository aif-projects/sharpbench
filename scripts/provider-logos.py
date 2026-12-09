#!/usr/bin/env python3
"""Generate src/agent_trust/reporting/logos.py — provider marks as data URIs.

Each mark is the favicon the provider serves for its own site, resolved via
Google's favicon endpoint at 32px (displayed at ~14px, so 2x density), and
embedded as a data URI so report pages stay self-contained — the page's
"nothing on this page causes a network request" guarantee is a regression
test, and a hotlinked logo would break it.

Dev-time tool: the generated module is committed. Re-run after adding a
provider; a provider absent from the map simply renders without a mark, so
nothing breaks between adding an adapter and regenerating this file.

Marks identify the ranked services (nominative use, standard on comparison
surfaces). Each is fetched from what the brand itself serves — never
hand-drawn approximations, which misrepresent the mark.
"""

import argparse
import base64
from pathlib import Path
from urllib.request import Request, urlopen

# provider name (REGISTRY key) -> the domain whose favicon is its mark
DOMAINS = {
    "brave": "brave.com",
    "tavily": "tavily.com",
    "serper": "serper.dev",
    "exa": "exa.ai",
    "perplexity": "perplexity.ai",
    "firecrawl": "firecrawl.dev",
    "jina": "jina.ai",
    "scrapingbee": "scrapingbee.com",
    "brightdata": "brightdata.com",
    "nimble": "nimbleway.com",
    "nimble-extract": "nimbleway.com",
    "e2b": "e2b.dev",
    "daytona": "daytona.io",
    "modal": "modal.com",
    "runloop": "runloop.ai",
}

RESOLVER = (
    "https://t2.gstatic.com/faviconV2?client=SOCIAL&type=FAVICON"
    "&fallback_opts=TYPE,SIZE,URL&url=https://{domain}&size=32"
)

OUT = Path(__file__).parent.parent / "src" / "agent_trust" / "reporting" / "logos.py"

HEADER = '''"""Provider marks as data-URI PNGs — generated, do not edit by hand.

Regenerate with `python scripts/provider-logos.py` (which documents sourcing
and the nominative-use rationale). Each value is the favicon the provider
serves for its own site. Report pages embed these so they stay
self-contained; a provider missing from this map renders without a mark.
"""

PROVIDER_LOGOS: dict[str, str] = {
'''


def main() -> None:
    # Parsed even though there is nothing to configure: with no parser,
    # `--help` ran the script, which fetches fifteen favicons and rewrites a
    # tracked file.
    argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        epilog="Takes no options. Fetches one favicon per provider over the"
        f" network and overwrites {OUT.relative_to(OUT.parents[3])}.",
    ).parse_args()
    lines = [HEADER]
    for name, domain in DOMAINS.items():
        req = Request(RESOLVER.format(domain=domain), headers={"User-Agent": "Mozilla/5.0"})
        png = urlopen(req, timeout=20).read()
        if not png.startswith(b"\x89PNG"):
            raise SystemExit(f"{name}: resolver returned non-PNG ({png[:40]!r})")
        uri = "data:image/png;base64," + base64.b64encode(png).decode()
        print(f"{name:<12} {len(png):>5} bytes")
        lines.append(f'    "{name}": "{uri}",\n')
    lines.append("}\n")
    OUT.write_text("".join(lines))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
