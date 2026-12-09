#!/usr/bin/env python3
"""Generate the social card served at /og.png (src/agent_trust/api/og.png).

A static 1200x630 brand card: the three-bar mark, the wordmark, the claim in
the display serif, and the domain. Deliberately no live counts or dates —
unfurlers cache og:image aggressively, so anything time-sensitive would ship
stale.

Dev-time tool, not part of the service: the output is committed, and this
script exists so the asset is reproducible rather than a binary of unknown
origin. Needs Pillow (`pip install pillow`) and the macOS system fonts named
below — the card mirrors the page's font stacks (Georgia for the serif claim,
Helvetica for the sans wordmark, Menlo for the mono domain), which the page
itself only ever asks of the viewer's system.
"""

import sys
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    # Not a dependency of the package: nothing the service runs needs it.
    sys.exit("og-card.py needs Pillow, which this project does not install: pip install pillow")

OUT = Path(__file__).parent.parent / "src" / "agent_trust" / "api" / "og.png"

W, H = 1200, 630

# the page's dark-theme tokens (html_report.py _CHROME_CSS): the dark plane,
# the dark accent, and the ink/muted pair
PLANE = "#0d0d0d"
ACCENT = "#3987e5"
INK = "#ffffff"
INK2 = "#c3c2b7"
MUTED = "#898781"

GEORGIA_BOLD = "/System/Library/Fonts/Supplemental/Georgia Bold.ttf"
HELVETICA = "/System/Library/Fonts/Helvetica.ttc"
MENLO = "/System/Library/Fonts/Menlo.ttc"


def main() -> None:
    img = Image.new("RGB", (W, H), PLANE)
    d = ImageDraw.Draw(img)

    wordmark = ImageFont.truetype(HELVETICA, 58, index=1)  # index 1 = Bold
    claim = ImageFont.truetype(GEORGIA_BOLD, 96)
    sub = ImageFont.truetype(HELVETICA, 34)
    mono = ImageFont.truetype(MENLO, 28)

    # the favicon's three ascending bars (api/http.py _FAVICON geometry,
    # scaled), bottom-aligned like the wordmark glyph
    bx, s = 80, 3.4
    base = 78 + 24 * s
    for cx, cy, cw, ch in ((4, 19, 6, 9), (13, 12, 6, 16), (22, 4, 6, 24)):
        d.rounded_rectangle(
            (bx + cx * s, base - (28 - cy) * s + 9 * 0, bx + (cx + cw) * s, base),
            radius=1.8 * s,
            fill=ACCENT,
        )

    d.text((bx + 32 * s + 26, base - 58), "SharpBench", font=wordmark, fill=INK)

    # the hero's claim, with its accent underline on the emphasised phrase
    cy = 236
    d.text((80, cy), "Assessed quality,", font=claim, fill=INK)
    underline_w = d.textlength("Assessed quality", font=claim)
    d.rounded_rectangle((80, cy + 118, 80 + underline_w, cy + 128), radius=5, fill=ACCENT)
    d.text((80, cy + 148), "not popularity.", font=claim, fill=INK)

    d.text(
        (80, 512),
        "Benchmarked ratings for the services agents consume",
        font=sub,
        fill=INK2,
    )
    d.text((80, 568), "sharpbench.com", font=mono, fill=ACCENT)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT, optimize=True)
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
