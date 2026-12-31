"""Write reports/card.json, the portfolio card, from results.json.

The thumbnail draws the stored monthly growth of three portfolios, so the card carries no typed number.

    python tools/make_card.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

DESC = ("Screened {{results.data.n_pairs}} US bank pairs for cointegration in {{results.data.n_windows}} rolling windows and "
        "traded them out of sample with a rolling OLS hedge and a Kalman-filter hedge, net of costs. The screen beats "
        "chance and Benjamini-Hochberg keeps {{results.claims.c2_bh_cuts_half.value:.0%}} of its picks. The Kalman hedge is steadier "
        "in {{results.hedge_sd.share_kalman_lower:.0%}} of pair-windows, but as a trading rule it does not beat rolling OLS. "
        "{{results.n_pass}} of {{results.n_claims}} pre-registered claims hold.")

LINES = (("ols_all", "#9c9c9c", "all pairs"), ("ols_raw", "#257de0", "rolling OLS"), ("kalman_raw", "#f47230", "Kalman"))


def thumb(ctx: dict) -> str:
    t = ctx["results"]["thumb"]
    allv = [v for k, _, _ in LINES for v in t[k]]
    lo, hi = min(allv), max(allv)
    n = len(t["ols_raw"])
    x = lambda i: 20 + i / (n - 1) * 230  # noqa: E731
    y = lambda s: 145 - (s - lo) / (hi - lo) * 110  # noqa: E731
    parts = ['<svg viewBox="0 0 320 160" preserveAspectRatio="none">',
             '<text x="160" y="16" font-family="IBM Plex Mono,monospace" font-size="8.5" fill="rgba(20,30,20,.45)" '
             'text-anchor="middle">PAIRS PORTFOLIOS, GROWTH OF 1</text>',
             f'<line x1="20" y1="{y(1):.1f}" x2="250" y2="{y(1):.1f}" stroke="rgba(20,30,20,.3)" stroke-width="1"/>']
    ends = []
    for k, col, lab in LINES:
        v = t[k]
        d = " ".join(f"{'M' if i == 0 else 'L'}{x(i):.1f},{y(s):.1f}" for i, s in enumerate(v))
        parts.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2"/>')
        ends.append([y(v[-1]), lab])
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 11)
    for yy, lab in ends:
        parts.append(f'<text x="255" y="{yy + 3:.1f}" font-family="IBM Plex Mono,monospace" font-size="7.5" '
                     f'fill="rgba(20,30,20,.6)">{lab}</text>')
    parts.append("</svg>")
    return "".join(parts)


if __name__ == "__main__":
    ctx = load_context(ROOT)
    card = {"tag": "Independent project",
            "title": "Is a Smarter Hedge Ratio Worth It? Kalman Filter vs Rolling OLS Pairs Trading",
            "desc": render_text(DESC, ctx),
            "stack": ["Python", "statsmodels", "Kalman filter", "yfinance"],
            "page": "projects/pairs-trading-kalman-vs-ols-multiple-testing.html",
            "thumb": thumb(ctx)}
    out = ROOT / "reports" / "card.json"
    out.write_text(json.dumps(card, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out.relative_to(ROOT))
