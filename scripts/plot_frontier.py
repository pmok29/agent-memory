"""Accuracy vs tokens per query for the main run -> docs/frontier.svg (no plotting dependency).

  python scripts/plot_frontier.py [results/main-v2/metrics.json] [docs/frontier.svg]

Dots are systems, whiskers are 95% bootstrap CIs, x is log scale (three near-identical x values are nudged apart). This system and its ablation share one color,
the baselines another; every dot is labelled, so color never carries identity alone.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

SHOW = {  # system key -> (label, group, label side, x nudge in px)
    "fc": ("Full context (60 q)", "base", "left", 0),
    "ours_turns_only": ("Ours, raw turns only", "ours", "right", 0),
    "rag": ("Top-k RAG", "base", "right", -9),  # RAG, OURS and turns-only sit within 2% of each other on x;
    "mem0": ("Mem0", "base", "left", 0),         # a few px of nudge keeps their whiskers apart
    "ours": ("Ours", "ours", "right", 9),
}
W, H = 720, 420
L, R, T, B = 64, 24, 48, 56  # plot margins
X_MIN, X_MAX = 2_000, 400_000
Y_MIN, Y_MAX = 70, 100

STYLE = """
  .surface { fill: #ffffff; } .grid { stroke: #e6e6e6; } .axis { stroke: #b3b3b3; }
  .t1 { fill: #191919; } .t2 { fill: #666666; }
  .ours { fill: #257de0; stroke: #257de0; } .base { fill: #f47230; stroke: #f47230; }
  .ring { stroke: #ffffff; }
  @media (prefers-color-scheme: dark) {
    .surface { fill: #191919; } .grid { stroke: #2e2e2e; } .axis { stroke: #555555; }
    .t1 { fill: #efefef; } .t2 { fill: #9c9c9c; }
    .ours { fill: #338ced; stroke: #338ced; } .base { fill: #e76624; stroke: #e76624; }
    .ring { stroke: #191919; }
  }
  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }
"""


def x(tokens: float) -> float:
    span = math.log10(X_MAX) - math.log10(X_MIN)
    return L + (math.log10(tokens) - math.log10(X_MIN)) / span * (W - L - R)


def y(pct: float) -> float:
    return T + (Y_MAX - pct) / (Y_MAX - Y_MIN) * (H - T - B)


def svg(metrics: dict) -> str:
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
           f'role="img" aria-labelledby="title desc">',
           '<title id="title">Accuracy vs tokens per query, LongMemEval-S main run</title>',
           '<desc id="desc">' + "; ".join(
               f"{SHOW[k][0]}: {metrics[k]['accuracy'] * 100:.1f}% at {metrics[k]['tokens_per_query']:,.0f} tokens"
               for k in SHOW) + '</desc>',
           f"<style>{STYLE}</style>", f'<rect class="surface" width="{W}" height="{H}" rx="8"/>',
           f'<text class="t1" x="{L}" y="26" font-size="15" font-weight="600">Accuracy vs tokens per query</text>',
           f'<text class="t2" x="{L}" y="42" font-size="12">150 LongMemEval-S questions, Claude Haiku 5.5 reader, '
           f'whiskers = 95% CI</text>']
    for pct in range(Y_MIN, Y_MAX + 1, 5):
        out.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y(pct):.1f}" y2="{y(pct):.1f}" stroke-width="1"/>')
        out.append(f'<text class="t2" x="{L - 8}" y="{y(pct) + 4:.1f}" font-size="11" text-anchor="end">{pct}%</text>')
    for tok, lab in [(3_000, "3K"), (10_000, "10K"), (30_000, "30K"), (100_000, "100K"), (300_000, "300K")]:
        out.append(f'<line class="axis" x1="{x(tok):.1f}" x2="{x(tok):.1f}" y1="{H - B}" y2="{H - B + 4}"/>')
        out.append(f'<text class="t2" x="{x(tok):.1f}" y="{H - B + 18}" font-size="11" text-anchor="middle">{lab}</text>')
    out.append(f'<line class="axis" x1="{L}" x2="{W - R}" y1="{H - B}" y2="{H - B}" stroke-width="1"/>')
    out.append(f'<text class="t2" x="{(L + W - R) / 2:.0f}" y="{H - 14}" font-size="12" text-anchor="middle">'
               f'Tokens per query (log scale)</text>')
    for k, (label, group, side, nudge) in SHOW.items():
        m = metrics[k]
        cx, cy = x(m["tokens_per_query"]) + nudge, y(m["accuracy"] * 100)
        lo, hi = (v * 100 for v in m["accuracy_ci95"])
        out.append(f'<line class="{group}" x1="{cx:.1f}" x2="{cx:.1f}" y1="{y(hi):.1f}" y2="{y(lo):.1f}" '
                   f'stroke-width="2" stroke-linecap="round" opacity="0.45"/>')
        out.append(f'<circle class="{group} ring" cx="{cx:.1f}" cy="{cy:.1f}" r="6" stroke-width="2" '
                   f'style="fill: inherit"/>')
        out.append(f'<circle class="{group}" cx="{cx:.1f}" cy="{cy:.1f}" r="5" stroke="none"/>')
        # right labels start past the widest nudge, so they never cross a neighbour's whisker
        tx, anchor = (cx - nudge + 9 + 12, "start") if side == "right" else (cx - 12, "end")
        out.append(f'<text class="t1" x="{tx:.1f}" y="{cy + 4:.1f}" font-size="12" text-anchor="{anchor}">'
                   f'{label} <tspan class="t2">{m["accuracy"] * 100:.1f}%</tspan></text>')
    lx, ly = W - R - 230, H - B - 44  # legend, bottom right (empty region of the plot)
    for i, (group, text) in enumerate([("ours", "This system (and its ablation)"), ("base", "Baselines")]):
        out.append(f'<circle class="{group}" cx="{lx + 6}" cy="{ly + i * 18}" r="5"/>')
        out.append(f'<text class="t2" x="{lx + 18}" y="{ly + i * 18 + 4}" font-size="12">{text}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "results/main-v2/metrics.json")
    dst = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/frontier.svg")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(svg(json.loads(src.read_text())["systems"]))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
