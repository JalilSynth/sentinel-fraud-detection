"""Render a laundering subgraph as a standalone HTML page (inline SVG, no JavaScript).

The page opens in any browser, can be attached to a case file and embeds cleanly in a README
screenshot. Edges are coloured by model score (or label), transfers that belong to a detected
motif are drawn thick, and hovering any node or edge shows its details.
"""

from __future__ import annotations

import html
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

W, H, PAD = 1100, 720, 40
_PATTERN_COLORS = {
    "CYCLE": "#d1495b",
    "FAN-OUT": "#edae49",
    "FAN-IN": "#edae49",
    "SCATTER-GATHER": "#8f2d56",
    "GATHER-SCATTER": "#00798c",
}


def _score_color(s: float) -> str:
    s = float(np.clip(s, 0, 1))
    r, g, b = (int(120 + 135 * s), int(130 - 90 * s), int(140 - 90 * s))
    return f"#{r:02x}{g:02x}{b:02x}"


def render_subgraph(
    sub: pd.DataFrame,
    center: str,
    findings: list[dict] | None = None,
    scores: pd.Series | None = None,
    title: str | None = None,
    max_nodes: int = 80,
) -> str:
    findings = findings or []
    motif_edges: dict[int, str] = {}
    for f in findings:
        for eid in f["edge_ids"]:
            motif_edges.setdefault(int(eid), f["pattern"])

    sub = sub.copy()
    sub["src"], sub["dst"] = sub["src"].astype(str), sub["dst"].astype(str)
    if scores is None:
        scores = sub["is_laundering"].astype(float) if "is_laundering" in sub else None
    sub["score_"] = scores.reindex(sub.index).fillna(0).to_numpy() if scores is not None else 0.0
    nodes = pd.unique(pd.concat([sub["src"], sub["dst"]]))
    if len(nodes) > max_nodes:
        keep = set(a for f in findings for a in f["accounts"]) | {center}
        ranked = sub.assign(
            motif_=sub["edge_id"].isin(motif_edges),
            center_=(sub["src"] == center) | (sub["dst"] == center),
        ).sort_values(["motif_", "center_", "score_"], ascending=False)
        for r in ranked.itertuples():
            if len(keep) >= max_nodes:
                break
            keep |= {r.src, r.dst}
        sub = sub[sub["src"].isin(keep) & sub["dst"].isin(keep)]

    g = nx.DiGraph()
    g.add_edges_from(zip(sub["src"], sub["dst"], strict=True))
    g.add_node(center)
    if len(g) <= 150:
        pos = nx.kamada_kawai_layout(g.to_undirected())
    else:
        pos = nx.spring_layout(g, seed=7, k=1.6 / np.sqrt(max(len(g), 1)), iterations=200)
    xs, ys = np.array([p[0] for p in pos.values()]), np.array([p[1] for p in pos.values()])
    span_x, span_y = max(np.ptp(xs), 1e-9), max(np.ptp(ys), 1e-9)

    def xy(n):
        x, y = pos[n]
        return (
            PAD + (x - xs.min()) / span_x * (W - 2 * PAD - 110),  # room for labels
            PAD + 40 + (y - ys.min()) / span_y * (H - 2 * PAD - 60),
        )

    parts: list[str] = []
    for r in sub.sort_values("score_").itertuples():
        if r.src == r.dst:
            continue
        (x1, y1), (x2, y2) = xy(r.src), xy(r.dst)
        pat = motif_edges.get(int(r.edge_id))
        color = _PATTERN_COLORS.get(pat, "#444") if pat else _score_color(r.score_)
        width = 3.2 if pat else 0.6 + 2.0 * float(r.score_)
        when = pd.to_datetime(r.ts, unit="s").strftime("%Y-%m-%d %H:%M")
        tip = (
            f"#{r.edge_id} {r.src} → {r.dst}\n${r.amount_usd:,.0f} via {r.payment_format}"
            f"\n{when}\nscore {r.score_:.3f}" + (f"\n{pat}" if pat else "")
        )
        parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
            f'stroke-width="{width:.1f}" stroke-opacity="0.85" marker-end="url(#arrow)">'
            f"<title>{html.escape(tip)}</title></line>"
        )
    deg = dict(g.degree())
    motif_nodes = {a for f in findings for a in f["accounts"]}
    for n in g.nodes:
        x, y = xy(n)
        rad = 4 + min(10, np.sqrt(deg.get(n, 1)) * 1.5)
        fill = "#1d3557" if n == center else ("#e63946" if n in motif_nodes else "#a8b3bf")
        label = (
            f'<text x="{x + rad + 2:.1f}" y="{y + 4:.1f}" font-size="11">{html.escape(n)}</text>'
            if n == center or n in motif_nodes
            else ""
        )
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rad:.1f}" fill="{fill}" stroke="#fff">'
            f"<title>{html.escape(n)} (degree {deg.get(n, 0)})</title></circle>{label}"
        )

    legend = "".join(
        f'<li><span style="background:{c}"></span>{html.escape(p)}</li>'
        for p, c in _PATTERN_COLORS.items()
        if p in {f["pattern"] for f in findings}
    )
    rows = "".join(
        f"<tr><td>{html.escape(f['pattern'])}</td><td>{html.escape(f['detail'])}</td>"
        f"<td>{len(f['edge_ids'])}</td><td>${f['total_usd']:,.0f}</td></tr>"
        for f in findings
    )
    title = title or f"Money flows around {center}"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;margin:24px;color:#1b1f24}}
h1{{font-size:20px;margin:0 0 4px}} p{{margin:0 0 12px;color:#57606a}}
svg{{border:1px solid #d0d7de;border-radius:8px;background:#fbfbfc}}
ul{{list-style:none;padding:0;display:flex;gap:16px;font-size:13px}}
li span{{display:inline-block;width:14px;height:4px;margin-right:6px;vertical-align:middle}}
table{{border-collapse:collapse;font-size:13px;margin-top:12px}}
td,th{{border-bottom:1px solid #d0d7de;padding:6px 10px;text-align:left}}
</style></head><body>
<h1>{html.escape(title)}</h1>
<p>{len(g)} accounts, {len(sub)} transfers. Thick edges belong to a detected motif; other edges
are shaded by model score. Hover for details.</p>
<ul>{legend}</ul>
<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{html.escape(title)}">
<defs><marker id="arrow" viewBox="0 0 10 10" refX="22" refY="5" markerWidth="8"
markerHeight="8" markerUnits="userSpaceOnUse" orient="auto">
<path d="M0,0L10,5L0,10z" fill="#666"/></marker></defs>
{"".join(parts)}
</svg>
<table><tr><th>Motif</th><th>Detail</th><th>Transfers</th><th>Total</th></tr>{rows}</table>
</body></html>
"""


def write_subgraph_html(path: str | Path, *args, **kwargs) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_subgraph(*args, **kwargs), encoding="utf-8")
    return path
