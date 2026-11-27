"""
Shared design system for the poster (SVG/PNG/PDF) and the interactive (pyvis) renders.

Both renderers use the SAME layouts and the SAME palette, so the interactive page and the
printable poster look like one piece of work.
"""
import math
import re

import networkx as nx
import numpy as np

from common import ROOT_ID

# ─────────────────────────────────────────────────────────────────────────────
# Editorial copy -- change these and every output updates
# ─────────────────────────────────────────────────────────────────────────────
COPY = {
    "transmission": ("TRANSMISSION", "How the form travelled, referral by referral"),
    "friendship": ("FRIENDSHIP", "Who calls whom a close friend"),
    "overlay": ("PROPAGATION ON FRIENDSHIP", "Did the form travel along friendships, or leap across them?"),
}

# ─────────────────────────────────────────────────────────────────────────────
# Palettes
# ─────────────────────────────────────────────────────────────────────────────
BATCH_ORDER = [
    "Origin", "Batch 2018", "Batch 2021", "Batch 2022", "Batch 2023",
    "Batch 2024", "Batch 2025", "Batch 2026", "Other / External",
]

THEMES = {
    # luminous colours on deep midnight
    "dark": {
        "glow": True,
        "bg_center": "#111A33", "bg_edge": "#04060C",
        "text": "#EEF1F8", "muted": "#8D97AE", "faint": "#3A4560",
        "accent": "#F2C879", "ring": "#5C6C94",
        "edge_base": "#9FB2DA", "weak": "#C792FF", "strong": "#FF5D73",
        "halo": "#05070D",
        "batch": {
            "Origin": "#FFF1C7", "Batch 2018": "#D9A66C", "Batch 2021": "#A9B4C4",
            "Batch 2022": "#FF5D73", "Batch 2023": "#4CC9F0", "Batch 2024": "#7CF2A2",
            "Batch 2025": "#B58CFF", "Batch 2026": "#FFB84D", "Other / External": "#6B7A90",
        },
    },
    # warm gallery paper with deep ink colours -- for print
    "light": {
        "glow": False,
        "bg_center": "#FBF8F1", "bg_edge": "#E9E1D0",
        "text": "#1A1E2B", "muted": "#6A6E7B", "faint": "#C9C1AE",
        "accent": "#9A6B1F", "ring": "#B9AE96",
        "edge_base": "#55627F", "weak": "#7A3FC4", "strong": "#D7263D",
        "halo": "#FBF8F1",
        "batch": {
            "Origin": "#14161D", "Batch 2018": "#8C5A2B", "Batch 2021": "#6B7785",
            "Batch 2022": "#D7263D", "Batch 2023": "#1C6FB0", "Batch 2024": "#1E9A55",
            "Batch 2025": "#6A3FB5", "Batch 2026": "#E37B00", "Other / External": "#8A95A5",
        },
    },
}


def batch_color(theme, batch):
    return THEMES[theme]["batch"].get(batch, THEMES[theme]["batch"]["Other / External"])


_ROLL = re.compile(r"[A-Za-z]{2}\d{2}[A-Za-z0-9]{3,4}")


def first_name(name, fallback=""):
    """Short display label: first name, roll numbers upper-cased, 'Secondary Bridge X' -> 'X'."""
    s = str(name or "").strip()
    if not s or s.lower() == "nan":
        return fallback
    toks = s.split()
    if _ROLL.fullmatch(toks[0]):
        return toks[0].upper()
    if "bridge" in s.lower() and len(toks) > 1:
        return toks[-1]
    return toks[0].title()


# ─────────────────────────────────────────────────────────────────────────────
# Layouts (all return {node: (x, y)} in roughly [-1, 1] space, y pointing UP)
# ─────────────────────────────────────────────────────────────────────────────
def _polar(r, a):
    return (r * math.cos(a), r * math.sin(a))


def radial_tree_layout(G, root=ROOT_ID, ring=(0.0, 1.0, 1.62, 2.12, 2.5, 2.8)):
    """
    Sunburst-style radial tree. Each subtree owns an angular wedge proportional to its leaf
    count; siblings are ordered by batch so colours form coherent sectors.
    Returns (pos, depth, theta).
    """
    batch_rank = {b: i for i, b in enumerate(BATCH_ORDER)}
    kids = {n: list(G.successors(n)) for n in G}
    leaves = {}

    def count(n):
        leaves[n] = 1 if not kids[n] else sum(count(c) for c in kids[n])
        return leaves[n]

    count(root)
    pos, depth, theta = {}, {}, {}

    def place(n, a0, a1, d):
        a = (a0 + a1) / 2
        r = ring[min(d, len(ring) - 1)] + (0.28 * (d - len(ring) + 1) if d >= len(ring) else 0)
        pos[n], depth[n], theta[n] = _polar(r, a), d, a
        if not kids[n]:
            return
        order = sorted(kids[n], key=lambda c: (batch_rank.get(G.nodes[c].get("batch"), 99), -leaves[c], str(c)))
        total, cur = sum(leaves[c] for c in order), a0
        for c in order:
            span = (a1 - a0) * leaves[c] / total
            place(c, cur, cur + span, d + 1)
            cur += span

    place(root, math.pi / 2, math.pi / 2 + 2 * math.pi, 0)
    return pos, depth, theta


def organic_layout(U, seed=7):
    """
    Force-directed layout that behaves with many components: the giant component uses
    Kamada-Kawai (it fans leaves out around hubs instead of clumping them); small satellite
    components are laid out on their own and tucked around the giant's actual outline.
    """
    comps = sorted(nx.connected_components(U), key=len, reverse=True)
    giant = U.subgraph(comps[0])
    p = nx.kamada_kawai_layout(giant) if len(giant) > 2 else {n: (0.0, 0.0) for n in giant}
    P = np.array(list(p.values()), float)
    P -= (P.max(0) + P.min(0)) / 2
    P /= max(np.abs(P).max(), 1e-9)
    pos = {n: tuple(xy) for n, xy in zip(p, P)}

    golden = math.pi * (3 - math.sqrt(5))
    placed = []  # (center, radius) of satellites already positioned
    for i, comp in enumerate(comps[1:]):
        sub = U.subgraph(comp)
        if len(sub) == 1:
            q, size = {next(iter(comp)): np.zeros(2)}, 0.03
        else:
            q = nx.spring_layout(sub, k=0.9 / math.sqrt(len(sub)), iterations=100, seed=seed)
            Q = np.array(list(q.values()))
            Q -= Q.mean(0)
            size = 0.06 + 0.04 * math.sqrt(len(sub))
            Q = Q / max(np.abs(Q).max(), 1e-9) * size
            q = {n: xy for n, xy in zip(q, Q)}
        ang = golden * i + 0.9
        d = np.array(_polar(1, ang))
        r = (P @ d).max() + size + 0.10          # hug the giant's outline in this direction
        for _ in range(40):                       # nudge outward until clear of earlier satellites
            c = d * r
            if all(np.hypot(*(c - c2)) > size + s2 + 0.07 for c2, s2 in placed):
                break
            r += 0.05
        placed.append((d * r, size))
        for n, xy in q.items():
            pos[n] = tuple(d * r + xy)
    return pos


# ─────────────────────────────────────────────────────────────────────────────
# Geometry
# ─────────────────────────────────────────────────────────────────────────────
def quad_curve(p0, p1, roundness=0.13, n=26):
    """
    Quadratic curve using vis-network's own 'curvedCW' control point, so the poster, the
    interactive page and the exported SVG all share identical edge shapes (y-up coordinates).
    """
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    o, r = p1[0] - p0[0], p1[1] - p0[1]
    dist, k = math.hypot(o, r), 0.5 * roundness + 0.5
    g = math.atan2(r, o) + k * math.pi
    ctrl = np.array([p0[0] + k * dist * math.sin(g), p0[1] - k * dist * math.cos(g)])
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * ctrl + t ** 2 * p1


def cubic_curve(p0, c0, c1, p1, n=30):
    p0, c0, c1, p1 = (np.asarray(v, float) for v in (p0, c0, c1, p1))
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * c0 + 3 * (1 - t) * t ** 2 * c1 + t ** 3 * p1


def tree_edge_curve(pu, pv, tu, tv, du):
    """Dendrogram-style edge: leaves its parent radially, bends toward the child's angle."""
    ru, rv = math.hypot(*pu), math.hypot(*pv)
    if du == 0:  # root spokes get a gentle swirl
        c0 = _polar(ru + (rv - ru) * 0.45, tv - 0.20)
        c1 = _polar(ru + (rv - ru) * 0.80, tv - 0.07)
        return cubic_curve(pu, c0, c1, pv)
    mid = ru + (rv - ru) * 0.55
    return cubic_curve(pu, _polar(ru + (rv - ru) * 0.3, tu), _polar(mid, tv), pv)
