"""
Wall-art renderer: exports each network as SVG (vector, text outlined so it prints identically
anywhere), plus PNG and PDF. Default canvas is 18 x 24 in (3:4 -- fits standard poster frames).
"""
import math
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, Rectangle

from art_common import (BATCH_ORDER, COPY, THEMES, batch_color, first_name, organic_layout,
                        quad_curve, radial_tree_layout, tree_edge_curve)
from common import ROOT_ID

# text becomes vector outlines in SVG/PDF -> no font dependency on the printer's machine
matplotlib.rcParams["svg.fonttype"] = "path"
matplotlib.rcParams["pdf.fonttype"] = 42
import logging
from matplotlib import font_manager as _fm
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
_AVAIL = {f.name for f in _fm.fontManager.ttflist}
BODY_FONTS = [f for f in ("Inter", "Helvetica Neue", "Helvetica", "Arial") if f in _AVAIL] + ["DejaVu Sans"]
DISPLAY_FONTS = [f for f in ("Inter Display", "Inter") if f in _AVAIL] + BODY_FONTS[-1:]
matplotlib.rcParams["font.family"] = BODY_FONTS

SHOW_LABELS = True          # set False (or pass --no-labels) for a label-free poster
FIG_W, FIG_H = 18, 24          # inches
GRAPH_BOX = (0.035, 0.20, 0.93, 0.645)   # left, bottom, width, height (figure fractions)
FOOT = "Roll numbers resolved from the survey  ·  node size encodes {size}  ·  {extra}"


# ─────────────────────────────────────────────────────────────────────────────
# drawing primitives
# ─────────────────────────────────────────────────────────────────────────────
def _track(text, spaces=1):
    """Poor-man's letter-spacing for uppercase titles."""
    return (" " * spaces).join(text) if spaces else text


def _gradient_collection(curves, cols_a, cols_b, widths, alphas, z):
    segs, cols, lws = [], [], []
    for pts, ca, cb, w, a in zip(curves, cols_a, cols_b, widths, alphas):
        n = len(pts) - 1
        ca, cb = np.array(to_rgb(ca)), np.array(to_rgb(cb))
        t = np.linspace(0, 1, n)[:, None]
        rgb = ca * (1 - t) + cb * t
        alpha = np.clip(a * (0.62 + 0.38 * t[:, 0]), 0, 1)          # brighter toward the target: direction cue
        for i in range(n):
            segs.append(pts[i:i + 2])
            cols.append((*rgb[i], alpha[i]))
            lws.append(w)
    return LineCollection(segs, colors=cols, linewidths=lws, capstyle="round", zorder=z)


def _draw_nodes(ax, theme, xy, diam, colors, alpha=1.0, glow=True, z=3, core_edge=None):
    T = THEMES[theme]
    xy, diam = np.asarray(xy), np.asarray(diam, float)
    alpha = np.broadcast_to(alpha, diam.shape)
    if T["glow"] and glow:
        for mult, a in ((5.2, 0.035), (3.2, 0.07), (2.0, 0.13)):
            ax.scatter(xy[:, 0], xy[:, 1], s=(diam * mult) ** 2, c=colors, alpha=a * alpha,
                       linewidths=0, zorder=z)
    ax.scatter(xy[:, 0], xy[:, 1], s=diam ** 2, c=colors, alpha=alpha,
               edgecolors=core_edge or T["halo"], linewidths=1.3, zorder=z + 0.1)
    if T["glow"]:  # tiny specular highlight -> gem-like depth
        ax.scatter(xy[:, 0], xy[:, 1], s=(diam * 0.30) ** 2, c="white",
                   alpha=0.55 * alpha, linewidths=0, zorder=z + 0.2)


def _label(ax, theme, x, y, text, size=8, weight=500, ha="center", va="center", rot=0, color=None, z=6):
    if not SHOW_LABELS:
        return
    T = THEMES[theme]
    ax.text(x, y, text, fontsize=size, fontweight=weight, ha=ha, va=va, rotation=rot,
            rotation_mode="anchor", color=color or T["text"], zorder=z,
            path_effects=[pe.withStroke(linewidth=2.6, foreground=T["halo"], alpha=0.9)])


def _background(fig, theme):
    T = THEMES[theme]
    ax = fig.add_axes([0, 0, 1, 1], zorder=-10)
    ax.axis("off")
    h, w = 800, 600
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.sqrt(((xx - w / 2) / (w * 0.75)) ** 2 + ((yy - h * 0.46) / (h * 0.62)) ** 2)
    d = np.clip(d, 0, 1) ** 1.35
    c0, c1 = np.array(to_rgb(T["bg_center"])), np.array(to_rgb(T["bg_edge"]))
    img = c0 * (1 - d[..., None]) + c1 * d[..., None]
    img += np.random.default_rng(1).normal(0, 0.004, img.shape)   # dither: no banding in print
    ax.imshow(np.clip(img, 0, 1), extent=[0, 1, 0, 1], aspect="auto", interpolation="bilinear")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    # museum-style inner frame
    ax.add_patch(Rectangle((0.022, 0.016), 0.956, 0.968, fill=False, ec=T["accent"], lw=0.8, alpha=0.55))
    ax.add_patch(Rectangle((0.027, 0.0205), 0.946, 0.959, fill=False, ec=T["accent"], lw=0.3, alpha=0.35))
    return ax


def _frame_text(fig, theme, kind, stats, legend_batches, counts, size_note, extra_key):
    T = THEMES[theme]
    title, subtitle = COPY[kind]
    fig.text(0.062, 0.925, _track(title, 1), fontsize=34, fontweight=300, color=T["text"],
             family=DISPLAY_FONTS, ha="left", va="center")
    fig.text(0.062, 0.894, subtitle, fontsize=13.5, color=T["muted"], ha="left", va="center")
    fig.add_artist(plt.Line2D([0.062, 0.132], [0.872, 0.872], color=T["accent"], lw=1.6))

    # legend row
    x, y = 0.062, 0.168
    for b in legend_batches:
        c = batch_color(theme, b)
        label = "Origin" if b == "Origin" else b.replace("Batch ", "")
        if b == "Other / External":
            label = "External"
        fig.add_artist(Circle((x + 0.004, y), 0.0042, transform=fig.transFigure, color=c, lw=0))
        fig.text(x + 0.0125, y, label, fontsize=10, color=T["text"], va="center", ha="left")
        wlab = 0.0088 * len(label) + 0.004
        if b != "Origin":
            fig.text(x + 0.0125 + wlab, y, f"{counts.get(b, 0)}", fontsize=10, color=T["muted"], va="center", ha="left")
        x += 0.0125 + wlab + (0.0 if b == "Origin" else 0.0095 * len(str(counts.get(b, 0))) + 0.006) + 0.030
    # hairline + stats
    fig.add_artist(plt.Line2D([0.062, 0.938], [0.118, 0.118], color=T["faint"], lw=0.6))
    fig.text(0.062, 0.093, _track(stats.upper(), 0), fontsize=10.5, fontweight=500, color=T["text"],
             ha="left", va="center")
    fig.text(0.062, 0.067, FOOT.format(size=size_note, extra=extra_key), fontsize=8.5, color=T["muted"],
             ha="left", va="center")
    return


def _fit(ax, pts, pad=0.06):
    pts = np.asarray(pts)
    cx, cy = (pts.min(0) + pts.max(0)) / 2
    hx, hy = (pts.max(0) - pts.min(0)) / 2 * (1 + pad * 2) + 1e-6
    box_ratio = (GRAPH_BOX[2] * FIG_W) / (GRAPH_BOX[3] * FIG_H)
    if hx / hy < box_ratio:
        hx = hy * box_ratio
    else:
        hy = hx / box_ratio
    ax.set_xlim(cx - hx, cx + hx)
    ax.set_ylim(cy - hy, cy + hy)


def _new_poster(theme):
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=100)
    _background(fig, theme)
    ax = fig.add_axes(GRAPH_BOX)
    ax.axis("off")
    ax.set_aspect("equal")
    return fig, ax


def _save(fig, out_dir, stem, theme, formats):
    paths = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        p = out_dir / f"{stem}_{theme}.{fmt}"
        fig.savefig(p, dpi=200 if fmt == "png" else 100, facecolor=fig.get_facecolor(), format=fmt)
        paths.append(p)
    plt.close(fig)
    return paths


def _batch_counts(G, exclude=(ROOT_ID,), only_respondents=False):
    c = Counter()
    for n, d in G.nodes(data=True):
        if n in exclude or (only_respondents and not d.get("respondent")):
            continue
        c[d.get("batch", "Other / External")] += 1
    return c


def _ordered(counts, keep_origin=False):
    return [b for b in BATCH_ORDER if counts.get(b) and (b != "Origin" or keep_origin)]


# ─────────────────────────────────────────────────────────────────────────────
# 1. transmission tree
# ─────────────────────────────────────────────────────────────────────────────
def poster_transmission(G_ref, theme, out_dir, formats):
    T = THEMES[theme]
    pos, depth, theta = radial_tree_layout(G_ref)
    fig, ax = _new_poster(theme)
    out = dict(G_ref.out_degree())

    # generation rings
    maxd = max(depth.values())
    radii = sorted({round(math.hypot(*pos[n]), 3) for n in pos if depth[n] > 0})
    for r in radii:
        ax.add_patch(Circle((0, 0), r, fill=False, ec=T["ring"], lw=0.6, ls=(0, (1.5, 4)), alpha=0.8, zorder=0))
        ax.add_patch(Circle((0, 0), r + 0.012, fill=False, ec=T["ring"], lw=0.25, alpha=0.25, zorder=0))

    curves, ca, cb, w, al = [], [], [], [], []
    for u, v in G_ref.edges():
        c = tree_edge_curve(pos[u], pos[v], theta[u], theta[v], depth[u])
        curves.append(c)
        ca.append(batch_color(theme, G_ref.nodes[u].get("batch")))
        cb.append(batch_color(theme, G_ref.nodes[v].get("batch")))
        w.append(1.7 if depth[u] > 0 else 1.05)
        al.append(0.95 if depth[u] > 0 else 0.72)
    if T["glow"]:
        ax.add_collection(_gradient_collection(curves, ca, cb, [x * 4.2 for x in w], [a * 0.14 for a in al], 1))
    ax.add_collection(_gradient_collection(curves, ca, cb, w, al, 2))

    nodes = list(G_ref.nodes())
    xy = [pos[n] for n in nodes]
    diam = [52 if n == ROOT_ID else 12 + 7.5 * math.sqrt(out[n]) * (1 if out[n] else 0) for n in nodes]
    cols = [batch_color(theme, G_ref.nodes[n].get("batch")) for n in nodes]
    _draw_nodes(ax, theme, xy, diam, cols, z=3)
    if T["glow"]:  # a crown of light around ORIGIN
        for k, a in ((90, 0.05), (140, 0.03), (210, 0.02)):
            ax.scatter([0], [0], s=k ** 2 * 1.2, c=T["batch"]["Origin"], alpha=a, linewidths=0, zorder=2.5)

    # labels: radial, reading outward (leaves) / inward (parents)
    for n in nodes:
        a = theta[n]
        x, y = pos[n]
        if n == ROOT_ID:
            _label(ax, theme, 0, -0.13, _track("ORIGIN", 1), size=11, weight=600, color=T["batch"]["Origin"])
            continue
        txt = first_name(G_ref.nodes[n].get("name"), n)
        left = math.cos(a) < 0
        rot = math.degrees(a) + (180 if left else 0)
        leaf = out[n] == 0
        sgn = 1 if leaf else -1                      # outward for leaves, inward for parents
        off = (0.045 + diam[nodes.index(n)] / 72 / 3.8 * 0.5) * sgn
        lx, ly = x + off * math.cos(a), y + off * math.sin(a)
        ha = ("right" if left else "left") if sgn > 0 else ("left" if left else "right")
        _label(ax, theme, lx, ly, txt, size=8.2 if leaf else 9.5, weight=500 if leaf else 700, ha=ha, rot=rot,
               color=T["text"] if not leaf else T["muted"] if theme == "dark" else T["text"])
    _fit(ax, [(-1, -1)] + [(1, 1)] + list(pos.values()), pad=0.04)

    counts = _batch_counts(G_ref)
    counts["Origin"] = 1
    n_resp = sum(1 for _, d in G_ref.nodes(data=True) if d.get("respondent"))
    direct = out.get(ROOT_ID, 0)
    stats = (f"{n_resp} participants   ·   {direct} direct from origin   ·   "
             f"{G_ref.number_of_edges() - direct} peer-to-peer   ·   {maxd} generations")
    _frame_text(fig, theme, "transmission", stats, _ordered(counts, keep_origin=True), counts,
                "referrals made", "rings mark generations from the origin")
    return _save(fig, out_dir, "transmission_network", theme, formats)


# ─────────────────────────────────────────────────────────────────────────────
# 2 + 3. friendship & overlay (shared layout, so the overlay is literally an overlay)
# ─────────────────────────────────────────────────────────────────────────────
def friend_layout(G_friend, G_ref):
    U = nx.Graph(G_friend.to_undirected())
    U.add_nodes_from(n for n in G_ref if n != ROOT_ID)
    return organic_layout(U)


def poster_friendship(G_friend, pos, theme, out_dir, formats):
    T = THEMES[theme]
    fig, ax = _new_poster(theme)
    indeg = dict(G_friend.in_degree())

    curves, ca, cb, w, al = [], [], [], [], []
    for u, v in G_friend.edges():
        mutual = G_friend.has_edge(v, u)
        curves.append(quad_curve(pos[u], pos[v], 0.13))
        ca.append(batch_color(theme, G_friend.nodes[u].get("batch")))
        cb.append(batch_color(theme, G_friend.nodes[v].get("batch")))
        w.append(1.7 if mutual else 0.95)
        al.append(0.88 if mutual else 0.55)
    if T["glow"]:
        ax.add_collection(_gradient_collection(curves, ca, cb, [x * 3.8 for x in w], [a * 0.13 for a in al], 1))
    ax.add_collection(_gradient_collection(curves, ca, cb, w, al, 2))

    nodes = list(G_friend.nodes())
    resp = np.array([bool(G_friend.nodes[n].get("respondent")) for n in nodes])
    diam = np.array([6 + 4.6 * math.sqrt(indeg[n]) for n in nodes]) * np.where(resp, 1.0, 0.78)
    cols = [batch_color(theme, G_friend.nodes[n].get("batch")) for n in nodes]
    _draw_nodes(ax, theme, [pos[n] for n in nodes], diam, cols, alpha=np.where(resp, 1.0, 0.62), z=3)

    taken = []
    for n, d in sorted(G_friend.nodes(data=True), key=lambda t: -indeg[t[0]])[:16]:
        if indeg[n] < 4:
            break
        x, y = pos[n]
        if any(math.hypot(x - a, y - b) < 0.55 * _units_per_inch(ax) for a, b in taken):
            continue          # keep the poster legible: skip labels that would collide
        taken.append((x, y))
        _label(ax, theme, x, y + (6 + 4.6 * math.sqrt(indeg[n])) / 72 / 2 * _units_per_inch(ax) + 0.012,
               first_name(d.get("name"), n), size=9, weight=600, va="bottom")
    _fit(ax, list(pos.values()))

    counts = _batch_counts(G_friend, exclude=())
    mutual = sum(1 for u, v in G_friend.edges() if G_friend.has_edge(v, u)) // 2
    n_resp = int(resp.sum())
    stats = (f"{n_resp} respondents   ·   {len(nodes)} people mapped   ·   "
             f"{G_friend.number_of_edges()} friendships named   ·   {mutual} mutual")
    _frame_text(fig, theme, "friendship", stats, _ordered(counts), counts,
                "friends who named them", "arcs bow clockwise from the person naming a friend; bright arcs are mutual")
    return _save(fig, out_dir, "friend_network", theme, formats)


def poster_overlay(G_friend, G_ref, pos, theme, out_dir, formats):
    T = THEMES[theme]
    fig, ax = _new_poster(theme)
    ref_out = dict(G_ref.out_degree())
    tx = [(u, v) for u, v in G_ref.edges() if u != ROOT_ID and u in pos and v in pos]
    tx_pairs = {frozenset(e) for e in tx}

    base, hot = [], []
    for u, v in G_friend.edges():
        (hot if frozenset((u, v)) in tx_pairs else base).append((u, v))
    friend_pairs = {frozenset(e) for e in G_friend.edges()}
    weak = [(u, v) for u, v in tx if frozenset((u, v)) not in friend_pairs]

    # 1) the friendship fabric
    ax.add_collection(LineCollection([quad_curve(pos[u], pos[v], 0.13) for u, v in base],
                                     colors=[(*to_rgb(T["edge_base"]), 0.30 if T["glow"] else 0.40)],
                                     linewidths=0.8, zorder=1))
    # 2) friendships the form actually travelled along
    c_hot = [quad_curve(pos[u], pos[v], 0.13) for u, v in hot]
    if T["glow"]:
        ax.add_collection(LineCollection(c_hot, colors=[(*to_rgb(T["strong"]), 0.12)], linewidths=9, zorder=2))
        ax.add_collection(LineCollection(c_hot, colors=[(*to_rgb(T["strong"]), 0.25)], linewidths=4.2, zorder=2))
    ax.add_collection(LineCollection(c_hot, colors=[(*to_rgb(T["strong"]), 0.95)], linewidths=2.1,
                                     capstyle="round", zorder=2.2))
    # 3) leaps across weak ties
    c_weak = [quad_curve(pos[u], pos[v], 0.10, n=60) for u, v in weak]
    if T["glow"]:
        ax.add_collection(LineCollection(c_weak, colors=[(*to_rgb(T["weak"]), 0.14)], linewidths=7, zorder=2))
    ax.add_collection(LineCollection(c_weak, colors=[(*to_rgb(T["weak"]), 0.95)], linewidths=1.7,
                                     linestyles=[(0, (1.2, 2.6))], capstyle="round", zorder=2.2))

    nodes = [n for n in set(G_friend.nodes()) | set(G_ref.nodes()) if n != ROOT_ID and n in pos]
    diam = np.array([7 + 8.5 * math.sqrt(ref_out.get(n, 0)) for n in nodes])
    meta = lambda n: G_friend.nodes.get(n) or G_ref.nodes.get(n) or {}
    cols = [batch_color(theme, meta(n).get("batch")) for n in nodes]
    _draw_nodes(ax, theme, [pos[n] for n in nodes], diam, cols, z=3)

    for n, dm in zip(nodes, diam):
        if ref_out.get(n, 0) >= 2:
            x, y = pos[n]
            _label(ax, theme, x, y + dm / 72 / 2 * _units_per_inch(ax) + 0.012,
                   first_name(meta(n).get("name"), n), size=9.5, weight=700, va="bottom")
    _fit(ax, list(pos.values()))

    counts = _batch_counts(G_friend, exclude=(ROOT_ID,))
    for n in G_ref:
        if n != ROOT_ID and n not in G_friend:
            counts[G_ref.nodes[n].get("batch", "Other / External")] += 1
    n_tx = len(tx)
    n_hot = n_tx - len(weak)
    stats = (f"{n_tx} peer transmissions   ·   {n_hot} along friendships ({n_hot / max(n_tx, 1):.0%})   ·   "
             f"{len(weak)} across weak ties ({len(weak) / max(n_tx, 1):.0%})")
    _frame_text(fig, theme, "overlay", stats, _ordered(counts), counts,
                "referrals made", "red: transmitted along a friendship  ·  violet dotted: leapt across a weak tie  ·  origin omitted")
    return _save(fig, out_dir, "propagation_on_friendship", theme, formats)


def _units_per_inch(ax):
    x0, x1 = ax.get_xlim()
    return (x1 - x0) / (GRAPH_BOX[2] * FIG_W)


# ─────────────────────────────────────────────────────────────────────────────
def render_all(df, G_ref, G_friend, out_dir, themes=("dark", "light"), formats=("svg", "png", "pdf")):
    out_dir.mkdir(parents=True, exist_ok=True)
    pos_f = friend_layout(G_friend, G_ref)
    written = []
    for th in themes:
        written += poster_transmission(G_ref, th, out_dir, formats)
        written += poster_friendship(G_friend, pos_f, th, out_dir, formats)
        written += poster_overlay(G_friend, G_ref, pos_f, th, out_dir, formats)
    return written
