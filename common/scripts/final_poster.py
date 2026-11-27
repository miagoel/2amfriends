"""
Final printed figure: the existing posters (same layouts, same drawing code as poster.py / the pyvis
pages), re-rendered for print with only two things changed:

  1. Colours: a pure black background and colour-blind-safe (Okabe-Ito) colours for the batches and the
     overlay edges; the three big batches also differ in lightness so a greyscale print keeps them apart.
  2. Text sizes: every piece of text is at least 8 pt when the 18 x 24 in poster is printed on A4
     (the brief's arm's-length test); the script checks this and stops if any text is smaller.

It also adds the team name and project number small in the bottom-right corner.

This script does not modify poster.py, art_common.py or any other file: it imports them and swaps in
its own theme, text frame and save step at run time.

Run from the repo root:
    python common/scripts/final_poster.py             # ~2 min, writes figure/final/
    python common/scripts/final_poster.py --check     # also writes greyscale / colour-blind previews
    python common/scripts/final_poster.py --no-labels # posters without student names

Outputs in figure/final/ (PDF + SVG, vector, fonts embedded):
    ID5080_EtTuAmicus_fig.pdf  -- the friendship network (the submitted figure)
    fig_option_a.pdf           -- friendship network (same as above)
    fig_option_b.pdf           -- propagation on friendship
    fig_option_c.pdf           -- transmission (referral) tree
"""
import argparse
import shutil
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

import art_common
import poster
from common import OUTPUT_DIR, build_graphs

ap = argparse.ArgumentParser()
ap.add_argument("--team", default="Et tu, Amicus?")
ap.add_argument("--project", default="3")
ap.add_argument("--no-labels", action="store_true", help="hide student names on the posters")
ap.add_argument("--check", action="store_true", help="write greyscale and colour-blind previews")
args = ap.parse_args()

THEME = "black"
OUT = OUTPUT_DIR / "final"
STEM = "ID5080_EtTuAmicus_fig"
NAMES = {"friend_network": "fig_option_a", "propagation_on_friendship": "fig_option_b",
         "transmission_network": "fig_option_c"}
A4_SCALE = min(8.27 / poster.FIG_W, 11.69 / poster.FIG_H)     # 18 x 24 in -> A4
MIN_PT = 8 / A4_SCALE                                            # = 17.4 pt on the poster

# ── 1. colours: black background, Okabe-Ito hues (safe for red-green colour blindness) ─────────
art_common.THEMES[THEME] = {
    "glow": True,
    "bg_center": "#000000", "bg_edge": "#000000",
    "text": "#FFFFFF", "muted": "#C8C8C8", "faint": "#5A5A5A",
    "accent": "#E69F00", "ring": "#6E6E6E",
    "edge_base": "#A0A0A0",
    "strong": "#FFFFFF",    # overlay: form passed along a friendship (solid)
    "weak": "#009E73",      # overlay: form leapt across a weak tie (dotted)
    "halo": "#000000",
    "batch": {
        "Origin": "#FFFFFF", "Batch 2018": "#BDBDBD", "Batch 2021": "#8C8C8C",
        # the three big batches are also far apart in lightness (2024 light, 2025 mid, 2023 dark),
        # so they stay apart in a greyscale print as well
        "Batch 2022": "#D55E00", "Batch 2023": "#0072B2", "Batch 2024": "#F0E442",
        "Batch 2025": "#CC79A7", "Batch 2026": "#E69F00", "Other / External": "#7A7A7A",
    },
}
EXTRA = {  # footnotes that name colours must match the new colours
    "overlay": "solid white: passed along a friendship  ·  green dotted: leapt across a weak tie  ·  origin omitted",
}

# ── 2. text sizes (pt on the 18 x 24 in poster; /2.2 roughly gives the size on A4) ────────────
TITLE, SUBTITLE, LEGEND, STATS, FOOT, TAG, LABEL_MIN = 76, 32, 24, 23, 19, 19, 19
poster.SHOW_LABELS = not args.no_labels
# larger labels need a little more clearance above the legend: the drawing area starts slightly higher
poster.GRAPH_BOX = (0.035, 0.228, 0.93, 0.612)

_orig_label = poster._label


def _label(ax, theme, x, y, text, size=8, **kw):
    """Same labels as before, scaled up to stay readable when printed small."""
    return _orig_label(ax, theme, x, y, text, size=max(LABEL_MIN, size * 2.1), **kw)


def _place(fig, x, y, text, width, **kw):
    """Draw text at (x, y); wrap it onto more lines if it would run past `width` (figure fraction)."""
    t = fig.text(x, y, text, **kw)
    r = fig.canvas.get_renderer()
    chars = len(text)
    while t.get_window_extent(r).width / fig.bbox.width > width and chars > 20:
        chars = int(chars * 0.92)
        t.set_text(textwrap.fill(text, chars))
    return t


def _frame_text(fig, theme, kind, stats, legend_batches, counts, size_note, extra_key):
    """poster._frame_text with print-size type, a measured legend and the team / project corner."""
    T = art_common.THEMES[theme]
    title, subtitle = art_common.COPY[kind]
    L, R = 0.062, 0.938
    t = fig.text(L, 0.932, poster._track(title, 1), fontsize=TITLE, fontweight=300, color=T["text"],
                 family=poster.DISPLAY_FONTS, ha="left", va="center")
    r = fig.canvas.get_renderer()
    while t.get_window_extent(r).width / fig.bbox.width > R - L:      # long titles shrink to fit
        t.set_fontsize(t.get_fontsize() - 2)
    fig.text(L, 0.886, subtitle, fontsize=SUBTITLE, color=T["muted"], ha="left", va="center")
    fig.add_artist(plt.Line2D([L, L + 0.07], [0.864, 0.864], color=T["accent"], lw=2.4))

    # legend: measured widths, wraps to a second row if needed
    x, y, dot = L, 0.178, 0.0075
    for b in legend_batches:
        label = "Origin" if b == "Origin" else ("External" if b == "Other / External" else b.replace("Batch ", ""))
        if b != "Origin":
            label += f"  ({counts.get(b, 0)})"
        probe = fig.text(0, 0, label, fontsize=LEGEND)
        w = probe.get_window_extent(r).width / fig.bbox.width
        probe.remove()
        if x + 2.9 * dot + w > R:
            x, y = L, y - 0.028
        fig.add_artist(Circle((x + dot, y), dot, transform=fig.transFigure, color=poster.batch_color(theme, b), lw=0))
        fig.text(x + 2.9 * dot, y, label, fontsize=LEGEND, color=T["text"], va="center", ha="left")
        x += 2.9 * dot + w + 0.03

    fig.add_artist(plt.Line2D([L, R], [0.133, 0.133], color=T["faint"], lw=0.9))
    _place(fig, L, 0.117, stats.upper(), R - L, fontsize=STATS, fontweight=500, color=T["text"],
           ha="left", va="top", linespacing=1.3)
    foot = poster.FOOT.format(size=size_note, extra=EXTRA.get(kind, extra_key))
    _place(fig, L, 0.083, foot, R - L, fontsize=FOOT, color=T["muted"], ha="left", va="top", linespacing=1.35)
    fig.text(0.958, 0.032, f"{args.team}  ·  ID5080 Project {args.project}", fontsize=TAG,
             color=T["muted"], ha="right", va="center")


saved = []


def _save(fig, out_dir, stem, theme, formats):
    """Check type sizes, then save as fig_option_*.pdf/.svg on a black page."""
    sizes = [t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip()]
    assert min(sizes) >= MIN_PT - 0.01, f"{stem}: text of {min(sizes):.1f} pt is under 8 pt on A4"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = NAMES[stem]
    paths = []
    for fmt in formats:
        p = out_dir / f"{name}.{fmt}"
        fig.savefig(p, dpi=200 if fmt == "png" else 100, facecolor="#000000", format=fmt)
        paths.append(p)
    print(f"[ok] {name}  ({stem}) | smallest text {min(sizes):.0f} pt = {min(sizes) * A4_SCALE:.1f} pt on A4")
    plt.close(fig)
    saved.extend(paths)
    return paths


poster._label, poster._frame_text, poster._save = _label, _frame_text, _save

# ── render the three posters with the existing layouts ─────────────────────────────────────────
df, G_ref, G_friend = build_graphs()
formats = ("pdf", "svg") + (("png",) if args.check else ())
poster.render_all(df, G_ref, G_friend, OUT, themes=(THEME,), formats=formats)
for ext in ("pdf", "svg"):
    shutil.copyfile(OUT / f"fig_option_a.{ext}", OUT / f"{STEM}.{ext}")
print(f"[ok] {OUT / (STEM + '.pdf')}  (= fig_option_a, the friendship network)")

# ── optional: what a colour-blind reader and a greyscale print would see ───────────────────────
if args.check:
    from PIL import Image
    for name in NAMES.values():
        png = OUT / f"{name}.png"
        im = Image.open(png).convert("RGB")
        im.thumbnail((900, 1200))
        rgb = np.asarray(im, float) / 255
        lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        sims = [  # Machado et al. (2009), severity 1.0: deuteranopia, protanopia
            [[0.367, 0.861, -0.228], [0.280, 0.673, 0.047], [-0.012, 0.043, 0.969]],
            [[0.152, 1.053, -0.205], [0.115, 0.786, 0.099], [-0.004, -0.048, 1.052]],
        ]
        panels = [rgb, np.repeat((lin @ [0.2126, 0.7152, 0.0722])[..., None], 3, axis=2) ** (1 / 2.2)]
        panels += [np.clip(lin @ np.array(M).T, 0, 1) ** (1 / 2.2) for M in sims]
        out = np.concatenate([np.clip(p, 0, 1) for p in panels], axis=1)
        Image.fromarray((out * 255).astype(np.uint8)).save(OUT / f"{name}_checks.png")
        png.unlink()
        print(f"[ok] {OUT / (name + '_checks.png')}  (original | greyscale | deuteranopia | protanopia)")
