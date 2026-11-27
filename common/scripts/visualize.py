import argparse

import networkx as nx
from scipy.stats import pearsonr, spearmanr

import interactive
import poster
from common import OUTPUT_DIR, ROOT_ID, build_graphs

ap = argparse.ArgumentParser(description="Analyse + render the referral / friendship networks.")
ap.add_argument("--themes", default="dark,light", help="poster themes: dark, light or dark,light (default both)")
ap.add_argument("--formats", default="svg,png,pdf", help="poster formats (default svg,png,pdf)")
ap.add_argument("--no-labels", action="store_true", help="posters without any node labels")
ap.add_argument("--no-posters", action="store_true", help="skip the static posters")
ap.add_argument("--no-interactive", action="store_true", help="skip the pyvis HTML pages")
args = ap.parse_args()
poster.SHOW_LABELS = not args.no_labels

df, G_referral, G_friend = build_graphs()

# Save GraphMLs
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
nx.write_graphml(G_referral, OUTPUT_DIR / "referral_network.graphml")
nx.write_graphml(G_friend, OUTPUT_DIR / "friend_network.graphml")
print(f"[✓] GraphML networks saved to {OUTPUT_DIR}")

# Precompute degree dictionaries for safe .get() lookups
friend_in = dict(G_friend.in_degree())
ref_out = dict(G_referral.out_degree())

# =========================================================================
# 1. CORRELATION & SOCIAL DISTANCE HOP ANALYSIS
# =========================================================================
print("\n" + "=" * 60 + "\n     CORRELATION: VIRAL PROPAGATION VS FRIENDSHIP\n" + "=" * 60)
G_friend_undir = G_friend.to_undirected()
transmissions = [(u, v) for u, v in G_referral.edges() if u != ROOT_ID]
n_tx = len(transmissions)

direct_ties = sum(1 for u, v in transmissions if G_friend.has_edge(u, v) or G_friend.has_edge(v, u))
mutual = sum(1 for u, v in transmissions if G_friend.has_edge(u, v) and G_friend.has_edge(v, u))
distances = []
for u, v in transmissions:
    try:
        distances.append(nx.shortest_path_length(G_friend_undir, u, v))
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        distances.append(float("inf"))

print(f"Total Organic Transmissions: {n_tx}")
print(f"├─ Along Direct Friendship Ties: {direct_ties} ({direct_ties/n_tx*100:.1f}%) | Mutual: {mutual} ({mutual/n_tx*100:.1f}%)")
print(f"└─ Weak-Tie Transmissions:       {n_tx - direct_ties} ({(n_tx - direct_ties)/n_tx*100:.1f}%)")
print(f"Social Distances: Hop=1: {distances.count(1)} | Hop=2: {distances.count(2)} | Hop=3+: {sum(1 for d in distances if d >= 3 and d != float('inf'))} | Disconnected: {distances.count(float('inf'))}")

common_nodes = [n for n in df["ID"].unique() if n != ROOT_ID]
p_corr, _ = pearsonr([friend_in.get(n, 0) for n in common_nodes], [ref_out.get(n, 0) for n in common_nodes])
s_corr, _ = spearmanr([friend_in.get(n, 0) for n in common_nodes], [ref_out.get(n, 0) for n in common_nodes])
print(f"Centrality Correlation (Popularity vs Virality): Pearson r = {p_corr:.3f} | Spearman ρ = {s_corr:.3f}")

# =========================================================================
# 2. INTERACTIVE PAGES  (pyvis, restyled -- see interactive.py)
# =========================================================================
if not args.no_posters:
    themes = tuple(t.strip() for t in args.themes.split(",") if t.strip())
    formats = tuple(f.strip() for f in args.formats.split(",") if f.strip())
    written = poster.render_all(df, G_referral, G_friend, OUTPUT_DIR,
                                themes=themes, formats=formats)
    print(f"{len(written)} poster files saved to {OUTPUT_DIR}")

# =========================================================================
# 3. WALL-ART POSTERS  (SVG + PNG + PDF, 18 x 24 in -- see poster.py)
# =========================================================================
if not args.no_posters:
    written = poster.render_all(df, G_referral, G_friend, OUTPUT_DIR / "posters",
                                themes=tuple(args.themes.split(",")), formats=tuple(args.formats.split(",")))
    print(f"[✓] {len(written)} poster files saved to {OUTPUT_DIR / 'posters'}")
