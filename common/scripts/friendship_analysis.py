import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from common import OUTPUT_DIR, build_graphs
from tqdm import tqdm

# 1. Build and Prepare Graphs
_, _, G_dir = build_graphs()
G_undir = G_dir.to_undirected()
N, E = G_undir.number_of_nodes(), G_undir.number_of_edges()

print("=" * 60)
print(f"1. NETWORK TOPOLOGY & SMALL-WORLD ANALYSIS\nTotal Nodes: {N} | Total Ties: {E} | <k>: {2*E/N:.2f}")

# Reciprocity among respondents
resp_nodes = [n for n, d in G_dir.nodes(data=True) if d.get("respondent")]
G_resp = G_dir.subgraph(resp_nodes).copy()
obs_recip = nx.reciprocity(G_resp)

# Null swap test
rng = np.random.default_rng(42)
n_sims, m = 500, G_resp.number_of_edges()
null_vals = [
    nx.reciprocity(nx.directed_edge_swap(G_resp.copy(), nswap=50 * m, max_tries=5000 * m, seed=int(rng.integers(1e9))))
    for _ in tqdm(range(n_sims))
]
null_vals = np.array(null_vals)
z = (obs_recip - null_vals.mean()) / null_vals.std()
print(f"Observed Reciprocity: {obs_recip:.4f} | Null: {null_vals.mean():.4f} ± {null_vals.std():.4f} | z: {z:.2f}")

# Small World (Humphries & Gurney sigma, degree-preserving null) on GCC
gcc_nodes = max(nx.connected_components(G_undir), key=len)
GCC = G_undir.subgraph(gcc_nodes).copy()
N_gcc, k_gcc = len(GCC), 2 * GCC.number_of_edges() / len(GCC)
C_act, L_act = nx.average_clustering(GCC), nx.average_shortest_path_length(GCC)
sigma = nx.sigma(GCC, niter=10, nrand=20, seed=42)
print(f"GCC: {N_gcc} nodes ({N_gcc/N*100:.1f}%) | <k>: {k_gcc:.2f} | C: {C_act:.4f} | L: {L_act:.4f} | σ (vs degree-preserving null): {sigma:.2f}")

# 2. Centrality Rankings
print("\n" + "=" * 60 + "\n2. CENTRALITY & POPULARITY RANKINGS")
metrics = pd.DataFrame({
    'In-Degree': dict(G_dir.in_degree()),
    'Betweenness': nx.betweenness_centrality(G_undir),
    'PageRank': nx.pagerank(G_dir),
    'Closeness': nx.closeness_centrality(G_undir)
}).sort_values(by='In-Degree', ascending=False)

print("\nTop 5 Nominated Students:")
print(metrics[['In-Degree', 'Betweenness', 'PageRank']].head(5))
print("\nTop 5 Social Brokers:")
print(metrics.sort_values(by='Betweenness', ascending=False)[['Betweenness', 'In-Degree']].head(5))

# 3. Homophily & Spectral Analysis
print("\n" + "=" * 60 + "\n3. HOMOPHILY & COMMUNITY STRUCTURE")
print(f"Degree Assortativity:   {nx.degree_assortativity_coefficient(G_undir):+.4f}")
print(f"Department Homophily:   {nx.attribute_assortativity_coefficient(G_undir, 'dept'):+.4f}")
print(f"Batch Homophily:        {nx.attribute_assortativity_coefficient(G_undir, 'batch'):+.4f}")

communities = nx.community.louvain_communities(G_undir, seed=42)
print(f"Louvain Modularity Q:   {nx.community.modularity(G_undir, communities):.4f} across {len(communities)} communities")

print(f"Fiedler Value (λ2 GCC): {nx.algebraic_connectivity(GCC, seed=42):.4f}")

# 4. Plot & Save
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist([d for _, d in G_undir.degree()], bins=15, color='royalblue', edgecolor='black', alpha=0.7)
axes[0].set_title("Degree Distribution P(k)")
axes[0].set_xlabel("Degree k"); axes[0].set_ylabel("Count")

node_comm = {n: i for i, c in enumerate(communities) for n in c}
pos = nx.spring_layout(GCC, seed=42, k=0.3)
nx.draw_networkx_nodes(GCC, pos, node_color=[node_comm.get(n, 0) for n in GCC.nodes()], cmap=plt.cm.tab10, node_size=70, ax=axes[1])
nx.draw_networkx_edges(GCC, pos, alpha=0.25, ax=axes[1])
axes[1].set_title("GCC Louvain Communities")
axes[1].axis('off')

plt.tight_layout()
out_png = OUTPUT_DIR / "friendship_network_analysis.png"
out_png.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out_png, dpi=300)
print(f"\n Plot saved to {out_png}")