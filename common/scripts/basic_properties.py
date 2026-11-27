"""Section 5 of the report: basic properties of the friendship network, compared with
Erdos-Renyi G(n, m) graphs of the same n and m.

Input:  common/data_processed/clean_data.csv (read through common.build_graphs)
Output: common/data_processed/results/basic_properties.json  + the same numbers printed

Run from the repo root:  python common/scripts/basic_properties.py      (~1 min)
"""
import json
from collections import Counter

import networkx as nx
import numpy as np
import pandas as pd

from common import BASE_DIR, DATA_PATH, build_graphs

RESULTS = BASE_DIR / "data_processed" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
N_ER = 200
rng = np.random.default_rng(42)

# The five people who first sent the form out. clean_data.csv records them only as "ORIGIN",
# so they are listed here by hand (team's own knowledge of who started the survey).
SEEDS = ["AE25D403", "BE24B031", "BS24B003", "MD23B024", "ME23B159"]

df, G_ref, G_dir = build_graphs()
G = G_dir.to_undirected()
n, m = G.number_of_nodes(), G.number_of_edges()

# Placeholder rows in clean_data.csv: forwarders who never filled the form ("Secondary Bridge ...")
clean = pd.read_csv(DATA_PATH, dtype=str)
placeholders = clean.loc[clean["Your Name?"].str.startswith("Secondary Bridge", na=False),
                         "Roll number"].str.strip().str.upper().tolist()


def describe(H):
    comps = sorted(nx.connected_components(H), key=len, reverse=True)
    gcc = H.subgraph(comps[0])
    return {
        "n": H.number_of_nodes(), "m": H.number_of_edges(),
        "density": nx.density(H), "mean_degree": 2 * H.number_of_edges() / H.number_of_nodes(),
        "components": len(comps), "isolated_nodes": sum(len(c) == 1 for c in comps),
        "gcc_size": len(comps[0]), "gcc_fraction": len(comps[0]) / H.number_of_nodes(),
        "gcc_mean_shortest_path": nx.average_shortest_path_length(gcc),
        "gcc_diameter": nx.diameter(gcc),
        "avg_clustering": nx.average_clustering(H),
        "transitivity": nx.transitivity(H),
    }


obs = describe(G)
deg = [d for _, d in G.degree()]
cnt = Counter(deg)
obs.update({
    "max_degree": max(deg), "median_degree": float(np.median(deg)),
    "share_degree_1": cnt[1] / n,
    "degree_counts": {int(k): v for k, v in sorted(cnt.items())},
    "max_in_degree": max(d for _, d in G_dir.in_degree()),
})

er = pd.DataFrame([describe(nx.gnm_random_graph(n, m, seed=int(rng.integers(1e9)))) for _ in range(N_ER)])
er_summary = {k: {"mean": float(er[k].mean()), "sd": float(er[k].std())} for k in er.columns}

# Top of the betweenness ranking, with who is a seed / a respondent
bet = nx.betweenness_centrality(G)
top = (pd.DataFrame({"in_degree": dict(G_dir.in_degree()), "betweenness": bet,
                     "respondent": {v: bool(d.get("respondent")) for v, d in G_dir.nodes(data=True)}})
       .assign(seed=lambda t: t.index.isin(SEEDS))
       .sort_values("betweenness", ascending=False).head(10))

# Reciprocity among respondents, with and without the two placeholder rows
resp = [v for v, d in G_dir.nodes(data=True) if d.get("respondent")]
recip_all = nx.reciprocity(G_dir.subgraph(resp))
recip_wo = nx.reciprocity(G_dir.subgraph([v for v in resp if v not in placeholders]))

out = {"observed": obs, "erdos_renyi": er_summary, "n_er_samples": N_ER,
       "seeds": SEEDS, "placeholder_rows": placeholders,
       "top_betweenness": top.reset_index(names="node").to_dict("records"),
       "reciprocity_all_nominations": nx.reciprocity(G_dir),
       "reciprocity_respondents": recip_all,
       "reciprocity_respondents_excl_placeholders": recip_wo,
       "n_respondent_nodes": len(resp), "respondent_edges": G_dir.subgraph(resp).number_of_edges()}
(RESULTS / "basic_properties.json").write_text(json.dumps(out, indent=2, default=float))

print(f"n={n} m={m} density={obs['density']:.4f} <k>={obs['mean_degree']:.2f} max k={obs['max_degree']} "
      f"median k={obs['median_degree']} share k=1: {obs['share_degree_1']:.1%}")
print(f"components={obs['components']} | GCC={obs['gcc_size']} ({obs['gcc_fraction']:.1%})")
for k in ("gcc_fraction", "components", "isolated_nodes", "gcc_mean_shortest_path", "gcc_diameter",
          "avg_clustering", "transitivity"):
    print(f"  {k:<24} observed {obs[k]:.4f} | ER {er_summary[k]['mean']:.4f} ± {er_summary[k]['sd']:.4f}")
print("placeholder rows:", placeholders)
print(top.to_string())
print(f"reciprocity: all nominations {out['reciprocity_all_nominations']:.4f} | respondents {recip_all:.4f} "
      f"({out['respondent_edges']} edges) | respondents excl. placeholders {recip_wo:.4f}")
print(f"[ok] {RESULTS / 'basic_properties.json'}")
