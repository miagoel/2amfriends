import networkx as nx
import numpy as np
import pandas as pd
from common import ROOT_ID, build_graphs, parse_all_rolls

df, T, _ = build_graphs()
df_resp = df[df["ID"] != ROOT_ID]  # ORIGIN is the seed row, not a respondent
node_meta = df_resp.set_index("ID").to_dict("index")
n_resp = len(node_meta)
out_deg = dict(T.out_degree())
resp_out = [out_deg.get(n, 0) for n in node_meta]
MATURE_HRS = 48  # respondents who joined at least this long before the last submission

print("=" * 70)
print("       CAMPUS CONTAGION & INFORMATION DIFFUSION ANALYSIS       ")
print("=" * 70)

# 1. Contagion Dynamics
# Every respondent has exactly one referrer, so total referrals = n_resp and the mean over
# all nodes is fixed at ~1. The meaningful quantity is the mean number of *peer* referrals.
from_origin = out_deg.get(ROOT_ID, 0)
via_resp = T.number_of_edges() - from_origin
leaf_nodes = [n for n in node_meta if out_deg.get(n, 0) == 0]
top_5 = sorted(resp_out, reverse=True)[:5]
t_end = df_resp["timestamp"].max()
mature = [n for n, m in node_meta.items()
          if (t_end - m["timestamp"]).total_seconds() >= MATURE_HRS * 3600]

print(f"\n[1] REPRODUCTION DYNAMICS\n"
      f"  • Respondents: {n_resp} | From ORIGIN: {from_origin} ({from_origin/n_resp*100:.1f}%) | "
      f"Via Peers: {via_resp} ({via_resp/n_resp*100:.1f}%)\n"
      f"  • Mean peer referrals per respondent (R, all): {np.mean(resp_out):.2f} | "
      f"Leaves (R=0): {len(leaf_nodes)} ({len(leaf_nodes)/n_resp*100:.1f}%)\n"
      f"  • R among respondents who joined >={MATURE_HRS}h before the last submission "
      f"(n={len(mature)}): {np.mean([out_deg.get(n, 0) for n in mature]):.2f}\n"
      f"  • Top 5 spreaders share: {sum(top_5)/sum(resp_out)*100:.1f}% of peer referrals")

# 2. Generation Interval Latency
latencies = [
    (node_meta[v]["timestamp"] - node_meta[u]["timestamp"]).total_seconds() / 60.0
    for u, v in T.edges() if u in node_meta and v in node_meta
]
latencies = [l for l in latencies if l >= 0]
print(f"\n[2] GENERATION INTERVAL (Parent -> Child)\n"
      f"  • Valid Pairs: {len(latencies)} | Median: {np.median(latencies):.1f} min | Mean: {np.mean(latencies)/60:.1f} hrs\n"
      f"  • Under 15m: {sum(l < 15 for l in latencies)/len(latencies)*100:.1f}% | "
      f"Over 3h: {sum(l > 180 for l in latencies)/len(latencies)*100:.1f}%")

# 3. Mixing Homophily Permutation Test
overlap = lambda a, b: bool(a & b)
tests = {
    "Degree (same program)": (lambda m: m["degree"], lambda a, b: a == b, lambda x: True),
    "Batch (same entry year)": (lambda m: m["batch"], lambda a, b: a == b, lambda x: True),
    "Department (same branch)": (lambda m: m["dept"], lambda a, b: a == b, lambda x: True),
    "Shared hostel history": (lambda m: set(m["hostels"]), overlap, bool),
    "Shared registered mess": (lambda m: m["mess"], lambda a, b: a == b, lambda x: x != "Unknown"),
    "Shared club/PoR": (lambda m: m["por_set"], overlap, bool),
}

internal_edges = [(u, v) for u, v in T.edges() if u in node_meta and v in node_meta]
rng = np.random.default_rng(42)
N_PERM = 10000

print(f"\n[3] TRANSMISSION VECTORS & HOMOPHILY (Permutations: {N_PERM:,})")
print(f"    {'Attribute':<26}{'Matches':<14}{'Expected':<10}{'p-val':<9}{'p(adj)'}")

for label, (key, match, has_data) in tests.items():
    vals = {n: key(m) for n, m in node_meta.items()}
    eligible = [n for n in vals if has_data(vals[n])]
    pos = {n: i for i, n in enumerate(eligible)}
    edges = [(pos[u], pos[v]) for u, v in internal_edges if u in pos and v in pos]
    if not edges: continue

    ev = [vals[n] for n in eligible]
    obs = sum(match(ev[a], ev[b]) for a, b in edges)
    sims = np.array([sum(match(ev[p[a]], ev[p[b]]) for a, b in edges) for p in (rng.permutation(len(ev)) for _ in range(N_PERM))])

    p = (np.sum(sims >= obs) + 1) / (N_PERM + 1)
    p_adj = min(1.0, p * len(tests))
    print(f"    {label:<26}{f'{obs}/{len(edges)} ({obs/len(edges)*100:.0f}%)':<14}"
          f"{f'{sims.mean()/len(edges)*100:.0f}%':<10}{p:<9.4f}{p_adj:.4f}")

# 4. Nomination coverage (who named whom, and how many named people also responded)
friend_cols = [c for c in df.columns if "friends" in c]
nominated = set()
for _, r in df_resp.iterrows():
    for c in friend_cols:
        nominated.update(v for v in parse_all_rolls(r[c]) if v != r["ID"])  # drop self-nominations

converted = nominated & set(node_meta.keys())
print(f"\n[4] NOMINATION COVERAGE\n"
      f"  • Unique nominated friends (excl. self): {len(nominated)} | Also responded: {len(converted)} "
      f"({len(converted)/len(nominated)*100:.1f}%)")

is_dag = nx.is_directed_acyclic_graph(T)
print(f"\n[5] STRUCTURE\n"
      f"  • Roots: {sum(1 for n in T if T.in_degree(n) == 0)} | "
      f"Max Chain Depth (edges from ORIGIN): {nx.dag_longest_path_length(T) if is_dag else 'Cycles detected'}")