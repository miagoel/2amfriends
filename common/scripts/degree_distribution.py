import matplotlib.pyplot as plt
import numpy as np
from collections import Counter
from scipy.optimize import minimize_scalar
from scipy.special import zeta
from common import OUTPUT_DIR, build_graphs

N_BOOT = 500          # bootstrap runs for the goodness-of-fit p-value
MIN_TAIL = 10         # smallest tail size allowed when choosing kmin
rng = np.random.default_rng(42)

_, _, G_dir = build_graphs()
G_undir = G_dir.to_undirected()
sequences = {
    "Undirected degree": [d for _, d in G_undir.degree()],
    "In-degree (times nominated)": [d for _, d in G_dir.in_degree()],
}


# --- Discrete power-law fit (Clauset, Shalizi & Newman 2009) ------------------
def fit_alpha(x, kmin):
    """Maximum-likelihood exponent for P(k) ~ k^-alpha, k >= kmin."""
    tail = x[x >= kmin]
    s = np.log(tail).sum()
    nll = lambda a: a * s + len(tail) * np.log(zeta(a, kmin))
    return minimize_scalar(nll, bounds=(1.01, 6), method="bounded").x


def ks_distance(x, kmin, alpha):
    tail = np.sort(x[x >= kmin])
    ks = np.unique(tail)
    emp_cdf = np.array([(tail <= k).mean() for k in ks])
    model_cdf = 1 - zeta(alpha, ks + 1) / zeta(alpha, kmin)
    return np.abs(emp_cdf - model_cdf).max()


def best_fit(x):
    """Choose kmin by minimising the KS distance. Returns (kmin, alpha, D)."""
    best = None
    for kmin in np.unique(x):
        if (x >= kmin).sum() < MIN_TAIL:
            break
        a = fit_alpha(x, kmin)
        d = ks_distance(x, kmin, a)
        if best is None or d < best[2]:
            best = (int(kmin), a, d)
    return best


def gof_pvalue(x, kmin, alpha, d_obs):
    """Semi-parametric bootstrap: share of synthetic power-law datasets that fit worse than the data."""
    body, n, p_tail = x[x < kmin], len(x), (x >= kmin).mean()
    support = np.arange(kmin, 100_000)
    pmf = support ** -alpha / zeta(alpha, kmin)
    pmf /= pmf.sum()
    worse = 0
    for _ in range(N_BOOT):
        from_tail = rng.random(n) < p_tail
        sim = np.where(from_tail, rng.choice(support, n, p=pmf),
                       rng.choice(body, n) if len(body) else kmin)
        worse += best_fit(sim)[2] >= d_obs
    return worse / N_BOOT


# --- Plot -------------------------------------------------------------------
fig, axes = plt.subplots(len(sequences), 2, figsize=(11, 4.8 * len(sequences)))

for row, (label, degrees) in zip(axes, sequences.items()):
    x = np.array([d for d in degrees if d > 0])
    n, n_zero = len(x), sum(d == 0 for d in degrees)
    counts = Counter(x)
    k = np.array(sorted(counts))
    pk = np.array([counts[v] for v in k]) / n
    ccdf = np.array([(x >= v).sum() for v in k]) / n

    kmin, alpha, d_obs = best_fit(x)
    p_gof = gof_pvalue(x, kmin, alpha, d_obs)
    n_tail = int((x >= kmin).sum())
    tail_frac = n_tail / n

    kk = np.arange(kmin, x.max() + 1)
    pk_fit = tail_frac * kk ** -alpha / zeta(alpha, kmin)
    ccdf_fit = tail_frac * zeta(alpha, kk) / zeta(alpha, kmin)
    fit_label = f"MLE fit: α = {alpha:.2f}, kmin = {kmin}"

    row[0].loglog(k, pk, "o", color="royalblue", markeredgecolor="black", label="Data")
    row[0].loglog(kk, pk_fit, "r-", lw=2, label=fit_label)
    row[0].set_title(f"{label}: P(k)")
    row[0].set_ylabel("P(k)")

    row[1].loglog(k, ccdf, "o", color="darkorange", markeredgecolor="black", label="Data")
    row[1].loglog(kk, ccdf_fit, "r-", lw=2, label=fit_label)
    row[1].set_title(f"{label}: CCDF P(K ≥ k)")
    row[1].set_ylabel("P(K ≥ k)")

    for ax in row:
        ax.set_xlabel("Degree k")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    row[0].annotate(f"{n_zero} nodes with k=0 not shown", xy=(0.03, 0.04),
                    xycoords="axes fraction", fontsize=8, color="gray")

    print(f"{label}: n(k>=1)={n} | kmin={kmin} | tail n={n_tail} | alpha={alpha:.3f} | "
          f"KS D={d_obs:.3f} | GoF p={p_gof:.3f}")

plt.tight_layout()
out_png = OUTPUT_DIR / "degree_distribution_loglog.png"
out_png.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out_png, dpi=300)
print(f"[✓] Plot saved to {out_png}")