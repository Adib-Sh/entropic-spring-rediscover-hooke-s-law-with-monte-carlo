import numpy as np
import math
import matplotlib.pyplot as plt

class Link:
    def __init__(self, direction=1):
        assert direction in (1, -1)
        self.direction = direction

    def flip(self):
        self.direction *= -1

class RubberBand:
    def __init__(self, N=100, a=2, p_plus=0.5):
        self.N = N
        self.a = a
        self.links = []
        for i in range(N):
            if np.random.rand() < p_plus:
                self.links.append(Link(1))
            else:
                self.links.append(Link(-1))

    def length(self):
        s = sum(link.direction for link in self.links)
        return self.a * s

# sampler for the ensemble
def sample_len(N=100, M=200000, a=1, biased=False, p_plus=0.5, rng=None):
    if rng is None:
        rng = np.random.default_rng()
        
    p = p_plus if biased else 0.5
    draws = rng.random((M, N)) < p
    dirs = 2 * draws.astype(int) - 1
    lengths = a * dirs.sum(axis=1)
    return lengths


def P_L(N=100, a=1):
    L_vals = np.array([a*(2*n - N) for n in range(N+1)], dtype=int)
    P_vals = np.array([math.comb(N, n) for n in range(N+1)], dtype=float) / (2**N)
    return L_vals, P_vals

# Monte Carlo sampling
N = 100      
a = 1        
M = 2000000   

lengths = sample_len(N=N, M=M, a=a, rng=np.random.default_rng(42))

# histogram computations
L_vals, P_analytic = P_L(N=N, a=a)
unique, counts = np.unique(lengths, return_counts=True)
mc_counts = {int(u): int(c) for u, c in zip(unique, counts)}
mc_P = np.array([mc_counts.get(int(L), 0) for L in L_vals], dtype=float) / M

# ratio where analytic > 0
ratio = np.zeros_like(mc_P)
nonzero_mask = P_analytic > 0
ratio[nonzero_mask] = mc_P[nonzero_mask] / P_analytic[nonzero_mask]
ratio[~nonzero_mask] = np.nan

# chi2/ndf
expected = P_analytic * M
observed = mc_P * M
valid = expected > 0
chi2 = np.sum((observed[valid] - expected[valid])**2 / expected[valid])
ndf = np.count_nonzero(valid) - 1
chi2_ndf = chi2 / ndf

# plots
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.25})

ax1.plot(L_vals, P_analytic, label='Analytic P(L)', linewidth=1.8, color="darkorange")
width = (L_vals[1] - L_vals[0]) * 0.8
ax1.bar(L_vals, mc_P, width=width, alpha=0.6, label=f'MC P(L) (M={M})', color='deepskyblue', edgecolor='black')
ax1.set_xlabel('L / a')
ax1.set_ylabel('P(L)')
ax1.set_title(f'Unbiased Rubber Band: Distribution of L (N={N}, M={M})')
ax1.legend()
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.text(0.02, 0.95, f'χ²/ndf = {chi2_ndf:.3f}\n(χ²={chi2:.1f}, ndf={ndf})',
         transform=ax1.transAxes,fontsize=10, va='top', ha='left', bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.7))

ax2.plot(L_vals, ratio, marker='o', linestyle='-', color="deepskyblue", markersize=4)
ax2.axhline(1.0, linestyle='-', color="darkorange", linewidth=1)
ax2.set_xlabel('L / a')
ax2.set_ylabel('MC / Analytic')
ax2.set_ylim(0.0, 1.2 * np.nanmax(ratio[np.isfinite(ratio)]))
ax2.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show()

beta = 1
forces = [0.01, 0.05, 0.1, 0.5, 1.0]  # forces

# Omega_L 
Omega_L = np.array([math.comb(N, int((L/a + N)/2)) for L in L_vals], dtype=float)
mu_eff = []

# Reweighting
for f in forces:
    w = np.exp(beta * f * lengths)
    bins = np.append(L_vals - a, L_vals[-1] + a)
    Pf_mc_counts, _ = np.histogram(lengths, bins=bins, weights=w)
    Pf_mc = Pf_mc_counts / np.sum(w)

    P_nominator = Omega_L * np.exp(beta * f * L_vals)
    Pf_analytic = P_nominator / np.sum(P_nominator)

    mu = (np.sum(w)**2) / (len(w) * np.sum(w**2))
    mu_eff.append(mu)

    plt.figure(figsize=(8, 4))
    plt.plot(L_vals, Pf_analytic, color="darkorange", lw=1.8, label="Analytic $P_f(L)$")
    width = (L_vals[1] - L_vals[0]) * 0.8
    plt.bar(L_vals, Pf_mc, width=width, alpha=0.6,
            color='deepskyblue', edgecolor='black',
            label=f"Reweighted MC (f={f})")
    plt.xlabel("L / a")
    plt.ylabel("P(L)")
    plt.title(f"Reweighted Distribution at f = {f} (μ_eff = {mu:.3f})")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()

plt.figure(figsize=(6, 4))
plt.plot(forces, mu_eff, marker='o', color='mediumvioletred')
plt.xlabel("Force f")
plt.ylabel("Effective sample fraction μ_eff")
plt.title("Effective Sample Fraction vs Force")
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()






'''
# Task 3 - Direct biased simulation
forces = np.linspace(0, 1.0, 10)
mean_L = []
std_L = []
theory_L = []

rng = np.random.default_rng(123)

for f in forces:
    p_plus = 0.5 * (1 + np.tanh(beta * f * a))
    lengths_biased = sample_len(N=N, M=200000, a=a, biased=True, p_plus=p_plus, rng=rng)
    mean_L.append(np.mean(lengths_biased))
    std_L.append(np.std(lengths_biased))
    theory_L.append(N * a * np.tanh(beta * f * a))

mean_L = np.array(mean_L)
std_L = np.array(std_L)
theory_L = np.array(theory_L)

plt.figure(figsize=(7.5, 5))
plt.errorbar(forces, mean_L, yerr=std_L/np.sqrt(M),
             fmt='o', color='deepskyblue', label='MC ⟨L⟩')
plt.plot(forces, theory_L, color='darkorange', lw=1.8,
         label='Theory $N a \\tanh(\\beta f a)$')
plt.xlabel("Force f")
plt.ylabel("⟨L⟩")
plt.title(f"Direct Biased Sampling (N={N})")
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.tight_layout()
plt.show()

from scipy.stats import linregress
mask = forces < 0.2
slope, intercept, r, p, se = linregress(forces[mask], mean_L[mask])
k_eff_MC = 1 / slope
k_eff_theory = 1 / (beta * N * a**2)

print(f"Linear fit (small f): slope = {slope:.4f}")
print(f"Effective spring constant (MC)   = {k_eff_MC:.4f}")
print(f"Theoretical spring constant (1/(β N a²)) = {k_eff_theory:.4f}")
'''