import numpy as np
import math
import matplotlib.pyplot as plt
from scipy.stats import linregress
import matplotlib.animation as animation
import os
save_dir = "plots"
os.makedirs(save_dir, exist_ok=True)



class Link:
    def __init__(self, direction=1):
        self.direction = direction

    def flip(self):
        self.direction = -self.direction


class RubberBand:
    def __init__(self, N=100, a=1, p_plus=0.5):
        self.N = N
        self.a = a
        
        # links
        for i in range(N):
            if np.random.rand() < p_plus:
                self.links.append(Link(1))
            else:
                self.links.append(Link(-1))

    def length(self):
        return self.a * sum(link.direction for link in self.links)


    # sampler for the ensemble
    def sample_len(N=100, M=20000, a=1, biased=False, kBT = None, force = None, rng=None):
        p_plus = 0.5
        if rng is None:
            rng = np.random.default_rng(seed=42)
        if biased:
                if kBT is None or force is None:
                    raise ValueError("kBT and force must be provided for biased sampling")
                beta = 1 / kBT
                p_plus = 0.5 * (1 + np.tanh(beta * force * a))
    
        draws = rng.random((M, N)) < p_plus
        dirs = 2 * draws.astype(int) - 1
        lengths = a * dirs.sum(axis=1)
        return lengths


def P_L(N=100, a=1):
    L_vals = np.array([a*(2*n - N) for n in range(N+1)])
    P_vals = np.array([math.comb(N, n) for n in range(N+1)]) / (2**N)
    return L_vals, P_vals


# Monte Carlo sampling
N = 100      
a = 1        
M = 200000   

lengths = RubberBand.sample_len(N=N, M=M, a=a, rng=np.random.default_rng(42))


# histogram computations
L_vals, P_analytic = P_L(N=N, a=a)
unique, counts = np.unique(lengths, return_counts=True)
mc_counts = {int(u): int(c) for u, c in zip(unique, counts)}
mc_P = np.array([mc_counts.get(int(L), 0) for L in L_vals]) / M


counts, bin_edges = np.histogram(lengths, bins=len(L_vals), range=(L_vals[0]-0.5, L_vals[-1]+0.5))

# normalize to get probability
mc_P = counts / M


# ratio where analytic > 0
ratio = np.zeros_like(mc_P)
nonzero_mask = P_analytic > 0
ratio[nonzero_mask] = mc_P[nonzero_mask] / P_analytic[nonzero_mask]
ratio[~nonzero_mask] = np.nan #setting all FALSE values to nan


# chi2/ndf
expected = P_analytic * M
observed = mc_P * M
valid_mask = observed > 5
N_data = np.count_nonzero(valid_mask)
chi2 = np.sum((observed[valid_mask] - expected[valid_mask])**2 / expected[valid_mask])
ndf = np.count_nonzero(valid_mask) - 1
chi2_ndf = chi2 / ndf

# plots
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.25})

ax1.plot(L_vals, P_analytic, label='Analytic P(L)', linewidth=1.8, color="darkorange")
width = (L_vals[1] - L_vals[0]) * 0.8
ax1.bar(L_vals, mc_P, width=width, alpha=0.6, label=f'MC P(L) (M={M})', color="deepskyblue", edgecolor='black')
ax1.set_xlabel('L / a')
ax1.set_ylabel('P(L)')
ax1.set_title(f'Unbiased Rubber Band: Distribution of L (N={N}, M={M})')
ax1.legend()
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.text(0.02, 0.95, f'χ²/ndf = {chi2_ndf:.3f}\n(χ²={chi2:.1f}, ndf={ndf})',
         transform=ax1.transAxes,fontsize=10, va='top', ha='left', bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.7))

ax2.plot(L_vals, ratio, color="deepskyblue", linewidth=2)
ax2.axhline(1.0, linestyle='-', color="darkorange", linewidth=1)
ax2.set_xlabel('L / a')
ax2.set_ylabel('MC / Analytic')
ax2.set_ylim(0.0, 1.2 * np.nanmax(ratio[np.isfinite(ratio)]))
ax2.grid(True, linestyle='--', alpha=0.6)

plt.savefig(os.path.join(save_dir,"unbiased distribution.jpg"), dpi=300, bbox_inches='tight')
plt.tight_layout()
plt.show()

# Sim 2
beta = 1
forces = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0]  # forces

# Omega_L 
Omega_L = np.array([math.comb(N, int((L/a + N)/2)) for L in L_vals])
mu_eff = []

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

for i, f in enumerate(forces):
    w = np.exp(beta * f * lengths)
    bins = np.append(L_vals - a, L_vals[-1] + a)
    Pf_mc_counts, _ = np.histogram(lengths, bins=bins, weights=w)
    Pf_mc = Pf_mc_counts / np.sum(w)

    P_nominator = Omega_L * np.exp(beta * f * L_vals)
    Pf_analytic = P_nominator / np.sum(P_nominator)

    mu = (np.sum(w) ** 2) / (len(w) * np.sum(w ** 2))
    mu_eff.append(mu)

    ax = axes[i]
    ax.plot(L_vals, Pf_analytic, color="darkorange", lw=1.8, label="Analytic $P_f(L)$")
    width = (L_vals[1] - L_vals[0]) * 0.8
    ax.bar(L_vals, Pf_mc, width=width, alpha=0.6,
           color='deepskyblue', edgecolor='black',
           label=f"Reweighted MC (f={f})")
    ax.set_xlabel("L / a")
    ax.set_ylabel("P(L)")
    ax.set_title(f"f = {f} (μ_eff = {mu:.3f})")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.6)


plt.title("Reweighted distrubutions")
plt.tight_layout()
plt.savefig(os.path.join(save_dir,"reweighted distrubutions.jpg"), dpi=300, bbox_inches='tight')
plt.show()


# Sim 3
forces = np.linspace(0, 1.0, 10)
mean_L = []
std_L = []
expected_L = []

rng = np.random.default_rng()

for f in forces:

    lengths_biased = RubberBand.sample_len(N=N, M=M, a=a, biased=True, kBT=1.0, force=f, rng=rng)
    mean_L.append(np.mean(lengths_biased))
    std_L.append(np.std(lengths_biased))
    expected_L.append(N * a * np.tanh(beta * f * a))

mean_L = np.array(mean_L)
std_L = np.array(std_L)
expected_L = np.array(expected_L)
linear_L = N * a**2 * beta * forces


print(f"expectation values for “observable” : <L>(f) = {expected_L}")


plt.figure(figsize=(7.5, 5))

plt.plot(forces, expected_L, color='darkorange', linewidth=2, label='Expected <L>')
plt.plot(forces, linear_L, '--', color='green', linewidth=2, label='Linear approx')
plt.scatter(forces, mean_L, marker='o', color='deepskyblue', label='MC <L>')

plt.xlabel("Force f")
plt.ylabel("<L>")
plt.title(f"Direct Biased Sampling (N={N})")
plt.grid(True, linestyle='-', alpha=0.6)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(save_dir,"direct bias sampling.jpg"), dpi=300, bbox_inches='tight')
plt.show()



mask = forces < 0.2
slope, intercept, r, p, se = linregress(forces[mask], mean_L[mask])
k_eff_MC = 1 / slope
k_eff_theory = 1 / (beta * N * a**2)

print(f"Linear fit (small f): slope = {slope:.4f}")
print(f"Effective spring constant (MC) = {k_eff_MC:.4f}")
print(f"Theoretical spring constant (1/(beta N a^2)) = {k_eff_theory:.4f}")



# VERY large-force values
forces_large = np.linspace(0.1, 4.0, 10)
M = 200000
rng = np.random.default_rng()


ig, axes = plt.subplots(nrows=5, ncols=2, figsize=(16, 20))
axes = axes.flatten()

for i, f in enumerate(forces_large):
    p_plus = 0.5 * (1 + np.tanh(beta * f * a))
    
    # simulate lengths using your RubberBand class method
    lengths_biased = RubberBand.sample_len(N=150, M=200000, a=a, biased=True, kBT=1.0, force=f, rng=rng)
    
    ax = axes[i]
    ax.hist(lengths_biased, bins=100, range=(-N*a*2, N*a*2), density=False, color='darkorange', edgecolor='black')
    ax.set_title(f'f = {f:.2f}, ⟨L⟩ = {np.mean(lengths_biased):.2f}')
    ax.set_xlabel('L')
    ax.set_ylabel('Pf(L)')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.set_yscale('log')
    
plt.tight_layout()
plt.suptitle("Distribution Pf(L) at Large Forces", fontsize=16, y=1.02)
plt.savefig(os.path.join(save_dir,"large force distrubution.jpg"), dpi=300, bbox_inches='tight')
plt.show()

