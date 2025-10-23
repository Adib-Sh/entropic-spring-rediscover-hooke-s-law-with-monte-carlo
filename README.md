# Entropic Spring Project Report

## Monte Carlo Simulation of Rubber Bands
**Adib Shaker**

---

## 1. Introduction

This project implements a Monte Carlo simulation of an entropic spring, a one-dimensional model of a rubber band. The rubber band consists of N links, each of length a, that can point in either the positive (+) or negative (−) direction. Unlike conventional springs that obey Hooke's law due to potential energy, entropic springs shows elastic behavior due to statistical mechanics

## 2. Implementation

### Data Structures

Two main classes were implemented:

**Link Class**: Represents a single link in the chain
- Stores direction (+1 or -1)
- Simple structure for building the rubber band

**RubberBand Class**: Represents the entire chain
- Parameters: N (number of links), a (link length)
- Constructor samples links with probability p_plus for + direction
- `length()`: calculates total extension L
- `sample_len()`: batch sampling using NumPy arrays

### Monte Carlo Sampling Strategy

For simulation, the `sample_len()` method generates M rubber band configurations simultaneously using NumPy:

1. Generate M×N random numbers
2. Compare with p_plus to determine link directions
3. Convert to +1/-1 values and sum along axis to get lengths
4. Return array of M length values
---

### Dependencies

- numpy: numerical computations and random sampling
- matplotlib: visualization
- scipy.stats: linear regression (linregress)
- math: combinatorics (comb function)

### Running the Code

```bash
python entropic_spring.py
```

Output: Six figures saved to `plots/` directory

---

## 3. Task I: Unbiased Microstates and Macrostates

### Objective

Generate an ensemble of unbiased rubber bands (no external force) and validate the Monte Carlo sampling against the analytical distribution.

### Simulation Parameters

- N = 100 links
- a = 1 (dimensionless units)
- M = 200,000 Monte Carlo samples

### Results

Figure: unbiased distribution.jpg
<img src="plots/unbiased distribution.jpg" width="200" height="150" 
alt="Length distribution P(L) for unbiased rubber bands with N=100 links and M=200,000 Monte Carlo samples. The plot shows agreement between Monte Carlo histogram (blue bars) and analytical binomial prediction (orange curve) and is confirmed by chi2/ndf = 0.932. The ratio plot (lower panel) fluctuates around the center point. This indicates that the Monte Carlo deviates only in the low-statistics tails.">


The figure shows agreement between Monte Carlo sampling and the analytical prediction.

The histogram of MC samples (blue bars) overlays almost perfectly with the theoretical curve (orange line). The distribution is centered at L/a = 0 with a Gaussian-like shape.

The ratio MC/Analytic fluctuates across the entire distribution, indicating excellent statistical agreement. Some deviations appear in the tails where statistics are limited.

**Statistical validation**:
- chi2/ndf = 0.932 (with chi2 = 36.3, ndf = 39)
- A value close to 1 confirms excellent agreement

### Discussion

The near-perfect match validates our Monte Carlo implementation. The binomial distribution comes from the combinatorial counting of microstates. This shows the statistical mechanics of observables. The width of the distribution (standard deviation) shows the entropy of the unbiased system.

---

## 4. Task II: Reweighting for Biased Distributions

### Objective

Apply external force f to the rubber band using reweighting techniques. Investigate when reweighting breaks down by analyzing effective sample size.

### Reweighting Procedure

1. Use the same unbiased ensemble from Task I
2. Calculate weight w_i = exp(beta* f *L_i) for each sample
3. Create weighted histogram using these weights
4. Compare to analytical P_f(L)

### Effective Sample Size

To quantify reweighting performance, we calculate the effective samples. This parameter shows how many samples effectively contribute to the reweighted distribution.

### Results

Figure: reweighted distrubutions.jpg

The figure shows six force values ranging from small (f = 0.01) to large (f = 1.0):

**Small forces (f = 0.01, 0.05, 0.1)**:
- Excellent agreement between MC (blue bars) and analytical (orange line)
- mu_eff remains high (0.990, 0.779, 0.370)
- Distributions shift gradually toward positive L

**Moderate force (f = 0.25)**:
- Slight disagreement
- mu_eff = 0.004 (only 0.4% of samples contribute)
- Distribution still captures the correct shape

**Large forces (f = 0.5, 1.0)**:
- Large breakdown of reweighting
- mu_eff ≈ 0
- MC histogram shows poor coverage
- Most weight concentrated in very few samples

### Discussion

Reweighting works only when the biased and unbiased ensembles have sufficient overlap. At small forces, the reweighted distribution differs only slightly from the unbiased one, so most samples remain relevant. As force increases, the biased distribution shifts far from the unbiased ensemble.

The effective sample size drops dramatically around f ≈ 0.1-0.25. This shows that we cannot reliably estimate distributions that have little overlap with your sampling distribution.

---

## 5. Task III: Direct Biased Sampling

### Objective

Generate rubber bands directly from the force-biased distribution by sampling each link with probability p_+(f). Calculate mean extension ⟨L⟩ as a function of force and validate against theoretical predictions.

### Simulation Parameters

- N = 100 links
- a = 1
- M = 200,000 samples per force value
- β = 1 (k_B T = 1)
- Force range: f = 0.1 to 1.0 for main analysis
- Extended range: f = 0.1 to 4.0 for large-force behavior

### Results: Mean Extension vs Force

Figure: direct bias sampling.jpg

The figure compares MC simulations (blue points) with two theoretical curves:
- **Full tanh prediction** (orange solid): ⟨L⟩ = Na tanh(beta* f* a)
- **Linear approximation** (green dashed): ⟨L⟩ = N* a^2* beta* f

**Observations**:

1. **Small forces (f < 0.2)**: Perfect agreement between all three—MC matches both theoretical predictions. This confirms that Hooke's law is applied.

2. **Moderate forces (0.2 < f < 0.6)**: MC follows the tanh curve closely, but deviates significantly from linear approximation. This shows the breakdown of Hooke's law as nonlinear effects become important.

3. **Large forces (f > 0.6)**: The extension approaches maximum value L. Here nearly all links align with the force. The linear approximation becomes increasingly wrong.

### Spring Constant Extraction

Fitting ⟨L⟩ vs f in the linear region (f < 0.2):

```
Slope (MC fit) = 99:7582
k_eff (MC) = 0.0100
k_theory = 1/(N* a^2* beta) = 0.0100
```

### Large-Force Behavior

Figure: large force distrubution.jpg

This figure shows how P_f(L) at ten force values from f = 0.1 to f = 4.0:

**Observations**:

1. **Distribution shape**: As f increases, the distribution becomes shaper around a single value. The standard deviation decreases,and entropy is being kicked out of the system.

2. **Rightward shift**: As the force increases, the distributions move toward the right and approaching the maximum possible value (Na = 150 for N=150).

3. **Saturation**: At very large forces (f > 3), the distribution becomes a sharp spike at L = 150. Almost all links point in the + direction.

### Physical Interpretation

- **Small f**: In this region entropy dominates. Hooke's law applies.

- **Moderate f**: Energy and entropy are fighting. The distribution shifts and narrows. Nonlinear effects appear as the tanh function deviates from linearity.

- **Large f**: In this region energy dominates.

This shows that the entropic spring is nonlinear and rge Hooke's law is just the small-displacement limit.

---


