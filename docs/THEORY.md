# Theory: what should happen, derived before running the experiments

This file was written before the full experiment grid was run. Its predictions
are checked in the README; where they fail, the README says so.

## 1. Where should a GCN fail? (first-order analysis of one aggregation step)

**Model.** C balanced classes with means μ_c (‖μ_c‖ = r); features
x_i = μ_{y_i} + ε_i with ε_i ~ N(0, σ²I). An edge stays within its class with
probability h; otherwise it goes to one of the other C−1 classes uniformly. This is
the DC-CSBM in `src/gnnrel/data/csbm.py`.

**One linearised GCN step** with a self-loop, for node i of degree d
(mean aggregation; symmetric normalisation is the same up to degree factors):

    z_i = (x_i + Σ_{j∈N(i)} x_j) / (d + 1)

Using Σ_{c'≠c} μ_{c'} = C μ̄ − μ_c, where μ̄ is the mean of the class means:

    E[z_i | y_i = c] = κ(h, d) · μ_c + (shared term independent of c)

    κ(h, d) = [1 + d (Ch − 1)/(C − 1)] / (d + 1)

    Var(z_i) = σ² / (d + 1)      (independent noise averages out)

The class-discriminative signal-to-noise ratio relative to the raw features
(what an MLP sees) is therefore

    G(h, d) = |κ(h, d)| · √(d + 1)

**Predictions** for our setting (C = 5, mean degree d̄ = 10):

* **P1: the GCN accuracy minimum is not at h = 0.** It is where κ = 0:

      h* = 1/C − (C − 1)/(C·d)  ≈ 0.12  for d = 10.

  At h = 0 the signal comes back with flipped sign (κ < 0). A neighbour mean
  pointing *away* from μ_c is still informative, which is the observation of
  Ma et al. (ICLR 2022, "Is homophily a necessity for GNNs?").
* **P2: the GCN only beats the MLP above h ≈ 0.39** (G > 1 ⇔ κ > 1/√(d+1)).
  On the heterophilous side, |κ| never reaches 1/√(d+1) for d = 10 and C = 5,
  so at the one-layer level the GCN should not beat the MLP for any h < 0.39.
* **P3: a GNN with a separate ego weight (GraphSAGE) cannot do much worse than
  the MLP.** It can down-weight the neighbour channel. Its minimum should sit at
  h = 1/C = 0.2, where the neighbour mean carries no class information
  (κ_neigh ∝ Ch − 1 = 0), and it should exploit heterophily at h → 0.
* **P4: the degree–accuracy relationship flips sign with homophily.**
  Homophilous (h = 0.7): G grows with d (1.15 at d = 1, 2.18 at d = 10,
  3.55 at d = 30), so low-degree nodes are the least accurate.
  Near h* (h = 0.1–0.15): κ ≈ 0 for typical d but κ > 0 for small d (the
  self-loop dominates), so **low-degree nodes should be the most accurate.**

**Caveats.** The analysis is linear, single-layer and degree-homogeneous. The
trained models are two-layer, non-linear and run on a heavy-tailed degree
distribution. Two hops at h ≈ 0 reach mostly same-class nodes again (the
"two wrongs make a right" effect), which can push a 2-layer GCN *above* the
one-layer prediction there. So the predictions are qualitative: the location
of the minimum, the sign of the degree effect, and the ordering relative to the MLP.

## 2. Why degree matters for uncertainty quantification

If accuracy depends on degree (P4), the distribution of conformity scores
depends on degree too. Split conformal guarantees only *marginal* coverage
over the calibration distribution:

    P(y ∈ C(x)) ≥ 1 − α,   averaged over exchangeable calib/test nodes.

* **Random split (β = 0).** Calibration and test nodes are exchangeable, because
  transductive GNN training is permutation-equivariant (Huang et al., NeurIPS
  2023), so marginal coverage holds. Coverage *conditional on degree* does
  not: low-degree nodes can be under-covered while hubs are over-covered, and
  the average still looks fine.
* **Label-selection bias (β > 0).** Labelled nodes are sampled ∝ (deg+1)^β.
  Calibration is now dominated by hubs, which are easy in the homophilous regime,
  so the threshold is too small for the low-degree test majority. We expect
  marginal under-coverage, concentrated in the lowest-degree bin.

**Fixes and the guarantees they carry:**

| method | guarantee | price |
|---|---|---|
| Mondrian by degree bin | coverage ≥ 1−α *within each bin*, if calib/test are exchangeable within the bin | needs ≥ ⌈(1−α)(n_b+1)⌉ ≤ n_b calibration nodes per bin; at α = 0.1 a bin with < 9 calibration nodes returns the full label set |
| Weighted CP (Tibshirani et al. 2019), w(bin) = p_test/p_calib | marginal coverage under covariate shift in degree, given correct w and independent nodes | w is estimated; graph dependence violates independence, so validity is checked empirically |
| DAPS (Zargarbashi et al. 2023) | marginal coverage under exchangeability only | not designed for selection bias: we expect it to inherit standard CP's failure, though possibly with smaller sets |

The selection mechanism depends on the node only through its degree, so
within a *single* degree value calibration and test nodes are exchangeable.
Within a degree *bin* this is only approximate, because deg still varies a
little inside the bin. This is a known, stated approximation.

## 3. Follow-up on P4: does depth erase the low-degree advantage?

*Written before experiment E5 was implemented or run. E1 gave, for the 2-layer
GCN, a degree effect (accuracy of the highest minus the lowest degree quintile)
of −0.001 at h = 0.10 and −0.024 ± 0.038 at h = 0.15: the right sign for P4, but
not distinguishable from zero with 5 seeds.*

**Hypothesis (H-depth).** The one-layer analysis of section 1 says that near h*
low-degree nodes keep a larger share of their own (class-informative) feature,
so they should be the *most* accurate. With the same formulas, G(0.15, d) =
0.66, 0.34 and 0.11 for d = 1, 4 and 10, and G(0.10, d) = 0.62 and 0.075 for
d = 1 and 10: the signal-to-noise ratio falls with degree. A second layer breaks
this. A degree-1 node's second hop passes through its single neighbour, which in a
heavy-tailed graph is likely a hub whose neighbours are mostly of other classes at
this h. We therefore expect the low-degree advantage to shrink as layers are added.

**Design (E5).** DC-CSBM exactly as in E1, GCN with L ∈ {1, 2, 3} layers, h ∈
{0.10, 0.15, 0.70}, 20 seeds. Graph, split and seed are shared across L within a
seed, so differences are paired. An MLP with the same seeds is the null control
(it never sees the graph, so its degree effect should be zero). The statistic is

    Δ_L(h) = acc(highest-degree quintile) − acc(lowest-degree quintile), test nodes,

summarised as a mean with a 95% t-interval over seeds.

**Pre-registered predictions.**

1. h ∈ {0.10, 0.15}: Δ_1 < 0 with a 95% interval that excludes 0, at both values of h.
2. h ∈ {0.10, 0.15}: Δ_1 < Δ_2 (paired difference, 95% interval excluding 0).
3. h = 0.70 (control): Δ_L > 0 for L = 1, 2, 3.
4. MLP: the interval of Δ includes 0 at every h.
5. Secondary, not part of the decision: Δ_3 ≥ Δ_2 at h ∈ {0.10, 0.15}.

**Decision rule.** H-depth is supported if 1 and 2 both hold at both values of h.
It is rejected if the interval of Δ_1 contains 0 or is positive at either value. In
that case depth is not the explanation, and the next suspect is the degree-homogeneous
assumption of section 1 (re-run with `degree_tail=None`). Results are reported in
the README whichever way they fall.
