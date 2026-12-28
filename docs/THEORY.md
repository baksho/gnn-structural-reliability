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

## 4. Why do 1- and 3-layer GCNs sit near chance while 2 layers do not? (post hoc mechanism test)

This was formulated **after** seeing the E5 table, so it is a mechanism test, not a pre-registered prediction.
The code and the criteria for support are in the docstring of `experiments/parity_diagnostic.py`.

Idea. One propagation step multiplies the class signal of a degree-d node by kappa(h, d) from section 1,
which for h < 1/C is positive at small d and negative at large d. After k steps the signal scales roughly like
kappa^k, so odd k mixes signs across degrees (one linear read-out cannot fit both) and even k does not.

Test. Replace the network by its propagation operator: logistic regression on A_hat^k X for k = 0..3 (20 seeds),
accuracy by degree group, and the cosine between the class-centroid pattern of A_hat^k X and that of X per group.

Result (results/e5_parity_diagnostic.md).
* The linear read-out reproduces the trained 1-, 2- and 3-layer GCN accuracies of E5 to within 0.005 at
  h = 0.10 (0.197 / 0.398 / 0.211 vs 0.196 / 0.394 / 0.206) and h = 0.15 (0.226 / 0.399 / 0.242 vs
  0.226 / 0.400 / 0.238). So the near-chance accuracy at odd depth is a property of the propagation operator, not of
  training, and not of the nonlinearity.
* k = 1: the class-centroid cosine turns negative for high-degree nodes (h = 0.10: degree >= 8; h = 0.15: degree
  >= 16, where it is -0.08 and -0.15, i.e. about zero to slightly negative). Accuracy for degree >= 32 is 0.15-0.18,
  below chance. This agrees with the sign change of kappa.
* k = 2: the cosine is positive in every degree group (0.73-0.97) and accuracy is about 0.37-0.47 in every group.
* k = 3: accuracy for degree >= 32 is below chance (0.143 and 0.147), but the cosine is only clearly negative at
  h = 0.10 (-0.11 and -0.06 for degree >= 16) and is positive (0.28, 0.04) at h = 0.15. So the sign flip supports
  the k = 1 case; for k = 3 it explains the hubs only partly, and the shrinking signal (kappa^3) probably
  contributes. I have not tested that.

Limits. This is a linear read-out on the propagation operator, not a proof about the trained network; it shows that the
operator alone is enough to reproduce the GCN numbers. It does not explain why Delta_3 < Delta_2 in the
secondary prediction beyond the hub accuracy above.


## 5. Is post-hoc calibration enough? Temperature scaling versus CaGCN (experiment E7)

*Written before CaGCN was implemented or run. Reference values below come from the existing E1/E4 runs (5 seeds).*

**Question.** Temperature scaling (TS) fits one scalar for all nodes. CaGCN (Wang, Liu, Shi, Yang, NeurIPS 2021) fits a
per-node temperature from a small GCN that sees the base model's logits and the graph, trained on the validation nodes.
If calibration error depends on a node's neighbourhood (degree, homophily), a per-node temperature should help where
one global scalar cannot. We test this where TS leaves the most error: Chameleon and Squirrel (TS ECE 0.06 to 0.09),
and on the E1 sweep, where TS already leaves 0.01 to 0.04.

**Calibrators compared** (same base logits, same validation nodes, accuracy unchanged by construction):
raw, TS, CaGCN, and *degree-TS* (one temperature per degree quintile, fitted on the validation nodes). Degree-TS is a
control: if CaGCN beats TS but not degree-TS, its gain is explained by degree alone.

**Implementation choices that the CaGCN paper does not fix** (documented in `src/gnnrel/cagcn.py`): the paper gives a
2-layer GCN with 16 hidden units, a softplus temperature, loss L_nll + 0.5 L_cal (Eq. 8 to 10), and weight decay 5e-3,
but states no learning rate, epoch count or dropout for CaGCN itself and says only that other settings follow Kipf and
Welling. We use Kipf and Welling's: Adam, lr 0.01, 200 epochs, dropout 0.5 on the hidden layer, no early stopping (only
validation nodes are labelled for it). L_nll is averaged over validation nodes; the paper's normaliser n in Eq. 9 is
undefined and we take n = number of validation nodes. These are our reading, not the authors' settings.
A confound to keep in mind: softplus(0) = 0.69, close to the TS optimum we measure on E1 (T about 0.70), so CaGCN
starts near the answer on that benchmark.

**Pre-registered predictions** (paired by seed and base model; ΔECE = ECE_CaGCN − ECE_TS on test nodes; 95% t-interval):

1. Accuracy of the calibrated predictions is identical to the raw predictions (exact, every run).
2. E1, GCN, h = 0.7: the interval of ΔECE includes 0 or lies above 0 (no gain: TS ECE is already 0.011).
3. Squirrel, β = 0, each of GCN, SAGE, GAT: ΔECE < 0 with an interval excluding 0, for at least two of the three models.
4. Squirrel, β = 1, standard split conformal (APS, α = 0.1) built on CaGCN probabilities: coverage of the lowest-degree
   bin stays at or below 0.87 for each GNN. The reason is that coverage under hub-biased labelling is set by whether the
   calibration nodes are exchangeable with the test nodes, not by which calibrator produced the scores.
5. Secondary, descriptive only: CaGCN versus degree-TS.

**Decision rule.** "Post-hoc calibration is enough" is supported only if 3 holds and 4 fails. If 3 fails, a per-node
temperature does not buy anything over TS in this setting. If 4 holds, a better calibrator does not replace a
group-conditional conformal method. All outcomes are reported.

## 6. Do the findings survive hyperparameter tuning? (experiment E6)

*Written before E6 was run.* All earlier experiments use one fixed configuration (hidden 64, dropout 0.5, weight decay
5e-4, lr 0.01). A reader can fairly ask whether the under-confidence and the GNN-versus-MLP gaps are artefacts of that
choice.

**Design.** DC-CSBM as in E1, h ∈ {0.1, 0.3, 0.7}, seeds 0 to 2, models GCN, SAGE, GAT and MLP. Grid, identical for every
model: weight decay ∈ {5e-5, 5e-4, 5e-3} × dropout ∈ {0.2, 0.5, 0.8}, hidden size 64 and lr 0.01 fixed (9 configurations,
which include the default). For each (model, h, seed) the configuration with the highest **validation accuracy** is chosen
(ties broken by lower validation NLL); test nodes are never used for selection. Validation nodes are also used for
temperature scaling, as in every other experiment. Reported alongside: the default configuration and the configuration
chosen by validation NLL.

**Pre-registered predictions** (tuned versus default, paired over the 3 seeds; with 3 seeds intervals are wide, so
statements use the sign and the size of the effect, and we say so):

1. Under-confidence of the tuned GCN (mean confidence minus accuracy) is negative at h = 0.1 and h = 0.3.
2. Tuning raises test accuracy by less than 0.03 for every model at h = 0.1 (the problem there is the propagation operator,
   section 4, not regularisation).
3. The sign of (GCN − MLP) accuracy at each h is the same for the tuned and the default configurations: negative at
   h ∈ {0.1, 0.3}, positive at h = 0.7.
4. At h = 0.7 the tuned GCN has higher temperature-scaled ECE in the lowest-degree quintile than in the highest.

**Decision rule.** A finding "survives tuning" if its prediction holds. Any prediction that fails is reported as a
limitation of the fixed-configuration results in the README.

### Outcome of section 5 (E7)

Real graphs use 10 seeds; the synthetic sweep reuses the 5 E1 base models. The real-graph extension from 5 to 10 seeds was planned
before the results, but the first 5 seeds were analysed before the other 5 ran; where that matters it is stated.

1. **Held.** Accuracy is identical for raw, TS, CaGCN and degree-TS in every run (maximum difference 0).
2. **Held.** E1, GCN, h = 0.7: ΔECE = +0.009 ± 0.009 (CaGCN slightly worse; TS ECE 0.011).
3. **Held with 10 seeds, failed with the first 5.** Squirrel, β = 0: GCN −0.016 ± 0.011, GAT −0.015 ± 0.009, GraphSAGE −0.004 ± 0.007
   (two of three intervals exclude 0, narrowly). With the first 5 seeds the values were −0.022 ± 0.025, −0.024 ± 0.012 and
   −0.001 ± 0.011, so only GAT qualified.
4. **Held.** Squirrel, β = 1, standard CP on CaGCN probabilities, coverage of the lowest-degree bin: GAT 0.780, GCN 0.815,
   GraphSAGE 0.805 (temperature scaling: 0.779, 0.813, 0.804). Mondrian by degree: 0.895, 0.900, 0.900.
5. *Descriptive.* CaGCN versus degree-TS on Squirrel at β = 0: degree-TS gains −0.008 ± 0.008 (GAT), −0.002 ± 0.006 (GCN) and
   −0.001 ± 0.007 (GraphSAGE) over TS, so CaGCN's gain on GCN and GAT is not explained by degree alone. On Chameleon the
   intervals are too wide to say.

**Decision.** "Post-hoc calibration is enough" requires 3 to hold and 4 to fail. 4 held, so it is **not supported**: a better
calibrator moves ECE by about 0.015 on Squirrel and leaves coverage of the lowest-degree bin where it was.

Not pre-registered, reported because they change the reading:

* On Cora, CiteSeer and PubMed CaGCN is *worse* than TS by 0.011 to 0.021 ECE. None of 12 settings of learning rate (0.001, 0.01),
  epochs (50, 200, 500) and dropout (0, 0.5) beats TS on Cora or CiteSeer, even picked on the test nodes (E7b,
  `results/e7b_cagcn_sensitivity.md`). On Squirrel and Chameleon every one of the 12 beats TS (GCN base model, 5 seeds).
* On Squirrel at β = 1 (hub-biased labels) CaGCN is *worse* than TS by +0.009 to +0.010 ECE for all three GNNs
  (GCN and GraphSAGE intervals exclude 0).
* A per-degree-bin temperature lifts standard-CP coverage of the lowest-degree bin on Squirrel at β = 1 to 0.855 to 0.883, from 0.78 to 0.81.
  Mondrian still gives 0.90. I have no tested explanation; one candidate is that per-bin scaling changes the score distributions
  the conformal quantile is computed on, but that is a guess.

Limits: the CaGCN training details are my reading of the paper (see above), and the comparison does not reproduce the paper's
claim of an improvement over TS on Cora, CiteSeer and PubMed. That may come from my choices or from the different protocol.

### Outcome of section 6 (E6)

3 seeds per cell, so only large effects are visible. Selection on validation accuracy unless stated.

1. **Weak.** Tuned GCN confidence minus accuracy: −0.051 at h = 0.1 and −0.018 at h = 0.3. The per-seed values change sign
   (h = 0.1: +0.009, −0.082, −0.080; h = 0.3: +0.050, −0.100, −0.005), and selecting by validation NLL gives +0.004 and −0.001.
   Under-confidence is largely a property of the default recipe (default GCN −0.055 and −0.083; default MLP −0.136, tuned +0.005).
2. **Failed.** Gain from tuning at h = 0.1: MLP +0.005, GCN −0.002, GraphSAGE +0.002, GAT +0.033 (max +0.079). The GAT default is
   unstable at this h (0.363 vs 0.396 tuned), which is probably why.
3. **Held.** GCN − MLP accuracy, default → tuned: −0.204 → −0.211 (h = 0.1), −0.092 → −0.098 (h = 0.3), +0.347 → +0.344 (h = 0.7).
4. **Held.** Tuned GCN at h = 0.7: ECE after TS 0.035 in the lowest-degree bin, 0.010 in the highest.

The configurations chosen by validation accuracy were spread over the grid (most common: weight decay 5e-5 with dropout 0.2, 11 of 36 runs); the default (5e-4, 0.5) was chosen in 2 of 36.
