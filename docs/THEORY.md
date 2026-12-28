# Theory and pre-registered predictions

This file holds what should happen and why, written **before** the experiments it governs were run. It contains no results.
Outcomes are in [RESULTS.md](RESULTS.md); the project overview is in the [README](../README.md).

**How to read this file.** It is organised in six parts (A to F). Part A is the first-order analysis that yields P1 to P4.
Part B explains why degree matters for conformal prediction (C1 to C3). Parts C, E and F were each written before the
corresponding experiment was implemented or run (E5, E6, E7). Part D is the one exception: a mechanism test written after
seeing E5, and labelled as such. Experiments are named E1, E3 to E7 (there is no E2) and predictions P, C, E5-, E6-, E7- followed
by a number. The two tables below define every ID used anywhere in the repository.

## Experiment register

| ID | question | design | defined in | script | raw data | result files | figure |
|---|---|---|---|---|---|---|---|
| **E1** | Where does message passing help or hurt, and is uncertainty equally reliable for every node? | DC-CSBM, h swept over 14 values (0 to 1), MLP / GCN / GraphSAGE / GAT, 5 seeds, random split; per-degree-bin accuracy, ECE, standard CP | Parts A, B | [`run.py --exp e1`](../experiments/run.py) | [e1.jsonl.gz](../results/raw/e1.jsonl.gz) | [overall](../results/e1_overall.csv), [degree bins](../results/e1_degree_bins.csv), [conformal](../results/e1_conformal.csv) | [accuracy](../figures/e1_accuracy_vs_homophily.png), [by degree](../figures/e1_accuracy_by_degree.png), [calibration](../figures/e1_calibration.png) |
| **E3** | What happens under hub-biased labels, and which conformal method fixes it? | DC-CSBM at h = 0.7, β ∈ {0, 1, 2}, 4 models, 10 seeds × 20 calibration re-draws; standard, DAPS, weighted, Mondrian, Mondrian + weights | Part B | [`run.py --exp e3`](../experiments/run.py) | [e3.jsonl.gz](../results/raw/e3.jsonl.gz) | [overall](../results/e3_overall.csv), [conformal](../results/e3_conformal.csv), [summary](../results/e3_summary.csv) | [selection bias](../figures/e3_selection_bias.png) |
| **E4** | Do the E1 and E3 findings transfer to real graphs? | Cora, CiteSeer, PubMed, Chameleon, Squirrel, Actor; β ∈ {0, 1}; 4 models; 10 seeds × 20 re-draws | Parts A, B | [`run.py --exp e4`](../experiments/run.py) | [e4.jsonl.gz](../results/raw/e4.jsonl.gz) | [overall](../results/e4_overall.csv), [degree bins](../results/e4_degree_bins.csv), [conformal](../results/e4_conformal.csv), [summary](../results/e4_summary.csv) | [real graphs](../figures/e4_real_low_degree_coverage.png) |
| **E5** | Does depth erase the low-degree advantage near h\* (follow-up on P4)? | DC-CSBM, h ∈ {0.10, 0.15, 0.70}; MLP and GCN with 1, 2, 3 layers; 20 seeds, paired | Part C | [`run.py --exp e5`](../experiments/run.py) | [e5.jsonl.gz](../results/raw/e5.jsonl.gz) | [depth](../results/e5_depth.csv), [per seed](../results/e5_per_seed.csv), [by degree group](../results/e5_by_degree_group.csv) | [depth](../figures/e5_depth.png) |
| **E5b** | Why do 1- and 3-layer GCNs sit near chance while 2 layers do not? (post hoc mechanism test, not pre-registered) | Logistic regression on Â^k X, k = 0..3, 20 seeds; class-centroid cosine per degree group | Part D | [`parity_diagnostic.py`](../experiments/parity_diagnostic.py) | none (regenerates graphs) | [csv](../results/e5_parity_diagnostic.csv), [md](../results/e5_parity_diagnostic.md) | none |
| **E6** | Do the synthetic findings survive hyperparameter tuning? | DC-CSBM, h ∈ {0.1, 0.3, 0.7}; 4 models; weight decay × dropout grid (9 configurations); 3 seeds; selection on validation data | Part E | [`tuning.py`](../experiments/tuning.py) | [e6.jsonl.gz](../results/raw/e6.jsonl.gz) | [selected configurations](../results/e6_selected.csv) | none |
| **E7** | Is post-hoc calibration enough? Temperature scaling vs CaGCN vs a per-degree-bin temperature | Re-calibrates the saved E1 logits (5 seeds) and E4 logits (10 seeds); ECE per degree bin; conformal coverage after each calibrator | Part F | [`calibrators.py`](../experiments/calibrators.py) | [e7_e1.jsonl.gz](../results/raw/e7_e1.jsonl.gz), [e7_e4.jsonl.gz](../results/raw/e7_e4.jsonl.gz) | [overall](../results/e7_overall.csv), [summary](../results/e7_summary.csv), [degree bins](../results/e7_degree_bins.csv), [conformal](../results/e7_conformal.csv) | [CaGCN vs TS](../figures/e7_cagcn_vs_ts.png) |
| **E7b** | Is the CaGCN result an artefact of the training details the paper leaves open? (exploratory) | GCN base model on Cora, CiteSeer, Squirrel, Chameleon; 12 combinations of learning rate, epochs, dropout; 5 seeds | Part F | [`cagcn_sensitivity.py`](../experiments/cagcn_sensitivity.py) | none (uses saved logits) | [csv](../results/e7b_cagcn_sensitivity.csv), [md](../results/e7b_cagcn_sensitivity.md) | none |

There is no E2: the per-degree analysis is part of E1. The `e1_...`, `e3_...` file names are produced by [`analyze.py`](../experiments/analyze.py); every number in [RESULTS.md](RESULTS.md) can be regenerated with `make figures`. [`results/summary.md`](../results/summary.md) holds the full generated tables.

## Prediction register

| ID | prediction | defined in | tested in |
|---|---|---|---|
| **P1** | GCN accuracy minimum is at h\* ≈ 0.12, not at h = 0 | Part A | E1 |
| **P2** | GCN beats the MLP only for h ≳ 0.39, never on the heterophilous side | Part A | E1, E4 (Actor) |
| **P3** | GraphSAGE is at worst about the MLP, with its minimum at h = 1/C = 0.2, and exploits heterophily | Part A | E1 |
| **P4** | Low-degree nodes are least accurate when homophilous and *most* accurate near h\* | Part A | E1, then E5 |
| **C1** | Standard CP: marginal coverage holds under random splits, coverage per degree bin does not | Part B | E1, E4 |
| **C2** | Hub-biased labels break marginal coverage; weighted CP restores it; Mondrian restores per-bin coverage at a set-size cost | Part B | E3, E4 |
| **C3** | DAPS inherits standard CP's weaknesses under bias | Part B | E3, E4 |
| **E5-1 … E5-5** (H-depth) | A second layer erases the 1-layer low-degree advantage near h\*: five numbered sub-predictions with a decision rule | Part C | E5 |
| **E6-1 … E6-4** | The synthetic findings survive tuning: under-confidence persists, small accuracy gain at h = 0.1, GCN − MLP sign unchanged, low-degree calibration gap at h = 0.7 persists | Part E | E6 |
| **E7-1 … E7-5** | CaGCN keeps accuracy; no gain over TS at h = 0.7; gain on Squirrel for at least 2 of 3 GNNs; does not fix low-degree coverage; descriptive comparison with degree-TS | Part F | E7 |

Outcomes for every ID are in [RESULTS.md](RESULTS.md#predictions-versus-outcomes).

## Part A. Where should a GCN fail? First-order analysis of one aggregation step (P1 to P4)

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

## Part B. Why degree matters for uncertainty quantification (C1 to C3)

**Predictions.**

* **C1.** Under a random split (β = 0) standard split CP has valid *marginal* coverage, but coverage *per degree bin* is not guaranteed.
* **C2.** Under hub-biased labels (β > 0) marginal coverage breaks. Weighted CP restores it, and Mondrian CP restores per-bin coverage, at a price in set size.
* **C3.** DAPS inherits standard CP's weaknesses under bias.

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

## Part C. Follow-up on P4: does depth erase the low-degree advantage? (E5-1 to E5-5)

*Written before experiment E5 was implemented or run. E1 gave, for the 2-layer
GCN, a degree effect (accuracy of the highest minus the lowest degree quintile)
of −0.001 at h = 0.10 and −0.024 ± 0.038 at h = 0.15: the right sign for P4, but
not distinguishable from zero with 5 seeds.*

**Hypothesis (H-depth).** The one-layer analysis of Part A says that near h*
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

**E5-1.** h ∈ {0.10, 0.15}: Δ_1 < 0 with a 95% interval that excludes 0, at both values of h.
**E5-2.** h ∈ {0.10, 0.15}: Δ_1 < Δ_2 (paired difference, 95% interval excluding 0).
**E5-3.** h = 0.70 (control): Δ_L > 0 for L = 1, 2, 3.
**E5-4.** MLP: the interval of Δ includes 0 at every h.
**E5-5.** Secondary, not part of the decision: Δ_3 ≥ Δ_2 at h ∈ {0.10, 0.15}.

**Decision rule.** H-depth is supported if E5-1 and E5-2 both hold at both values of h.
It is rejected if the interval of Δ_1 contains 0 or is positive at either value. In
that case depth is not the explanation, and the next suspect is the degree-homogeneous
assumption of Part A (re-run with `degree_tail=None`). Results are reported in
[RESULTS.md](RESULTS.md) whichever way they fall.

## Part D. Why do 1- and 3-layer GCNs sit near chance while 2 layers do not? (E5b, post hoc)

This was formulated **after** seeing the E5 table, so it is a mechanism test (experiment **E5b**), not a pre-registered prediction.

Idea. One propagation step multiplies the class signal of a degree-d node by kappa(h, d) from Part A,
which for h < 1/C is positive at small d and negative at large d. After k steps the signal scales roughly like
kappa^k, so odd k mixes signs across degrees (one linear read-out cannot fit both) and even k does not.

Test. Replace the network by its propagation operator: logistic regression on A_hat^k X for k = 0..3 (20 seeds),
accuracy by degree group, and the cosine between the class-centroid pattern of A_hat^k X and that of X per group.

Criteria for support, code and numerical results: `experiments/parity_diagnostic.py` (docstring) and [RESULTS.md](RESULTS.md#e5b).

## Part E. Do the findings survive hyperparameter tuning? (E6-1 to E6-4)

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

**E6-1.** Under-confidence of the tuned GCN (mean confidence minus accuracy) is negative at h = 0.1 and h = 0.3.
**E6-2.** Tuning raises test accuracy by less than 0.03 for every model at h = 0.1 (the problem there is the propagation operator,
   Part D, not regularisation).
**E6-3.** The sign of (GCN − MLP) accuracy at each h is the same for the tuned and the default configurations: negative at
   h ∈ {0.1, 0.3}, positive at h = 0.7.
**E6-4.** At h = 0.7 the tuned GCN has higher temperature-scaled ECE in the lowest-degree quintile than in the highest.

**Decision rule.** A finding "survives tuning" if its prediction holds. Any prediction that fails is reported as a
limitation of the fixed-configuration results (see [RESULTS.md](RESULTS.md) and the README limitations).

## Part F. Is post-hoc calibration enough? Temperature scaling versus CaGCN (E7-1 to E7-5, E7b)

*Written before CaGCN was implemented or run. Reference values below come from the existing E1/E4 runs (5 seeds at that time).*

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

**E7-1.** Accuracy of the calibrated predictions is identical to the raw predictions (exact, every run).
**E7-2.** E1, GCN, h = 0.7: the interval of ΔECE includes 0 or lies above 0 (no gain: TS ECE is already 0.011).
**E7-3.** Squirrel, β = 0, each of GCN, SAGE, GAT: ΔECE < 0 with an interval excluding 0, for at least two of the three models.
**E7-4.** Squirrel, β = 1, standard split conformal (APS, α = 0.1) built on CaGCN probabilities: coverage of the lowest-degree
   bin stays at or below 0.87 for each GNN. The reason is that coverage under hub-biased labelling is set by whether the
   calibration nodes are exchangeable with the test nodes, not by which calibrator produced the scores.
**E7-5.** Secondary, descriptive only: CaGCN versus degree-TS.

**Decision rule.** "Post-hoc calibration is enough" is supported only if E7-3 holds and E7-4 fails. If E7-3 fails, a per-node
temperature does not buy anything over TS in this setting. If E7-4 holds, a better calibrator does not replace a
group-conditional conformal method. All outcomes are reported.
