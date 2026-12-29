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
| **E8** | Does Part G explain the sign and size of the coverage failure under hub-biased calibration, and does the failure grow with selection strength? | E3 and E4 models trained on a random split (β = 0) and held fixed; calibration set re-drawn at β' ∈ {0, 0.25, 0.5, 1, 2}, 20 draws; 280 models | Part G | [`selection_theory.py`](../experiments/selection_theory.py), [`analyze_e8.py`](../experiments/analyze_e8.py) | [e8.jsonl.gz](../results/raw/e8.jsonl.gz) | [md](../results/e8_selection_theory.md), [csv](../results/e8_selection_theory_cells.csv) | none |
| **E9** | Are the labelled nodes of public benchmarks biased toward high degree? (descriptive, no prediction) | Public Planetoid splits of Cora, CiteSeer, PubMed; maximum-likelihood β̂ and class-stratified permutation test | [PRIOR_WORK.md](PRIOR_WORK.md), Task 2 note in RESULTS | [`selection_evidence.py`](../experiments/selection_evidence.py) | none | [md](../results/selection_evidence.md), [csv](../results/selection_evidence.csv) | none |
| **E6+ / E6R** | Do the E6 findings survive 10 seeds and tuning on real graphs? | E6 grid with seeds 0-9 (DC-CSBM); Cora, CiteSeer, Chameleon, Squirrel × 4 models × 9 configurations (MLP, GCN, SAGE 5 seeds, GAT 3); conformal coverage under β' = 1 for every configuration | Part H | [`tuning.py`](../experiments/tuning.py), [`tuning_real.py`](../experiments/tuning_real.py), [`analyze_e6r.py`](../experiments/analyze_e6r.py) | [e6.jsonl.gz](../results/raw/e6.jsonl.gz), [e6r.jsonl.gz](../results/raw/e6r.jsonl.gz) | [e6_selected.csv](../results/e6_selected.csv), [e6r_tuning.md](../results/e6r_tuning.md), [e6r_selected.csv](../results/e6r_selected.csv) | none |
| **E10** | Do the coverage findings hold when the model is trained inductively (train+validation subgraph only)? | MLP, GCN, SAGE × Cora, CiteSeer, Chameleon, Squirrel, DC-CSBM n = 3000 and n = 20000; 5 seeds; paired transductive control; calibration re-drawn at β' ∈ {0, 1, 2} | Part I | [`inductive.py`](../experiments/inductive.py), [`analyze_e10.py`](../experiments/analyze_e10.py) | [e10.jsonl.gz](../results/raw/e10.jsonl.gz) | [e10_inductive.md](../results/e10_inductive.md), [e10_inductive_cells.csv](../results/e10_inductive_cells.csv) | none |
| **E11** | Do the selection findings hold on a larger real graph (ogbn-arxiv, 169k nodes)? | MLP, GCN, SAGE; transductive and inductive; β' ∈ {0, 1, 2}; 3 seeds; 200-epoch cap | Part J | [`arxiv.py`](../experiments/arxiv.py), [`analyze_e11.py`](../experiments/analyze_e11.py) | [e11_p0.jsonl.gz](../results/raw/e11_p0.jsonl.gz), [e11_p1.jsonl.gz](../results/raw/e11_p1.jsonl.gz) | [e11_arxiv.md](../results/e11_arxiv.md), [e11_arxiv_cells.csv](../results/e11_arxiv_cells.csv) | none |
| **E12** | Is the official ogbn-arxiv time split hub-biased, and what do its coverage and degree bins look like? (descriptive) | β̂ of the labelled sets; GCN with CP calibrated on 2018 papers, tested on 2019+ | Part J | [`arxiv.py`](../experiments/arxiv.py) | [e12.json](../results/raw/e12.json) | [e11_arxiv.md](../results/e11_arxiv.md) | none |
| **E13** | Does a real, non-random labelling process (labels from earlier years, deployment on later ones) shift the degree mix, can the label-free audit see it, and how much of the coverage gap is a degree effect? | ogbn-arxiv; train and validation from papers up to 2014; calibration windows 2015, 2016, 2017, 2018 and 2015-2018 random (5000 nodes, 20 draws) with and without degree matching to the test papers; test = all 2019 and later papers; MLP, GCN; 3 seeds | Part K | [`arxiv.py e13`](../experiments/arxiv.py), [`analyze_e13.py`](../experiments/analyze_e13.py) | [e13_p0.jsonl.gz](../results/raw/e13_p0.jsonl.gz), [e13_p1.jsonl.gz](../results/raw/e13_p1.jsonl.gz) | [e13_arxiv.md](../results/e13_arxiv.md), [e13_arxiv_cells.csv](../results/e13_arxiv_cells.csv) | [e13_chronological.png](../figures/e13_chronological.png) |
| **E14** | Is assumption A1 (scores depend on a node only through its degree bin) enough? Direct tests: calibration-only post-stratified prediction of test coverage with 1 to 20 groups, within-bin score-degree dependence, and a labelling process that violates A1' (random-walk crawl) | Stored E3/E4 logits (6 real graphs + DC-CSBM h = 0.7; MLP, GCN, SAGE, GAT; seeds 0-4); β' ∈ {0, 0.5, 1, 2}; 20 draws; crawl on 5 graphs × MLP, GCN × 5 seeds | Part L | [`protocol.py`](../experiments/protocol.py), [`analyze_protocol.py`](../experiments/analyze_protocol.py) | [protocol.jsonl.gz](../results/raw/protocol.jsonl.gz) | [protocol.md](../results/protocol.md), [protocol_cells.csv](../results/protocol_cells.csv), [protocol_crawl_cells.csv](../results/protocol_crawl_cells.csv) | [e15_protocol.png](../figures/e15_protocol.png) |
| **E15** | Is there a practical recipe better than "use Mondrian"? Label-free audit + degree-window conformal (`degwindow`) against standard, Mondrian-5 and weighted_fine | Same grid and same pass as E14; 10 evaluation degree bins | Part M | [`protocol.py`](../experiments/protocol.py), [`analyze_protocol.py`](../experiments/analyze_protocol.py) | [protocol.jsonl.gz](../results/raw/protocol.jsonl.gz) | [protocol.md](../results/protocol.md), [protocol_cells.csv](../results/protocol_cells.csv), [protocol_crawl_cells.csv](../results/protocol_crawl_cells.csv) | [e15_protocol.png](../figures/e15_protocol.png) |
| **E16** | Does randomized localized conformal prediction (RLCP, Hore and Barber 2023) with degree as the covariate do better than `degwindow` or Mondrian-5 under hub-biased calibration? | Same grid and same draws as E14/E15 (a replay of `protocol.py` with `rlcp` added; the four earlier methods must reproduce the stored rows exactly) | Part N | [`rlcp_replay.py`](../experiments/rlcp_replay.py) | `results/raw/rlcp.jsonl.gz` | `results/rlcp.md` | |
| **E17** | In a real catalogue where labels exist for best-selling products only (ogbn-products, official sales-rank split), is the labelled set hub-biased, does coverage fail on the long tail, and is it a degree effect? | MLP and one-hop SGC trained on a random part of the top-8% sales ranks; calibrated on the next 1.6% (official validation split); tested on the remaining 90%; 3 seeds, 20 re-draws of 5,000 calibration nodes; random-calibration control | Part O | [`products.py`](../experiments/products.py) | `results/raw/e17.jsonl.gz` | `results/e17_products.md` | |
| **E17b** | (exploratory, not pre-registered) Is the E17 failure a covariate shift in the node features that likelihood-ratio weighting can repair? | Same models, seeds and draws as E17; logistic domain classifier (calibration vs 20,000 random test nodes) on features, degree, or both; weighted conformal prediction | Part O (addendum) | [`products_weighted.py`](../experiments/products_weighted.py) | `results/raw/e17b.jsonl.gz` | `results/e17_products.md` | [`figures/e16_e17_rlcp_products.png`](../figures/e16_e17_rlcp_products.png) |
| **E18** | Why does coverage fail on the ogbn-products long tail, and what repairs it? | Same models, seeds and calibration draws as E17; diagnostics (score uniformity, tail calibration), label-shift and covariate-shift repairs that use only best-seller labels, and a sweep over the number of random long-tail labels | Part P | [`products_diag.py`](../experiments/products_diag.py) | `results/raw/e18.jsonl.gz` | `results/e18_products_diag.md` | |
| **E18b** | (exploratory, not pre-registered) With m random test-tier labels, is it better to refit the temperature on half and set the threshold on the other half? | Same models and seeds; m ∈ {100, 200, 500, 1,000}; 200,000 evaluation nodes | Part P (addendum) | [`products_recal.py`](../experiments/products_recal.py) | `results/raw/e18b.jsonl.gz` | `results/e18_products_diag.md` | [`figures/e18_products_diagnosis.svg`](../figures/e18_products_diagnosis.svg) |
| **E18c** | (exploratory, not pre-registered) Classwise CP with the standard threshold for classes with fewer than 9 calibration nodes | Same models, seeds and draws; 200,000 evaluation nodes | Part P (addendum) | [`products_cw.py`](../experiments/products_cw.py) | `results/raw/e18c.jsonl.gz` | `results/e18_products_diag.md` | [`figures/e18_products_diagnosis.svg`](../figures/e18_products_diagnosis.svg) |

There is no E2: that number was never assigned to an experiment, so the numbering skips it (the per-degree analysis, which one might look for under it, is part of E1). The labels were kept as they are because they appear in file names, figures and results. The `e1_...`, `e3_...` file names are produced by [`analyze.py`](../experiments/analyze.py); every number in [RESULTS.md](RESULTS.md) can be regenerated with `make figures`. [`results/summary.md`](../results/summary.md) holds the full generated tables.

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
| **G-1 … G-4** | Sign of the coverage failure follows the accuracy–degree slope; marginal gap ≤ TV·R; effect nondecreasing in β'; Mondrian restores bin 0 | Part G | E8 |
| **H-1 … H-8** | The E6 findings survive 10 seeds; real-graph tuning leaves GCN − MLP sign, ECE-by-degree sign and the coverage effect unchanged | Part H | E6+, E6R |
| **I-1 … I-5** | The coverage findings hold in the inductive setting | Part I | E10 |
| **J-1 … J-6** | The selection findings hold on ogbn-arxiv in both training settings | Part J | E11, E12 |
| **K-1 … K-4** | Real chronological labelling: audit detects the degree shift (sign: calibration lower than test), coverage gap negative and larger for older windows, degree matching explains under half of it, methods compared descriptively | Part K | E13 |
| **L-1 … L-5** | Post-stratified prediction from calibration data explains at least 80% of the standard-CP gap with 5 groups, finer groups do not hurt; crawl labelling is detected by the audit but degree correction is not sufficient | Part L | E14 |
| **M-1 … M-5** | `degwindow` is valid without selection, has no more full sets than Mondrian, matches its worst-bin coverage, the audit has size and power as stated, and always-on `degwindow` costs at most 2% in set size | Part M | E15 |
| **N-1 … N-5** | RLCP is valid at β' = 0, costs more than 2% set size, does not beat Mondrian-5 or `degwindow` on worst-bin shortfall, avoids full sets, and gets marginal coverage closer to 0.90 than standard CP under strong selection | Part N | E16 |
| **O-1 … O-6** | Sales-rank labelling on ogbn-products: audit rejects with labelled nodes at higher degree, standard CP misses on the long tail with the sign of the sign rule, degree explains under half of it, random calibration restores 0.90 | Part O | E17 |
| **P-1 … P-5** | Products failure is tail miscalibration (APS scores of the true label are not uniform on the tail), not class mix; classwise CP, label-shift weighting and nonlinear covariate weighting do not repair it; a few hundred random tail labels do | Part P | E18 |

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

## Part G. Why hub-biased labelling changes coverage, in which direction, and by how much (G-1 to G-3)

*Written before experiment E8 (dose-response and theory check) was run. It uses the E3/E4 results already seen for β = 0, 1, 2, so the sign statement below is partly a post hoc explanation of those results. The tests in E8 use quantities not yet computed: coverage at β ∈ {0.25, 0.5}, and the bound.*

**Setting.** A fixed trained model. A pool of n nodes is split into calibration and test nodes; each node has a degree bin g ∈ {0, …, B−1} (0 = lowest degree). Write S for the nonconformity score of the *true* label, so a node is covered by the set at threshold q iff S ≤ q. Standard split CP uses the ⌈(1−α)(n_cal+1)⌉-th smallest calibration score.

**Assumptions.**

* **A1 (scores depend on the node only through its bin).** Within a bin the true-label scores of calibration and test nodes are exchangeable draws from a distribution F_g (CDF). This is the "approximately true" assumption already noted in Part B: it ignores dependence through the graph and degree variation inside a bin, and it is a population-level (n → ∞) statement. The finite-sample coverage of a single calibration draw is random with a Beta-type spread, which this part does not model.
* **A2 (selection acts through the bin and favours high degree).** A node of bin g enters the calibration set with probability ρ(g), nondecreasing in g. This holds for the selection rule used here, which draws the calibration nodes without replacement with probability proportional to (deg+1)^β, β ≥ 0. I do not prove monotonicity of the inclusion probability for successive sampling; E8 checks it numerically for every cell.

Let π(g) be the share of pool nodes in bin g. Then the calibration and test bin distributions are π_cal(g) ∝ π(g) ρ(g) and π_test(g) ∝ π(g)(1 − ρ(g)), and F_cal = Σ π_cal(g) F_g, F_test = Σ π_test(g) F_g. In the population limit standard CP uses q* = inf{ q : F_cal(q) ≥ 1−α }.

**Proposition 1 (exact characterisation).** Coverage of bin g on the test nodes is F_g(q*), and marginal test coverage is Σ π_test(g) F_g(q*) = F_test(q*). With continuous scores (the randomised APS score is continuous) F_cal(q*) = 1−α, so the marginal gap equals Σ (π_test − π_cal)(g) F_g(q*).

**Proposition 2 (sign of the failure).**

* (a) If low-degree bins are *harder*, meaning F_g(q) is nondecreasing in g for every q, then q* ≤ q*_test, marginal test coverage is ≤ 1−α, and the lowest-degree bin is covered no better than the test average: F_0(q*) ≤ F_test(q*) ≤ 1−α.
* (b) If low-degree bins are *easier*, meaning F_g(q) is nonincreasing in g, every inequality reverses: coverage is ≥ 1−α overall and the lowest-degree bin is over-covered.

*Proof of (a).* The ratio π_cal(g)/π_test(g) ∝ ρ(g)/(1−ρ(g)) is nondecreasing in g (A2), so π_cal dominates π_test in the likelihood-ratio order and hence stochastically. Since g ↦ F_g(q) is nondecreasing for each q, F_cal(q) = E_{π_cal}[F_g(q)] ≥ E_{π_test}[F_g(q)] = F_test(q) for all q. So {q : F_test(q) ≥ 1−α} ⊆ {q : F_cal(q) ≥ 1−α}, giving q* ≤ q*_test and F_test(q*) ≤ F_test(q*_test) = 1−α. Finally F_0 ≤ F_g for every g implies F_0(q*) ≤ F_test(q*). Part (b) is symmetric. ∎

*What it explains.* The direction of the failure is set by the *direction of the accuracy–degree relationship*, which Part A (P4) already says depends on homophily and the graph: low-degree nodes are harder on homophilous graphs, so hub-biased calibration under-covers them; where low-degree nodes are easier (near h\*, possibly Chameleon), the failure reverses. This is the claim E8 tests on the real graphs.

**Proposition 3 (size of the marginal gap).** With TV = ½ Σ |π_test − π_cal| and R = max_g F_g(q*) − min_g F_g(q*) (the spread of per-bin coverage at the threshold actually used):

    | marginal test coverage − (1−α) |  ≤  TV · R.

*Proof.* Σ_g (π_test − π_cal)(g) = 0, so Σ (π_test − π_cal)(g) F_g(q*) = Σ (π_test − π_cal)(g) (F_g(q*) − c) for any constant c, which is at most TV (max F_g − min F_g) in absolute value. ∎ TV grows with β (the selection ratio ρ/(1−ρ) becomes steeper), and R is the per-bin coverage spread seen under a random split. So the marginal gap is small when either factor is small: at small β, or for models whose coverage does not depend on degree.

**What fixes do, in this language.** Mondrian by bin replaces q* by a per-bin threshold, so coverage of each bin is F_g(q_g) ≥ 1−α under A1 whatever ρ is (finite-sample, given enough calibration nodes in the bin); the cost is the number of calibration nodes per bin, which selection reduces in exactly the bin of interest, and larger sets for hard bins. Weighted CP with weights π_test/π_cal restores the *marginal* guarantee (Tibshirani et al. 2019; for degree-biased node sampling, Lunde 2023) but not per-bin coverage, since F_g(q) differs across bins. A better calibrator changes the F_g but does not remove the dependence of F_g on g.

**Pre-registered predictions (E8).** Cells are (graph, model) pairs; models are trained with a random split (β = 0) and the calibration set is re-drawn with selection exponent β′ ∈ {0.25, 0.5, 1, 2}, 20 draws per model, 10 seeds (E4) or 10 seeds (E3 graph).

* **G-1 (sign).** Let Δc = (coverage of the highest-degree bin) − (coverage of the lowest-degree bin) at β′ = 0. For every cell with |Δc| > 0.02, the sign of (marginal test coverage at β′ ∈ {1, 2}) − (1−α) equals −sign(Δc) whenever the 95% interval over seeds of that difference excludes 0. Success: agreement in at least 90% of such cells; every disagreement is listed.
* **G-2 (bound).** For every cell and β′, the observed |marginal gap| is at most TV·R + 0.01, where TV and R are computed from the realised calibration/test bin shares and per-bin coverage in the same 20 draws. The 0.01 allows for finite calibration size. Success: no violation. The ratio |gap| / (TV·R) is reported as the tightness of the bound.
* **G-3 (dose-response).** For each cell, |marginal gap| and the shortfall of the lowest-bin coverage below the random-split value are nondecreasing in β′ over {0, 0.25, 0.5, 1, 2} up to Monte-Carlo error (a decrease larger than the 95% half-width counts as a violation). Success: no violation in more than 10% of cells.
* **G-4 (fix).** Mondrian by degree keeps the lowest-bin coverage within 0.02 of 1−α at every β′ ≤ 1 on every graph. Failure is reported with the number of calibration nodes in the bin.

**Decision rule.** Part G is "supported" if G-1 and G-2 hold; G-3 and G-4 are reported either way. A violation of G-2 means the proof or assumption A1 is wrong for the data and the proposition is not used in the paper.

## Part H. Do the findings survive tuning on more seeds and on real graphs? (H-1 to H-8)

*Written before the E6 extension (E6+) and the real-graph tuning run (E6R) were run.* Part E used 3 seeds, so its
intervals were wide, and it covered only the synthetic graphs. This part repeats E6 with 10 seeds (seeds 3 to 9 added) and
adds a tuning study on four real graphs.

**Design (E6+).** Exactly the Part E design (h ∈ {0.1, 0.3, 0.7}, four models, 9 configurations of weight decay × dropout,
selection on validation accuracy, ties by validation NLL), now with seeds 0 to 9.

**Design (E6R).** Cora, CiteSeer, Chameleon (deduplicated), Squirrel (deduplicated); the same four models and the same
grid; seeds 0 to 4 for MLP, GCN and SAGE and seeds 0 to 2 for GAT (one GAT run on Squirrel takes about 170 CPU seconds, so the full grid with 5 seeds was too costly; this was decided before any E6R run, after timing one job), each a random 20/10/20/50 split (β = 0) as in E4. GAT is therefore reported descriptively, and no prediction below depends on it. For every trained configuration the script also runs
conformal prediction (APS, α = 0.1, 5 degree bins) with the calibration set re-drawn 20 times under selection β' = 1 (model
fixed), and records standard and Mondrian coverage overall and in the lowest-degree bin. Selection of the configuration is
by validation accuracy, applied afterwards in the analysis, never with test data.

**Pre-registered predictions** (10 seeds: statements use the 95% interval of the paired difference over seeds; 5 seeds for
E6R: sign and size only, and we say so):

* **H-1** (E6-1, re-tested). Tuned GCN confidence minus accuracy is negative at h = 0.1 and h = 0.3, with the 95% interval over
  10 seeds excluding 0. In Part E this was "weak" and sign-unstable, so a failure here is a live possibility; I expect the
  effect to be small.
* **H-2** (E6-2, re-tested). Mean test-accuracy gain from tuning at h = 0.1 is below 0.03 for MLP, GCN and SAGE. GAT is
  expected to exceed 0.03 (its default was unstable in Part E); this expectation is declared in advance, not a post hoc exemption.
* **H-3** (E6-3, re-tested). The sign of GCN − MLP accuracy is the same for default and tuned at each h.
* **H-4** (E6-4, re-tested). At h = 0.7 the tuned GCN has higher temperature-scaled ECE in the lowest-degree bin than in the highest.
* **H-5** (E6R). On each of the four real graphs the sign of mean GCN − MLP accuracy is the same for the default and tuned configurations.
* **H-6** (E6R). Tuning raises mean test accuracy by less than 0.03 for every graph and model except GAT.
* **H-7** (E6R). The sign of (ECE of the lowest-degree bin − ECE of the highest-degree bin) after temperature scaling is the
  same for default and tuned GCN on at least 3 of 4 graphs.
* **H-8** (E6R). Tuning does not remove the degree-selection effect on coverage: for the tuned GCN, the mean bin-0 coverage of
  standard CP at β' = 1 is within 0.01 of the default GCN's on every graph, and on Squirrel it stays at least 0.015 below 0.90.

**Decision rule.** A finding "survives tuning" if its prediction holds; failures are reported as failures. The two parts are
reported separately, because E6+ changes only the number of seeds, and E6R tests new graphs.

## Part I. Is the finding specific to transductive training? (E10, I-1 to I-5)

*Written before E10 was run.* Every earlier experiment is transductive: the model sees the whole graph, with all labels
hidden except the training nodes, at training time. A calibration set that is hub-biased is a different matter if the
model never saw the calibration and test nodes' neighbourhoods. E10 repeats the Part G analysis in an inductive setting.

**Design.** The model is trained on the subgraph induced by the training and validation nodes only (30% of the nodes), with
early stopping on the validation loss inside that subgraph. At inference the full graph is used; calibration and test nodes
are new to the model, which is the "simultaneous inductive" setting in which DAPS says its marginal guarantee is kept. Degree
bins use full-graph degrees, as before. The same random split (β = 0) is also trained transductively with the identical
configuration, so each inductive result has a paired transductive control. Calibration is then re-drawn under β' ∈ {0, 1, 2}
(20 draws, model fixed). Graphs: Cora, CiteSeer, Chameleon, Squirrel, DC-CSBM at h = 0.7 with n = 3000, and the same
generator with n = 20000 (a size check: when E10 was run, no larger real graph could be downloaded, because snap.stanford.edu and the Amazon
and Coauthor graphs on github.com returned HTTP 403 from the build environment, and I did not try to work around that;
the real larger graph, ogbn-arxiv, was added afterwards from a release supplied by the user, see Part J). Models: MLP, GCN, GraphSAGE (GAT left out for cost); 5 seeds.

**Pre-registered predictions.**

* **I-1.** In the inductive setting, marginal standard-CP coverage at β' = 0 is within 0.90 ± 0.01 for every graph and model.
* **I-2.** The sign rule of Part G holds: for cells with |Δc| > 0.02 whose gap at β' ∈ {1, 2} is significant (95% interval over
  seeds excluding 0), sign(gap) = −sign(Δc) in at least 90% of cells.
* **I-3.** On Squirrel the mean bin-0 coverage shortfall of standard CP at β' = 1, for GCN and GraphSAGE, is at least 0.015 in
  the inductive setting as well.
* **I-4.** Mondrian keeps bin-0 coverage within 0.02 of 0.90 at β' = 1 in every cell with at least 30 bin-0 calibration nodes.
* **I-5** (descriptive, no threshold). Inductive accuracy of GCN and GraphSAGE is below the transductive control on every graph,
  because the training graph is sparser. The number of cells in which the sign of Δc differs between the two settings is reported.

**Decision rule.** Predictions that fail are reported as failures. The statement "not specific to transductive splits" is
claimed only if I-1 to I-4 hold; I-5 is not part of the claim.

## Part J. A larger real graph: ogbn-arxiv (E11, E12, J-1 to J-6)

*Written before any ogbn-arxiv model was trained.* The OGB release (169,343 papers, 40 subject classes, 1,166,243 citations, 128-d skip-gram features, official time split: train up to 2017, validation 2018, test 2019 and later) could not be downloaded from the build environment, so the user supplied the unzipped release. The loader ([`load_ogbn_arxiv`](../src/gnnrel/data/real.py)) reads the CSV files directly, symmetrises the citations and removes duplicates (2,315,598 directed edge entries), and the release folder is located through the environment variable `GNNREL_ARXIV_DIR`. The graph is not committed.

**E11 (selection on a larger real graph).** The Part I design, unchanged: random 20/10/20/50 split, MLP, GCN and GraphSAGE (GAT left out), transductive and inductive training with the default configuration, calibration re-drawn under β' ∈ {0, 1, 2} (20 draws), 3 seeds (the cost per run, not the statistics, sets this: so intervals use the t distribution with 2 degrees of freedom, and only large effects can be called significant).

**E12 (a real labelling process, descriptive).** The official time split is a real, non-random labelling process: labelled papers are older. (a) For the training, validation and test papers of the time split, the maximum-likelihood exponent β̂ of P(labelled) ∝ (deg+1)^β against all papers, as in E9 (the age of a paper and its citation count are confounded, so a positive β̂ here is not evidence of hub-targeting). (b) A GCN trained on the time-split training papers, with standard and Mondrian CP calibrated on the 2018 validation papers and evaluated on the 2019-and-later test papers, with per-degree-bin coverage. This mixes temporal shift with degree, so it is reported as an illustration, not a test of Part G.

**Pre-registered predictions (E11).**

* **J-1.** Marginal coverage of standard CP at β' = 0 is within 0.90 ± 0.01 in every model × mode cell.
* **J-2.** Sign rule: for cells with |Δc| > 0.02 whose gap at β' ∈ {1, 2} is significant, sign(gap) = −sign(Δc) (at least 90%). If no cell qualifies, the prediction is reported as untested.
* **J-3.** The bin-0 coverage shortfall at β' = 1 is below 0.015 for every model and mode (the effect sizes of E8 and E10 were above that only on Squirrel).
* **J-4.** Mondrian bin-0 coverage is within 0.02 of 0.90 at β' ≤ 2 in every cell (the lowest-degree bin holds thousands of calibration nodes here, so the small-sample failure seen on Chameleon should not occur).
* **J-5.** The sign of Δc is the same in the transductive and inductive settings in at least 5 of 6 model × mode cells.
* **J-6 (E12, no threshold).** The values of β̂ and the per-bin coverage under the time split are reported; none is predicted. I have no basis for a sign.

**Decision rule.** As in Parts G to I: failures are reported as failures, and a null effect on the one large real graph is reported as such.

**Protocol changes for ogbn-arxiv, fixed before any arxiv model was trained** (after timing: one epoch of the from-scratch GCN takes about 6 s on one CPU core, and the default cap of 500 epochs would take about 50 minutes per model). For E11 and E12 the cap is 200 epochs with patience 20 (validation-NLL early stopping and checkpoint selection as before); all other settings are the defaults. Weighted CP is omitted from E11 (standard and Mondrian only, which is all that J-1 to J-5 use). Training that stops at the cap is likely to be less converged than on the small graphs, so absolute accuracies are not comparable with published ogbn-arxiv numbers; the coverage statements do not depend on convergence, but the sign of Δc could.

## Part K. A real, non-random labelling process: chronological labels on ogbn-arxiv (E13, K-1 to K-4)

*Written before any E13 model was trained and before any E13 number was computed.* Why the design changed from my first idea: E12 found the official time split is not hub-biased (β̂ between −0.13 and 0.16), and a descriptive pass over ogbn-arxiv (papers per year, mean log(1 + degree) per year; no model, no coverage) showed that newer papers have *higher* mean log-degree than older ones (about 1.7 to 1.8 up to 2013, 2.07 in 2016, 2.14 in 2017, 2.17 in 2018, 2.23 in 2019), because citations here are symmetrised and the 2019 papers cite many in-sample papers. So "labels are old, hence labels are high-degree" is false on this graph, and the experiment must not be sold as hub-biased labelling. What it is: a real labelling process (labels exist for the past, the model is deployed on the future) under which the calibration and test degree distributions differ by an amount and in a direction that I measure and did not choose. It also carries a temporal covariate shift that has nothing to do with degree, which is exactly what makes it a test of how much of a real gap the degree mechanism accounts for.

**Design.** Train and validation: papers up to 2014 (41,125; random 70/30; validation does early stopping and temperature scaling). Calibration: 5000 papers drawn uniformly without replacement from one window W ∈ {2015, 2016, 2017, 2018, 2015 to 2018 pooled}; 20 draws per window; the model is fixed. Test: all papers from 2019 on (48,603). Two calibration variants per window: *plain* (uniform within W) and *degree-matched* (successive sampling within W with probability proportional to π_test(g) / π_W(g), g the 20 degree-quantile groups of all nodes, so that the calibration degree mix equals the test mix and only non-degree shift remains). MLP and GCN (GraphSAGE left out for cost), 3 seeds, 200-epoch cap, patience 20 as in Part J. Methods: standard, Mondrian-5, `degwindow`, `weighted_fine`. Recorded per draw: audit statistic, calibration and test coverage, per-degree-bin test coverage, set size, post-stratified predicted test coverage (K = 5 and 20).

**Pre-registered predictions.**

* **K-1.** The audit (two-sided, level 0.01) rejects in 100% of draws for the windows 2015, 2016 and 2017 and in at least 70% for 2018, and in every draw the calibration mean log-degree is below the test mean.
* **K-2.** Standard-CP test coverage is below its calibration coverage (gap < 0) in at least 90% of model × seed × window cells, and |gap| for window 2015 exceeds |gap| for window 2018 in at least 5 of the 6 model × seed pairs.
* **K-3.** Degree matching removes less than half of the gap: median over cells of 1 − |gap_matched| / |gap_plain| is below 0.5. I expect the temporal shift to dominate; a value above 0.8 would be a surprise and would be reported as such.
* **K-4 (descriptive, no threshold).** Marginal and worst-bin test coverage and set size of the four methods per window.

**Decision rule.** The sentence "a real labelling process produces a degree shift the audit detects" needs K-1. The sentence "degree explains the gap" needs the opposite of K-3 and will not be written if K-3 holds. E13 is not used as evidence for hub-biased labelling in any case.

## Part L. Is assumption A1 enough? (E14, L-1 to L-5)

*Written before any E14 number was computed.* Part G's decomposition needs A1: the score distribution of a node depends only on its degree bin. A1 is strong. Two things can be done about it.

**Proposition 1' (exact-degree version, no assumption on scores).** Let A1' hold: whether a node is labelled depends on it only through its exact degree d (labelling is missing-at-random given degree). Fix the model, so scores S_i are fixed functions of the graph. Then the labelled nodes of degree d are a uniformly random subset of the nodes of degree d in the pool, and the unlabelled ones are the complement. Hence, for a fixed threshold q, E[coverage of calibration nodes] = Σ_d π_cal(d) G_d(q) and E[coverage of test nodes] = Σ_d π_te(d) G_d(q), with G_d(q) = P(S ≤ q | degree d) the same function for both, and the gap is Σ_d (π_te(d) − π_cal(d)) G_d(q) exactly (in expectation over the labelling, q fixed). No statement about how scores depend on degree is made. Grouping degrees into bins g and replacing G_d by the bin mean F_g introduces an error bounded by Σ_g δ_g m_g with δ_g = max_{d ∈ g} |G_d(q) − F_g(q)| and m_g = Σ_{d ∈ g} |π_te(d) − π_cal(d)|, so A1 is only an approximation device whose error is measurable. The threshold q is computed from the calibration scores, so the statement for the realised q holds up to a term of order 1/√n_cal; that term is not bounded here and is checked empirically. If labelling depends on anything else than degree (A1' fails), nothing here applies.

**E14a (A1 tested through its consequence).** On the stored logits, for each model and each re-drawn calibration set at β' ∈ {1, 2}, predict the test coverage of standard CP from calibration data only: ĉ_K = Σ_g π_te(g) F̂_g(q̂), F̂_g measured on the calibration nodes of group g, with groups K ∈ {1 (no correction), 2, 5, 10, 20, strata} (strata = merged exact-degree strata with at least 20 calibration nodes). Error err_K = ĉ_K − observed test coverage. Explained fraction EF_K = 1 − |mean err_K| / |mean err_1| per graph × model cell (means over seeds and draws), over cells with |mean err_1| ≥ 0.01.

**E14b (descriptive).** Within each of the 5 degree bins, the Spearman correlation between log-degree and score of the true label (calibration nodes, β' = 0). Reported, no threshold: it shows where A1 is least true.

**E14c (A1' violated on purpose).** Calibration drawn by a random-walk crawl (restart probability 0.1; first n_cal distinct pool nodes visited; [`crawl_calibration`](../src/gnnrel/data/splits.py)), n_cal = 28.6% of the pool as in E8, on Cora, CiteSeer, PubMed, Chameleon, Squirrel with MLP and GCN, 5 seeds, 10 crawls per model.

**Pre-registered predictions.**

* **L-1.** Median EF_5 over qualifying cells is at least 0.80.
* **L-2.** Finer groups do not hurt: median (EF_strata − EF_5) ≥ −0.02 and median (EF_20 − EF_5) ≥ −0.05.
* **L-3 (E14b, descriptive).** Reported; none predicted.
* **L-4.** In E14c the audit rejects uniform labelling (level 0.05) in at least 90% of crawls.
* **L-5.** In E14c Mondrian-5 raises the worst-bin test coverage over standard in at least 70% of cells, and at least one cell keeps Mondrian-5 worst-bin coverage below 0.88 (degree correction does not suffice when labelling depends on graph position).

**Decision rule.** If L-1 fails, the claim "the degree mechanism explains the gap" is withdrawn for the cells where it fails and the paper says that A1 is not sufficient there. If L-5's second half fails (Mondrian-5 restores every cell), the paper says position-based labelling is also handled by degree correction on these graphs, with the caveat that five graphs were tried.

## Part M. A practical recipe better than "use Mondrian"? (E15, M-1 to M-5)

*Written before any E15 number was computed.* Mondrian-5 restores per-bin coverage in 18 of 18 ogbn-arxiv cells (Part J), so a fix is mostly known. What a practitioner lacks is (i) a way to know whether to apply it, which needs no test labels, and (ii) a version that does not return the full label set in sparse bins. Recipe: (1) run the audit (two-sample test on mean log(1 + degree), calibration against test nodes; label-free) at level 0.05; (2) if it rejects, use `degwindow` (threshold from the k nearest calibration nodes in log-degree, k = 10% of the calibration set clipped to [30, 300]), otherwise standard CP. Localized conformal prediction with kernel or window weights is not new (Hore and Barber 2023, read in full; Guan 2023, identified but not read); the contribution here is its use for label-selection bias with a stated audit, not a new method.

**Grid.** The E14a grid (same pass, same draws), β' ∈ {0, 0.5, 1, 2}. Methods: standard, Mondrian-5, `degwindow`, `weighted_fine`, audit-gated `degwindow`. Evaluation bins: 10 degree-quantile groups of all nodes (finer than the 5 Mondrian uses, so Mondrian is not graded on its own bins). Worst-bin coverage = minimum over the 10 bins of the draw-averaged bin coverage (averaging before the minimum limits the min-of-noisy-bins bias). Full-set rate = share of test nodes whose set contains every class.

**Pre-registered predictions.**

* **M-1.** At β' = 0 `degwindow` has marginal test coverage within 0.90 ± 0.01 in at least 90% of graph × model cells.
* **M-2.** `degwindow` has a full-set rate no higher than Mondrian-5's in every cell where Mondrian-5's exceeds 0.01, and strictly lower on Chameleon and Squirrel at β' = 2.
* **M-3.** `degwindow` worst-bin coverage is at least Mondrian-5's minus 0.005 in at least 75% of cells at β' ∈ {1, 2}.
* **M-4.** Audit false-alarm rate at β' = 0 is at most 0.07 pooled over cells; power at β' = 1 is at least 0.9 in cells with at least 500 calibration nodes.
* **M-5.** At β' = 0, mean set size of always-on `degwindow` is at most 2% above standard CP's in at least 75% of cells.

**Decision rule.** The paper recommends `degwindow` over Mondrian-5 only if, at β' ∈ {1, 2}, (a) it reduces mean worst-bin shortfall (0.90 − worst-bin coverage, floored at 0) by at least 0.005 with a 95% interval over graph × model cells excluding 0, or M-2 holds with at least one strict case, and (b) its mean set size is not more than 2% larger, and (c) M-1 holds. Otherwise the paper recommends Mondrian with a minimum-count rule and states that no better recipe was found. The audit is reported on its own merits either way (M-4).

## Part N. Randomized localized conformal prediction as a baseline (E16, N-1 to N-5)

*Written before any RLCP number was computed.* Part M's `degwindow` is the deterministic form of localized conformal prediction (baseLCP). Hore and Barber (2023, read in full) show that baseLCP can lose marginal validity and that drawing a random localization centre restores it. A reviewer will therefore ask for the randomized version. **Method as defined in their Section 3.** Covariate x = log(1 + degree). Kernel H(x, x') = Gaussian density in x' with mean x and standard deviation h. For a test node with covariate x_t, draw x̃ ~ H(x_t, ·) independently per test node; weights w̃_i = H(x_i, x̃) for calibration nodes and w̃_t = H(x_t, x̃) for the test node, normalised to sum to one over the n + 1 points; the threshold is the (1 − α) quantile of Σ w̃_i δ(s_i) + w̃_t δ(+∞); the set is {y : s(x_t, y) ≤ threshold}. This is the unsmoothed version (conservative; their Appendix B adds a smoothing step for exact coverage, which we do not implement, so over-coverage is expected and set sizes are not directly comparable with `degwindow`'s).

**Choices the paper leaves open, fixed here.** Bandwidth h is set per draw, from label-free data only, so that the effective sample size (Σw)² / Σw² of the calibration weights reaches the `degwindow` window size k (see the amendment below for the exact rule) (10% of the calibration set clipped to [30, 300]); bisection on log h. Their own experiments use an effective sample size of 50; matching `degwindow`'s k keeps the two at the same level of localisation. The random centres use a separate generator, so the other four methods see the same random stream as in E14/E15 and must reproduce the stored rows exactly (this is checked first; if it fails, the replay is discarded and the cause reported). The weighted quantile is evaluated on a grid of 1,024 centre values spanning the observed range of x ± 4h, each test node's x̃ being snapped to the nearest grid value for the *calibration* weights only (the test weight w̃_t uses the exact x̃); a unit test compares this with the exact computation on small problems.

**Amendment to the bandwidth rule (made after implementing, before any E16 grid run, on a synthetic toy only).** The rule above, on the *mean* effective sample size, collapses to the smallest allowed bandwidth whenever many nodes share one degree: a degree-1 node already has hundreds of tied calibration neighbours, so the mean reaches the target at h → 0 and rare high degrees get no weight (11% infinite thresholds on a toy with a heavy-tailed degree distribution; reproduced at n_cal = 3,000). Replaced by: the smallest h at which at least 90% of 200 probe test nodes (each with its own random centre) have effective sample size at least k. The grid is made fine enough that its spacing is at most h/4 (at most 4,096 values). On the toy the grid and exact computations agree on 97% of thresholds and on the mean threshold to four decimals; this is unit-tested.

**Grid.** E14/E15 grid, β' ∈ {0, 0.5, 1, 2}, methods standard, Mondrian-5, `degwindow`, `rlcp`; 10 evaluation bins; worst-bin and full-set definitions as in Part M.

**Pre-registered predictions.**

* **N-1.** At β' = 0, RLCP marginal coverage is at least 0.895 in at least 90% of cells (validity; the guarantee is ≥ 0.90 in expectation).
* **N-2.** At β' = 0, RLCP's mean set size exceeds standard CP's by more than 2% in at least 75% of cells (the unsmoothed method is conservative).
* **N-3.** At β' ∈ {1, 2}, RLCP does *not* beat Mondrian-5 on worst-bin shortfall: the mean of (Mondrian-5 shortfall − RLCP shortfall) over cells is below 0.005, and the 95% bootstrap interval contains 0 or lies below it. Same statement against `degwindow`.
* **N-4.** RLCP's full-set rate is no higher than Mondrian-5's in at least 75% of cells where Mondrian-5's exceeds 0.01 (a Gaussian kernel never runs out of calibration data).
* **N-5.** At β' = 2, in cells where standard CP's marginal coverage is more than 0.01 from 0.90, RLCP's is closer to 0.90 in at least 75% of them.

**Decision rule.** RLCP replaces `degwindow` in the recommended recipe only if it reduces mean worst-bin shortfall against both Mondrian-5 and `degwindow` by at least 0.005 with intervals excluding 0 *and* its mean set size is within 2% of Mondrian-5's. Otherwise it is reported as a baseline and the recommendation stays as in Part M. Either way the paper states that the audit, not the localisation, is the part that is specific to selection bias.


## Part O. A real catalogue where labels exist for best-selling products only (E17, O-1 to O-6)

*Written before any ogbn-products number, including its degrees, was computed.* The Open Graph Benchmark split ogbn-products by sales rank: the top 8% of products are the training set, the next 1.6% validation and the remaining 90% test (Hu et al. 2020, read in full; they call it a more realistic and challenging split than random assignment). The OGB paper makes no statement about degree. This is the closest real labelling process I have found that is documented, non-random and fully labelled, so coverage on the unlabelled part can actually be measured. It is not a clean test of hub-biased selection: sales rank may shift the class mix and the score distribution through channels other than degree (a class-prior difference between the training and test tiers is plausible; I have not measured it before writing this).

**Data and models.** Mirror of the OGB archive on Hugging Face (`zkchen/OGBProducts`, an unofficial copy; node, edge and class counts were compared with the OGB documentation before use. Correction made after the run: the split sizes were not compared with OGB's own files, they only sum to the node count). Node features (100-d), labels (47 classes), edges, official sales-rank split. Models: MLP on node features and a one-hop SGC (logistic head on the mean of a node's own and neighbours' features), because full-batch GCN on 62M edges does not fit in 7 GB; 3 seeds. Training: a random 70% of the official training nodes; temperature scaling on the other 30%. **Calibration set:** 5,000 nodes drawn at random from the official validation split (the labelled tier next to the training tier), 20 re-draws per seed. **Test set:** all official test nodes (the long tail). **Control:** 5,000 nodes drawn at random from the official test nodes and removed from the test set, same draws. Score APS (randomised), α = 0.1. Degrees from the raw edge list.

**Pre-registered predictions.**

* **O-1.** The label-free audit rejects at 0.05 in at least 95% of draws, and the calibration nodes have the higher mean log(1 + degree).
* **O-2.** Standard CP's test coverage differs from 0.90 by more than 0.01 for both models (mean over draws and seeds).
* **O-3.** If accuracy increases with degree among test nodes (Spearman ρ between degree and correctness greater than 0.05), the standard-CP coverage on the test set is below 0.90; if ρ is below −0.05 it is above 0.90 (the sign rule of Part G). If |ρ| ≤ 0.05 no sign is predicted.
* **O-4.** Degree explains less than half of the standard-CP gap: the explained fraction EF_5 of the post-stratified predictor (Part L definition, 5 degree bins, from calibration data only) is below 0.5 for both models. This is stated against the Part L result (median 0.73 on synthetic-and-citation graphs), because sales rank plausibly acts through other channels.
* **O-5.** Control: random calibration gives test coverage within 0.90 ± 0.01 for both models.
* **O-6.** Descriptive, no threshold: Mondrian-5, `degwindow` and RLCP (if E16 shows it to be usable) worst-bin coverage on the 10 degree bins, and their set sizes, next to standard CP's.

**What would count as a failure of the paper's story.** If O-1 fails (no degree difference) then sales-rank labelling is not hub-biased on this graph and the paper has no real-world example of the mechanism. If O-1 holds but O-2 fails, hub-biased labelling occurs in the wild but does not break coverage here. Both would be reported as such.

**Addendum (E17b, written after seeing the E17 coverage numbers; exploratory, no prediction was registered).** The first E17 results showed a coverage failure of about 0.10 that degree does not explain (O-4). To ask whether it is a covariate shift in the node features, the same models and calibration draws were re-run with weighted conformal prediction (Tibshirani et al. 2019) using a density ratio from a logistic domain classifier, fitted on the calibration nodes (label 1) against 20,000 random test nodes (label 0) with an L2 penalty of 0.01, on (a) the 100 node features, (b) log-degree, (c) both. The classifier is linear; a nonlinear shift in the features could escape it, so a null result limits only what a linear weighting can repair. The re-run model must reproduce E17's per-draw standard-CP coverage exactly (it does, to the last digit, all 120 draws).

## Part P. Why does coverage fail on the ogbn-products long tail, and what repairs it? (E18, P-1 to P-5)

*Written after E17 and E17b were run and read, before any E18 number was computed. The E17 outcome (coverage 0.80 and 0.78, degree explains little) is known; the predictions below are guesses made on that knowledge and on the argument in the next paragraph. Every quantity that uses test-tier labels is an oracle diagnostic, not a method.*

**An identity that locates the failure.** With the randomised APS score, if the model's probabilities are correct for a population (the label is drawn from them), the score of the true label is uniform on (0, 1), whatever the input. So split conformal's threshold on a population where the model is calibrated is about 1 − α, and its coverage on another population is the value at that threshold of the CDF F_tail of the true-label score there. Coverage fails by 0.10 exactly when F_tail(q) = 0.80, so the failure is the same as the model being miscalibrated on the long tail, in the specific sense that the true-label scores there are not uniform. This is an identity for the score, not a finding. What it does change is the question: not "which feature shift", but "can anything that uses only best-seller labels learn the tail's F_tail?" Without an assumption that ties the tail's P(y | x) to the best sellers', nothing can (the usual necessity of the covariate-shift assumption; stated here from general knowledge, not from a source I have re-read).

**Hypotheses.** H1: the failure is mostly a shift in the class mix (total-variation distance 0.17 between the validation and test tiers). H2: it is mostly miscalibration within classes, with the model overconfident on the tail, so that class mix is secondary.

**Quantities (all per draw, seed and model; same models, seeds and 20 calibration draws of 5,000 validation-tier nodes as E17, checked by reproducing E17's standard-CP coverage in every draw).**

* *Uniformity.* Kolmogorov–Smirnov distance to U(0,1) of the true-label score on (a) the 5,000 calibration nodes' tier (all validation nodes), (b) the whole test tier.
* *Calibration.* Top-label expected calibration error (15 equal-width bins) on the validation tier and on the test tier; the NLL-optimal temperature on the test tier (oracle) against the temperature fitted on the held-out training tier.
* *Classwise CP* (uses calibration labels only; threshold per true class from the calibration nodes of that class, +∞ when a class has fewer than 9 calibration nodes). Removes any class-prior shift by construction.
* *Oracle label-shift weighting* (uses the test tier's class frequencies; not a method). Weighted CP with weights p_test(c) / p_cal(c), calibration prior with add-one smoothing.
* *Nonlinear covariate weighting* (uses calibration labels and unlabelled test features only). A one-hidden-layer MLP domain classifier (32 units, weight decay 1e-3, 100 full-batch Adam steps), cross-fitted over two halves of the calibration set against two halves of 20,000 random test nodes, on (a) the 100 features and log-degree, (b) the model's confidence summaries only (largest probability, entropy, log-degree). Weighted CP as in E17b.
* *Label budget.* Standard CP calibrated on m random test-tier nodes (removed from the test set), m ∈ {50, 100, 200, 500, 1,000, 5,000}.

**Pre-registered predictions** (means over the 20 draws and 3 seeds, per model; a prediction holds if it holds for both models).

* **P-1.** The true-label score is close to uniform on the validation tier (KS < 0.03) and far from it on the test tier (KS above three times the validation value).
* **P-2.** The model is overconfident on the test tier: top-label ECE on the test tier is at least three times that on the validation tier, and the test-tier NLL-optimal temperature exceeds the fitted one.
* **P-3.** H2, not H1: both classwise CP and oracle label-shift weighting leave test coverage below 0.85.
* **P-4.** No method that uses only best-seller labels repairs it: both nonlinear covariate weightings leave coverage below 0.85. (A result at or above 0.88 for either would be reported as a fix and examined for how much it depends on the 20,000 unlabelled test nodes the domain classifier uses.)
* **P-5.** Random tail labels repair it, with finite-sample slack: for m ≥ 200 the mean coverage is within 0.90 ± 0.01 and the 5th-percentile coverage over the 60 draws per model is at least 0.86; set sizes are reported without a prediction.

**What would count as a failure of the explanation.** If P-3 fails because classwise CP or label-shift weighting reaches 0.88, class mix is the cause, which would also give a label-free-at-test-time repair. If P-1 or P-2 fails, the failure is not simple tail miscalibration and the identity above would be a poor description of it. All outcomes are reported either way.

**Addendum (written after E18 was run and read; the three items below are exploratory and had no registered prediction).**

* *Class-support facts, computed from the labels after seeing the E18 numbers:* the validation tier contains 34 of the 47 classes, the training tier 42; classes absent from the training tier hold 1.6% of the test tier (class 42 alone: 32,500 nodes), classes absent from the validation tier 1.6%; class 12 is 5.8% of the test tier and 1.3% of the validation tier.
* **E18b.** Spend m random test-tier labels either (a) all on the conformal threshold, or (b) half to refit the temperature and half to set the threshold, m ∈ {100, 200, 500, 1,000}. Evaluation on 200,000 random test-tier nodes disjoint from the labelled ones, with an independent draw of the APS randomisation.
* **E18c.** Classwise CP in which classes with fewer than 9 calibration nodes use the standard-CP threshold in place of +∞ (the null-cluster rule of Ding et al. 2023), the other classes their own threshold. Same evaluation as E18b.
