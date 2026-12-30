# Results and findings

This file lists every result of the project in one place: the experiments, the predictions and what happened to each, the main findings, and all figures. Every table and figure links to the file it comes from. Derivations and the pre-registered predictions are in [THEORY.md](THEORY.md); the project overview and setup are in the [README](../README.md). The full machine-generated tables are in [`results/summary.md`](../results/summary.md); everything here can be regenerated with `make figures`.

## Contents

- [Experiments](#experiments)
- [Predictions versus outcomes](#predictions-versus-outcomes)
- [Main findings](#main-findings)
- [What did not hold up](#what-did-not-hold-up)
- [Results by experiment](#results-by-experiment): [E1](#e1) · [E3](#e3) · [E4](#e4) · [E5](#e5) · [E5b](#e5b) · [E6](#e6) · [E7](#e7) · [E7b](#e7b) · [E6+/E6R](#e6plus) · [E8](#e8) · [E10](#e10) · [E11/E12](#e11) · [E13](#e13) · [E14/E15](#e14) · [E16](#e16) · [E17](#e17) · [E18](#e18) · [E9](#e9)
- [Protocol notes](#protocol-notes)
- [File index](#file-index)

## Experiments

There is no E2: that number was never assigned to an experiment (the per-degree analysis is part of E1). Each experiment is defined, with its design and the part of THEORY.md that motivates it, in the table below; the same table is in [THEORY.md](THEORY.md#experiment-register).

| ID | question | design | defined in | script | raw data | result files | figure |
|---|---|---|---|---|---|---|---|
| **E1** | Where does message passing help or hurt, and is uncertainty equally reliable for every node? | DC-CSBM, h swept over 14 values (0 to 1), MLP / GCN / GraphSAGE / GAT, 5 seeds, random split; per-degree-bin accuracy, ECE, standard CP | Parts A, B | [`run.py --exp e1`](../experiments/run.py) | [e1.jsonl.gz](../results/raw/e1.jsonl.gz) | [overall](../results/e1_overall.csv), [degree bins](../results/e1_degree_bins.csv), [conformal](../results/e1_conformal.csv) | [accuracy](../figures/e1_accuracy_vs_homophily.svg), [by degree](../figures/e1_accuracy_by_degree.svg), [calibration](../figures/e1_calibration.svg) |
| **E3** | What happens under hub-biased labels, and which conformal method fixes it? | DC-CSBM at h = 0.7, β ∈ {0, 1, 2}, 4 models, 10 seeds × 20 calibration re-draws; standard, DAPS, weighted, Mondrian, Mondrian + weights | Part B | [`run.py --exp e3`](../experiments/run.py) | [e3.jsonl.gz](../results/raw/e3.jsonl.gz) | [overall](../results/e3_overall.csv), [conformal](../results/e3_conformal.csv), [summary](../results/e3_summary.csv) | [selection bias](../figures/e3_selection_bias.svg) |
| **E4** | Do the E1 and E3 findings transfer to real graphs? | Cora, CiteSeer, PubMed, Chameleon, Squirrel, Actor; β ∈ {0, 1}; 4 models; 10 seeds × 20 re-draws | Parts A, B | [`run.py --exp e4`](../experiments/run.py) | [e4.jsonl.gz](../results/raw/e4.jsonl.gz) | [overall](../results/e4_overall.csv), [degree bins](../results/e4_degree_bins.csv), [conformal](../results/e4_conformal.csv), [summary](../results/e4_summary.csv) | [real graphs](../figures/e4_real_low_degree_coverage.svg) |
| **E5** | Does depth erase the low-degree advantage near h\* (follow-up on P4)? | DC-CSBM, h ∈ {0.10, 0.15, 0.70}; MLP and GCN with 1, 2, 3 layers; 20 seeds, paired | Part C | [`run.py --exp e5`](../experiments/run.py) | [e5.jsonl.gz](../results/raw/e5.jsonl.gz) | [depth](../results/e5_depth.csv), [per seed](../results/e5_per_seed.csv), [by degree group](../results/e5_by_degree_group.csv) | [depth](../figures/e5_depth.svg) |
| **E5b** | Why do 1- and 3-layer GCNs sit near chance while 2 layers do not? (post hoc mechanism test, not pre-registered) | Logistic regression on Â^k X, k = 0..3, 20 seeds; class-centroid cosine per degree group | Part D | [`parity_diagnostic.py`](../experiments/parity_diagnostic.py) | none (regenerates graphs) | [csv](../results/e5_parity_diagnostic.csv), [md](../results/e5_parity_diagnostic.md) | none |
| **E6** | Do the synthetic findings survive hyperparameter tuning? | DC-CSBM, h ∈ {0.1, 0.3, 0.7}; 4 models; weight decay × dropout grid (9 configurations); 3 seeds; selection on validation data | Part E | [`tuning.py`](../experiments/tuning.py) | [e6.jsonl.gz](../results/raw/e6.jsonl.gz) | [selected configurations](../results/e6_selected.csv) | none |
| **E7** | Is post-hoc calibration enough? Temperature scaling vs CaGCN vs a per-degree-bin temperature | Re-calibrates the saved E1 logits (5 seeds) and E4 logits (10 seeds); ECE per degree bin; conformal coverage after each calibrator | Part F | [`calibrators.py`](../experiments/calibrators.py) | [e7_e1.jsonl.gz](../results/raw/e7_e1.jsonl.gz), [e7_e4.jsonl.gz](../results/raw/e7_e4.jsonl.gz) | [overall](../results/e7_overall.csv), [summary](../results/e7_summary.csv), [degree bins](../results/e7_degree_bins.csv), [conformal](../results/e7_conformal.csv) | [CaGCN vs TS](../figures/e7_cagcn_vs_ts.svg) |
| **E7b** | Is the CaGCN result an artefact of the training details the paper leaves open? (exploratory) | GCN base model on Cora, CiteSeer, Squirrel, Chameleon; 12 combinations of learning rate, epochs, dropout; 5 seeds | Part F | [`cagcn_sensitivity.py`](../experiments/cagcn_sensitivity.py) | none (uses saved logits) | [csv](../results/e7b_cagcn_sensitivity.csv), [md](../results/e7b_cagcn_sensitivity.md) | none |
| **E8** | Does Part G explain the sign and size of the coverage failure under hub-biased calibration, and does the failure grow with selection strength? | E3 and E4 models trained on a random split (β = 0) and held fixed; calibration set re-drawn at β' ∈ {0, 0.25, 0.5, 1, 2}, 20 draws; 280 models | Part G | [`selection_theory.py`](../experiments/selection_theory.py), [`analyze_e8.py`](../experiments/analyze_e8.py) | [e8.jsonl.gz](../results/raw/e8.jsonl.gz) | [md](../results/e8_selection_theory.md), [csv](../results/e8_selection_theory_cells.csv) | none |
| **E9** | Are the labelled nodes of public benchmarks biased toward high degree? (descriptive, no prediction) | Public Planetoid splits of Cora, CiteSeer, PubMed; maximum-likelihood β̂ and class-stratified permutation test | [PRIOR_WORK.md](PRIOR_WORK.md), Task 2 note in RESULTS | [`selection_evidence.py`](../experiments/selection_evidence.py) | none | [md](../results/selection_evidence.md), [csv](../results/selection_evidence.csv) | none |
| **E6+ / E6R** | Do the E6 findings survive 10 seeds and tuning on real graphs? | E6 grid with seeds 0-9 (DC-CSBM); Cora, CiteSeer, Chameleon, Squirrel × 4 models × 9 configurations (MLP, GCN, SAGE 5 seeds, GAT 3); conformal coverage under β' = 1 for every configuration | Part H | [`tuning.py`](../experiments/tuning.py), [`tuning_real.py`](../experiments/tuning_real.py), [`analyze_e6r.py`](../experiments/analyze_e6r.py) | [e6.jsonl.gz](../results/raw/e6.jsonl.gz), [e6r.jsonl.gz](../results/raw/e6r.jsonl.gz) | [e6_selected.csv](../results/e6_selected.csv), [e6r_tuning.md](../results/e6r_tuning.md), [e6r_selected.csv](../results/e6r_selected.csv) | none |
| **E10** | Do the coverage findings hold when the model is trained inductively (train+validation subgraph only)? | MLP, GCN, SAGE × Cora, CiteSeer, Chameleon, Squirrel, DC-CSBM n = 3000 and n = 20000; 5 seeds; paired transductive control; calibration re-drawn at β' ∈ {0, 1, 2} | Part I | [`inductive.py`](../experiments/inductive.py), [`analyze_e10.py`](../experiments/analyze_e10.py) | [e10.jsonl.gz](../results/raw/e10.jsonl.gz) | [e10_inductive.md](../results/e10_inductive.md), [e10_inductive_cells.csv](../results/e10_inductive_cells.csv) | none |
| **E11** | Do the selection findings hold on a larger real graph (ogbn-arxiv, 169k nodes)? | MLP, GCN, SAGE; transductive and inductive; β' ∈ {0, 1, 2}; 3 seeds; 200-epoch cap | Part J | [`arxiv.py`](../experiments/arxiv.py), [`analyze_e11.py`](../experiments/analyze_e11.py) | [e11_p0.jsonl.gz](../results/raw/e11_p0.jsonl.gz), [e11_p1.jsonl.gz](../results/raw/e11_p1.jsonl.gz) | [e11_arxiv.md](../results/e11_arxiv.md), [e11_arxiv_cells.csv](../results/e11_arxiv_cells.csv) | none |
| **E12** | Is the official ogbn-arxiv time split hub-biased, and what do its coverage and degree bins look like? (descriptive) | β̂ of the labelled sets; GCN with CP calibrated on 2018 papers, tested on 2019+ | Part J | [`arxiv.py`](../experiments/arxiv.py) | [e12.json](../results/raw/e12.json) | [e11_arxiv.md](../results/e11_arxiv.md) | none |
| **E13** | Does a real, non-random labelling process (labels from earlier years, deployment on later ones) shift the degree mix, can the label-free audit see it, and how much of the coverage gap is a degree effect? | ogbn-arxiv; train and validation from papers up to 2014; calibration windows 2015 to 2018 (5000 papers, 20 draws; plain and degree-matched to the test papers); test = papers from 2019 on; MLP, GCN; 3 seeds | Part K | [`arxiv.py e13`](../experiments/arxiv.py), [`analyze_e13.py`](../experiments/analyze_e13.py) | [e13_p0.jsonl.gz](../results/raw/e13_p0.jsonl.gz), [e13_p1.jsonl.gz](../results/raw/e13_p1.jsonl.gz) | [e13_arxiv.md](../results/e13_arxiv.md), [e13_arxiv_cells.csv](../results/e13_arxiv_cells.csv) | [e13_chronological.svg](../figures/e13_chronological.svg) |
| **E14** | Is assumption A1 enough? Calibration-only post-stratified prediction of the test coverage with 2 to 20 groups, within-bin score-degree dependence, and random-walk (crawl) labelling that violates A1' | Stored E3/E4 logits (6 real graphs + DC-CSBM, 4 models, seeds 0 to 4); β' ∈ {0, 0.5, 1, 2}; 20 draws; crawl on 5 graphs × MLP, GCN × 5 seeds × 10 crawls | Part L | [`protocol.py`](../experiments/protocol.py), [`analyze_protocol.py`](../experiments/analyze_protocol.py) | [protocol.jsonl.gz](../results/raw/protocol.jsonl.gz) | [protocol.md](../results/protocol.md), [protocol_cells.csv](../results/protocol_cells.csv), [protocol_crawl_cells.csv](../results/protocol_crawl_cells.csv) | [e15_protocol.svg](../figures/e15_protocol.svg) |
| **E15** | Is there a practical recipe better than "use Mondrian"? Label-free audit plus degree-window conformal against standard, Mondrian-5 and fine-strata weighting | Same pass and draws as E14; 10 evaluation degree bins | Part M | [`protocol.py`](../experiments/protocol.py), [`analyze_protocol.py`](../experiments/analyze_protocol.py) | [protocol.jsonl.gz](../results/raw/protocol.jsonl.gz) | [protocol.md](../results/protocol.md) | [e15_protocol.svg](../figures/e15_protocol.svg) |
| **E16** | Does randomized localized conformal prediction (RLCP, Hore and Barber 2023) with degree as the covariate do better than `degwindow` or Mondrian-5 under hub-biased calibration? | Same grid and same draws as E14/E15 (a replay of `protocol.py` with `rlcp` added; the four earlier methods must reproduce the stored rows exactly) | Part N | [`rlcp_replay.py`](../experiments/rlcp_replay.py) | `results/raw/rlcp.jsonl.gz` | `results/rlcp.md` | |
| **E17** | In a real catalogue where labels exist for best-selling products only (ogbn-products, official sales-rank split), is the labelled set hub-biased, does coverage fail on the long tail, and is it a degree effect? | MLP and one-hop SGC trained on a random part of the top-8% sales ranks; calibrated on the next 1.6% (official validation split); tested on the remaining 90%; 3 seeds, 20 re-draws of 5,000 calibration nodes; random-calibration control | Part O | [`products.py`](../experiments/products.py) | `results/raw/e17.jsonl.gz` | `results/e17_products.md` | |
| **E17b** | (exploratory, not pre-registered) Is the E17 failure a covariate shift in the node features that likelihood-ratio weighting can repair? | Same models, seeds and draws as E17; logistic domain classifier (calibration vs 20,000 random test nodes) on features, degree, or both; weighted conformal prediction | Part O (addendum) | [`products_weighted.py`](../experiments/products_weighted.py) | `results/raw/e17b.jsonl.gz` | `results/e17_products.md` | [`figures/e16_e17_rlcp_products.svg`](../figures/e16_e17_rlcp_products.svg) |
| **E18** | Why does coverage fail on the ogbn-products long tail, and what repairs it? (E18b and E18c are exploratory, not pre-registered) | Same models, seeds and draws as E17; score uniformity and tail calibration, label-shift, classwise and covariate-shift corrections that use only best-seller labels, and a sweep over the number of random long-tail labels | Part P | [`products_diag.py`](../experiments/products_diag.py), [`products_recal.py`](../experiments/products_recal.py), [`products_cw.py`](../experiments/products_cw.py) | `results/raw/e18.jsonl.gz`, `e18b.jsonl.gz`, `e18c.jsonl.gz` | `results/e18_products_diag.md` | [`figures/e18_products_diagnosis.svg`](../figures/e18_products_diagnosis.svg) |

There is no E2: that number was never assigned to an experiment, so the numbering skips it (the per-degree analysis, which one might look for under it, is part of E1). The labels were kept as they are because they appear in file names, figures and results. The `e1_...`, `e3_...` file names are produced by [`analyze.py`](../experiments/analyze.py); every number in [RESULTS.md](RESULTS.md) can be regenerated with `make figures`. [`results/summary.md`](../results/summary.md) holds the full generated tables.

## Predictions versus outcomes

The prediction IDs are defined in [THEORY.md](THEORY.md#prediction-register). P1 to P4 and C1 to C3 were derived before the E1/E3/E4 grid was run; E5-x, E6-x and E7-x were each written down before their experiment was implemented or run.

| prediction | result |
|---|---|
| **P1** GCN accuracy minimum at h\* ≈ 0.12, not at h = 0 | **AGREED:** argmin ∈ {0.10, 0.15} in all seeds; accuracy recovers to 0.45 at h = 0 |
| **P2** GCN beats MLP only for h ≳ 0.39; never on the heterophilous side | **AGREED:** crossover between h = 0.3 (0.525 vs 0.615) and h = 0.4 (0.677 vs 0.615); GCN < MLP for all h ≤ 0.3 |
| **P3** GraphSAGE ≈ MLP at worst, minimum at h = 1/C = 0.2, exploits heterophily | **AGREED:** minimum at 0.2 (0.596; MLP 0.615); 0.730 at h = 0 |
| **P4** low-degree nodes least accurate when homophilous, *most* accurate near h\* | **PARTLY AGREED:** first half confirmed strongly. Reversal not significant with 5 seeds (E1), small but significant with 20 seeds (E5, 2-layer GCN, h = 0.10 and 0.15) |
| **E5-1 … E5-5** (H-depth, pre-registered after E1, [THEORY.md Part C](THEORY.md#part-c-follow-up-on-p4-does-depth-erase-the-low-degree-advantage-e5-1-to-e5-5)): a second layer erases the 1-layer reversal | **MIXED:** AGREED at h = 0.15, not at h = 0.10; the secondary prediction (3 layers ≥ 2 layers) failed. Not supported as stated and not rejected |
| **C1** Standard CP: marginal coverage holds under random splits, conditional coverage by degree does not | **AGREED:** see [E1](#e1) |
| **C2** Hub-biased labels break marginal coverage; weighted CP restores it; Mondrian restores per-bin coverage at a set-size cost | **AGREED:** see [E3](#e3); on real graphs the direction of the break depends on the dataset ([E4](#e4)) |
| **C3** DAPS inherits standard CP's weaknesses under bias | **AGREED:** see [E3](#e3) and [E4](#e4). It is also *worse* on low-degree nodes even without bias |
| **E7-1** CaGCN keeps accuracy ([THEORY.md Part F](THEORY.md#part-f-is-post-hoc-calibration-enough-temperature-scaling-versus-cagcn-e7-1-to-e7-5-e7b)) | **AGREED:** identical in every run |
| **G-1 … G-4** (Part G: sign, bound, dose-response, Mondrian fix) | **AGREED / PARTLY:** sign 26/26, bound 0/112 cells violated, dose-response 27/28 cells monotone, Mondrian 109/112 cells within ±0.02; failures concentrated in Chameleon at β' = 1 (17 bin-0 calibration nodes). See [E8](#e8) |
| **H-1 … H-8** (Part H: tuning on 10 synthetic seeds and 4 real graphs) | **MIXED:** H-1 partly (vanishes under validation-NLL selection), H-2 agreed except my GAT expectation, H-3, H-4, H-5, H-7, H-8 agreed, **H-6 failed** (MLP on Chameleon and Squirrel gain 0.05 to 0.06 from tuning). See [E6+/E6R](#e6plus) |
| **I-1 … I-5** (Part I: inductive setting) | **MOSTLY AGREED:** I-1, I-2 agreed; I-3 partly (GraphSAGE fails), I-4 partly (14/15). See [E10](#e10) |
| **J-1 … J-6** (Part J: ogbn-arxiv) | **MOSTLY AGREED:** J-1, J-2, J-4, J-5 agreed; **J-3 failed** (MLP and GraphSAGE lose 0.021 to 0.024 of bin-0 coverage at β' = 1). See [E11/E12](#e11) |
| **K-1 … K-4** (Part K: chronological labelling, E13) | **PARTLY AGREED:** K-1 agreed (audit rejects in 100% of draws for 2015 to 2017 and 95% for 2018; calibration lower in degree than test in every draw). K-2 **failed on sign**: the test coverage was *above* the calibration coverage in 30 of 30 cells (gap +0.003 to +0.024), not below it; the older-window-larger-gap half held (6 of 6 pairs). K-3 agreed: degree matching removed a median of 3.6% of the gap. K-4 descriptive. See [E13](#e13) |
| **L-1 … L-5** (Part L: is A1 enough, E14) | **MOSTLY AGREED, headline failed:** **L-1 failed** (median explained fraction with 5 groups 0.73, threshold 0.80; 34% of 29 cells reach 0.8); L-2 agreed (finer groups help: exact strata +0.04, 20 groups +0.06); L-3 descriptive (median |ρ| within bins 0.062); L-4 agreed (crawl detected in 500 of 500); L-5 agreed (Mondrian above standard in 8 of 10 cells; Chameleon cells stay at 0.84 and 0.86). See [E14/E15](#e14) |
| **M-1 … M-5** (Part M: practical recipe, E15) | **MOSTLY FAILED:** M-1 failed (degwindow over-covers by 0.011 to 0.018 on Cora and CiteSeer at β' = 0, 21 of 28 cells within 0.01), M-2 failed (degwindow has a higher full-set rate than Mondrian in 35 of 65 cells, mostly at β' ≤ 1), M-3 agreed (84% of cells), M-4 agreed (false alarm 0.040; power 1.00 in 24 of 24 cells), M-5 failed (ratio 1.034). By the pre-registered rule degwindow is **not** recommended over Mondrian-5. See [E14/E15](#e14) |
| **N-1 … N-5** (Part N: RLCP baseline, E16) | **MIXED:** N-1 agreed (RLCP marginal coverage 0.900 to 0.910, all 28 cells ≥ 0.895), N-2 failed (RLCP is more than 2% larger than standard CP in 46% of cells, not 75%; mean ratio 1.039), N-3 agreed (RLCP does not beat Mondrian-5 or `degwindow`: shortfall difference −0.000 and −0.002), N-4 failed (full-set rate no higher than Mondrian-5's in 52% of 65 cells), N-5 agreed (closer to 0.90 than standard CP in 15 of 15 cells at β' = 2). See [E16](#e16) |
| **P-1 … P-5** (Part P: why the products coverage fails and what repairs it, E18) | **MIXED:** P-1 and P-2 agreed (the true-label score is uniform on the best-seller tier, KS 0.009 and 0.013, and not on the tail, KS 0.110 and 0.128; the model is overconfident there, tail temperature 1.61 and 2.08 against 0.93 and 1.01). P-3 failed (classwise CP 0.888 and 0.845, label-shift weights with the oracle class mix 0.862 and 0.819: class mix explains part of the gap, 62% for the MLP and 33% for SGC with oracle weights). P-4 failed without a repair (the nonlinear feature weighting reaches 0.841 and 0.947, the second with 24-label sets). P-5 failed narrowly (5th percentile 0.8585 for SGC at m = 200 against my bound of 0.86; mean coverage 0.891 to 0.903 for every m from 50 to 5,000). See [E18](#e18) |
| **O-1 … O-6** (Part O: sales-rank labelling on ogbn-products, E17) | **MOSTLY AGREED, with the cause not as assumed:** O-1 agreed (audit rejects in 120 of 120 draws, mean log-degree difference +1.17), O-2 agreed (standard-CP coverage 0.801 MLP, 0.779 SGC), **O-3 failed for the MLP** (ρ = −0.07 predicted over-coverage, observed 0.801; the sign held for SGC), O-4 agreed (explained fraction −0.02 and +0.22), O-5 agreed (0.901 and 0.900 with random calibration), O-6 descriptive: no degree-based method restores coverage. See [E17](#e17) |
| **E7-2** no CaGCN gain over TS for GCN at h = 0.7 | **AGREED:** +0.009 ± 0.009 (CaGCN slightly worse) |
| **E7-3** CaGCN beats TS on Squirrel for at least 2 of 3 GNNs | **AGREED with 10 seeds, not with the first 5:** GCN −0.016 ± 0.011, GAT −0.015 ± 0.009, GraphSAGE −0.004 ± 0.007. With the first 5 seeds only GAT's interval excluded 0. I saw those 5 before extending to 10 (the extension was planned beforehand) |
| **E7-4** CaGCN does not fix lowest-degree coverage of standard CP on Squirrel at β = 1 | **AGREED:** 0.780, 0.815, 0.805 (GAT, GCN, GraphSAGE) |
| **E6-1** tuned GCN is still under-confident at h = 0.1 and 0.3 ([THEORY.md Part E](THEORY.md#part-e-do-the-findings-survive-hyperparameter-tuning-e6-1-to-e6-4)) | **WEAK:** the mean is negative (−0.051, −0.018) but the sign changes between seeds, and about 0 when selecting by validation NLL |
| **E6-2** tuning raises accuracy by < 0.03 for every model at h = 0.1 | **DISAGREED:** GAT +0.033 (max +0.079); MLP, GCN and GraphSAGE ≤ +0.005 |
| **E6-3** the sign of GCN − MLP accuracy does not change with tuning | **AGREED** |
| **E6-4** at h = 0.7 the lowest-degree bin is worse calibrated than the highest after tuning | **AGREED:** 0.035 vs 0.010 |

Detail for the pre-registered E5 predictions (20 seeds; Δ = accuracy of the top degree quintile minus the bottom one):

| prediction                                | outcome       | estimate                 |
|:------------------------------------------|:--------------|:-------------------------|
| E5-1 h=0.1: Δ_1 < 0, interval excludes 0  | holds         | Δ_1 = -0.032 ± 0.015     |
| E5-2 h=0.1: Δ_1 < Δ_2 (paired)            | does not hold | Δ_1−Δ_2 = -0.006 ± 0.019 |
| E5-5 h=0.1 (secondary): Δ_3 ≥ Δ_2         | does not hold | Δ_3−Δ_2 = -0.025 ± 0.023 |
| E5-1 h=0.15: Δ_1 < 0, interval excludes 0 | holds         | Δ_1 = -0.089 ± 0.019     |
| E5-2 h=0.15: Δ_1 < Δ_2 (paired)           | holds         | Δ_1−Δ_2 = -0.059 ± 0.021 |
| E5-5 h=0.15 (secondary): Δ_3 ≥ Δ_2        | does not hold | Δ_3−Δ_2 = -0.053 ± 0.025 |
| E5-3 h=0.70 (control): Δ_1 > 0            | holds         | Δ_1 = +0.158 ± 0.010     |
| E5-3 h=0.70 (control): Δ_2 > 0            | holds         | Δ_2 = +0.099 ± 0.007     |
| E5-3 h=0.70 (control): Δ_3 > 0            | holds         | Δ_3 = +0.097 ± 0.009     |
| E5-4 h=0.1: MLP interval includes 0       | holds         | Δ = +0.002 ± 0.023       |
| E5-4 h=0.15: MLP interval includes 0      | holds         | Δ = -0.001 ± 0.021       |
| E5-4 h=0.7: MLP interval includes 0       | holds         | Δ = +0.004 ± 0.021       |

## Main findings

Experiment IDs link to the per-experiment sections below.

| # | finding | evidence |
|---|---|---|
| 1 | **A GCN's worst case is not maximal heterophily.** Accuracy bottoms out at h ≈ 0.10–0.15, as the first-order analysis predicts (h\* = 1/C − (C−1)/(C·d̄) ≈ 0.12), and recovers toward h = 0. | Minimum at h ∈ {0.10, 0.15} in 5/5 seeds; GCN 0.40 vs MLP 0.62 there |
| 2 | **GraphSAGE's separate ego weight acts as a safety net.** It never falls meaningfully below the MLP (worst: 0.596 vs 0.615 at h = 0.2 = 1/C, as predicted) and *exploits* strong heterophily (0.73 at h = 0). | [E1](#e1) |
| 3 | **Calibration failure is structural, and fixable post hoc.** Raw GAT ECE peaks at 0.26 at intermediate homophily. 98% of synthetic runs are *under*-confident, the MLP included, so this comes from the training recipe, not specifically from GNNs. Temperature scaling brings mean ECE to 0.024–0.033. On the heterophilous real graphs the sign depends on the dataset: Chameleon and Squirrel are *over*-confident (mean fitted T = 1.15–1.47 and 1.21–1.55 across the four models, random labels), Actor is *under*-confident like the synthetic graphs (T = 0.88–0.90). | [E1](#e1), [E4](#e4) |
| 4 | **Marginal coverage hides who is under-covered.** With a perfectly random split, standard conformal hits 0.90 overall, yet GNNs cover only 0.865–0.88 of low-degree nodes on the synthetic graph (MLP: 0.906). On real homophilous graphs GraphSAGE and GAT show the same gap (0.879–0.892); GCN does not. | [E1](#e1), [E4](#e4) |
| 5 | **Hub-biased labels break marginal coverage, in either direction.** On the synthetic graph standard CP drops to 0.882–0.891 (β = 2). On PubMed it *over*-covers (GCN 0.921), wasting set size. Weighted conformal brings both back to ≈ 0.90 and gives 6% smaller sets on PubMed for GCN (±1% for the other models). | [E3](#e3), [E4](#e4) |
| 6 | **Mondrian conformal by degree bin restores low-degree coverage.** Adding within-bin likelihood-ratio weights closes the remaining gap under bias (0.890–0.894 → 0.896–0.901). The price is larger sets for low-degree nodes: +4–12% on the synthetic graph, median +6% (up to +23%) at β = 1 on real graphs. | [E3](#e3), [E4](#e4) |
| 7 | **DAPS (score diffusion) gives the smallest sets but systematically under-covers low-degree nodes:** 0.85–0.89 on every homophilous graph, with or without bias. On Squirrel it is worse (0.72–0.85); on Actor it does not under-cover for GCN and GAT. | [E3](#e3), [E4](#e4) |
| 8 | **On heterophilous real graphs, hub-biased labels cost low-degree coverage, and Mondrian fixes it.** At β = 1, standard CP covers only 0.78–0.83 of the lowest-degree bin on Squirrel (GCN, GAT, GraphSAGE and the MLP) and 0.83–0.90 on Chameleon. Weighted CP alone recovers only part of it on Squirrel (0.85–0.87 for the three GNNs). Mondrian by degree gives 0.897–0.912 on both. **Actor shows no such failure** (standard CP 0.87–0.91). | [E4](#e4) |
| 9 | **A graph-aware calibrator (CaGCN) does not beat temperature scaling where temperature scaling already works, and helps only partly where it does not.** On Cora, CiteSeer and PubMed it is *worse* by 0.011–0.021 ECE for GCN, GraphSAGE and GAT (10 seeds). None of 12 learning-rate, epoch and dropout settings, the details the paper leaves open, beats temperature scaling on Cora or CiteSeer (E7b, GCN base model, 5 seeds; the best setting, chosen on test and so optimistic, gives 0.039 vs 0.034 on Cora and 0.042 vs 0.033 on CiteSeer). On Squirrel it lowers ECE for GCN (−0.016 ± 0.011) and GAT (−0.015 ± 0.009) but not GraphSAGE (−0.004 ± 0.007); on Chameleon the intervals include 0. Under hub-biased labels on Squirrel it is worse than temperature scaling (+0.009 to +0.010). Accuracy is identical by construction. On the synthetic sweep there is no consistent difference. | [E7](#e7), [E7b](#e7b) |
| 10 | **A better calibrator does not fix coverage under hub-biased labels.** On Squirrel at β = 1, standard conformal built on CaGCN probabilities covers 0.78–0.82 of the lowest-degree bin (temperature scaling: 0.78–0.81); Mondrian by degree gives 0.895–0.900 with CaGCN. Exploratory, not pre-registered: a per-degree-bin temperature, fitted on the same hub-biased validation nodes, lifts standard conformal to 0.86–0.88 without any conformal change. I have not tested why. | [E7](#e7) |
| 11 | **The findings mostly survive tuning (10 synthetic seeds; four real graphs).** The GNN-versus-MLP ordering does not change (synthetic GCN − MLP: −0.219 → −0.223 at h = 0.1, +0.345 → +0.342 at h = 0.7; same sign on Cora, CiteSeer, Chameleon, Squirrel), the low-degree calibration gap at h = 0.7 stays (ECE after TS 0.038 vs 0.008), and the bin-0 coverage of the tuned GCN at β' = 1 is within 0.005 of the default on all four real graphs. Under-confidence (finding 3) is largely a property of the default and accuracy-selected recipes: it vanishes when configurations are chosen by validation NLL (−0.004 ± 0.022 at h = 0.1). Tuning does help substantially on the heterophilous real graphs (MLP +0.052 on Chameleon, +0.060 on Squirrel; GCN +0.032 on Squirrel), which failed prediction H-6, and with 3 to 5 seeds only large effects are visible. | [E6](#e6), [E6+/E6R](#e6plus) |
| 12 | **The coverage failure under hub-biased calibration has a simple explanation, but it is large in one graph only.** If calibration labels favour high degree, the standard-CP threshold is set by the high-degree score distribution; low-degree nodes then under-cover when they are harder and over-cover when they are easier (THEORY Part G). The sign was right in 26 of 26 significant cells, the bound TV × (per-bin coverage spread) held in every cell, and the effect grows with selection strength. In size, the bin-0 shortfall at β' = 1 is 0.024 on Squirrel and below 0.005 elsewhere. The sign statement was partly formulated after seeing E3/E4 results. | [E8](#e8) |
| 13 | **Public benchmark training labels lean mildly toward hubs, not to the degree used in the simulations.** Maximum-likelihood β̂ = 0.36 (Cora), 0.27 (CiteSeer), 0.15 (PubMed, not significant); validation and test nodes show none. β = 1 to 2 is therefore a stress test and not an estimate of what benchmarks do. | [E9](#e9) |
| 14 | **The findings are not specific to transductive training.** With models trained on the train+validation subgraph only, marginal validity holds in all 18 cells, the sign rule holds in 24 of 24 significant cells, and the Squirrel GCN under-coverage is larger than in the transductive control (0.037 vs 0.015). On Squirrel an MLP under-covers low-degree nodes most (0.063), so that effect is a property of the data, not of message passing. | [E10](#e10) |
| 15 | **On a 169k-node real graph the effect is not small.** On ogbn-arxiv (user-supplied release; random splits, 3 seeds, 200-epoch cap) hub-biased calibration moves marginal coverage by 0.02 to 0.04 at β' = 1 to 2 (GraphSAGE and MLP under-cover, GCN over-covers because its low-degree bin is easier), the sign rule held in 12 of 12 cells, Mondrian restored bin-0 coverage in all 18 cells, and the results were the same inductively. The official time split is not hub-biased (β̂ between −0.13 and 0.16). | [E11/E12](#e11) |
| 16 | **On a real chronological labelling process the audit sees the degree shift, but degree does not explain the coverage gap.** On ogbn-arxiv, calibrating on papers from 2015 to 2018 and testing on 2019 and later (model trained on papers up to 2014), calibration papers have lower mean log-degree than test papers in every draw (difference −0.25 for 2015 down to −0.05 for 2018, z from −19 to −4). The coverage gap is real but has the opposite sign from a hub-bias story (test over-covered by 0.003 to 0.024, larger for older windows), and matching the calibration degree mix to the test papers removes a median 3.6% of it. Calibrating on random 2019+ papers instead gives 0.8998, so the pipeline is valid. The gap comes from something other than degree that I did not identify. | [E13](#e13) |
| 17 | **Degree explains most of the coverage failure under degree-biased labelling, not all.** Predicting the test coverage of standard CP from calibration data alone, by direct standardisation over degree groups, removes 73% (median; 5 groups) to 79% (20 groups) of the gap in the 29 cells where it is at least 0.01, and cuts the mean absolute prediction error over all cells from 0.0086 to 0.0026 to 0.0023. The pre-registered 80% with 5 groups was missed. A1 (scores depend on the node only through its degree bin) is an approximation with a measurable error, and the exact-degree version (Proposition 1') needs no assumption on scores but does need that labelling depends on degree only. | [E14](#e14) |
| 18 | **Labelling by a random-walk crawl is detected by the audit in 500 of 500 crawls, and Mondrian by degree is not enough everywhere.** With 10 crawls per model on five graphs, Mondrian-5 raises the worst-of-10-bins coverage over standard CP in 8 of 10 cells; on Chameleon (395 calibration nodes) it stays at 0.84 to 0.86. Evaluated on its own five bins it is at 0.892 or above in every cell, so the shortfall appears when the bins are finer than the correction. | [E14](#e14) |
| 19 | **No recipe beat Mondrian-5 by the pre-registered rule; the label-free audit works.** The audit (two-sample test on mean log-degree between calibration and test nodes) has a false-alarm rate of 0.040 and detects selection at β' = 1 in all 24 cells with at least 500 calibration nodes. The degree-window method (localised conformal prediction with degree as the covariate, an application of Hore and Barber 2023) gave no worst-bin gain over Mondrian-5 (mean shortfall difference +0.002, 95% interval −0.005 to +0.008), over-covers by 0.01 to 0.02 on Cora and CiteSeer (rounding at a window of 54 to 67 nodes), and is far worse on Squirrel at β' = 2 (worst-bin shortfall 0.070 against 0.016). It cuts the full-set rate on Chameleon, Squirrel and Actor at β' = 2 (0.12 to 0.13 against 0.43 to 0.52 on Chameleon and Squirrel). | [E15](#e14) |
| 20 | **Randomized localized conformal prediction (RLCP) with degree as the covariate does no better than Mondrian-5 or the degree window.** It is valid (marginal coverage 0.900 to 0.910 in all 28 cells at β' = 0) and the closest of the four methods to 0.90 under strong selection (mean distance 0.009 against 0.023 for standard CP at β' = 2, in 15 cells), but its worst-bin shortfall is the same as Mondrian-5's (difference −0.000, interval [−0.005, +0.004]) and `degwindow`'s (−0.002, [−0.007, +0.003]). It is reported as a baseline; the recommendation is unchanged. | [E16](#e16) |
| 21 | **A real, documented non-random labelling process breaks coverage by 0.10 to 0.12, the audit sees the degree shift, and degree is not the cause.** On ogbn-products with its official sales-rank split (labels for best sellers, deployment on the long tail), the labelled products have higher degree (mean log(1 + degree) 4.16 against 2.99; audit z ≈ 65, 120 of 120 draws), and standard CP calibrated on them covers 0.801 (MLP) and 0.779 (one-hop SGC) of the long tail; random calibration gives 0.901 and 0.900. Degree explains none of it for the MLP and a fifth for SGC, Mondrian-5, the degree window, RLCP and a linear feature-based density ratio all leave coverage at 0.80 to 0.82, and the shortfall is spread over the degree range (every decile is below 0.84). This is the first real case in this repo where coverage fails materially, and it shows that the audit can fire correctly while the degree-based repair does nothing. | [E17](#e17) |
| 22 | **On ogbn-products the coverage failure is the model being overconfident on the long tail; nothing that uses only best-seller labels repairs it, and a few hundred random tail labels do.** The true-label APS score is uniform on the labelled tier (KS 0.009 and 0.013) and piles up above 0.9 on the tail (0.20 and 0.22 of nodes instead of 0.10); the tail-optimal temperature is 1.6 and 2.1 against 0.9 and 1.0. Label-shift weights with the oracle class mix reach 0.862 and 0.819, classwise CP reaches 0.888 and 0.845 only with sets of about 30 labels, nonlinear covariate weighting is unstable or buys coverage with 24-label sets, and weights on confidence do nothing. Calibrating on 200 random tail labels gives mean coverage 0.896 and 0.895 with sets of 6.5 and 9.0 labels (against 3.5 and 2.7 under best-seller calibration); a single run at that size can land near 0.86. Refitting the temperature on half the labels makes sets larger (E18b). See [E18](#e18) |

## What did not hold up

The honest version of the story includes what *didn't* hold up:

* **Prediction P4: the first half is strong, the reversal is small, and my depth explanation is only partly supported.** On the homophilous side, low-degree nodes are clearly less accurate (GCN at h = 0.7: 0.907 vs 0.996 for the top bin). The reversal near h\* was not significant with 5 seeds (−0.024 ± 0.038). With 20 seeds (E5) it is, but it is small: the top-minus-bottom-quintile gap of a 2-layer GCN is −0.026 ± 0.020 at h = 0.10 and −0.029 ± 0.017 at h = 0.15. My pre-registered follow-up ([THEORY.md Part C](THEORY.md#part-c-follow-up-on-p4-does-depth-erase-the-low-degree-advantage-e5-1-to-e5-5)) said a second layer erases a 1-layer reversal. That held at h = 0.15 (Δ₁ − Δ₂ = −0.059 ± 0.021) but not at h = 0.10 (−0.006 ± 0.019). The secondary prediction (3 layers ≥ 2 layers) failed in both cases. 1- and 3-layer GCNs sit near chance (0.20–0.24) while 2 layers reach about 0.40. A post hoc test shows this is a property of the propagation operator, not of training: a logistic regression on the propagated features Â^k X, with no neural network, reproduces the GCN accuracy at every depth to within 0.005 ([THEORY.md Part D](THEORY.md#part-d-why-do-1--and-3-layer-gcns-sit-near-chance-while-2-layers-do-not-e5b-post-hoc)). At k = 1 the class signal flips sign for high-degree nodes, which fits the odd/even pattern; at k = 3 the sign flip is only partly visible and I have not tested what else contributes.
* **Finding 4 does not transfer to GCN on real citation graphs.** I don't have a tested explanation for that, so I offer none. On Squirrel the MLP also covers only 0.875 of the lowest-degree bin with a random split, so the low-degree gap there is not specific to graph models.
* **The graph does not always help.** On Actor the MLP (0.346) beats GCN (0.297), as P2 predicts for edge homophily ≈ 0.2. On Chameleon and Squirrel GNNs beat the MLP by 0.10–0.17.
* **The one real case of a coverage failure is not a degree effect.** E9, E12 and E13 found no real labelling process in which degree explains the coverage gap (public Planetoid labels are only mildly degree-biased, the official ogbn-arxiv split is not hub-biased, the chronological labelling on ogbn-arxiv shifts degree the other way and the gap has the wrong sign). E17 (ogbn-products, sales-rank labelling) is a real process with a clear degree shift and a coverage failure of 0.10 to 0.12, but the post-stratified degree predictor explains none of it for the MLP and 22% for SGC, and every degree-based method (Mondrian, degree window, RLCP) leaves coverage near 0.80. So the mechanism of Parts G and L, hub-biased labels shifting the degree mix, is demonstrated under simulated selection and is *detected* in a real case, but no real case shows it *causing* the failure. What does cause E17's failure is not identified here (the model is far less accurate on the long tail, 0.78 to 0.87 on the held-out part of the best-seller training tier against 0.61 to 0.65 on the long tail, and the class mix differs by a total-variation distance of 0.17); a linear feature-based density ratio does not repair it either (E17b, exploratory).
* **Part L: degree does not explain 80% with five groups (L-1).** The median is 0.73; the finer 20-group and exact-stratum predictors reach 0.77 to 0.79, so the remaining 20% or so is within-group heterogeneity (A1) that the correction cannot see.
* **Part M: the degree-window method is not a better recipe than Mondrian-5 by the rule I wrote down** (M-1, M-2 and M-5 failed; mean worst-bin gain +0.002 with an interval around 0). Its one clear advantage, fewer full-set predictions where degree bins are sparse and selection is strong, is real on Chameleon, Squirrel and Actor, and on Squirrel the method pays for it with a worse worst bin.
* **Parts K and M predictions failed in specific ways worth keeping:** the sign of the E13 gap (I predicted under-coverage and found over-coverage); the claim that degwindow would have no more full sets than Mondrian (it has more in 35 of 65 cells, mostly at weak selection, because its windows are larger than the bins).
* **Part P predictions that failed:** P-3 (I expected class mix to be secondary; with oracle test-tier class frequencies it closes 62% of the gap for the MLP and 33% for SGC, and classwise CP reaches 0.888 for the MLP, though only with sets of about 30 labels); P-4 (the SGC feature weighting reaches 0.947, but with 24-label sets, and the MLP weighting is unstable, coverage standard deviation 0.063; it is counted as failed because the prediction said "below 0.85", not because a repair was found); P-5 (my 5th-percentile bound of 0.86 at m = 200 was too tight; 0.8585 for SGC, 0.8607 for the MLP, consistent with the Beta sampling spread).
* **Part N and O predictions that failed:** N-2 (RLCP is conservative by more than 2% in only 46% of cells; the extra width is small, 3.9% on average) and N-4 (RLCP does not have fewer full-set predictions than Mondrian-5 in half the cells; it does at β' = 2, 0.059 against 0.156, but at β' ≤ 0.5 Mondrian has fewer). O-3 failed for the MLP: within the long tail its accuracy *falls* slightly with degree (ρ = −0.07), which under the sign rule predicts over-coverage, and the observed coverage is 0.80. The sign rule describes the effect of the degree mix on coverage; it does not apply when most of the failure comes from somewhere else.

## Results by experiment

### <a id="e1"></a>E1. Homophily sweep on DC-CSBM

5 seeds, 14 homophily values, four models, random split. Supports findings 1 to 4 and prediction rows P1 to P3, C1.

* Files: [e1_overall.csv](../results/e1_overall.csv), [e1_degree_bins.csv](../results/e1_degree_bins.csv), [e1_conformal.csv](../results/e1_conformal.csv); raw data [`e1.jsonl.gz`](../results/raw/e1.jsonl.gz); code [`run.py`](../experiments/run.py).

![E1 accuracy vs homophily](../figures/e1_accuracy_vs_homophily.svg)

*Accuracy vs homophily; dashed lines are the predictions from [THEORY.md Part A](THEORY.md#part-a-where-should-a-gcn-fail-first-order-analysis-of-one-aggregation-step-p1-to-p4).*

![E1 accuracy by degree quintile](../figures/e1_accuracy_by_degree.svg)

*Accuracy by node-degree quintile.*

![E1 calibration](../figures/e1_calibration.svg)

*Calibration before and after temperature scaling.*

### <a id="e3"></a>E3. Conformal prediction under hub-biased labelling

DC-CSBM at h = 0.7, β ∈ {0, 1, 2}, 10 seeds × 20 calibration re-draws. Supports findings 5 to 7.

* Files: [e3_overall.csv](../results/e3_overall.csv), [e3_conformal.csv](../results/e3_conformal.csv), [e3_summary.csv](../results/e3_summary.csv); raw data [`e3.jsonl.gz`](../results/raw/e3.jsonl.gz).

![E3 selection bias](../figures/e3_selection_bias.svg)

### <a id="e4"></a>E4. Real graphs

Cora, CiteSeer, PubMed, Chameleon, Squirrel, Actor; β ∈ {0, 1}; 10 seeds × 20 re-draws. Supports findings 3 to 8.

* Files: [e4_overall.csv](../results/e4_overall.csv), [e4_degree_bins.csv](../results/e4_degree_bins.csv), [e4_conformal.csv](../results/e4_conformal.csv), [e4_summary.csv](../results/e4_summary.csv); raw data [`e4.jsonl.gz`](../results/raw/e4.jsonl.gz).

![E4 real graphs](../figures/e4_real_low_degree_coverage.svg)

*Coverage of the lowest-degree bin on the real graphs (10 seeds).*

### <a id="e5"></a>E5. Degree effect versus depth

DC-CSBM, h ∈ {0.10, 0.15, 0.70}, MLP and GCN with 1, 2, 3 layers, 20 seeds, paired. Pre-registered in [THEORY.md Part C](THEORY.md#part-c-follow-up-on-p4-does-depth-erase-the-low-degree-advantage-e5-1-to-e5-5). Mixed outcome: see the E5-x rows above.

* Files: [e5_depth.csv](../results/e5_depth.csv), [e5_per_seed.csv](../results/e5_per_seed.csv), [e5_by_degree_group.csv](../results/e5_by_degree_group.csv); raw data [`e5.jsonl.gz`](../results/raw/e5.jsonl.gz).

|    h | model     |   n_seeds |   acc |   acc_low |   acc_high |   delta |   delta_ci |
|-----:|:----------|----------:|------:|----------:|-----------:|--------:|-----------:|
| 0.1  | GCN (L=1) |        20 | 0.196 |     0.213 |      0.181 |  -0.032 |      0.015 |
| 0.1  | GCN (L=2) |        20 | 0.394 |     0.412 |      0.386 |  -0.026 |      0.02  |
| 0.1  | GCN (L=3) |        20 | 0.206 |     0.229 |      0.178 |  -0.051 |      0.022 |
| 0.1  | MLP (L=2) |        20 | 0.613 |     0.61  |      0.612 |   0.002 |      0.023 |
| 0.15 | GCN (L=1) |        20 | 0.226 |     0.276 |      0.187 |  -0.089 |      0.019 |
| 0.15 | GCN (L=2) |        20 | 0.4   |     0.422 |      0.393 |  -0.029 |      0.017 |
| 0.15 | GCN (L=3) |        20 | 0.238 |     0.275 |      0.193 |  -0.082 |      0.016 |
| 0.15 | MLP (L=2) |        20 | 0.613 |     0.61  |      0.609 |  -0.001 |      0.021 |
| 0.7  | GCN (L=1) |        20 | 0.88  |     0.805 |      0.962 |   0.158 |      0.01  |
| 0.7  | GCN (L=2) |        20 | 0.957 |     0.897 |      0.996 |   0.099 |      0.007 |
| 0.7  | GCN (L=3) |        20 | 0.959 |     0.898 |      0.996 |   0.097 |      0.009 |
| 0.7  | MLP (L=2) |        20 | 0.613 |     0.609 |      0.613 |   0.004 |      0.021 |

![E5 depth](../figures/e5_depth.svg)

*Δ = accuracy of the top degree quintile minus the bottom one; negative means low-degree nodes are better.*

The pre-registered checks are in [results/summary.md](../results/summary.md). The per-degree-group table there is **exploratory** (chosen after seeing the quintile result): at h = 0.15 a 1-layer GCN is above chance (0.20) for nodes of degree below 16 (0.31 for degree 0–3, falling to 0.21 for 8–15) and at or below chance for degree 16 and above, which is where the first-order analysis puts the sign change of the aggregation weight. It is a lead for a follow-up, not a result. The depth pattern itself is explained in [THEORY.md Part D](THEORY.md#part-d-why-do-1--and-3-layer-gcns-sit-near-chance-while-2-layers-do-not-e5b-post-hoc), with the caveats stated there.

All result tables, including every method, model and dataset, are generated into [results/summary.md](../results/summary.md).

### <a id="e5b"></a>E5b. Mechanism test for odd versus even depth (post hoc)

Formulated after seeing the E5 table, so not pre-registered. Design in [THEORY.md Part D](THEORY.md#part-d-why-do-1--and-3-layer-gcns-sit-near-chance-while-2-layers-do-not-e5b-post-hoc); code [`parity_diagnostic.py`](../experiments/parity_diagnostic.py); data [e5_parity_diagnostic.csv](../results/e5_parity_diagnostic.csv) and [`e5_parity_diagnostic.md`](../results/e5_parity_diagnostic.md).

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

### <a id="e6"></a>E6. Do the findings survive hyperparameter tuning?

3 seeds per cell, so only large effects are visible. Selection on validation accuracy unless stated. Pre-registered in [THEORY.md Part E](THEORY.md#part-e-do-the-findings-survive-hyperparameter-tuning-e6-1-to-e6-4).

* Files: [e6_selected.csv](../results/e6_selected.csv); raw data [`e6.jsonl.gz`](../results/raw/e6.jsonl.gz); code [`tuning.py`](../experiments/tuning.py).


* **E6-1:** **Weak.** Tuned GCN confidence minus accuracy: −0.051 at h = 0.1 and −0.018 at h = 0.3. The per-seed values change sign
   (h = 0.1: +0.009, −0.082, −0.080; h = 0.3: +0.050, −0.100, −0.005), and selecting by validation NLL gives +0.004 and −0.001.
   Under-confidence is largely a property of the default recipe (default GCN −0.055 and −0.083; default MLP −0.136, tuned +0.005).
* **E6-2:** **Failed.** Gain from tuning at h = 0.1: MLP +0.005, GCN −0.002, GraphSAGE +0.002, GAT +0.033 (max +0.079). The GAT default is
   unstable at this h (0.363 vs 0.396 tuned), which is probably why.
* **E6-3:** **Held.** GCN − MLP accuracy, default → tuned: −0.204 → −0.211 (h = 0.1), −0.092 → −0.098 (h = 0.3), +0.347 → +0.344 (h = 0.7).
* **E6-4:** **Held.** Tuned GCN at h = 0.7: ECE after TS 0.035 in the lowest-degree bin, 0.010 in the highest.

The configurations chosen by validation accuracy were spread over the grid (most common: weight decay 5e-5 with dropout 0.2, 11 of 36 runs); the default (5e-4, 0.5) was chosen in 2 of 36.

### <a id="e6plus"></a>E6+ and E6R. Tuning with 10 synthetic seeds and on four real graphs (Part H)

Pre-registered in [THEORY.md Part H](THEORY.md#part-h-do-the-findings-survive-tuning-on-more-seeds-and-on-real-graphs-h-1-to-h-8). Files: [e6_selected.csv](../results/e6_selected.csv) (synthetic, 10 seeds), [e6r_tuning.md](../results/e6r_tuning.md) and [e6r_selected.csv](../results/e6r_selected.csv) (real graphs, MLP/GCN/SAGE 5 seeds, GAT 3 seeds), code [`tuning.py`](../experiments/tuning.py), [`tuning_real.py`](../experiments/tuning_real.py), [`analyze_e6r.py`](../experiments/analyze_e6r.py). Selection by validation accuracy.

| Prediction | Outcome |
|---|---|
| H-1 under-confidence of tuned GCN, h = 0.1 and 0.3 | **PARTLY AGREED:** −0.043 ± 0.029 (h = 0.1) and −0.044 ± 0.039 (h = 0.3), intervals exclude 0 but only just. Selecting by validation NLL instead gives −0.004 ± 0.022 and +0.003 ± 0.020, so the under-confidence is mainly a property of accuracy-selected and default configurations, not a robust finding. |
| H-2 gain from tuning < 0.03 at h = 0.1 (MLP, GCN, SAGE); GAT expected to exceed it | **AGREED for MLP (+0.002), GCN (−0.002), SAGE (+0.004). My declared expectation for GAT was wrong:** its mean gain is +0.009 ± 0.020 (one seed gains 0.079). |
| H-3 sign of GCN − MLP unchanged | **AGREED:** −0.219 → −0.223 (h = 0.1), −0.092 → −0.092 (h = 0.3), +0.345 → +0.342 (h = 0.7), ± 0.01 to 0.017. |
| H-4 low-degree ECE higher than high-degree at h = 0.7 | **AGREED:** +0.029 ± 0.010 (0.038 vs 0.008). |
| H-5 sign of GCN − MLP unchanged on real graphs | **AGREED** on 4 of 4 graphs (Cora +0.160 → +0.160, CiteSeer +0.044 → +0.049, Chameleon +0.138 → +0.103, Squirrel +0.112 → +0.085); the gap shrinks on the two heterophilous graphs because the MLP gains most from tuning. |
| H-6 gain from tuning < 0.03 except GAT | **FAILED:** 3 of 12 cells exceed it: Chameleon MLP +0.052, Squirrel MLP +0.060, Squirrel GCN +0.032. On Cora and CiteSeer tuning changes accuracy by less than 0.01 for every model. |
| H-7 low-vs-high-degree ECE sign unchanged for GCN on ≥ 3 of 4 graphs | **AGREED** on 3 of 4 (Chameleon flips, from +0.010 to −0.009, both close to 0). |
| H-8 degree-selection effect on coverage persists after tuning | **AGREED:** GCN bin-0 coverage of standard CP at β' = 1 differs from the default by ≤ 0.005 on all four graphs; Squirrel stays at 0.856. |

Two limits. With 3 to 5 seeds on real graphs, only large effects are visible. And the tuned bin-0 coverage of single models can move by 0.05 to 0.13 (Squirrel MLP 0.802 → 0.932, SAGE 0.865 → 0.800), so the coverage of one tuned model on a heterophilous graph is not stable across configurations.

### <a id="e7"></a>E7. Is post-hoc calibration enough? Temperature scaling versus CaGCN

Pre-registered in [THEORY.md Part F](THEORY.md#part-f-is-post-hoc-calibration-enough-temperature-scaling-versus-cagcn-e7-1-to-e7-5-e7b). Real graphs use 10 seeds; the synthetic sweep reuses the 5 E1 base models. The real-graph extension from 5 to 10 seeds was planned before the results, but the first 5 seeds were analysed before the other 5 ran; where that matters it is stated.

* Files: [e7_overall.csv](../results/e7_overall.csv), [e7_summary.csv](../results/e7_summary.csv), [e7_degree_bins.csv](../results/e7_degree_bins.csv), [e7_conformal.csv](../results/e7_conformal.csv); raw data [`e7_e1.jsonl.gz`](../results/raw/e7_e1.jsonl.gz), [`e7_e4.jsonl.gz`](../results/raw/e7_e4.jsonl.gz); code [`calibrators.py`](../experiments/calibrators.py), [`cagcn.py`](../src/gnnrel/cagcn.py).

* **E7-1:** **Held.** Accuracy is identical for raw, TS, CaGCN and degree-TS in every run (maximum difference 0).
* **E7-2:** **Held.** E1, GCN, h = 0.7: ΔECE = +0.009 ± 0.009 (CaGCN slightly worse; TS ECE 0.011).
* **E7-3:** **Held with 10 seeds, failed with the first 5.** Squirrel, β = 0: GCN −0.016 ± 0.011, GAT −0.015 ± 0.009, GraphSAGE −0.004 ± 0.007
   (two of three intervals exclude 0, narrowly). With the first 5 seeds the values were −0.022 ± 0.025, −0.024 ± 0.012 and
   −0.001 ± 0.011, so only GAT qualified.
* **E7-4:** **Held.** Squirrel, β = 1, standard CP on CaGCN probabilities, coverage of the lowest-degree bin: GAT 0.780, GCN 0.815,
   GraphSAGE 0.805 (temperature scaling: 0.779, 0.813, 0.804). Mondrian by degree: 0.895, 0.900, 0.900.
* **E7-5:** *Descriptive.* CaGCN versus degree-TS on Squirrel at β = 0: degree-TS gains −0.008 ± 0.008 (GAT), −0.002 ± 0.006 (GCN) and
   −0.001 ± 0.007 (GraphSAGE) over TS, so CaGCN's gain on GCN and GAT is not explained by degree alone. On Chameleon the
   intervals are too wide to say.

**Decision.** "Post-hoc calibration is enough" requires E7-3 to hold and E7-4 to fail. E7-4 held, so it is **not supported**: a better
calibrator moves ECE by about 0.015 on Squirrel and leaves coverage of the lowest-degree bin where it was.

Not pre-registered, reported because they change the reading:

* On Cora, CiteSeer and PubMed CaGCN is *worse* than TS by 0.011 to 0.021 ECE. None of 12 settings of learning rate (0.001, 0.01),
  epochs (50, 200, 500) and dropout (0, 0.5) beats TS on Cora or CiteSeer, even picked on the test nodes (E7b,
  [`results/e7b_cagcn_sensitivity.md`](../results/e7b_cagcn_sensitivity.md)). On Squirrel and Chameleon every one of the 12 beats TS (GCN base model, 5 seeds).
* On Squirrel at β = 1 (hub-biased labels) CaGCN is *worse* than TS by +0.009 to +0.010 ECE for all three GNNs
  (GCN and GraphSAGE intervals exclude 0).
* A per-degree-bin temperature lifts standard-CP coverage of the lowest-degree bin on Squirrel at β = 1 to 0.855 to 0.883, from 0.78 to 0.81.
  Mondrian still gives 0.90. I have no tested explanation; one candidate is that per-bin scaling changes the score distributions
  the conformal quantile is computed on, but that is a guess.

Limits: the CaGCN training details are my reading of the paper (see [THEORY.md Part F](THEORY.md#part-f-is-post-hoc-calibration-enough-temperature-scaling-versus-cagcn-e7-1-to-e7-5-e7b)), and the comparison does not reproduce the paper's
claim of an improvement over TS on Cora, CiteSeer and PubMed. That may come from my choices or from the different protocol.

### Outcome of section 6 (E6)

![E7 CaGCN vs TS](../figures/e7_cagcn_vs_ts.svg)

*Paired difference in ECE (CaGCN minus temperature scaling), 10 seeds; negative means CaGCN is better.*

### <a id="e8"></a>E8. Theory check: sign, size and dose-response of the coverage failure (Part G)

Models trained under a random split and held fixed; the calibration set is re-drawn with selection exponent β' ∈ {0, 0.25, 0.5, 1, 2}; 280 models (6 real graphs and DC-CSBM at h = 0.7, 4 models, 5 to 10 seeds), 20 draws each. Full tables: [results/e8_selection_theory.md](../results/e8_selection_theory.md). The sign statement was partly formulated after seeing E3/E4 (post hoc); the dose-response and the bound were not computed before.

| Prediction | Outcome |
|---|---|
| G-1 sign | AGREED in 26 of 26 cells with a significant gap and |Δc| > 0.02 (28 cells qualified). The sign is predicted by the accuracy–degree slope: low-degree nodes are harder on Squirrel, CiteSeer and DC-CSBM (under-coverage); easier on Cora, PubMed, Chameleon (over-coverage). |
| G-2 bound | AGREED at cell level (0 of 112 cells exceed TV·R + 0.01; median |gap|/(TV·R) = 0.46, max 1.13). At draw level 14.0% of draws exceed it, because a single calibration set has sampling noise that the population statement ignores. |
| G-3 dose-response | AGREED: 1 of 28 graph × model cells shows a decrease beyond the 95% half-widths (DC-CSBM, MLP, which has no degree effect). |
| G-4 Mondrian | PARTLY: 3 of 112 cells miss the ±0.02 band, all Chameleon at β' = 1, where bin 0 holds about 17 calibration nodes and the method over-covers (0.92 to 0.93). At β' = 2 Mondrian returns full sets on Chameleon and Squirrel (bin-0 coverage 1.00, no information). |

**Size of the effect, which limits the claim.** Averaged over models, the bin-0 coverage shortfall at β' = 1 is 0.024 on Squirrel and below 0.005 on every other graph; at β' = 2 it is 0.033 on Squirrel, 0.008 on DC-CSBM, 0.007 on CiteSeer. Marginal coverage moves by at most 0.036 (Squirrel, β' = 2). The failure is theoretically explained and monotone in selection strength, but practically large only on Squirrel in this design. A paper claim has to say that. The larger E4 numbers for Squirrel (bin-0 coverage 0.78 to 0.83 at β = 1) come from models whose *training* labels were also hub-biased; E8 biases only the calibration set.

### <a id="e9"></a>E9. Are benchmark labels degree-biased? (descriptive)

Public Planetoid split, training nodes (Yang et al. protocol, 20 per class). Maximum-likelihood exponent β̂ of P(labelled) ∝ (deg+1)^β, with 95% profile-likelihood interval, and a class-stratified permutation test (2000 permutations) on the mean log-degree. Table: [results/selection_evidence.md](../results/selection_evidence.md).

| Graph | β̂ (95% interval) | permutation p | mean degree, labelled vs all |
|---|---|---|---|
| Cora | 0.36 (0.07, 0.62) | 0.022 | 4.56 vs 3.90 |
| CiteSeer | 0.27 (−0.04, 0.57) | 0.024 | 3.03 vs 2.74 |
| PubMed | 0.15 (−0.16, 0.44) | 0.28 | 4.95 vs 4.50 |

Validation and test nodes of the same splits show no degree bias (β̂ between −0.05 and 0.10; CiteSeer test p = 0.010 with β̂ = 0.10). **Reading:** the public training sets lean mildly toward hubs (β̂ about 0.2 to 0.4), significantly on Cora and CiteSeer by the permutation test, but this is far below the β = 1 and 2 used in E3 to E4, and it concerns training labels, which the conformal guarantee does not depend on. The data therefore do **not** show that benchmark calibration sets are hub-biased. The motivation for β ≥ 1 has to come from settings where labels follow attention or study effort: the literature on protein-interaction and gene-annotation resources documents such study bias (Schaefer et al., Front. Genet. 2015; Haynes et al., Sci. Rep. 2018), but I read only search-result excerpts of those papers, not the full texts, so treat them as pointers, not verified support.

### <a id="e10"></a>E10. Inductive versus transductive training (Part I)

Pre-registered in [THEORY.md Part I](THEORY.md#part-i-is-the-finding-specific-to-transductive-training-e10-i-1-to-i-5). Models trained on the subgraph induced by train and validation nodes, evaluated on the full graph; each result is paired with a transductive control on the same split. MLP, GCN, GraphSAGE; Cora, CiteSeer, Chameleon, Squirrel, DC-CSBM (n = 3000) and a synthetic DC-CSBM with n = 20000; 5 seeds. Full tables: [results/e10_inductive.md](../results/e10_inductive.md), [e10_inductive_cells.csv](../results/e10_inductive_cells.csv). Code: [`inductive.py`](../experiments/inductive.py), [`analyze_e10.py`](../experiments/analyze_e10.py).

| Prediction | Outcome |
|---|---|
| I-1 marginal coverage 0.90 ± 0.01 at β' = 0 | **AGREED:** 0 of 18 cells outside the band. |
| I-2 sign rule of Part G | **AGREED:** 24 of 24 significant cells with |Δc| > 0.02. |
| I-3 Squirrel bin-0 shortfall ≥ 0.015 at β' = 1, GCN and SAGE | **PARTLY AGREED:** GCN 0.037 (transductive control 0.015), SAGE 0.008 (control 0.012), so it fails for SAGE in both settings. |
| I-4 Mondrian bin 0 within 0.02 of 0.90 (≥ 30 calibration nodes) | **PARTLY AGREED:** 14 of 15 cells; Squirrel MLP is at 0.922 with 33 bin-0 calibration nodes. |
| I-5 (descriptive) | Inductive accuracy is below transductive for GCN and SAGE on every graph except CiteSeer GCN (+0.008); the largest drops are Chameleon GCN −0.173, Squirrel GCN −0.110, Chameleon SAGE −0.099. The sign of Δc differs in 1 of 18 cells (DC-CSBM MLP, where Δc ≈ 0 anyway). |

**Reading.** The coverage findings are not specific to transductive training: validity at β' = 0 holds, the sign rule holds and the Squirrel failure is at least as large for GCN when the model is inductive. **A caveat that matters for the paper's framing:** on Squirrel the MLP has the largest bin-0 shortfall of the three models (0.063 inductive, 0.068 transductive), larger than either GNN. The degree effect on coverage on that graph therefore comes from how node difficulty correlates with degree in the data, not from message passing. The synthetic n = 20000 graph behaves like n = 3000 (GCN shortfall 0.005, SAGE 0.010), as a size check only; no larger real graph could be used (ogbn-arxiv on snap.stanford.edu, and the Amazon and Coauthor graphs on github.com, returned HTTP 403 here).

### <a id="e11"></a>E11 and E12. ogbn-arxiv, a larger real graph (Part J)

Pre-registered in [THEORY.md Part J](THEORY.md#part-j-a-larger-real-graph-ogbn-arxiv-e11-e12-j-1-to-j-6). The OGB release (169,343 papers, 40 classes, 1,166,243 citations, symmetrised to 2,315,598 edge entries) was supplied by you, because the official host is unreachable from the build environment; it is not in the repository, and the loader reads it from `GNNREL_ARXIV_DIR`. E11 is the E10 protocol (random 20/10/20/50 split, transductive and inductive training, calibration re-drawn under β' ∈ {0, 1, 2}, 20 draws) for MLP, GCN and GraphSAGE with 3 seeds, a 200-epoch cap with patience 20, and standard and Mondrian CP only. Files: [e11_arxiv.md](../results/e11_arxiv.md), [e11_arxiv_cells.csv](../results/e11_arxiv_cells.csv); code [`arxiv.py`](../experiments/arxiv.py), [`analyze_e11.py`](../experiments/analyze_e11.py). Accuracies (GCN 0.651 transductive, 0.605 inductive; GraphSAGE 0.652 and 0.621; MLP 0.46) are below published ogbn-arxiv numbers because of the epoch cap, which the coverage statements do not depend on but the sign of Δc could.

| Prediction | Outcome |
|---|---|
| J-1 marginal coverage 0.90 ± 0.01 at β' = 0 | **AGREED:** 6 of 6 cells (0.900 everywhere). |
| J-2 sign rule | **AGREED:** 12 of 12 cells qualify (|Δc| > 0.02) and are significant; all agree. |
| J-3 bin-0 shortfall at β' = 1 below 0.015 | **FAILED:** MLP 0.021 and GraphSAGE 0.024 (both settings). GCN has a negative shortfall: its low-degree bin is *over*-covered (Δc = −0.04, easier low-degree nodes). |
| J-4 Mondrian bin-0 within 0.02 of 0.90, β' ≤ 2 | **AGREED:** 0 of 18 cells outside; the bin holds 459 to 7,816 calibration nodes. |
| J-5 sign of Δc the same in both settings | **AGREED:** 3 of 3 models (6 of 6 cells would be needed for no loss, and none differs). |

**Size of the effect.** On this graph the marginal coverage moves by 0.02 to 0.04 at β' = 1 to 2 (GraphSAGE 0.900 → 0.871 → 0.859; MLP 0.900 → 0.875 → 0.860; GCN 0.900 → 0.918 → 0.924, over-coverage), the intervals over 3 seeds are about 0.001 to 0.007 wide, and the direction depends on the model: it follows the sign of the accuracy–degree slope as in Part G. This is the largest marginal effect in the study on a real graph, and it is not confined to one dataset. It also shows again that the MLP, with no message passing, is affected as much as GraphSAGE.

**E12 (time split, descriptive).** The official split (train up to 2017, validation 2018, test 2019 and later) is a real, non-random labelling process, but it is **not** hub-biased in the sense of this study: the fitted exponent β̂ of P(labelled) ∝ (deg+1)^β is −0.13 for training papers, 0.10 for validation and 0.16 for test papers (mean degree 14.4, 13.4, 12.4 against 13.7 overall). A GCN trained on the training papers, with standard CP calibrated on the 2018 validation papers (which also fix the temperature), covers 0.902 of the 2019+ test papers overall, with a mild degree trend (0.911 in the lowest-degree bin, 0.886 in the highest); Mondrian gives 0.901 to 0.910 in every bin. One model and one calibration set, so no interval. This is an illustration that temporal shift can leave marginal coverage intact while degree bins differ by about 0.025; it is not a test of Part G.

### <a id="e13"></a>E13. A real chronological labelling process on ogbn-arxiv (Part K)

Pre-registered in [THEORY.md Part K](THEORY.md#part-k-a-real-non-random-labelling-process-chronological-labels-on-ogbn-arxiv-e13-k-1-to-k-4), which also records why the first design (labels from the oldest papers as a hub-bias case) was dropped before any model was trained: newer arXiv papers have a *higher* mean log-degree than older ones in this graph. Design: model trained and validated on papers up to 2014 (41,125; 200-epoch cap), calibration on 5000 papers from one window (2015, 2016, 2017, 2018, or 2015 to 2018 pooled; 20 draws each), test on all 48,603 papers from 2019 on; "matched" calibration is drawn with weights that give it the degree mix of the test papers (20 degree groups). MLP and GCN, 3 seeds (test accuracy 0.39 and 0.63; the MLP number is low because it saw only 28,800 old training papers). Files: [e13_arxiv.md](../results/e13_arxiv.md), [e13_arxiv_cells.csv](../results/e13_arxiv_cells.csv), [figure](../figures/e13_chronological.svg).

![E13](../figures/e13_chronological.svg)

*Figure: (a) test minus calibration coverage of standard CP per window, plain and degree-matched, mean ± standard deviation over seeds. (b) the same gap per model × seed × window: purple GCN, red MLP; points near the diagonal mean matching changed little.*

| Audit, plain calibration vs test | mean log-degree difference | z | rejections at 0.01 |
|---|---|---|---|
| 2015 | −0.251 | −18.9 | 100% |
| 2016 | −0.158 | −11.9 | 100% |
| 2017 | −0.088 | −6.7 | 100% |
| 2018 | −0.053 | −4.1 | 95% |
| 2015 to 2018 | −0.116 | −8.8 | 100% |

| Prediction | Outcome |
|---|---|
| K-1 audit detects the shift, calibration below test | **AGREED:** table above; sign negative in all draws. |
| K-2 gap < 0 in ≥ 90% of cells and larger for 2015 than 2018 | **FAILED:** the gap is **positive** (test over-covered) in 30 of 30 cells, +0.003 to +0.024; the monotone half held in 6 of 6 model × seed pairs (GCN: +0.023 for 2015 falling to +0.006 for 2018). |
| K-3 degree matching removes less than half of the gap | **AGREED:** median 3.6% (4.9% among the 21 cells with a gap of at least 0.01). The matched gap is as large as the plain one for 2015 to 2017. |
| K-4 methods compared (descriptive) | Standard CP over-covers the test papers in every window (test coverage 0.905 to 0.917); the worst of 10 degree bins is 0.887 to 0.900 for standard CP and 0.892 to 0.906 for Mondrian-5 (degree-window and fine-strata values are in the file). See the table in [e13_arxiv.md](../results/e13_arxiv.md). |

**What this does and does not show.** It is a real labelling process in which calibration papers differ in degree from the test papers in a direction and by an amount I did not choose, and the label-free audit detects it with the right sign and a dose-response (larger for earlier windows). It is *not* evidence that degree-biased labelling breaks coverage in practice: the coverage gap that exists is of the opposite sign from the one the degree story predicts for this graph, and matching the degree mix leaves it in place, so it is a non-degree shift between periods. Two checks make me trust the number: calibrating on a random 5000 of the 2019+ papers and testing on the rest gives coverage 0.8998 (GCN seed 0), and the true-label scores of 2015 papers are higher than those of the 2019+ papers (median 0.46 against 0.41, 90th percentile 0.88 against 0.85), which is what over-coverage needs. Top-1 accuracy falls slowly from 2015 to 2020 papers (GCN 0.640 to 0.618), so I do not have a mechanism for why the scores move the other way (the fitted temperature is 0.79, so the model is sharpened on old validation papers); that explanation is untested and I do not offer one. The post-stratified prediction from calibration data (K = 5) has mean absolute error 0.0125 against 0.0129 with no correction, for the same reason.

### <a id="e14"></a>E14 and E15. Is A1 enough, and is there a better recipe than Mondrian? (Parts L and M)

Pre-registered in [THEORY.md Part L](THEORY.md#part-l-is-assumption-a1-enough-e14-l-1-to-l-5) and [Part M](THEORY.md#part-m-a-practical-recipe-better-than-use-mondrian-e15-m-1-to-m-5). One pass over the stored E3/E4 logits (6 real graphs and DC-CSBM at h = 0.7, MLP, GCN, GraphSAGE and GAT, seeds 0 to 4, β' ∈ {0, 0.5, 1, 2}, 20 calibration re-draws) plus a random-walk crawl labelling on five graphs. A cell is a graph × model combination (seeds and draws averaged); worst-bin coverage is the minimum over 10 degree bins of the draw-averaged bin coverage. Files: [protocol.md](../results/protocol.md), [protocol_cells.csv](../results/protocol_cells.csv), [protocol_crawl_cells.csv](../results/protocol_crawl_cells.csv), [protocol_summary.json](../results/protocol_summary.json).

![E14 and E15](../figures/e15_protocol.svg)

*Figure: (a) explained fraction of the standard-CP gap by number of degree groups, one point per cell, black bar = median. (b) worst-bin shortfall (0.9 minus the lowest of 10 bin coverages) by selection exponent. (c) share of test nodes whose prediction set contains every class.*

**E14a: how much of the gap does degree explain?** Direct standardisation over degree groups, from calibration data only (the plug-in form of [Proposition 1' in Part L](THEORY.md#part-l-is-assumption-a1-enough-e14-l-1-to-l-5)). In the 29 cells with |gap| ≥ 0.01 at β' ∈ {1, 2}:

| groups | 2 | 5 | 10 | 20 | exact strata |
|---|---|---|---|---|---|
| median explained fraction | 0.59 | **0.73** | 0.78 | 0.79 | 0.77 |

The mean absolute error of the predicted test coverage over all 112 cells and selection strengths falls from 0.0086 (no correction) to 0.0041 (2 groups), 0.0026 (5) and 0.0023 (20 or exact strata). One cell (Chameleon MLP at β' = 2, gap 0.011) goes the wrong way with 5 groups, and the six weakest cells are in the table in protocol.md; five of them are DC-CSBM. E14b (descriptive): within the five degree bins the correlation between log-degree and the true-label score is small (median |ρ| 0.062), most negative in the lowest bin of Chameleon (−0.14) and DC-CSBM (−0.10), so the within-bin dependence that A1 neglects is weak but not zero where the lowest bin is wide.

**E14c: labelling by crawling.** The audit rejects in 500 of 500 crawls (mean |z| 12 to 48). Mondrian-5 raises worst-of-10-bin coverage above standard CP in 8 of 10 cells; the two exceptions are the Chameleon cells (395 calibration nodes), where Mondrian is at 0.861 (GCN) and 0.835 (MLP). On its own five bins it is at 0.892 or above everywhere and above standard in all 10 cells, so the "not enough" cells are cells where the evaluation bins are finer than the correction and calibration nodes are few.

**E15: the recipe.** Audit at level 0.05, then use a degree-adapted conformal method if it rejects. Results over 28 graph × model cells and 4 selection strengths:

| β' | marginal coverage: standard / Mondrian / degwindow | worst-bin shortfall: standard / Mondrian / degwindow | mean set size: standard / Mondrian / degwindow | full-set rate: standard / Mondrian / degwindow |
|---|---|---|---|---|
| 0 | 0.901 / 0.903 / 0.906 | 0.034 / 0.014 / 0.009 | 2.54 / 2.57 / 2.61 | 0.043 / 0.054 / 0.061 |
| 0.5 | 0.898 / 0.903 / 0.905 | 0.035 / 0.018 / 0.008 | 2.53 / 2.58 / 2.61 | 0.037 / 0.059 / 0.062 |
| 1 | 0.896 / 0.905 / 0.905 | 0.036 / 0.016 / 0.010 | 2.52 / 2.61 / 2.63 | 0.036 / 0.076 / 0.065 |
| 2 | 0.894 / 0.914 / 0.900 | 0.039 / 0.020 / 0.022 | 2.52 / 2.75 / 2.60 | 0.034 / 0.156 / 0.051 |

The worst-bin shortfall at β' = 0 (0.034 for standard CP) is the noise floor of taking the minimum of ten bins of a few hundred calibration nodes, not a selection effect.

| Prediction | Outcome |
|---|---|
| L-1 median explained fraction with 5 groups ≥ 0.80 | **FAILED:** 0.73; 34% of cells reach 0.8. |
| L-2 finer groups do not hurt | **AGREED:** exact strata − 5 groups = +0.037, 20 groups − 5 groups = +0.062. |
| L-3 within-bin dependence (descriptive) | median \|ρ\| 0.062. |
| L-4 audit rejects crawl labelling in ≥ 90% | **AGREED:** 500 of 500. |
| L-5 Mondrian helps in ≥ 70% of cells and one cell stays below 0.88 | **AGREED:** 8 of 10 cells; two Chameleon cells at 0.835 and 0.861 (on Mondrian's own 5 bins: none below 0.892). |
| M-1 degwindow marginal coverage 0.90 ± 0.01 at β' = 0 in ≥ 90% of cells | **FAILED:** 21 of 28 (75%); the 7 outside are Cora and CiteSeer at 0.911 to 0.918. With 54 to 67 nodes in the window the threshold is the 50th of 54 (or 62nd of 67) order statistic, whose expected coverage is 50/55 = 0.909 (62/68 = 0.912), so this is a rounding effect of the window size; I have not tested a fix. |
| M-2 degwindow full-set rate ≤ Mondrian's wherever Mondrian's exceeds 0.01, strictly lower on Chameleon and Squirrel at β' = 2 | **FAILED** on the first half: higher in 35 of 65 cells (15 at β' = 0, 11 at 0.5, 7 at 1, 2 at 2); the second half held (8 of 8 cells). |
| M-3 degwindow worst-bin ≥ Mondrian − 0.005 at β' ∈ {1, 2} in ≥ 75% of cells | **AGREED:** 84% of 56 cells. |
| M-4 audit false alarm ≤ 0.07; power ≥ 0.9 in every cell with ≥ 500 calibration nodes at β' = 1 | **AGREED:** false alarm 0.040 over 2,800 draws at β' = 0; power 1.00 in 24 of 24 cells. |
| M-5 degwindow set size ≤ 1.02 × standard at β' = 0 in ≥ 75% of cells | **FAILED:** 57% of cells; mean ratio 1.034. |

**Decision rule (written before the run).** Recommend degwindow over Mondrian-5 only if (a) the worst-bin shortfall falls by at least 0.005 with an interval excluding 0, or M-2 holds with a strict case, (b) set size is within 2% of Mondrian's and (c) M-1 holds. Result: shortfall difference +0.002, 95% bootstrap interval [−0.005, +0.008] over 56 cells, so (a) is not met; (b) is met (ratio 0.992); (c) is not met. **No better recipe than Mondrian-5 was found.** What the data support, and what I would write: run the audit first (it is label-free and works); use Mondrian on degree bins; check the number of calibration nodes per bin, because with fewer than 9 nodes in a bin at α = 0.1 the threshold is infinite and the bin gets the full label set. Where bins are that sparse and selection is strong, the degree window avoids most of the full-set predictions (Chameleon 0.43 → 0.12, Squirrel 0.52 → 0.13 at β' = 2) but on Squirrel it also leaves a worse worst bin (shortfall 0.070 against Mondrian's 0.016, marginal coverage 0.877 against 0.942): the window is too smooth for a strong degree effect. That last point is an observation from the same data, not a pre-registered result.

Audit-gated degwindow equals always-degwindow whenever selection is present (the audit rejects), and costs 0.1% more set size than standard CP at β' = 0 (always-on degwindow: 3.4%).

### <a id="e16"></a>E16. Randomized localized conformal prediction as a baseline (Part N)

Pre-registered in [THEORY.md Part N](THEORY.md#part-n-randomized-localized-conformal-prediction-as-a-baseline-e16-n-1-to-n-5), with one amendment made before any grid run (the bandwidth rule collapsed on a toy with many tied degrees and was replaced by a low-quantile rule). The E14/E15 pass was replayed with RLCP added (Hore and Barber 2023, Section 3, unsmoothed, Gaussian kernel on log(1 + degree), bandwidth set from degrees only so that nearly every node has an effective sample size equal to `degwindow`'s window). The replay reproduces all 11,840 stored E14/E15 rows exactly. (An earlier version of this repository stored 200 Chameleon and Squirrel crawl rows whose `degwindow` fields differed from a clean pass by up to 0.029, because they came from a repair run with a different random stream; the full re-run of 29 December 2026 replaced them, which changes the third decimal of a few `degwindow` crawl cells in [protocol.md](../results/protocol.md).)

![E16 and E17](../figures/e16_e17_rlcp_products.svg)

*Figure, left: mean worst-bin shortfall by selection strength over 28 cells. Middle and right: E17, below.*

| β' | marginal coverage: standard / Mondrian / degwindow / RLCP | worst-bin shortfall | mean set size | full-set rate |
|---|---|---|---|---|
| 0 | 0.901 / 0.903 / 0.906 / 0.905 | 0.034 / 0.014 / 0.009 / 0.009 | 2.54 / 2.57 / 2.61 / 2.62 | 0.043 / 0.054 / 0.061 / 0.067 |
| 0.5 | 0.898 / 0.903 / 0.905 / 0.905 | 0.035 / 0.018 / 0.008 / 0.010 | 2.53 / 2.58 / 2.61 / 2.62 | 0.037 / 0.059 / 0.062 / 0.067 |
| 1 | 0.896 / 0.905 / 0.905 / 0.903 | 0.036 / 0.016 / 0.010 / 0.015 | 2.52 / 2.61 / 2.63 / 2.61 | 0.036 / 0.076 / 0.065 / 0.061 |
| 2 | 0.894 / 0.914 / 0.900 / 0.901 | 0.039 / 0.020 / 0.022 / 0.021 | 2.52 / 2.75 / 2.60 / 2.61 | 0.034 / 0.156 / 0.051 / 0.059 |

| Prediction | Outcome |
|---|---|
| N-1 RLCP marginal coverage ≥ 0.895 at β' = 0 in ≥ 90% of cells | **AGREED:** 28 of 28; range 0.900 to 0.910. |
| N-2 RLCP set size > 1.02 × standard at β' = 0 in ≥ 75% of cells | **FAILED:** 46% of cells; mean ratio 1.039 (`degwindow` 1.034). |
| N-3 RLCP does not beat Mondrian-5 or `degwindow` on worst-bin shortfall at β' ∈ {1, 2} | **AGREED:** Mondrian − RLCP = −0.0002, 95% interval [−0.0050, +0.0044]; `degwindow` − RLCP = −0.0022, [−0.0073, +0.0030] (56 cells). |
| N-4 RLCP full-set rate ≤ Mondrian-5's in ≥ 75% of cells where Mondrian-5's exceeds 0.01 | **FAILED:** 52% of 65 cells. |
| N-5 at β' = 2, RLCP marginal coverage closer to 0.90 than standard CP's in ≥ 75% of the cells where standard is more than 0.01 away | **AGREED:** 15 of 15; mean distance from 0.90: standard 0.023, Mondrian 0.016, `degwindow` 0.012, RLCP 0.009. |

**Decision rule.** RLCP would replace `degwindow` only if it cut the worst-bin shortfall by at least 0.005 against both Mondrian-5 and `degwindow` with intervals above 0, and was within 2% of Mondrian-5's size. It does neither (size ratio 0.992 against Mondrian-5), so it is reported as a baseline and the recommendation of Part M stands. The unsmoothed RLCP is slightly conservative at β' = 0 (0.905), as its authors say it can be; I did not implement their smoothing step, so its set sizes are not an exact like-for-like comparison. Cost: 0.09 s per draw on average. Files: [rlcp.md](../results/rlcp.md), [rlcp_cells.csv](../results/rlcp_cells.csv), [rlcp.jsonl.gz](../results/raw/rlcp.jsonl.gz).

### <a id="e17"></a>E17. A real catalogue labelled by sales rank: ogbn-products (Part O)

Pre-registered in [THEORY.md Part O](THEORY.md#part-o-a-real-catalogue-where-labels-exist-for-best-selling-products-only-e17-o-1-to-o-6) before any degree was computed. The OGB split labels the top 8% of products by sales rank for training, the next 1.6% for validation and leaves the remaining 90% as the long tail. The data came from an unofficial Hugging Face mirror of the OGB archive (`zkchen/OGBProducts`); the node count (2,449,029), edge count (61,859,140 listed rows; 61,859,012 undirected edges after symmetrising and removing duplicates and self-loops) and the 47 classes match what the OGB documentation and papers report, and the mean degree is 50.5. The split sizes (196,615 / 39,323 / 2,213,091, i.e. 8.0%, 1.6% and 90.4%) sum to the node count, but I did not check them against OGB's own files, and papers describe the shares differently (8% / 2% / 90%, or 10% / 2% / 88%). Models: an MLP on the 100 node features and a one-hop SGC (linear head on the mean of the own and neighbour features), 3 seeds each; test accuracy 0.609 and 0.647. Calibration: 5,000 random nodes from the validation tier, 20 draws per seed; test: the whole long tail. Control: 5,000 random long-tail nodes for calibration, removed from the test set.

| tier | nodes | mean log(1 + degree) | median degree |
|---|---|---|---|
| training (top 8%) | 196,615 | 4.71 | 113 |
| validation (next 1.6%) | 39,323 | 4.16 | 75 |
| test (long tail) | 2,213,091 | 2.99 | 21 |

| | MLP | SGC |
|---|---|---|
| audit rejects (120 draws each) / mean z | 100% / 64.9 | 100% / 64.9 |
| standard-CP test coverage, sales-rank calibration | **0.801** (per seed 0.802, 0.803, 0.799) | **0.779** (0.779, 0.779, 0.779) |
| standard-CP test coverage, random calibration | 0.901 | 0.900 |
| post-stratified prediction from calibration data (5 degree bins) | 0.902 (explained fraction −0.02) | 0.874 (0.22) |
| Spearman ρ(log-degree, correct) in the long tail | −0.073 | +0.115 |
| coverage in degree deciles 1 to 10 (standard CP) | 0.81 0.83 0.82 0.81 0.80 0.79 0.79 0.80 0.78 0.74 | 0.68 0.76 0.77 0.78 0.79 0.80 0.81 0.83 0.83 0.82 |
| Mondrian-5 / degree window / RLCP: marginal coverage | 0.800 / 0.797 / 0.801 | 0.815 / 0.808 / 0.808 |
| same, worst of 10 degree bins (standard CP: 0.741 / 0.681) | 0.743 / 0.748 / 0.745 | 0.795 / 0.760 / 0.798 |
| mean set size: standard / Mondrian-5 / degree window / RLCP | 3.54 / 3.55 / 3.51 / 3.61 | 2.69 / 3.83 / 3.39 / 3.77 |

The total-variation distance between the class priors of the validation tier and the test tier is 0.166.

| Prediction | Outcome |
|---|---|
| O-1 audit rejects in ≥ 95% of draws with calibration at higher degree | **AGREED:** 120 of 120, difference +1.17 in mean log(1 + degree). |
| O-2 standard-CP coverage differs from 0.90 by more than 0.01 for both models | **AGREED:** 0.801 and 0.779. |
| O-3 sign rule: coverage below 0.90 if accuracy rises with degree (ρ > 0.05), above if it falls (ρ < −0.05) | **FAILED for the MLP, held for SGC:** MLP ρ = −0.073 predicted above 0.90, observed 0.801; SGC ρ = +0.115 predicted below, observed 0.779. |
| O-4 degree explains less than half of the gap (explained fraction below 0.5, both models) | **AGREED**, more strongly than predicted: −0.02 and +0.22. |
| O-5 random calibration restores 0.90 ± 0.01 | **AGREED:** 0.901 and 0.900. |
| O-6 methods compared (descriptive) | no degree-based method restores coverage; see the table. |

**What this shows.** Labelling by sales rank is a real, documented, non-random process; it makes the labelled products much higher in degree than the long tail, the label-free audit detects it with z ≈ 65, and standard CP calibrated on the labelled products under-covers the long tail by 0.10 to 0.12, with random calibration (same size, same model) at 0.90. So the audit's detection and the coverage failure are both real. But the failure is spread over every degree decile (0.74 to 0.83 for the MLP), the degree-based predictor predicts almost no gap, and Mondrian, the degree window and RLCP all stay near 0.80. The degree shift is a symptom of the labelling process, not the cause of the failure. I did not identify the cause. What the data show is that the model is much less accurate on the long tail than on held-out best sellers (0.61 against 0.78 for the MLP, 0.65 against 0.87 for SGC; the best-seller figures are measured on the 30% of the training tier not used for fitting) and that the class mix differs. Whether that is a shift in the features, in the classes or in how labels relate to features is not tested here, apart from E17b. One more descriptive fact points the same way: with random calibration the prediction sets are about twice as large as with best-seller calibration (MLP 6.5 against 3.5 labels, SGC 9.1 against 2.7), that is, the best sellers' scores are much lower than the long tail's, so the threshold they give is far too small.

**E17b (exploratory, not pre-registered).** Weighted conformal prediction with a density ratio from a *linear* domain classifier on the features, on log-degree, or on both ([Part O addendum](THEORY.md#part-o-a-real-catalogue-where-labels-exist-for-best-selling-products-only-e17-o-1-to-o-6)). The re-run reproduces E17's per-draw standard-CP coverage in all 120 draws.

| weights | MLP coverage / worst of 10 bins | SGC coverage / worst of 10 bins |
|---|---|---|
| none (standard CP) | 0.801 / 0.741 | 0.779 / 0.681 |
| features and degree | 0.801 / 0.740 | 0.822 / 0.742 |
| degree only | 0.800 / 0.739 | 0.810 / 0.719 |
| features only | 0.802 / 0.742 | 0.782 / 0.687 |

None reaches 0.90. Linear reweighting moves SGC's coverage by up to +0.04 and the MLP's by nothing. A nonlinear domain classifier could do better; I did not try one, so this rules out only what a linear density-ratio correction can repair, and it is a weaker statement than "this is not a covariate shift". Files: [e17_products.md](../results/e17_products.md), [e17_cells.csv](../results/e17_cells.csv), [e17.jsonl.gz](../results/raw/e17.jsonl.gz), [e17b.jsonl.gz](../results/raw/e17b.jsonl.gz).

### <a id="e18"></a>E18. Why coverage fails on the ogbn-products tail, and what repairs it (Part P)

Same models, seeds and calibration draws as E17; the re-run reproduces E17's standard-CP coverage and its random-control coverage in all 120 draws (largest difference 3e-8). Pre-registered in [Part P](THEORY.md#part-p-why-does-coverage-fail-on-the-ogbn-products-long-tail-and-what-repairs-it-e18-p-1-to-p-5) before any E18 number existed. Figure: [`figures/e18_products_diagnosis.svg`](../figures/e18_products_diagnosis.svg).

**The failure is the model being overconfident on the long tail.** With the randomised APS score, a calibrated model gives a true-label score that is uniform on (0, 1). On the best-seller tier it is (Kolmogorov–Smirnov distance to uniform 0.009 for the MLP and 0.013 for SGC); on the long tail it is not (0.110 and 0.128): the share of nodes whose true-label score exceeds 0.9 is 0.20 (MLP) and 0.22 (SGC) instead of 0.10, which is exactly the coverage shortfall. Top-label calibration error is 0.013 / 0.024 on the best sellers and 0.081 / 0.118 on the tail, and the temperature that minimises the tail's NLL is 1.61 (MLP) and 2.08 (SGC) against 0.93 and 1.01 fitted on held-out best sellers. P-1 and P-2 agreed.

| P | outcome |
|---|---|
| P-1 true-label score uniform on the labelled tier, not on the tail | **AGREED** (KS 0.009 / 0.013 against 0.110 / 0.128) |
| P-2 overconfident on the tail (ECE at least 3x, tail temperature above fitted) | **AGREED** (ECE ratio 6.2 and 4.9; T 1.61 and 2.08 against 0.93 and 1.01) |
| P-3 classwise CP and oracle label-shift weighting both leave coverage below 0.85 | **FAILED** (MLP 0.888 and 0.862; SGC 0.845 and 0.819) |
| P-4 both nonlinear covariate weightings leave coverage below 0.85 | **FAILED, but not a repair** (features: MLP 0.841, SGC 0.947 with sets of 24.3 labels; confidence: 0.799 and 0.812) |
| P-5 for m ≥ 200 random tail labels, mean coverage 0.90 ± 0.01 and 5th percentile ≥ 0.86 | **FAILED narrowly** (means 0.891 to 0.903 over all m; 5th percentile 0.8585 for SGC and 0.8607 for MLP at m = 200; 0.876 and above for m ≥ 500) |

Coverage on the long tail (mean over 3 seeds × 20 draws = 60 per model; set size = mean number of labels per set):

| method | MLP coverage | MLP size | SGC coverage | SGC size |
|---|---|---|---|---|
| standard CP, best-seller calibration | 0.801 | 3.5 | 0.779 | 2.7 |
| label-shift weights with the *test tier's* class mix (oracle, not a method) | 0.862 | 4.9 | 0.819 | 3.5 |
| classwise CP (exact rule: classes with fewer than 9 calibration nodes always included) | 0.888 | 30.6 | 0.845 | 29.0 |
| covariate weights, MLP domain classifier on features and degree | 0.841 (5th to 95th percentile 0.749 to 0.941) | 5.4 | 0.947 (0.892 to 0.995) | 24.3 |
| covariate weights, MLP domain classifier on confidence summaries | 0.799 | 3.5 | 0.812 | 3.3 |
| standard CP, 50 random tail labels | 0.903 (0.825 to 0.963) | 8.1 | 0.897 (0.821 to 0.954) | 11.4 |
| standard CP, 100 random tail labels | 0.895 (0.847 to 0.934) | 6.6 | 0.891 (0.844 to 0.933) | 9.2 |
| standard CP, 200 random tail labels | 0.896 (0.861 to 0.926) | 6.5 | 0.895 (0.859 to 0.926) | 9.0 |
| standard CP, 500 random tail labels | 0.902 (0.880 to 0.922) | 6.6 | 0.899 (0.877 to 0.914) | 9.1 |
| standard CP, 1,000 random tail labels | 0.901 (0.886 to 0.916) | 6.6 | 0.901 (0.884 to 0.914) | 9.3 |
| standard CP, 5,000 random tail labels (the E17 control) | 0.901 | 6.5 | 0.900 | 9.1 |

**What this says.**

* *Nothing that uses only best-seller labels repairs it.* Class mix is a real but partial cause: oracle weights built from the test tier's class frequencies (which nobody has at deployment) close about 62% of the gap for the MLP and 33% for SGC and still leave coverage at 0.862 and 0.819, so a label-shift estimate could not be expected to do better. Classwise CP reaches 0.888 and 0.845 only by putting about 25 of the 47 classes in every set: only 34 classes occur in the validation tier at all, and in a 5,000-node draw 24.7 classes on average have fewer than 9 calibration nodes, so their threshold is infinite (the exact finite-sample rule; its behaviour in this regime is described by Ding et al. 2023, read). Nonlinear covariate weighting is unstable: the effective sample size of the weights is about 61 to 69 of 5,000, the largest weight is about 190 to 240 times the mean, and coverage varies from draw to draw (standard deviation 0.063 for the MLP). For SGC it reaches 0.947 only because sets are 24.3 labels long (13% are the full label set), against the 9.1 that calibrating on tail labels needs. Weights built from confidence summaries do nothing.
* *What does repair it is labels from the deployment population.* A random sample of a few hundred tail labels gives mean coverage 0.891 to 0.903 for every m from 50 to 5,000; the spread is what the finite-sample theory gives (standard deviation 0.022 at m = 200 against 0.021 from the Beta distribution of conformal coverage), so a single run at m = 200 can land at about 0.86, at m = 500 at about 0.88. My pre-registered 5th-percentile bound of 0.86 was too tight for m = 200 and was missed by 0.0015 for SGC; the result is reported as failed. The price is set size: the sets are 6.5 (MLP) and 9.0 (SGC) labels, against the 3.5 and 2.7 that best-seller calibration reports. Those small sets are the misleading ones; the larger ones are what a 90% guarantee on this population costs.
* *Class support facts computed after seeing the numbers (post hoc, from the labels, for context only).* The validation tier contains 34 of the 47 classes and the training tier 42. The 13 classes missing from the validation tier hold 1.6% of the tail; the 5 classes missing from the training tier hold 1.6%, almost all of it one class (class 42, 32,500 tail nodes, none in training), so no model of this kind can cover them with small sets. Class 12 is 5.8% of the tail but 1.3% of the validation tier.
* *Per class, standard CP is below 0.85 for 68% (MLP) and 85% (SGC) of the 34 classes present in both tiers.* The shortfall is therefore broad, not a few classes.

**E18b (exploratory, not pre-registered).** With m tail labels, is it better to fit a new temperature on half and set the threshold on the other half? No. The recalibrated temperature moves to about 1.5 to 1.6 (MLP) and 2.0 to 2.1 (SGC), which matches the oracle tail value, but sets get larger, not smaller: at m = 200 MLP 7.9 labels against 6.5 for using all 200 labels on the threshold, SGC 13.1 against 9.2, with the same mean coverage (0.901 and 0.906 against 0.896 and 0.897). Using all m labels for the threshold is best at every m tried (100, 200, 500, 1,000). Evaluation on 200,000 random tail nodes, with its own randomisation, so these are not digit-for-digit comparable with the table above; the direct baseline agrees with it to 0.002.

**E18c (exploratory, not pre-registered).** Classwise CP with the standard threshold for classes with fewer than 9 calibration nodes (the "null cluster" rule of clustered CP, Ding et al. 2023): MLP 0.852 coverage with 5.9 labels per set (standard CP on the same evaluation: 0.802 and 3.6), SGC 0.810 with 4.4 (0.780 and 2.7). It improves on standard CP and does not repair the failure; it is not a tuned clustered CP.

**What I cannot say.** I did not test a label-shift estimate from predictions (it cannot beat the oracle weights above), a classifier-based density ratio with more careful regularisation, or the clustered CP of Ding et al. itself. The tail's within-class change (the part that class mix does not explain) is not decomposed further; the 4.5-fold rise in class 12 and the classes unseen in training are two visible contributors, not a complete account. Files: [e18_products_diag.md](../results/e18_products_diag.md), [e18_cells.csv](../results/e18_cells.csv), [e18b_cells.csv](../results/e18b_cells.csv), [e18.jsonl.gz](../results/raw/e18.jsonl.gz), [e18b.jsonl.gz](../results/raw/e18b.jsonl.gz), [e18c.jsonl.gz](../results/raw/e18c.jsonl.gz).

### <a id="e7b"></a>E7b. Sensitivity of CaGCN to its open training details (exploratory)

12 combinations of learning rate {0.001, 0.01}, epochs {50, 200, 500} and dropout {0, 0.5}, GCN base model, 5 seeds, on Cora, CiteSeer, Squirrel and Chameleon. None beats temperature scaling on Cora or CiteSeer, even when picked on the test nodes (best 0.039 vs 0.034 on Cora, 0.042 vs 0.033 on CiteSeer); all beat it on Squirrel (TS 0.059) and Chameleon (TS 0.089). Files: [e7b_cagcn_sensitivity.csv](../results/e7b_cagcn_sensitivity.csv), [`e7b_cagcn_sensitivity.md`](../results/e7b_cagcn_sensitivity.md); code [`cagcn_sensitivity.py`](../experiments/cagcn_sensitivity.py).

## Protocol notes

**Full re-run (29 to 30 December 2026).** Every experiment E1 to E18c was re-run from an empty `results/` directory with [`experiments/reproduce_all.sh`](../experiments/reproduce_all.sh) (2 CPU cores, about 11 hours; the ogbn-products cache was rebuilt from the archive and is byte-identical to the earlier one). Raw rows of E1, E3 to E8, E10 to E13, E17, E17b, E18, E18b and E18c are identical to the committed ones in every field except wall-clock times, and every table derived from them is identical (differences below 1e-9, plus the `seconds` columns, which are machine-dependent and were not replaced). Two things changed. (1) 200 Chameleon and Squirrel crawl rows of E14/E15 whose `degwindow` fields had come from a repair run now come from a clean pass; the third decimal of a few `degwindow` crawl cells in [protocol.md](../results/protocol.md) moved (largest coverage change 0.029 in a single draw, 0.0005 in a cell mean), and no number quoted in this file changed. (2) E16: the replay now reproduces all stored rows, and the RLCP summary moved in the fourth decimal (N-3 intervals; see above), with no change in any outcome. The re-run also found and fixed a bug: after the `_L2` infix was added to logit file names, `selection_theory.py` and `protocol.py` silently skipped the synthetic graph; the patterns now accept both names, and E8 reproduces its 28,000 rows exactly.

Three things found while running the experiments that affect how the numbers should be read:

* **One calibration draw per seed is too noisy for small groups.** With 30 to 60 calibration nodes in the lowest-degree bin, the coverage of one calibration set has a standard deviation of about 0.04, so a single draw per seed produced an apparent Mondrian "failure" that was noise. The trained model is therefore held fixed and the calibration set is re-drawn 20 times under the same selection rule.
* **Ties at a degree-quantile boundary stay in the lower bin.** An earlier binning sent tied values to the upper bin, which left PubMed's lowest quintile empty. Bins are now (q_(k-1), q_k]. Covered by `test_degree_bins_put_lowest_degrees_in_bin_zero_with_ties`.
* **DAPS keeps the own score of isolated nodes.** Their neighbour mean is 0, which shrank the diffused score and gave them the full label set. Covered by `test_daps_leaves_isolated_scores_unchanged`.

The worst-bin coverage in the generated tables is the minimum of the per-bin averages, not the average of per-draw minima (the latter is biased low).

## File index

| what | where |
|---|---|
| all generated tables | [`results/summary.md`](../results/summary.md) |
| per-experiment CSVs | [`results/`](../results) |
| raw per-run data (gzipped JSON lines) | [`results/raw/`](../results/raw) |
| figures | [`figures/`](../figures) |
| experiment scripts | [`experiments/`](../experiments) |
| theory and registers | [`THEORY.md`](THEORY.md) |
| overview and setup | [`README.md`](../README.md) |
