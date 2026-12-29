# Can you trust a GNN on the nodes that matter?

[![tests](https://github.com/baksho/gnn-structural-reliability/actions/workflows/ci.yml/badge.svg)](https://github.com/baksho/gnn-structural-reliability/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![pytorch](https://img.shields.io/badge/PyTorch-from%20scratch-EE4C2C?logo=pytorch&logoColor=white)
![tests](https://img.shields.io/badge/tests-68%20passing-brightgreen)
![preregistered](https://img.shields.io/badge/predictions-pre--registered-blue)
[![license](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

**A controlled audit of how reliable GNN node classification is (accuracy, calibration and conformal coverage) across graph structure, with uncertainty fixes that carry guarantees.**

GNN papers usually report a single accuracy number per dataset. In practice you need to know *which predictions to trust*. For a sparsely connected node, a rarely studied gene or a new user, the graph gives the model little to work with. And labels are rarely collected at random: well-connected nodes get labelled first.

This repo asks four questions and answers them with controlled experiments:

1. **Where does message passing help or hurt?** It sweeps homophily on a synthetic graph where it is a knob, and tests predictions derived *before* the runs ([docs/THEORY.md](docs/THEORY.md)).
2. **Is uncertainty equally reliable for every node?** It measures calibration and conformal coverage *per degree bin*, not just on average.
3. **What happens when labels are biased toward hubs, and what fixes it?** It compares standard split conformal, DAPS, weighted conformal and Mondrian (group-conditional) conformal.
4. **Is post-hoc calibration enough, and do the findings survive tuning?** It compares temperature scaling with a graph-aware per-node calibrator (CaGCN) and re-runs part of the synthetic sweep over a hyperparameter grid.

Everything is implemented from first principles in PyTorch: GCN, GraphSAGE and GAT layers, the graph generator, calibration, and every conformal method. PyG is used only to download datasets and as a numerical reference in tests.

**Where to read what:** this README is the overview. [docs/THEORY.md](docs/THEORY.md) holds the derivations and every pre-registered prediction. [docs/RESULTS.md](docs/RESULTS.md) holds all results, every table and every figure, each linked to its data file. Experiment IDs (E1, E3 to E7) and prediction IDs (P1 to P4, C1 to C3, E5-x, E6-x, E7-x) are defined in the [experiment register](docs/THEORY.md#experiment-register) and the [prediction register](docs/THEORY.md#prediction-register).

## Table of contents

- [About](#about)
- [Tech stack](#tech-stack)
- [Architecture and pipeline](#architecture-and-pipeline)
- [Project setup](#project-setup)
- [Repository layout](#repository-layout)
- [Reproduction notes](#reproduction-notes)
- [Results and main findings](#results-and-main-findings)
  - [Theory predictions vs. results](#theory-predictions-vs-results)
  - [Main findings](#main-findings)
  - [What did not hold up](#what-did-not-hold-up)
  - [Key figures](#key-figures)
- [Limitations](#limitations)
- [References](#references)
- [License](#license)

## About

**The setting.** Transductive node classification with a small set of labelled nodes. The audit separates three things that a single accuracy number mixes: how accurate the model is per node group (degree quintiles), whether its confidence is calibrated, and whether conformal prediction sets cover the true label at the promised rate for each group.

**Why synthetic and real graphs.** On a degree-corrected contextual stochastic block model (DC-CSBM, [`csbm.py`](src/gnnrel/data/csbm.py)) homophily and degree are set by hand, so effects can be attributed to causes. The same questions are then repeated on six real graphs, and the findings that do not transfer are reported as such.

**What is pre-registered.** The first-order analysis in [THEORY.md Part A](docs/THEORY.md#part-a-where-should-a-gcn-fail-first-order-analysis-of-one-aggregation-step-p1-to-p4) predicts where a GCN fails and in which direction the degree effect goes. The follow-up experiments (depth, tuning, CaGCN) each had their predictions and decision rule written before they were run. Where a prediction failed, [RESULTS.md](docs/RESULTS.md#predictions-versus-outcomes) says so.

**What this is not.** It is not a new method. It is a controlled audit with implemented baselines and carefully stated claims. The narrow claim: under hub-biased labelling, standard split conformal prediction loses its coverage (below target on some graphs, above on others, and for the lowest-degree nodes on Squirrel and Chameleon), and Mondrian conformal by degree bin restores per-bin coverage at a measurable set-size cost. Degree-related conditional coverage of conformal GNNs is not new in itself: CF-GNN ([Huang et al., NeurIPS 2023](https://arxiv.org/abs/2305.14535)) already reports conditional coverage over network features, and DAPS ([Zargarbashi et al., ICML 2023](https://proceedings.mlr.press/v202/h-zargarbashi23a.html)) is a baseline here. A complete prior-work check has not been done.

## Tech stack

**Language and libraries.** Python 3.10+, PyTorch (CPU is enough), NumPy, pandas, SciPy, matplotlib. PyTorch Geometric is optional: it downloads the real datasets and serves as a numerical reference in tests. Tests: pytest. CI: GitHub Actions.

**Models** (all written from scratch in [`models.py`](src/gnnrel/models.py)): 2-layer MLP, GCN, GraphSAGE (mean) and GAT (8 heads; 2 layers only). E5 also trains 1- and 3-layer GCNs.

**Calibration:** top-label ECE (15 bins), temperature scaling, CaGCN (node-wise temperature from a 2-layer GCN, re-implemented from the paper in [`cagcn.py`](src/gnnrel/cagcn.py)) and a per-degree-bin temperature control.

**Conformal methods** ([`conformal.py`](src/gnnrel/conformal.py)): standard split CP, DAPS, weighted CP, Mondrian by degree bin, Mondrian with within-bin weights; randomised APS scores, α = 0.1.

**Datasets.**

| dataset | nodes | edges (undirected) | features | classes | edge homophily | adjusted homophily | source |
|---|---|---|---|---|---|---|---|
| DC-CSBM (synthetic) | 3,000 | ≈ 14,700–14,950 (target mean degree 10) | 32 (Gaussian) | 5 | swept 0 → 1 | — | generated by [`csbm.py`](src/gnnrel/data/csbm.py) |
| Cora | 2,708 | 5,278 | 1,433 (bag of words) | 7 | 0.81 | 0.77 | Sen et al. 2008, via Yang et al. 2016 |
| CiteSeer | 3,327 | 4,552 | 3,703 (bag of words) | 6 | 0.74 | 0.67 | Sen et al. 2008, via Yang et al. 2016 |
| PubMed | 19,717 | 44,324 | 500 (TF-IDF) | 3 | 0.80 | 0.69 | Namata et al. 2012, via Yang et al. 2016 |
| Chameleon | 1,974 (2,277 before deduplication) | 27,474 | 2,325 | 5 | 0.24 | 0.03 | Rozemberczki et al. 2021, 5-class version of Pei et al. 2020 |
| Squirrel | 5,011 (5,201 before deduplication) | 182,894 | 2,089 | 5 | 0.23 | 0.00 | Rozemberczki et al. 2021, 5-class version of Pei et al. 2020 |
| Actor | 7,600 | 26,659 | 932 (binary keywords) | 5 | 0.22 | 0.00 | Tang et al. 2009, graph from Pei et al. 2020 |

* The statistics above are recomputed from the loaded data, after preprocessing.
* All real graphs are downloaded through PyTorch Geometric: `Planetoid` for Cora, CiteSeer and PubMed, and `WikipediaNetwork(geom_gcn_preprocess=True)` for Chameleon and Squirrel, and `Actor` for Actor. They are cached in `data/`, which is not committed.
* Features are row-normalised for the citation graphs and Actor. Chameleon and Squirrel are used as distributed, minus 303 and 190 exact feature+label duplicates.
* **The public Planetoid split (20 labels per class) is not used.** Every seed draws its own 20/10/20/50 split, either uniformly or hub-biased, because the audit needs a calibration set and control over how labels are selected.
* Datasets I planned but could not download in the build environment: Amazon co-purchase, and the benchmarks of Platonov et al. (2023) (Roman-empire, Amazon-ratings, Minesweeper), whose host returned HTTP 403. Squirrel and Actor were added instead; they come from the Geom-GCN files on GitHub. Texas, Wisconsin and Cornell download fine but have only 183–251 nodes, too few for per-degree-bin conformal analysis, so they are not used.

## Architecture and pipeline

```mermaid
flowchart LR
    subgraph DATA["1 · Data"]
        S["DC-CSBM generator<br/>knobs: homophily, degree tail, feature SNR"]
        R["Real graphs<br/>Cora · CiteSeer · PubMed ·<br/>Chameleon · Squirrel · Actor"]
    end
    SP["2 · Splits<br/>train / val / calib / test<br/>uniform or hub-biased: P ∝ (deg+1)^β"]
    M["3 · Models, written from scratch<br/>MLP · GCN · GraphSAGE · GAT"]
    TS["4 · Calibration<br/>temperature scaling on val nodes<br/>(compared with CaGCN in E7)"]
    CP["5 · Conformal prediction sets<br/>standard · DAPS · weighted ·<br/>Mondrian by degree · Mondrian + weights"]
    EV["6 · Evaluation per degree bin<br/>accuracy · ECE · coverage · set size<br/>20 calibration re-draws, model fixed"]
    TH["Pre-registered predictions<br/>docs/THEORY.md"]
    S --> SP
    R --> SP
    SP --> M --> TS --> CP --> EV
    TH -. compared with .-> EV
```

Each stage maps to one module in [`src/gnnrel/`](src/gnnrel): `data/` (1–2), `models.py` + `train.py` (3), `calibration.py` + `cagcn.py` (4), `conformal.py` (5), `evaluate.py` (6).

## Project setup

**Experiment labels.** Wherever this section (or any other) refers to an experiment such as E5 or E6, the complete list is in the [experiment register](docs/THEORY.md#experiment-register) (also reproduced in [RESULTS.md](docs/RESULTS.md#experiments)): for each experiment, its question, design, code, raw data and outputs. The experiments are E1 and E3 to E7 as described here, plus the later E8 to E10 and the E6+/E6R extension listed in the register. **There is no E2:** that number was never assigned to an experiment, so the numbering skips it (the per-degree analysis, which one might look for under it, is part of E1). The labels were kept because they appear in file names, figures and results.

Setup at a glance:

* **Synthetic graphs:** degree-corrected contextual SBM ([`csbm.py`](src/gnnrel/data/csbm.py)). 3,000 nodes, 5 classes, Pareto(2.5) degree propensities, Gaussian features with SNR 1.5 (MLP ≈ 62% accuracy). Homophily is swept from 0 to 1. Graph sample, split and initialisation all vary with the seed.
* **Real graphs:** Cora, CiteSeer and PubMed (homophilous), plus Chameleon, Squirrel and Actor (heterophilous, edge homophily 0.22–0.24). Chameleon and Squirrel have known duplicate nodes (Platonov et al., 2023); I remove exact feature+label duplicates (303 and 190 nodes), which is less strict than their filtered versions, so results on them are indicative only.
* **Models:** 2-layer MLP, GCN, GraphSAGE (mean) and GAT (8 heads; 2 layers only). E5 also trains 1- and 3-layer GCNs. All use one fixed standard configuration (64 hidden, dropout 0.5, Adam lr 0.01, weight decay 5e-4, early stopping on validation NLL). E1, E3, E4 and E5 measure this default behaviour on purpose; E6 repeats part of E1 over a grid of weight decay × dropout (hidden size and learning rate stay fixed).
* **Splits:** 20% train / 10% validation / 20% calibration / 50% test. Hub-biased labelling draws the labelled nodes with P ∝ (deg+1)^β. For conformal evaluation the trained model is held fixed and the calibration set is re-drawn 20 times under the same rule. One draw per seed is too noisy for small groups; see [protocol notes](docs/RESULTS.md#protocol-notes).
* **Calibration:** top-label ECE with 15 bins, before and after temperature scaling fitted on validation nodes. At h ≥ 0.9 validation accuracy is ~100% and the fitted T collapses toward 0; that's degenerate but harmless. E7 compares temperature scaling with CaGCN (a 2-layer GCN on the logits that outputs one temperature per node, trained on the validation nodes) and with one temperature per degree quintile. Several CaGCN training details are not in the paper; our choices are in [`cagcn.py`](src/gnnrel/cagcn.py) and [THEORY.md Part F](docs/THEORY.md#part-f-is-post-hoc-calibration-enough-temperature-scaling-versus-cagcn-e7-1-to-e7-5-e7b).
* **Conformal:** randomised APS scores, α = 0.1. Methods: standard split CP; DAPS (λ = 0.5); weighted CP with degree-bin likelihood ratios (coarse quintiles, and fine strata with ≥ 20 calibration nodes each); Mondrian by degree bin; Mondrian with within-bin weights. Degree bins are quantile bins over *all* nodes, so they are label-free. Tied degrees stay in one bin, which gives fewer than 5 bins on CiteSeer and PubMed.

### Engineering

* **68 tests** ([tests/](tests)):
  * every layer is **numerically identical to PyTorch Geometric** with copied weights (GCN, SAGE, GAT with 1–4 heads, concat and mean), including graphs with isolated nodes;
  * the sparse-feature path equals the dense path in outputs and gradients;
  * the **statistical guarantees are checked empirically**: marginal coverage and its upper bound over 200 draws, Mondrian group-conditional coverage, weighted CP under a known covariate shift, and within-group re-weighting;
  * temperature scaling recovers a known distortion; the CSBM homophily knob is accurate to ±0.03;
  * the layer-count option is checked against hand-computed 1- and 2-layer GCNs, and by perturbing one node's feature to confirm that exactly the nodes within L hops change; unsupported depths raise an error instead of being ignored;
  * the duplicate-node filter merges only nodes with identical features *and* label, and remaps edges correctly;
  * CaGCN: the calibration loss equals a hand computation of the paper's Eq. 9, temperatures are positive and the argmax never changes, fitting is deterministic and uses only validation labels.
* **Resumable experiment runner:** every job is appended to JSONL as it finishes, and logits are saved so analyses can be redone without retraining.
* **CI** (GitHub Actions) runs the tests plus a pipeline smoke test.

## Repository layout

```
src/gnnrel/
  graph_ops.py      sparse propagation, GCN/mean normalisation, segment softmax, homophily measures
  models.py         GCNConv, SAGEConv, GATConv, MLP from first principles (dense or sparse input)
  data/csbm.py      degree-corrected contextual SBM
  data/real.py      Planetoid, Chameleon, Squirrel and Actor loaders (with deduplication)
  data/splits.py    random / hub-biased splits, biased calibration re-draws
  train.py          full-batch training, early stopping on validation NLL
  calibration.py    ECE, temperature scaling, reliability curves
  cagcn.py          CaGCN node-wise temperature (Wang et al. 2021) and a per-degree-bin temperature baseline
  conformal.py      APS/THR scores, split / Mondrian / weighted / DAPS conformal, degree bins & strata
  evaluate.py       one call → every reliability metric, overall and per degree bin
experiments/
  run.py                  experiment grid: E1 homophily sweep, E3 selection bias, E4 real graphs, E5 depth
  tuning.py               E6: hyperparameter grid on the synthetic sweep
  calibrators.py          E7: temperature scaling vs CaGCN vs per-degree temperature, on the saved logits
  cagcn_sensitivity.py    E7b: CaGCN learning rate / epochs / dropout
  parity_diagnostic.py    E5b: linear read-out of the propagation operator (post hoc)
  analyze.py              tables + figures
tests/                    68 tests (see Engineering)
results/                  summary.md, per-experiment CSVs, raw/*.jsonl.gz
figures/                  PNG figures
docs/THEORY.md            derivations, experiment and prediction registers, pre-registered predictions
docs/RESULTS.md           all results and findings, with figures, linked to the data files
```

Direct links: [`THEORY.md`](docs/THEORY.md) · [`RESULTS.md`](docs/RESULTS.md) · [`results/summary.md`](results/summary.md) · [`Makefile`](Makefile) · [`CI workflow`](.github/workflows/ci.yml) · [`LICENSE`](LICENSE)

## Reproduction notes

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build
pip install -e ".[dev]"
make test          # < 1 min
make smoke         # tiny version of every experiment
make experiments   # full grid (E1 to E7): ~2,000 training runs, several hours on 2 CPU cores
make figures       # results/*.csv, results/summary.md, figures/*.png
```

* The committed [`results/raw/*.jsonl.gz`](results/raw) let `make figures` reproduce every table and plot without retraining. Logits (`results/logits/`) and downloaded data (`data/`) are not committed; E7 and E7b need the logits, so re-run `make experiments` to regenerate them.
* Runs are resumable: every job is appended to a JSONL file as it finishes, and an interrupted `make experiments` continues where it stopped.
* Bit-for-bit reproducibility needs one CPU thread (`torch.set_num_threads(1)`, which the experiment scripts and tests set), because scatter-add is not deterministic across threads.
* ogbn-arxiv (E11, E12) is not downloaded by the code: unzip the OGB release yourself and set `GNNREL_ARXIV_DIR` to the folder that holds `raw/` and `split/` (`python experiments/arxiv.py e11 --part 0 --parts 2`, then `e12`; each job takes 3 to 23 minutes on one CPU core). The dataset is not part of this repository.
* Real-graph runs download data through PyTorch Geometric on first use. The Platonov et al. (2023) benchmarks were not reachable from the build environment (HTTP 403) and are not used.
* Seeds: E1 5, E3 10, E4 10, E5 20, E6 3. A seed varies the graph sample (synthetic), the split and the initialisation together.
* Full-grid runtime is several hours on 2 CPU cores; the E4 PubMed jobs dominate (GAT about 5 minutes per job).

## Results and main findings

All numbers below come from the committed raw data. The full set of tables and figures is in [docs/RESULTS.md](docs/RESULTS.md); the machine-generated tables are in [results/summary.md](results/summary.md).

### Theory predictions vs. results

Written before the full grid was run ([docs/THEORY.md](docs/THEORY.md)). Prediction IDs are defined in the [prediction register](docs/THEORY.md#prediction-register).

| prediction | result |
|---|---|
| **P1** GCN accuracy minimum at h\* ≈ 0.12, not at h = 0 | **AGREED:** argmin ∈ {0.10, 0.15} in all seeds; accuracy recovers to 0.45 at h = 0 |
| **P2** GCN beats MLP only for h ≳ 0.39; never on the heterophilous side | **AGREED:** crossover between h = 0.3 (0.525 vs 0.615) and h = 0.4 (0.677 vs 0.615); GCN < MLP for all h ≤ 0.3 |
| **P3** GraphSAGE ≈ MLP at worst, minimum at h = 1/C = 0.2, exploits heterophily | **AGREED:** minimum at 0.2 (0.596; MLP 0.615); 0.730 at h = 0 |
| **P4** low-degree nodes least accurate when homophilous, *most* accurate near h\* | **PARTLY AGREED:** first half confirmed strongly. Reversal not significant with 5 seeds (E1), small but significant with 20 seeds (E5, 2-layer GCN, h = 0.10 and 0.15) |
| **E5-1 … E5-5** (H-depth, pre-registered after E1, [THEORY.md Part C](docs/THEORY.md#part-c-follow-up-on-p4-does-depth-erase-the-low-degree-advantage-e5-1-to-e5-5)): a second layer erases the 1-layer reversal | **MIXED:** AGREED at h = 0.15, not at h = 0.10; the secondary prediction (3 layers ≥ 2 layers) failed. Not supported as stated and not rejected |
| **C1** Standard CP: marginal coverage holds under random splits, conditional coverage by degree does not | **AGREED:** see [E1](docs/RESULTS.md#e1) |
| **C2** Hub-biased labels break marginal coverage; weighted CP restores it; Mondrian restores per-bin coverage at a set-size cost | **AGREED:** see [E3](docs/RESULTS.md#e3); on real graphs the direction of the break depends on the dataset ([E4](docs/RESULTS.md#e4)) |
| **C3** DAPS inherits standard CP's weaknesses under bias | **AGREED:** see [E3](docs/RESULTS.md#e3) and [E4](docs/RESULTS.md#e4). It is also *worse* on low-degree nodes even without bias |
| **E7-1** CaGCN keeps accuracy ([THEORY.md Part F](docs/THEORY.md#part-f-is-post-hoc-calibration-enough-temperature-scaling-versus-cagcn-e7-1-to-e7-5-e7b)) | **AGREED:** identical in every run |
| **E7-2** no CaGCN gain over TS for GCN at h = 0.7 | **AGREED:** +0.009 ± 0.009 (CaGCN slightly worse) |
| **E7-3** CaGCN beats TS on Squirrel for at least 2 of 3 GNNs | **AGREED with 10 seeds, not with the first 5:** GCN −0.016 ± 0.011, GAT −0.015 ± 0.009, GraphSAGE −0.004 ± 0.007. With the first 5 seeds only GAT's interval excluded 0. I saw those 5 before extending to 10 (the extension was planned beforehand) |
| **E7-4** CaGCN does not fix lowest-degree coverage of standard CP on Squirrel at β = 1 | **AGREED:** 0.780, 0.815, 0.805 (GAT, GCN, GraphSAGE) |
| **E6-1** tuned GCN is still under-confident at h = 0.1 and 0.3 ([THEORY.md Part E](docs/THEORY.md#part-e-do-the-findings-survive-hyperparameter-tuning-e6-1-to-e6-4)) | **WEAK:** the mean is negative (−0.051, −0.018) but the sign changes between seeds, and about 0 when selecting by validation NLL |
| **E6-2** tuning raises accuracy by < 0.03 for every model at h = 0.1 | **DISAGREED:** GAT +0.033 (max +0.079); MLP, GCN and GraphSAGE ≤ +0.005 |
| **E6-3** the sign of GCN − MLP accuracy does not change with tuning | **AGREED** |
| **E6-4** at h = 0.7 the lowest-degree bin is worse calibrated than the highest after tuning | **AGREED:** 0.035 vs 0.010 |

### Main findings

Experiment IDs link to their entry in [RESULTS.md](docs/RESULTS.md).

| # | finding | evidence |
|---|---|---|
| 1 | **A GCN's worst case is not maximal heterophily.** Accuracy bottoms out at h ≈ 0.10–0.15, as the first-order analysis predicts (h\* = 1/C − (C−1)/(C·d̄) ≈ 0.12), and recovers toward h = 0. | Minimum at h ∈ {0.10, 0.15} in 5/5 seeds; GCN 0.40 vs MLP 0.62 there |
| 2 | **GraphSAGE's separate ego weight acts as a safety net.** It never falls meaningfully below the MLP (worst: 0.596 vs 0.615 at h = 0.2 = 1/C, as predicted) and *exploits* strong heterophily (0.73 at h = 0). | [E1](docs/RESULTS.md#e1) |
| 3 | **Calibration failure is structural, and fixable post hoc.** Raw GAT ECE peaks at 0.26 at intermediate homophily. 98% of synthetic runs are *under*-confident, the MLP included, so this comes from the training recipe, not specifically from GNNs. Temperature scaling brings mean ECE to 0.024–0.033. On the heterophilous real graphs the sign depends on the dataset: Chameleon and Squirrel are *over*-confident (mean fitted T = 1.15–1.47 and 1.21–1.55 across the four models, random labels), Actor is *under*-confident like the synthetic graphs (T = 0.88–0.90). | [E1](docs/RESULTS.md#e1), [E4](docs/RESULTS.md#e4) |
| 4 | **Marginal coverage hides who is under-covered.** With a perfectly random split, standard conformal hits 0.90 overall, yet GNNs cover only 0.865–0.88 of low-degree nodes on the synthetic graph (MLP: 0.906). On real homophilous graphs GraphSAGE and GAT show the same gap (0.879–0.892); GCN does not. | [E1](docs/RESULTS.md#e1), [E4](docs/RESULTS.md#e4) |
| 5 | **Hub-biased labels break marginal coverage, in either direction.** On the synthetic graph standard CP drops to 0.882–0.891 (β = 2). On PubMed it *over*-covers (GCN 0.921), wasting set size. Weighted conformal brings both back to ≈ 0.90 and gives 6% smaller sets on PubMed for GCN (±1% for the other models). | [E3](docs/RESULTS.md#e3), [E4](docs/RESULTS.md#e4) |
| 6 | **Mondrian conformal by degree bin restores low-degree coverage.** Adding within-bin likelihood-ratio weights closes the remaining gap under bias (0.890–0.894 → 0.896–0.901). The price is larger sets for low-degree nodes: +4–12% on the synthetic graph, median +6% (up to +23%) at β = 1 on real graphs. | [E3](docs/RESULTS.md#e3), [E4](docs/RESULTS.md#e4) |
| 7 | **DAPS (score diffusion) gives the smallest sets but systematically under-covers low-degree nodes:** 0.85–0.89 on every homophilous graph, with or without bias. On Squirrel it is worse (0.72–0.85); on Actor it does not under-cover for GCN and GAT. | [E3](docs/RESULTS.md#e3), [E4](docs/RESULTS.md#e4) |
| 8 | **On heterophilous real graphs, hub-biased labels cost low-degree coverage, and Mondrian fixes it.** At β = 1, standard CP covers only 0.78–0.83 of the lowest-degree bin on Squirrel (GCN, GAT, GraphSAGE and the MLP) and 0.83–0.90 on Chameleon. Weighted CP alone recovers only part of it on Squirrel (0.85–0.87 for the three GNNs). Mondrian by degree gives 0.897–0.912 on both. **Actor shows no such failure** (standard CP 0.87–0.91). | [E4](docs/RESULTS.md#e4) |
| 9 | **A graph-aware calibrator (CaGCN) does not beat temperature scaling where temperature scaling already works, and helps only partly where it does not.** On Cora, CiteSeer and PubMed it is *worse* by 0.011–0.021 ECE for GCN, GraphSAGE and GAT (10 seeds). None of 12 learning-rate, epoch and dropout settings, the details the paper leaves open, beats temperature scaling on Cora or CiteSeer (E7b, GCN base model, 5 seeds; the best setting, chosen on test and so optimistic, gives 0.039 vs 0.034 on Cora and 0.042 vs 0.033 on CiteSeer). On Squirrel it lowers ECE for GCN (−0.016 ± 0.011) and GAT (−0.015 ± 0.009) but not GraphSAGE (−0.004 ± 0.007); on Chameleon the intervals include 0. Under hub-biased labels on Squirrel it is worse than temperature scaling (+0.009 to +0.010). Accuracy is identical by construction. On the synthetic sweep there is no consistent difference. | [E7](docs/RESULTS.md#e7), [E7b](docs/RESULTS.md#e7b) |
| 10 | **A better calibrator does not fix coverage under hub-biased labels.** On Squirrel at β = 1, standard conformal built on CaGCN probabilities covers 0.78–0.82 of the lowest-degree bin (temperature scaling: 0.78–0.81); Mondrian by degree gives 0.895–0.900 with CaGCN. Exploratory, not pre-registered: a per-degree-bin temperature, fitted on the same hub-biased validation nodes, lifts standard conformal to 0.86–0.88 without any conformal change. I have not tested why. | [E7](docs/RESULTS.md#e7) |
| 11 | **The synthetic findings mostly survive tuning (3 seeds).** The GNN-versus-MLP ordering does not change (GCN − MLP: −0.204 → −0.211 at h = 0.1, +0.347 → +0.344 at h = 0.7) and the low-degree calibration gap at h = 0.7 stays (ECE after TS 0.035 vs 0.010). The under-confidence of finding 3 is largely a property of the default recipe: at h = 0.1 the MLP goes from −0.136 (confidence minus accuracy) to +0.005 with the configuration chosen by validation accuracy, and GCN from −0.055 to +0.004 with the one chosen by validation NLL. One pre-registered prediction failed: tuning raised GAT accuracy at h = 0.1 by +0.033 (max +0.079), not under 0.03. | [E6](docs/RESULTS.md#e6) |

### What did not hold up

The honest version of the story includes what *didn't* hold up:

* **Prediction P4: the first half is strong, the reversal is small, and my depth explanation is only partly supported.** On the homophilous side, low-degree nodes are clearly less accurate (GCN at h = 0.7: 0.907 vs 0.996 for the top bin). The reversal near h\* was not significant with 5 seeds (−0.024 ± 0.038). With 20 seeds (E5) it is, but it is small: the top-minus-bottom-quintile gap of a 2-layer GCN is −0.026 ± 0.020 at h = 0.10 and −0.029 ± 0.017 at h = 0.15. My pre-registered follow-up ([THEORY.md Part C](docs/THEORY.md#part-c-follow-up-on-p4-does-depth-erase-the-low-degree-advantage-e5-1-to-e5-5)) said a second layer erases a 1-layer reversal. That held at h = 0.15 (Δ₁ − Δ₂ = −0.059 ± 0.021) but not at h = 0.10 (−0.006 ± 0.019). The secondary prediction (3 layers ≥ 2 layers) failed in both cases. 1- and 3-layer GCNs sit near chance (0.20–0.24) while 2 layers reach about 0.40. A post hoc test shows this is a property of the propagation operator, not of training: a logistic regression on the propagated features Â^k X, with no neural network, reproduces the GCN accuracy at every depth to within 0.005 ([THEORY.md Part D](docs/THEORY.md#part-d-why-do-1--and-3-layer-gcns-sit-near-chance-while-2-layers-do-not-e5b-post-hoc)). At k = 1 the class signal flips sign for high-degree nodes, which fits the odd/even pattern; at k = 3 the sign flip is only partly visible and I have not tested what else contributes.
* **Finding 4 does not transfer to GCN on real citation graphs.** I don't have a tested explanation for that, so I offer none. On Squirrel the MLP also covers only 0.875 of the lowest-degree bin with a random split, so the low-degree gap there is not specific to graph models.
* **The graph does not always help.** On Actor the MLP (0.346) beats GCN (0.297), as P2 predicts for edge homophily ≈ 0.2. On Chameleon and Squirrel GNNs beat the MLP by 0.10–0.17.

### Key figures

**E1: accuracy vs homophily** (DC-CSBM, 5 classes, mean degree 10, 5 seeds; dashed lines are the predictions from [THEORY.md](docs/THEORY.md))

![E1 accuracy](figures/e1_accuracy_vs_homophily.png)

**E3: conformal prediction under hub-biased labelling** (10 seeds × 20 calibration re-draws)

![E3](figures/e3_selection_bias.png)

**E4: real graphs, coverage of the lowest-degree bin** (10 seeds)

![E4](figures/e4_real_low_degree_coverage.png)

**E5: degree effect vs depth** (GCN with 1, 2, 3 layers; 20 seeds; Δ = accuracy of the top degree quintile minus the bottom one, negative = low-degree nodes better)

![E5](figures/e5_depth.png)

**E7: CaGCN versus temperature scaling on the real graphs** (10 seeds; paired difference in ECE, negative = CaGCN better)

![E7](figures/e7_cagcn_vs_ts.png)

The remaining figures (accuracy by degree quintile, calibration before and after temperature scaling) are in [RESULTS.md](docs/RESULTS.md#e1). The pre-registered checks are in [results/summary.md](results/summary.md).

## Limitations

* Transductive node classification only; no inductive or temporal settings and no link prediction.
* Tuning was tested only on the synthetic sweep (E6): 3 seeds, three homophily values, a 9-point grid of weight decay × dropout, and selection on validation accuracy. Every other experiment uses one fixed configuration. Tuning hidden size, learning rate or depth, and tuning on the real graphs, were not done.
* CaGCN is my re-implementation from the paper. Its learning rate, epoch count and dropout are not stated there, so I used Kipf and Welling's values and checked 12 alternatives (E7b). I did not read the authors' code in full; their README gives a learning rate of 0.01 and weight decay of 5e-3 for the calibration model, which match mine. Their protocol differs from mine (the paper uses 500 validation nodes; I use 10% of the nodes), which could change the comparison with temperature scaling.
* The E7 conformal results use the standard and Mondrian methods only, and the per-degree-bin temperature result (finding 10) is exploratory.
* Depth is varied only for GCN (E5). GAT is restricted to 2 layers, and the MLP has a fixed 2.
* Weighted conformal assumes independent nodes; graph dependence violates that, so its validity is shown only empirically here.
* The theory is a linear, single-layer, degree-homogeneous approximation. It predicts locations and signs, not exact accuracies.
* The heterophilous real graphs are Chameleon, Squirrel and Actor, with my own deduplication; the filtered Platonov et al. benchmarks were not downloadable (HTTP 403). Results on all real graphs use 10 seeds; Chameleon's intervals are still wide.
* The real-graph degree observations (E4 accuracy by degree quintile) are descriptive. On Chameleon, low-degree nodes are *more* accurate than high-degree ones for the GNNs (paired low − high: GCN +0.15 ± 0.04, GAT +0.19 ± 0.06, GraphSAGE +0.22 ± 0.03; MLP +0.07 ± 0.03), which is in the direction of the P4 reversal. It was not tested, and degree is confounded with page popularity there.

## References

All entries were checked against the publisher or proceedings page, arXiv, or DBLP (Dec 2026). Links go to the canonical version.

**GNN architectures**
* T. N. Kipf, M. Welling (2017). Semi-supervised classification with graph convolutional networks. *ICLR 2017*. [arXiv:1609.02907](https://arxiv.org/abs/1609.02907)
* W. L. Hamilton, R. Ying, J. Leskovec (2017). Inductive representation learning on large graphs. *NIPS 2017 (NeurIPS vol. 30)*. [arXiv:1706.02216](https://arxiv.org/abs/1706.02216)
* P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò, Y. Bengio (2018). Graph attention networks. *ICLR 2018*. [arXiv:1710.10903](https://arxiv.org/abs/1710.10903)

**Graph models and homophily**
* Y. Deshpande, S. Sen, A. Montanari, E. Mossel (2018). Contextual stochastic block models. *NeurIPS 2018*. [arXiv:1807.09596](https://arxiv.org/abs/1807.09596)
* B. Karrer, M. E. J. Newman (2011). Stochastic blockmodels and community structure in networks. *Physical Review E* 83, 016107. [doi:10.1103/PhysRevE.83.016107](https://doi.org/10.1103/PhysRevE.83.016107)
* Y. Ma, X. Liu, N. Shah, J. Tang (2022). Is homophily a necessity for graph neural networks? *ICLR 2022*. [arXiv:2106.06134](https://arxiv.org/abs/2106.06134)
* O. Platonov, D. Kuznedelev, M. Diskin, A. Babenko, L. Prokhorenkova (2023). A critical look at the evaluation of GNNs under heterophily: are we really making progress? *ICLR 2023*. [arXiv:2302.11640](https://arxiv.org/abs/2302.11640)

**Calibration**
* C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger (2017). On calibration of modern neural networks. *ICML 2017*, PMLR 70:1321–1330. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
* X. Wang, H. Liu, C. Shi, C. Yang (2021). Be confident! Towards trustworthy graph neural networks via confidence calibration (CaGCN). *NeurIPS 2021*. [arXiv:2109.14285](https://arxiv.org/abs/2109.14285)
* H. H.-H. Hsu, Y. Shen, C. Tomani, D. Cremers (2022). What makes graph neural networks miscalibrated? (GATS). *NeurIPS 2022*. [arXiv:2210.06391](https://arxiv.org/abs/2210.06391)

**Conformal prediction**
* V. Vovk, A. Gammerman, G. Shafer (2005). *Algorithmic Learning in a Random World*. Springer. [doi:10.1007/b106715](https://doi.org/10.1007/b106715)
* V. Vovk, D. Lindsay, I. Nouretdinov, A. Gammerman (2003). Mondrian confidence machine. On-line Compression Modelling Project, Working Paper 4, Royal Holloway, University of London. [pdf](http://alrw.net/old/04.pdf)
* Y. Romano, M. Sesia, E. J. Candès (2020). Classification with valid and adaptive coverage (APS). *NeurIPS 2020*. [arXiv:2006.02544](https://arxiv.org/abs/2006.02544)
* M. Sadinle, J. Lei, L. Wasserman (2019). Least ambiguous set-valued classifiers with bounded error levels. *Journal of the American Statistical Association* 114(525):223–234. [doi:10.1080/01621459.2017.1395341](https://doi.org/10.1080/01621459.2017.1395341)
* R. J. Tibshirani, R. Foygel Barber, E. J. Candès, A. Ramdas (2019). Conformal prediction under covariate shift. *NeurIPS 2019*. [arXiv:1904.06019](https://arxiv.org/abs/1904.06019)
* A. N. Angelopoulos, S. Bates (2021). A gentle introduction to conformal prediction and distribution-free uncertainty quantification. [arXiv:2107.07511](https://arxiv.org/abs/2107.07511)
* K. Huang, Y. Jin, E. Candès, J. Leskovec (2023). Uncertainty quantification over graph with conformalized graph neural networks (CF-GNN). *NeurIPS 2023*. [arXiv:2305.14535](https://arxiv.org/abs/2305.14535)
* S. H. Zargarbashi, S. Antonelli, A. Bojchevski (2023). Conformal prediction sets for graph neural networks (DAPS). *ICML 2023*, PMLR 202:12292–12318. [proceedings](https://proceedings.mlr.press/v202/h-zargarbashi23a.html)

**Datasets**
* P. Sen, G. Namata, M. Bilgic, L. Getoor, B. Gallagher, T. Eliassi-Rad (2008). Collective classification in network data. *AI Magazine* 29(3):93–106. [doi:10.1609/aimag.v29i3.2157](https://doi.org/10.1609/aimag.v29i3.2157) (Cora, CiteSeer)
* G. Namata, B. London, L. Getoor, B. Huang (2012). Query-driven active surveying for collective classification. *Workshop on Mining and Learning with Graphs (MLG 2012)*. [pdf](https://linqs.org/assets/resources/namata-mlg12.pdf) (PubMed)
* Z. Yang, W. W. Cohen, R. Salakhutdinov (2016). Revisiting semi-supervised learning with graph embeddings (Planetoid). *ICML 2016*, PMLR 48:40–48. [arXiv:1603.08861](https://arxiv.org/abs/1603.08861) (the preprocessed versions distributed by PyG)
* B. Rozemberczki, C. Allen, R. Sarkar (2021). Multi-scale attributed node embedding. *Journal of Complex Networks* 9(2). [doi:10.1093/comnet/cnab014](https://doi.org/10.1093/comnet/cnab014) (Chameleon)
* H. Pei, B. Wei, K. C.-C. Chang, Y. Lei, B. Yang (2020). Geom-GCN: geometric graph convolutional networks. *ICLR 2020*. [arXiv:2002.05287](https://arxiv.org/abs/2002.05287) (5-class Chameleon and Squirrel preprocessing, and the Actor graph)
* J. Tang, J. Sun, C. Wang, Z. Yang (2009). Social influence analysis in large-scale networks. *KDD 2009*, pp. 807–816. [doi:10.1145/1557019.1557108](https://doi.org/10.1145/1557019.1557108) (source network of Actor)

## License

MIT, see [LICENSE](LICENSE).
