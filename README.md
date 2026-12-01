# Can you trust a GNN on the nodes that matter?

**A controlled audit of how reliable GNN node classification is (accuracy, calibration and conformal coverage) across graph structure, with uncertainty fixes that carry guarantees.**

GNN papers usually report a single accuracy number per dataset. In practice you need to know *which predictions to trust*. For a sparsely connected node, a rarely studied gene or a new user, the graph gives the model little to work with. And labels are rarely collected at random: well-connected nodes get labelled first.

This repo asks three questions and answers them with controlled experiments:

1. **Where does message passing help or hurt?** It sweeps homophily on a synthetic graph where it is a knob, and tests predictions derived *before* the runs ([docs/THEORY.md](docs/THEORY.md)).
2. **Is uncertainty equally reliable for every node?** It measures calibration and conformal coverage *per degree bin*, not just on average.
3. **What happens when labels are biased toward hubs, and what fixes it?** It compares standard split conformal, DAPS, weighted conformal and Mondrian (group-conditional) conformal.

Everything is implemented from first principles in PyTorch: GCN, GraphSAGE and GAT layers, the graph generator, calibration, and every conformal method. PyG is used only to download datasets and as a numerical reference in tests.

## Main findings

| # | finding | evidence |
|---|---|---|
| 1 | **A GCN's worst case is not maximal heterophily.** Accuracy bottoms out at h ≈ 0.10–0.15, as the first-order analysis predicts (h\* = 1/C − (C−1)/(C·d̄) ≈ 0.12), and recovers toward h = 0. | Minimum at h ∈ {0.10, 0.15} in 5/5 seeds; GCN 0.40 vs MLP 0.62 there |
| 2 | **GraphSAGE's separate ego weight acts as a safety net.** It never falls meaningfully below the MLP (worst: 0.596 vs 0.615 at h = 0.2 = 1/C, as predicted) and *exploits* strong heterophily (0.73 at h = 0). | E1 |
| 3 | **Calibration failure is structural, and fixable post hoc.** Raw GAT ECE peaks at 0.26 at intermediate homophily. 98% of synthetic runs are *under*-confident, the MLP included, so this comes from the training recipe, not specifically from GNNs. Temperature scaling brings mean ECE to 0.024–0.033. The heterophilous real graph (Chameleon) is the exception: models there are *over*-confident (T = 1.2–1.5). | E1, E4 |
| 4 | **Marginal coverage hides who is under-covered.** With a perfectly random split, standard conformal hits 0.90 overall, yet GNNs cover only 0.865–0.88 of low-degree nodes on the synthetic graph (MLP: 0.906). On real homophilous graphs GraphSAGE and GAT show the same gap (0.879–0.892); GCN does not. | E1, E4 |
| 5 | **Hub-biased labels break marginal coverage, in either direction.** On the synthetic graph standard CP drops to 0.882–0.891 (β = 2). On PubMed it *over*-covers (GCN 0.921), wasting set size. Weighted conformal brings both back to ≈ 0.90 and gives 6% smaller sets on PubMed. | E3, E4 |
| 6 | **Mondrian conformal by degree bin restores low-degree coverage.** Adding within-bin likelihood-ratio weights closes the remaining gap under bias (0.890–0.894 → 0.896–0.901). The price is larger sets for low-degree nodes: +4–12% on the synthetic graph, median +6% (up to +22%) on real graphs. | E3, E4 |
| 7 | **DAPS (score diffusion) gives the smallest sets but systematically under-covers low-degree nodes:** 0.84–0.89 on every homophilous graph, with or without bias. | E3, E4 |

The honest version of the story includes what *didn't* hold up:

* **Prediction P4 holds only on one side.** On the homophilous side, low-degree nodes are clearly less accurate (GCN at h = 0.7: 0.907 vs 0.996 for the top bin). The predicted *reversal* near h\* is not significant (−0.024 ± 0.038).
* **Finding 4 does not transfer to GCN on real citation graphs.** I don't have a tested explanation for that, so I offer none.
* [docs/DESIGN.md](docs/DESIGN.md) records a wrong turn (a "failure" that was evaluation noise) and two bugs that only real data exposed.

## Pipeline

```mermaid
flowchart LR
    subgraph DATA["1 · Data"]
        S["DC-CSBM generator<br/>knobs: homophily, degree tail, feature SNR"]
        R["Real graphs<br/>Cora · CiteSeer · PubMed · Chameleon"]
    end
    SP["2 · Splits<br/>train / val / calib / test<br/>uniform or hub-biased: P ∝ (deg+1)^β"]
    M["3 · Models, written from scratch<br/>MLP · GCN · GraphSAGE · GAT"]
    TS["4 · Calibration<br/>temperature scaling on val nodes"]
    CP["5 · Conformal prediction sets<br/>standard · DAPS · weighted ·<br/>Mondrian by degree · Mondrian + weights"]
    EV["6 · Evaluation per degree bin<br/>accuracy · ECE · coverage · set size<br/>20 calibration re-draws, model fixed"]
    TH["Pre-registered predictions<br/>docs/THEORY.md"]
    S --> SP
    R --> SP
    SP --> M --> TS --> CP --> EV
    TH -. compared with .-> EV
```

Each stage maps to one module in [`src/gnnrel/`](src/gnnrel): `data/` (1–2), `models.py` + `train.py` (3), `calibration.py` (4), `conformal.py` (5), `evaluate.py` (6).

## Figures

**E1: accuracy vs homophily** (DC-CSBM, 5 classes, mean degree 10, 5 seeds; dashed lines are the predictions from [THEORY.md](docs/THEORY.md))

![E1 accuracy](figures/e1_accuracy_vs_homophily.png)

**E1: accuracy by node-degree quintile**

![E1 degree](figures/e1_accuracy_by_degree.png)

**E1: calibration before and after temperature scaling**

![E1 calibration](figures/e1_calibration.png)

**E3: conformal prediction under hub-biased labelling** (10 seeds × 20 calibration re-draws)

![E3](figures/e3_selection_bias.png)

**E4: real graphs, coverage of the lowest-degree bin**

![E4](figures/e4_real_low_degree_coverage.png)

All result tables, including every method, model and dataset, are generated into [results/summary.md](results/summary.md).

## Theory predictions vs. results

Written before the full grid was run ([docs/THEORY.md](docs/THEORY.md)):

| prediction | result |
|---|---|
| **P1** GCN accuracy minimum at h\* ≈ 0.12, not at h = 0 | **AGREED:** argmin ∈ {0.10, 0.15} in all seeds; accuracy recovers to 0.45 at h = 0 |
| **P2** GCN beats MLP only for h ≳ 0.39; never on the heterophilous side | **AGREED:** crossover between h = 0.3 (0.525 vs 0.615) and h = 0.4 (0.677 vs 0.615); GCN < MLP for all h ≤ 0.3 |
| **P3** GraphSAGE ≈ MLP at worst, minimum at h = 1/C = 0.2, exploits heterophily | **AGREED:** minimum at 0.2 (0.596; MLP 0.615); 0.730 at h = 0 |
| **P4** low-degree nodes least accurate when homophilous, *most* accurate near h\* | **PARTLY AGREED:** first half confirmed strongly; reversal not significant |
| Standard CP: marginal coverage holds under random splits, conditional coverage by degree does not | **AGREED:** see E1 |
| Hub-biased labels break marginal coverage; weighted CP restores it; Mondrian restores per-bin coverage at a set-size cost | **AGREED:** see E3; on real graphs the direction of the break depends on the dataset (E4) |
| DAPS inherits standard CP's weaknesses under bias | **AGREED:** see E3 and E4. It is also *worse* on low-degree nodes even without bias |

## Setup at a glance

* **Synthetic graphs:** degree-corrected contextual SBM ([`csbm.py`](src/gnnrel/data/csbm.py)). 3,000 nodes, 5 classes, Pareto(2.5) degree propensities, Gaussian features with SNR 1.5 (MLP ≈ 62% accuracy). Homophily is swept from 0 to 1. Graph sample, split and initialisation all vary with the seed.
* **Real graphs:** Cora, CiteSeer and PubMed (homophilous), plus Chameleon (heterophilous). Chameleon has known near-duplicate nodes (Platonov et al., 2023); I remove exact feature+label duplicates (303 nodes), which is less strict than their filtered version, so Chameleon results are indicative only.
* **Models:** 2-layer MLP, GCN, GraphSAGE (mean) and GAT (8 heads), all with one fixed standard configuration (64 hidden, dropout 0.5, Adam lr 0.01, weight decay 5e-4, early stopping on validation NLL). Tuning per model is out of scope on purpose: the audit measures default behaviour.
* **Splits:** 20% train / 10% validation / 20% calibration / 50% test. Hub-biased labelling draws the labelled nodes with P ∝ (deg+1)^β. For conformal evaluation the trained model is held fixed and the calibration set is re-drawn 20 times under the same rule. One draw per seed is too noisy for small groups; see [DESIGN.md](docs/DESIGN.md).
* **Calibration:** top-label ECE with 15 bins, before and after temperature scaling fitted on validation nodes. At h ≥ 0.9 validation accuracy is ~100% and the fitted T collapses toward 0; that's degenerate but harmless.
* **Conformal:** randomised APS scores, α = 0.1. Methods: standard split CP; DAPS (λ = 0.5); weighted CP with degree-bin likelihood ratios (coarse quintiles, and fine strata with ≥ 20 calibration nodes each); Mondrian by degree bin; Mondrian with within-bin weights. Degree bins are quantile bins over *all* nodes, so they are label-free. Tied degrees stay in one bin, which gives fewer than 5 bins on CiteSeer and PubMed.

## Datasets

| dataset | nodes | edges (undirected) | features | classes | edge homophily | adjusted homophily | source |
|---|---|---|---|---|---|---|---|
| DC-CSBM (synthetic) | 3,000 | ≈ 14,700–14,950 (target mean degree 10) | 32 (Gaussian) | 5 | swept 0 → 1 | — | generated by [`csbm.py`](src/gnnrel/data/csbm.py) |
| Cora | 2,708 | 5,278 | 1,433 (bag of words) | 7 | 0.81 | 0.77 | Sen et al. 2008, via Yang et al. 2016 |
| CiteSeer | 3,327 | 4,552 | 3,703 (bag of words) | 6 | 0.74 | 0.67 | Sen et al. 2008, via Yang et al. 2016 |
| PubMed | 19,717 | 44,324 | 500 (TF-IDF) | 3 | 0.80 | 0.69 | Namata et al. 2012, via Yang et al. 2016 |
| Chameleon | 1,974 (2,277 before deduplication) | 27,474 | 2,325 | 5 | 0.24 | 0.03 | Rozemberczki et al. 2021, 5-class version of Pei et al. 2020 |

* The statistics above are recomputed from the loaded data, after preprocessing.
* All real graphs are downloaded through PyTorch Geometric: `Planetoid` for Cora, CiteSeer and PubMed, and `WikipediaNetwork(geom_gcn_preprocess=True)` for Chameleon. They are cached in `data/`, which is not committed.
* Features are row-normalised for the citation graphs. Chameleon is used as distributed, minus 303 exact feature+label duplicates.
* **The public Planetoid split (20 labels per class) is not used.** Every seed draws its own 20/10/20/50 split, either uniformly or hub-biased, because the audit needs a calibration set and control over how labels are selected.
* Datasets I planned but could not download in the build environment: Amazon co-purchase, and the filtered heterophily benchmarks of Platonov et al. (2023)..

## Engineering

* **32 tests** ([tests/](tests)):
  * every layer is **numerically identical to PyTorch Geometric** with copied weights (GCN, SAGE, GAT with 1–4 heads, concat and mean), including graphs with isolated nodes;
  * the sparse-feature path equals the dense path in outputs and gradients;
  * the **statistical guarantees are checked empirically**: marginal coverage and its upper bound over 200 draws, Mondrian group-conditional coverage, weighted CP under a known covariate shift, and within-group re-weighting;
  * temperature scaling recovers a known distortion; the CSBM homophily knob is accurate to ±0.03.
* **Resumable experiment runner:** every job is appended to JSONL as it finishes, and logits are saved so analyses can be redone without retraining.
* **CI** (GitHub Actions) runs the tests plus a pipeline smoke test.

## Reproduce

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build
pip install -e ".[dev]"
make test          # < 1 min
make smoke         # tiny version of every experiment
make experiments   # full grid: 560 training runs, ~2.5 h on 2 CPU cores
make figures       # results/*.csv, results/summary.md, figures/*.png
```

The committed `results/raw/*.jsonl.gz` let `make figures` reproduce every table and plot without retraining.

## Repository layout

```
src/gnnrel/
  graph_ops.py      sparse propagation, GCN/mean normalisation, segment softmax, homophily measures
  models.py         GCNConv, SAGEConv, GATConv, MLP from first principles (dense or sparse input)
  data/csbm.py      degree-corrected contextual SBM
  data/real.py      Planetoid + Chameleon loaders (with deduplication)
  data/splits.py    random / hub-biased splits, biased calibration re-draws
  train.py          full-batch training, early stopping on validation NLL
  calibration.py    ECE, temperature scaling, reliability curves
  conformal.py      APS/THR scores, split / Mondrian / weighted / DAPS conformal, degree bins & strata
  evaluate.py       one call → every reliability metric, overall and per degree bin
experiments/run.py      experiment grid (E1 homophily sweep, E3 selection bias, E4 real graphs)
experiments/analyze.py  tables + figures
docs/THEORY.md          derivations and pre-registered predictions
docs/DESIGN.md          why this project, self-critique, wrong turns, scope
```

## Limitations

* Transductive node classification only; no inductive or temporal settings and no link prediction.
* One fixed hyperparameter configuration. Some findings, the under-confidence in particular, depend on the training recipe.
* Weighted conformal assumes independent nodes; graph dependence violates that, so its validity is shown only empirically here.
* The theory is a linear, single-layer, degree-homogeneous approximation. It predicts locations and signs, not exact accuracies.
* The only heterophilous real graph reachable from the build environment was Chameleon (the Platonov et al. benchmarks were not downloadable). Chameleon results have wide confidence intervals.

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
* H. Pei, B. Wei, K. C.-C. Chang, Y. Lei, B. Yang (2020). Geom-GCN: geometric graph convolutional networks. *ICLR 2020*. [arXiv:2002.05287](https://arxiv.org/abs/2002.05287) (5-class Chameleon preprocessing)

## License

MIT
