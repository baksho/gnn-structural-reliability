# Prior work on conformal prediction for GNN node classification, and the gap this repo addresses

Written 28 Dec 2026. Every statement about a paper below comes from its text, which I retrieved and searched (see "How I read them"). Statements about papers I only saw as search snippets are marked.

## How I read them

| paper | what I read | how |
|---|---|---|
| CF-GNN, Huang, Jin, Candès, Leskovec, NeurIPS 2023 ([arXiv:2305.14535](https://arxiv.org/abs/2305.14535)) | full extracted text (about 95k characters) | abstract, problem setup, the conditional-coverage section, appendix tables 10 and 11, conclusion and related work read in full; the rest searched for degree, selection, split and shift terms |
| DAPS, Zargarbashi, Antonelli, Bojchevski, ICML 2023 ([PMLR 202](https://proceedings.mlr.press/v202/h-zargarbashi23a.html)) | pages 1 to 2, 4, 6, 8 to 9, 21, 23, 25 of the PDF (the tool returns the most relevant pages, not the whole file) | exchangeability discussion, evaluation protocol, limitations, degree-conditional figure, inductive appendix, NAPS discussion |
| SNAPS, Song et al. ([arXiv:2405.14303](https://arxiv.org/abs/2405.14303)) | full extracted text | abstract, exchangeability section, evaluation protocol and limitations read; the rest searched |
| CondSR, Akansha ([arXiv:2405.11968](https://arxiv.org/abs/2405.11968), v3) | full extracted text | how the biased data are generated, the evaluation protocol, the method section skimmed; the rest searched |
| GLocalCP, Xu and Lu ([arXiv:2611.04066](https://arxiv.org/abs/2611.04066)) | full extracted text | abstract, introduction, experiment section, related work read; the rest searched for degree and selection terms |
| Lunde, validity of conformal prediction for network data under non-uniform sampling ([arXiv:2306.07252](https://arxiv.org/abs/2306.07252)) | pages 1 to 4, 6, 8 to 10, 12 to 14, 17 to 22 | problem setup, theorems 3.1, 3.2 and 4.1 statements, experiments, discussion |
| Hore and Barber, *Conformal prediction with local weights: randomization enables robust guarantees* (RLCP, [arXiv:2310.07850](https://arxiv.org/abs/2310.07850)) | full text, retrieved through alphaXiv | the method (kernel-localised weights with a randomised localisation point), the marginal guarantee and the relaxed local-coverage guarantee, the covariate-shift robustness statement |
| Guan, *Localized conformal prediction* ([arXiv:2106.08460](https://arxiv.org/abs/2106.08460)) | **not read** (identified from the RLCP paper's related work) | cited below only as the origin of the localised-weights idea, on the strength of the RLCP paper's description |
| Open Graph Benchmark, Hu et al. ([arXiv:2005.00687](https://arxiv.org/abs/2005.00687)) | full text | the dataset descriptions of ogbn-arxiv and ogbn-products, in particular how the splits are made |

"Read in full" above means the sections listed; for the others I searched for the terms that matter to this question (degree, hub, selection, biased, non-uniform, covariate shift, exchangeability, limitations) and read the passages around every hit. I have not read every proof.

Seen only as search-result snippets, not read: Clarkson, *Distribution free prediction sets for node classification* (ICML 2023, NAPS); *Conformal inductive graph neural networks* (ICLR 2024, [arXiv:2407.09173](https://arxiv.org/abs/2407.09173)); JOMI, *Confidence on the Focal: Conformal Prediction* (JOMI; full title not seen, [arXiv:2403.03868](https://arxiv.org/abs/2403.03868)); RoCP-GNN ([arXiv:2408.13825](https://arxiv.org/abs/2408.13825)).

## What each paper does about degree and about how labelled nodes are chosen

**CF-GNN.** Proves that split conformal prediction is valid for a GNN in the transductive setting when the calibration and test nodes are *randomly allocated*: the setup states that it works "on the prevalent random split setting". Reports conditional coverage as worst-slice coverage over slices of node features and over label-agnostic network features, one of which is degree. For standard CP on Cora (target 0.9) its appendix table gives worst-slice coverage 0.79 for degree against 0.89 for CF-GNN (and 0.83 against 0.88 at target 0.95). The conclusion lists "transductive but non-random split settings" as future work.
*Consequence:* under-coverage of standard CP for some degree slices under a random split is already reported. Finding 4 of this repo (standard CP under-covers low-degree nodes with a random split) is a confirmation, not a new observation. The non-random split setting is explicitly left open.

**DAPS.** Calibration nodes are "sampled uniformly at random", so exchangeability holds by construction. Limitations state that guarantees are marginal and that conditional coverage is impossible without strong assumptions; it plots coverage by class, set size and degree bin, relative to APS (CoraML, GCN), and finds diffusion helps. It studies an inductive and a simultaneous-inductive variant in an appendix: coverage guarantee lost in the first and kept in the second. It discusses weighted CP under covariate shift only in related work.
*Consequence:* no selection bias in calibration is studied. Our finding that DAPS under-covers low-degree nodes (0.85 to 0.89 against a 0.9 target) is a statement about absolute coverage, while DAPS reports enhancement relative to APS; the two are not contradictory, but I have not reproduced their figure.

**SNAPS.** Random splits of calibration and test nodes, 1000 trials, exchangeability argument, transductive only. Its stated limitations are the transductive setting, the cost and accuracy of its node selection, and heterophily.
*Consequence:* nothing on selection bias or on degree.

**CondSR.** Studies a *conditional shift* between training data and test data. Biased training data are generated with personalized-PageRank matrices following an earlier shift-robust-GNN construction. The calibration and test data are assumed i.i.d. ("assuming that the calibration and test data samples are IID"). The method adds a regulariser to the training loss that aligns biased and unbiased representations.
*Consequence:* the bias acts on the *training* set, and calibration and test stay exchangeable, so coverage is not at risk by design. It does not treat bias in the calibration set, and degree is not a part of it.

**GLocalCP.** Online, inductive setting; kernel-localised feedback and a mutual-information score scale; guarantees without exchangeability. It reports that similar marginal coverage can hide very different "graph-local" calibration, and that on CiteSeer DAPS and SNAPS reach coverage 0.734 and 0.767 against a 0.9 target. Degree and label selection do not appear in it.
*Consequence:* the message "marginal coverage hides local failure" is already made there with a graph-local metric. Our version is by degree bin and tied to a selection mechanism.

**Lunde (2023), regression.** The closest paper. It treats *non-uniform sampling of nodes*, including sampling that is biased toward high degree. Two results: (1) for selection rules that are permutation-invariant (ego networks, snowball sampling), conformal prediction remains finite-sample valid *within the selected sample*; (2) when nodes are sampled by a random walk, which is biased toward high-degree nodes, a weighted conformal procedure with weight 2|E| / (n D_j) (inverse of the stationary probability, so inverse degree) is *asymptotically* valid for a new, randomly selected node. The setting is regression with network covariates, not GNN classification. Simulations and one real example (Twitch) follow; on Twitch the random-walk method under-covers (0.78 to 0.82 against 0.9), which the author attributes to the heavy-tailed degree distribution. No coverage by degree group, and no Mondrian method.
*Consequence:* degree-inverse weighting of conformal scores for degree-biased node sampling is **not new**; it is Lunde's weight, specialised from the random walk, and the general covariate-shift tool is Tibshirani et al. (2019). This repo's "weighted CP" must be presented as an application of those, not as a contribution.

**Seen only as snippets.** JOMI states selection-conditional coverage via a Mondrian construction for selected units; NAPS and the conformal inductive GNN paper address non-exchangeability from graph updates in the inductive setting, not selection of labelled nodes. I have not read these and make no claim beyond what their snippets say.

## The gap, stated narrowly

What is already known, and therefore not claimed here:

1. Conformal prediction on a GNN is marginally valid under a random split (CF-GNN, DAPS), and coverage by node-feature or network-feature slice, degree included, can be uneven (CF-GNN).
2. Weighting by inverse selection probability handles degree-biased node sampling (Lunde, regression; Tibshirani et al., generally). Mondrian conformal gives group-conditional validity (Vovk et al.).
3. Under-coverage can hide behind good marginal coverage on a graph (CF-GNN, GLocalCP).

What I could not find in the papers I read, and what this repo can claim, **subject to an incomplete search**:

* **G1.** A study of *label-selection bias in the calibration set* for GNN node classification, with selection driven by degree and a single exponent β, including the random split as the β = 0 control. CF-GNN names the setting as future work; DAPS, SNAPS and GLocalCP do not address it; CondSR biases only the training set.
* **G2.** A comparison, on the same trained models, of standard CP, DAPS scores, degree-weighted CP and Mondrian-by-degree under that selection, on synthetic graphs with controlled homophily and on six real graphs, including the finding that the *direction* of the failure depends on the graph (under-coverage on Squirrel and Chameleon, over-coverage on PubMed).
* **G3.** (new work in this repo, see THEORY Part G) An explanation of the sign and size of that failure from the dependence of the score distribution on degree and the selection ratio.
* **G4.** The negative result that a graph-aware calibrator (CaGCN) does not repair conformal coverage under this selection.

What this repo does not claim: a new conformal method, a first observation of degree-dependent coverage, or a first use of degree weights.

**Added with E13 to E15 (Parts K to M).**

* *Localised conformal prediction is established.* RLCP (Hore and Barber 2023, read in full) weights calibration points by a kernel of the distance to the test point in a chosen feature space, gives marginal validity and a relaxed local-coverage guarantee, and is approximately robust to covariate shift. The `degwindow` method of this repo (a k-nearest-neighbour window in log-degree, without the randomised centre) is therefore an *application* of that idea with degree as the only covariate, not a new method, and is described as such. The finite-sample guarantee that RLCP proves comes from its randomisation, which `degwindow` does not have: its coverage is checked empirically (E15), and the over-coverage found there at small calibration sets (M-1) is a consequence.
* *A real popularity-prioritised labelling is documented, and E17 runs it.* The OGB paper (read in full) states that ogbn-products is split by sales rank (training set: the best-selling products; validation: the next tier; test: the remaining long tail) and says this "closely matches the real-world application where manual labeling is prioritized to important nodes in the network". That is a published, deliberate popularity-ordered labelling. The paper says nothing about *degree*; E17 measures it (the labelled tiers have much higher degree than the test tier; Part O, RESULTS E17) from an unofficial Hugging Face mirror of the archive, because the OGB host is not reachable from the build environment. Two limits: the split sizes in the mirror (8.0% / 1.6% / 90.4%) were not compared with OGB's own files, and papers describe the shares differently. E13 uses a different real process (labels exist for older papers, deployment is on newer ones) on ogbn-arxiv, where the measured degree shift is in the opposite direction from hub bias (Part K).
* *RLCP is run as a baseline (E16).* Implemented from its Section 3 with degree as the covariate and checked against a manual weight computation; the paper's smoothing step, which removes the over-coverage of the unsmoothed version, is not implemented. Guan (2023) remains unread; what is said about baseLCP and calLCP comes from the RLCP paper's description.
* *Classwise (label-conditional) conformal prediction is established, and its failure in the many-class, few-calibration-points regime is documented.* Ding et al. (2023, arXiv 2306.09335, read in full text) state that classwise CP, which they attribute to Vovk (2012; not read), guarantees class-conditional coverage; that a class with fewer than 1/α − 1 calibration points gets an infinite threshold and so enters every set; and that under class imbalance classwise CP gives overly large sets. Their clustered CP groups classes with similar score quantiles and gives rare classes the standard threshold. E18 meets exactly this regime on ogbn-products (24.7 of 47 classes below 9 calibration nodes per draw) and does not test clustered CP itself.

## Residual risk

* My search was a handful of web and arXiv queries plus the papers above. A paper on selection-biased calibration in GNNs that none of them cites could exist; I would only find it by a broader search (for example through citations of Lunde 2023 and of CF-GNN), which I recommend before any submission.
* I read DAPS partially and four related papers only as snippets.
