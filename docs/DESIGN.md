# Design log: how this project was chosen and where it was criticised

## Goal

A Graph ML portfolio project for PhD and industry applications. Novelty was
**not** the bar. The bar was to show, in one coherent piece of work:

1. real understanding of message passing, not just calling a library;
2. statistical maturity: uncertainty, calibration, guarantees, honest error bars;
3. experimental design: controlled variables, predictions made before results,
   and negative results reported;
4. engineering: tests, reproducibility, a clean package.

## Candidates considered

| idea | verdict | why |
|---|---|---|
| Benchmark GCN/GAT/SAGE on Cora/OGB | rejected | It is the most common GNN portfolio project and mostly shows that one can call PyG. Leaderboard differences on Cora sit inside split noise. |
| Biomedical knowledge-graph link prediction (drug repurposing) | rejected | Rigorous KG evaluation (leakage via inverse relations, temporal splits) is a project of its own. PrimeKG/Hetionet were also not downloadable from the build environment, and it overlaps another project of the author. |
| Re-implement a graph transformer (GPS, Exphormer) | rejected | Mostly CPU-bound engineering whose story is "I re-implemented X". There's no question being answered. |
| Over-smoothing / over-squashing study | considered | Good theory, but well trodden, and it doesn't connect to reliability or decision-making. |
| **Reliability of GNN predictions across structural regimes** | **chosen** | It asks a real question ("when can a GNN's output be trusted, and for which nodes?"), allows controlled experiments, combines graph theory with statistics, and transfers directly to high-stakes settings like clinical decision support or fraud. |

## Criticism of the chosen idea, and what changed because of it

1. **"Conformal prediction for GNNs already exists (CF-GNN, DAPS, ...)."**
   True. The project does not claim a new method. It reimplements DAPS as a
   baseline and credits prior work. Its value is the *controlled audit*: on a
   synthetic graph where homophily and degree are set by hand, effects can be
   attributed to causes instead of to "dataset X is different".

2. **"Synthetic results don't transfer."**
   Every synthetic finding is repeated on Cora, CiteSeer, PubMed, Chameleon, Squirrel
   and Actor. Chameleon and Squirrel are deduplicated and treated as indicative only (see
   `data/real.py`). Not every finding transfers; the README says which ones do not.

3. **"Plots without theory are just plots."**
   `docs/THEORY.md` derives where a GCN should fail and in which direction the
   degree effect should go, before the grid was run. The README checks each
   prediction and reports misses.

4. **"Degree-shifted splits are artificial."**
   The shift is a *label-selection* mechanism: well-connected nodes are more
   likely to be labelled, as with highly studied genes or popular papers. It is
   parameterised by one exponent β, and β = 0 is the exchangeable control.

5. **"The fixes look too good."**
   Each fix's cost is reported: Mondrian's set size and the number of
   low-degree calibration nodes it has, and weighted CP's reliance on
   independence that a graph violates.

6. **"Hand-written layers might be subtly wrong."**
   Each layer is tested for numerical equality against PyTorch Geometric with
   copied weights (`tests/test_layers_vs_pyg.py`). PyG is used for nothing else
   except downloading datasets.

7. **"Single-seed results."**
   Synthetic experiments vary graph sample, split and initialisation together over
   5–10 seeds. In exchangeable settings, conformal metrics are also averaged over
   20 calibration/test re-splits. Figures show mean ± 95% CI over seeds.

## A wrong turn, kept on record

The first E3 run used **one** hub-biased calibration draw per seed. Its table
seemed to show that Mondrian (degree-bin) conformal *failed* in the very bin it
protects: GCN low-degree coverage was 0.848 at β = 1, against a 0.9 target.

My first explanation was a within-bin covariate shift. Selection ∝ (deg+1)^β
favours the higher degrees inside the lowest quintile too, and accuracy rises
steeply with degree at the low end. I implemented a fix for that hypothesis:
likelihood ratios on fine degree strata (`weighted_fine`) and Mondrian with
within-bin weighting (`mondrian_weighted`). Both have unit tests showing they
work when that kind of shift exists. On the trained GNNs they changed nothing
(0.850 vs 0.848).

That pushed me to look at the uncertainty, not just the means. The 95% CI on the
low-bin coverage was ±0.04 to ±0.06. With 30–60 calibration nodes in a bin,
coverage given a particular calibration set is itself random (roughly
Beta-distributed, SD ≈ 0.04). So one draw per seed estimates the expected
coverage very poorly. The "failure" was never significant.

**Fix to the protocol.** Hold the trained model fixed and re-draw the
hub-biased calibration set 20 times under the same selection rule
(`resample_calib_test(..., beta)`). Under the (buggy, see below) original
binning, Mondrian was then back at target and the fine-strata variants did
nothing. I first wrote that up as "within-bin shift is negligible".

**Postscript after the binning fix.** Once tied degrees were kept in the
lowest bin, that bin became wider. Plain Mondrian then sat slightly but
significantly below target under bias (GCN 0.892 ± 0.004 at β = 1). Mondrian
with within-bin likelihood-ratio weights restored it (0.896–0.901 across all
GNNs and both β). So the original hypothesis was right in substance; it was
hidden first by evaluation noise and then by a too-narrow bin. The lesson I
take from this: a negative result reached under a protocol later found to be
flawed has to be re-checked, not carried over.

A second, smaller bug was found the same way. The table's "worst-bin coverage"
was the minimum over bins *per draw*, averaged afterwards. That takes the
minimum of noisy estimates and is biased low. It is now the minimum of the
per-bin averages.

## Two bugs that real data exposed (synthetic data hid them)

The first real-graph tables looked wrong in two places:

* **PubMed's "lowest-degree quintile" was empty (NaN).** On CiteSeer it was only
  the 48 isolated nodes. Degree quantile bins were built with
  `bucketize(right=True)`, which sends values tied with a boundary into the
  *upper* bin. Synthetic degrees are spread out enough that this never mattered.
  On real graphs, where 20–30% of nodes have degree 1, it did. Bins are now
  (q_{k-1}, q_k], so ties stay low, and labels are made contiguous.
  Covered by `test_degree_bins_put_lowest_degrees_in_bin_zero_with_ties`.
* **DAPS gave isolated nodes the full label set** (coverage 1.0, set size 6 on
  CiteSeer). The neighbour mean of an isolated node is 0, so its diffused score
  shrank towards 0. Isolated nodes now keep their own score. Covered by
  `test_daps_leaves_isolated_scores_unchanged`.

Both bugs affected every experiment, so all of them were re-run. Two changes
make the next such fix cheaper. Every run now saves its logits and split
(`results/logits/`, not committed), so conformal and calibration analyses can be
redone without retraining. And the layers accept sparse feature matrices
(mathematically identical, tested against the dense path and PyG, 4–7× faster
on bag-of-words features).

## Out of scope (stated rather than hidden)

* Graph-level tasks and link prediction.
* Hyperparameter tuning per model and dataset. Every model uses the same fixed,
  standard configuration (2 layers, 64 hidden, dropout 0.5, Adam 1e-2,
  wd 5e-4). This measures defaults, not tuned optima.
* Inductive settings, where test nodes arrive after training.
* Training-time calibration methods (CaGCN, GATS). Only post-hoc temperature
  scaling is used.
