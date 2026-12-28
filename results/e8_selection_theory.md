# E8: theory check (Part G)

Columns: dc0 = coverage(top degree bin) − coverage(bottom bin) under a random split; gap = marginal test coverage − 0.90 of standard CP; lo0 / lo = bottom-bin coverage under random split / under β'; mon_lo = bottom-bin coverage of Mondrian.

## G-1 (sign)

Cells with |Δc| > 0.02 at β'=0 and β' ∈ {1, 2}: 28; of these with the 95% interval of the gap excluding 0: 26. Agreement with the predicted sign: **26/26** (100%). Success threshold 90%.

Per graph (averaged over models and β' ∈ {1, 2}):

| graph     |   cells |   sig |   agree_of_sig |   mean_dc0 |   mean_gap |
|:----------|--------:|------:|---------------:|-----------:|-----------:|
| CiteSeer  |       6 |     6 |              6 |      0.038 |     -0.01  |
| Cora      |       2 |     2 |              2 |     -0.034 |      0.011 |
| PubMed    |       2 |     2 |              2 |     -0.066 |      0.031 |
| actor     |       4 |     4 |              4 |      0     |      0.001 |
| chameleon |       2 |     2 |              2 |     -0.061 |      0.026 |
| csbm_h0.7 |       4 |     4 |              4 |      0.037 |     -0.01  |
| squirrel  |       8 |     6 |              6 |      0.055 |     -0.031 |

## G-2 (bound)

Cell level (graph × model × β' > 0, 112 cells): cells with |mean gap| > mean(TV·R) + 0.01: **0**. Per-draw level: share of the 22400 draws with |gap| > TV·R + 0.01: **14.0%**. Tightness |gap|/(TV·R), median over cells with TV·R > 0.005: 0.46 (max 1.13).

## G-3 (dose-response)

Cells (graph × model) with a decrease larger than the combined 95% half-widths in |gap| or in the bin-0 shortfall (half-width 0.01 used for the shortfall): **1/28** (4%). Success threshold: ≤ 10%.

| graph     | model   | quantity   |
|:----------|:--------|:-----------|
| csbm_h0.7 | mlp     | |gap|      |

## G-4 (Mondrian keeps bin 0 within 0.02 of 0.90, β' ≤ 1)

Cells violating: **3/112**. Worst deviation and smallest mean number of bin-0 calibration nodes per graph:

| graph     |   max_dev |   min_n0 |
|:----------|----------:|---------:|
| CiteSeer  |     0.008 |  170.69  |
| Cora      |     0.005 |  130.56  |
| PubMed    |     0.001 |  920.825 |
| actor     |     0.002 |  114.845 |
| chameleon |     0.03  |   17.01  |
| csbm_h0.7 |     0.008 |   94.995 |
| squirrel  |     0.014 |   31.02  |

## A2 check

Share of draws (β' > 0) in which the realised inclusion share per bin is nondecreasing in degree bin up to 0.02 sampling slack: 93.2%.

## Headline (β' = 1, mean over models)

| graph     |    dc0 |    gap |   lo0 |    lo |   mon_lo |    tv |     R |
|:----------|-------:|-------:|------:|------:|---------:|------:|------:|
| CiteSeer  |  0.024 | -0.003 | 0.888 | 0.886 |    0.905 | 0.259 | 0.047 |
| Cora      | -0.001 | -0.001 | 0.895 | 0.892 |    0.9   | 0.241 | 0.053 |
| PubMed    | -0.014 |  0.005 | 0.901 | 0.905 |    0.9   | 0.382 | 0.032 |
| actor     | -0.001 |  0.001 | 0.9   | 0.901 |    0.902 | 0.381 | 0.028 |
| chameleon | -0.019 |  0.006 | 0.898 | 0.899 |    0.923 | 0.46  | 0.088 |
| csbm_h0.7 |  0.024 | -0.004 | 0.883 | 0.879 |    0.897 | 0.219 | 0.053 |
| squirrel  |  0.055 | -0.025 | 0.869 | 0.845 |    0.911 | 0.582 | 0.091 |
