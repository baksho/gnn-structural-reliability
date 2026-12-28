# E11: ogbn-arxiv (Part J)

Seeds: 3. Intervals: t distribution. Training cap 200 epochs; mean best epoch listed.

## Accuracy, coverage, bin-0 shortfall and gap by selection exponent

| model   | mode         |   beta |   acc |   cov |    gap |   gap_ci |   short |    dc0 |       n0 |   best_epoch |   n |
|:--------|:-------------|-------:|------:|------:|-------:|---------:|--------:|-------:|---------:|-------------:|----:|
| gcn     | inductive    |      0 | 0.605 | 0.9   | -0     |    0.001 |   0     | -0.053 | 7816.35  |      198     |   3 |
| gcn     | inductive    |      1 | 0.605 | 0.922 |  0.022 |    0.003 |  -0.014 | -0.053 | 2158.55  |      198     |   3 |
| gcn     | inductive    |      2 | 0.605 | 0.931 |  0.031 |    0.003 |  -0.019 | -0.053 |  459.183 |      198     |   3 |
| gcn     | transductive |      0 | 0.651 | 0.9   | -0     |    0.002 |   0     | -0.041 | 7816.35  |      198.667 |   3 |
| gcn     | transductive |      1 | 0.651 | 0.918 |  0.018 |    0.004 |  -0.011 | -0.041 | 2158.55  |      198.667 |   3 |
| gcn     | transductive |      2 | 0.651 | 0.924 |  0.024 |    0.005 |  -0.014 | -0.041 |  459.183 |      198.667 |   3 |
| mlp     | inductive    |      0 | 0.461 | 0.9   |  0     |    0.001 |   0     |  0.056 | 7816.35  |      160.667 |   3 |
| mlp     | inductive    |      1 | 0.461 | 0.875 | -0.025 |    0.002 |   0.021 |  0.056 | 2158.55  |      160.667 |   3 |
| mlp     | inductive    |      2 | 0.461 | 0.86  | -0.04  |    0.004 |   0.034 |  0.056 |  459.183 |      160.667 |   3 |
| mlp     | transductive |      0 | 0.463 | 0.9   |  0     |    0.001 |   0     |  0.057 | 7816.35  |      197     |   3 |
| mlp     | transductive |      1 | 0.463 | 0.875 | -0.025 |    0.004 |   0.021 |  0.057 | 2158.55  |      197     |   3 |
| mlp     | transductive |      2 | 0.463 | 0.86  | -0.04  |    0.004 |   0.034 |  0.057 |  459.183 |      197     |   3 |
| sage    | inductive    |      0 | 0.621 | 0.9   | -0     |    0.001 |   0     |  0.087 | 7816.35  |      197.333 |   3 |
| sage    | inductive    |      1 | 0.621 | 0.871 | -0.029 |    0.003 |   0.024 |  0.087 | 2158.55  |      197.333 |   3 |
| sage    | inductive    |      2 | 0.621 | 0.859 | -0.041 |    0.001 |   0.033 |  0.087 |  459.183 |      197.333 |   3 |
| sage    | transductive |      0 | 0.652 | 0.9   | -0     |    0.001 |   0     |  0.091 | 7816.35  |      196     |   3 |
| sage    | transductive |      1 | 0.652 | 0.871 | -0.029 |    0.006 |   0.024 |  0.091 | 2158.55  |      196     |   3 |
| sage    | transductive |      2 | 0.652 | 0.858 | -0.042 |    0.007 |   0.033 |  0.091 |  459.183 |      196     |   3 |

## J-1 marginal coverage at β' = 0 within 0.90 ± 0.01

Violations: **0/6**.

## J-2 sign rule

Qualifying cells (|Δc| > 0.02, β' ∈ {1, 2}): 12; significant: 12; agreeing: **12/12**.

## J-3 bin-0 shortfall at β' = 1 below 0.015

Cells at or above 0.015: **4/6**.

| model   | mode         |   short |    gap |      n0 |
|:--------|:-------------|--------:|-------:|--------:|
| gcn     | inductive    |  -0.014 |  0.022 | 2158.55 |
| gcn     | transductive |  -0.011 |  0.018 | 2158.55 |
| mlp     | inductive    |   0.021 | -0.025 | 2158.55 |
| mlp     | transductive |   0.021 | -0.025 | 2158.55 |
| sage    | inductive    |   0.024 | -0.029 | 2158.55 |
| sage    | transductive |   0.024 | -0.029 | 2158.55 |

## J-4 Mondrian bin-0 within 0.02 of 0.90 (β' ≤ 2)

Violations: **0/18**.

## J-5 sign of Δc same in both settings

3/3 models.

| model   |   inductive |   transductive |
|:--------|------------:|---------------:|
| gcn     |      -0.053 |         -0.041 |
| mlp     |       0.056 |          0.057 |
| sage    |       0.087 |          0.091 |

## E12 (time split, descriptive)

β̂ of P(labelled) ∝ (deg+1)^β against all papers: train -0.13, valid 0.10, test 0.16; mean degree: train 14.4, valid 13.4, test 12.4, all 13.7. GCN test accuracy (2019+): 0.645.

| method   |   coverage |   size |   cov_bin0 |   n_bin0 |   cov_bin1 |   n_bin1 |   cov_bin2 |   n_bin2 |   cov_bin3 |   n_bin3 |   cov_bin4 |   n_bin4 |
|:---------|-----------:|-------:|-----------:|---------:|-----------:|---------:|-----------:|---------:|-----------:|---------:|-----------:|---------:|
| standard |      0.902 |  4.515 |      0.911 |     7997 |      0.919 |     9411 |      0.911 |     8623 |      0.893 |    10820 |      0.886 |    11752 |
| mondrian |      0.905 |  4.332 |      0.901 |     7997 |      0.902 |     9411 |      0.91  |     8623 |      0.904 |    10820 |      0.908 |    11752 |
