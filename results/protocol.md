# E14 and E15: A1 tests and a practical protocol (Parts L, M)

## E14a: explained fraction of the standard-CP gap (β' ∈ {1, 2}, |gap| ≥ 0.01: 29 cells)

|      |   EF2 |    EF5 |   EF10 |   EF20 |   EFstrata |
|:-----|------:|-------:|-------:|-------:|-----------:|
| mean | 0.56  |  0.711 |  0.772 |  0.759 |      0.77  |
| 50%  | 0.594 |  0.732 |  0.783 |  0.794 |      0.769 |
| min  | 0.031 | -0.354 |  0.159 |  0.01  |      0.251 |
| max  | 0.963 |  0.999 |  0.99  |  0.985 |      0.996 |

**L-1** median EF_5 = 0.732: DISAGREED (threshold 0.80). Share of cells with EF_5 ≥ 0.8: 0.34.

**L-2** median EF_strata − EF_5 = +0.037, EF_20 − EF_5 = +0.062: AGREED.

Cells with the lowest EF_5:

| graph     | model   |   beta |   err1 |   pred5 |   standard_cov |    EF5 |   EF20 |   EFstrata |
|:----------|:--------|-------:|-------:|--------:|---------------:|-------:|-------:|-----------:|
| chameleon | mlp     |      2 |  0.011 |   0.908 |          0.893 | -0.354 |  0.01  |      0.708 |
| csbm_h0.7 | gcn     |      2 |  0.013 |   0.896 |          0.889 |  0.439 |  0.45  |      0.441 |
| csbm_h0.7 | gat     |      1 |  0.012 |   0.896 |          0.89  |  0.493 |  0.709 |      0.68  |
| csbm_h0.7 | sage    |      2 |  0.018 |   0.892 |          0.884 |  0.55  |  0.607 |      0.625 |
| csbm_h0.7 | gat     |      2 |  0.015 |   0.893 |          0.887 |  0.555 |  0.562 |      0.588 |
| csbm_h0.7 | sage    |      1 |  0.013 |   0.894 |          0.889 |  0.578 |  0.844 |      0.81  |

Mean |predicted − observed test coverage| over all cells and β' ∈ {0, 0.5, 1, 2}: K=1: 0.0086, K=2: 0.0041, K=5: 0.0026, K=10: 0.0025, K=20: 0.0023, K=strata: 0.0023

## E14b: within-bin Spearman correlation of log-degree and true-label score (β' = 0, one draw per model and seed)

| graph     |    bin0 |    bin1 |    bin2 |    bin3 |    bin4 |
|:----------|--------:|--------:|--------:|--------:|--------:|
| CiteSeer  |   0.024 | nan     |  -0.063 |   0.002 | nan     |
| Cora      |  -0.04  | nan     | nan     | nan     |  -0.019 |
| PubMed    | nan     | nan     |   0.012 |   0.001 | nan     |
| actor     | nan     |  -0.006 |   0.024 |  -0.018 |   0.044 |
| chameleon |  -0.141 |  -0.017 |  -0.034 |   0.029 |   0.054 |
| csbm_h0.7 |  -0.096 |  -0.038 |  -0.086 |   0.053 |   0.052 |
| squirrel  |  -0.06  |   0.003 |  -0.033 |   0.01  |  -0.002 |

Median |ρ| over all graphs, models, seeds and bins: 0.062

## E14c: crawl labelling (10 graph × model cells, 500 crawls)

| graph     | model   |   audit_rej |      z |   n_cal |   standard_cov |   standard_worst10 |   mondrian_cov |   mondrian_worst10 |   degwindow_cov |   degwindow_worst10 |   weighted_fine_cov |   weighted_fine_worst10 |   standard_worst5 |   mondrian_worst5 |
|:----------|:--------|------------:|-------:|--------:|---------------:|-------------------:|---------------:|-------------------:|----------------:|--------------------:|--------------------:|------------------------:|------------------:|------------------:|
| CiteSeer  | gcn     |           1 | 14.342 |     665 |          0.903 |              0.872 |          0.899 |              0.891 |           0.908 |               0.899 |               0.898 |                   0.867 |             0.888 |             0.895 |
| CiteSeer  | mlp     |           1 | 14.342 |     665 |          0.894 |              0.881 |          0.903 |              0.891 |           0.914 |               0.897 |               0.902 |                   0.891 |             0.881 |             0.899 |
| Cora      | gcn     |           1 | 12.292 |     542 |          0.908 |              0.87  |          0.903 |              0.893 |           0.911 |               0.897 |               0.902 |                   0.861 |             0.883 |             0.899 |
| Cora      | mlp     |           1 | 12.292 |     542 |          0.901 |              0.893 |          0.902 |              0.894 |           0.908 |               0.898 |               0.9   |                   0.891 |             0.893 |             0.898 |
| PubMed    | gcn     |           1 | 48.153 |    3943 |          0.923 |              0.865 |          0.903 |              0.896 |           0.902 |               0.896 |               0.901 |                   0.842 |             0.873 |             0.901 |
| PubMed    | mlp     |           1 | 48.153 |    3943 |          0.904 |              0.884 |          0.899 |              0.893 |           0.9   |               0.892 |               0.899 |                   0.877 |             0.887 |             0.895 |
| chameleon | gcn     |           1 | 12.285 |     395 |          0.928 |              0.896 |          0.922 |              0.861 |           0.917 |               0.891 |               0.914 |                   0.864 |             0.901 |             0.905 |
| chameleon | mlp     |           1 | 12.285 |     395 |          0.899 |              0.851 |          0.905 |              0.835 |           0.9   |               0.86  |               0.901 |                   0.853 |             0.861 |             0.892 |
| squirrel  | gcn     |           1 | 23.543 |    1002 |          0.903 |              0.869 |          0.918 |              0.903 |           0.913 |               0.894 |               0.916 |                   0.888 |             0.872 |             0.903 |
| squirrel  | mlp     |           1 | 23.543 |    1002 |          0.863 |              0.804 |          0.898 |              0.881 |           0.897 |               0.874 |               0.896 |                   0.841 |             0.827 |             0.893 |

**L-4** audit rejects in 1.000 of crawls: AGREED (threshold 0.90).

**L-5** Mondrian-5 raises 10-bin worst coverage over standard in 0.80 of cells (threshold 0.70); cells with Mondrian worst-bin coverage < 0.88: 2 (chameleon/gcn, chameleon/mlp): AGREED. 5-bin sensitivity: Mondrian above standard in 1.00 of cells.

## E15

**M-1** degwindow marginal coverage at β' = 0 within 0.90 ± 0.01 in 0.750 of 28 cells (need ≥ 0.90): DISAGREED. Range 0.897 to 0.918; cells outside: CiteSeer/gat 0.918, CiteSeer/gcn 0.916, CiteSeer/mlp 0.915, CiteSeer/sage 0.916, Cora/gat 0.914, Cora/gcn 0.911, Cora/sage 0.915.

**M-2** cells with Mondrian full-set rate > 0.01: 65; degwindow ≤ Mondrian in all of them: False; strictly lower in all 8 Chameleon/Squirrel β' = 2 cells with Mondrian > 0.01: True. DISAGREED. Mean full-set rate at β' = 2: Mondrian 0.1563, degwindow 0.0507, weighted_fine 0.0699.

**M-3** degwindow worst-bin ≥ Mondrian − 0.005 in 0.839 of 56 cells (need ≥ 0.75): AGREED.

**M-4** audit false-alarm rate at β' = 0: 0.040 (≤ 0.07 needed). Power at β' = 1 (n_cal ≥ 500): pooled 1.000; cells with power ≥ 0.9: 24/24. AGREED (needs every such cell).

Lowest-power cells at β' = 1:

| graph    | model   |   n_cal |   audit_rej |
|:---------|:--------|--------:|------------:|
| CiteSeer | gat     |     665 |           1 |
| CiteSeer | gcn     |     665 |           1 |
| CiteSeer | mlp     |     665 |           1 |
| CiteSeer | sage    |     665 |           1 |
| Cora     | gat     |     542 |           1 |
| Cora     | gcn     |     542 |           1 |
| Cora     | mlp     |     542 |           1 |
| Cora     | sage    |     542 |           1 |

**M-5** at β' = 0 degwindow set size ≤ 1.02 × standard in 0.571 of cells (need ≥ 0.75): DISAGREED. Mean ratio 1.0337.

## Method comparison (cell means; shortfall = max(0, 0.9 − worst 10-bin coverage))

### marginal coverage

|   beta |   standard |   mondrian |   degwindow |   weighted |   gated |
|-------:|-----------:|-----------:|------------:|-----------:|--------:|
|    0   |     0.9009 |     0.9034 |      0.9055 |     0.901  |  0.9011 |
|    0.5 |     0.8982 |     0.9032 |      0.9046 |     0.9008 |  0.9046 |
|    1   |     0.8959 |     0.9045 |      0.9048 |     0.9019 |  0.9048 |
|    2   |     0.894  |     0.9138 |      0.8999 |     0.9034 |  0.8999 |

### worst-bin shortfall

|   beta |   standard |   mondrian |   degwindow |   weighted |   gated |
|-------:|-----------:|-----------:|------------:|-----------:|--------:|
|    0   |     0.0335 |     0.0144 |      0.0088 |     0.0335 |  0.0322 |
|    0.5 |     0.0353 |     0.0176 |      0.0081 |     0.0325 |  0.0081 |
|    1   |     0.0361 |     0.0164 |      0.0104 |     0.0298 |  0.0104 |
|    2   |     0.0389 |     0.0197 |      0.0217 |     0.0305 |  0.0217 |

### set size

|   beta |   standard |   mondrian |   degwindow |   weighted |   gated |
|-------:|-----------:|-----------:|------------:|-----------:|--------:|
|    0   |     2.5449 |     2.5719 |      2.6131 |     2.5452 |  2.5468 |
|    0.5 |     2.5296 |     2.5772 |      2.6115 |     2.5493 |  2.6115 |
|    1   |     2.5239 |     2.6084 |      2.6256 |     2.5723 |  2.6256 |
|    2   |     2.5213 |     2.7458 |      2.6001 |     2.6053 |  2.6001 |

### full-set rate

|   beta |   standard |   mondrian |   degwindow |   weighted |   gated |
|-------:|-----------:|-----------:|------------:|-----------:|--------:|
|    0   |     0.0434 |     0.054  |      0.0606 |     0.0434 |  0.0443 |
|    0.5 |     0.0372 |     0.059  |      0.0619 |     0.0454 |  0.0619 |
|    1   |     0.0364 |     0.0756 |      0.065  |     0.0552 |  0.065  |
|    2   |     0.034  |     0.1563 |      0.0507 |     0.0699 |  0.0507 |

## Decision rule (Part M)

Mondrian − degwindow worst-bin shortfall at β' ∈ {1, 2}: mean +0.0020, 95% bootstrap interval over 56 cells [-0.0045, +0.0076]. (a) False; mean set-size ratio degwindow/Mondrian 0.9921: (b) True; (c) M-1 False. **Do not recommend degwindow over Mondrian-5; recommend Mondrian with a minimum-count rule.**

Audit-gated degwindow vs always-degwindow, worst-bin shortfall at β' ∈ {1, 2}: mean +0.0000; at β' = 0 gated size / standard size = 1.0010, always-degwindow / standard = 1.0337.
