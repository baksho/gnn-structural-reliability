# E10: inductive versus transductive (Part I)

## I-1 marginal coverage at β' = 0 within 0.90 ± 0.01 (inductive)

Violations: **0/18** cells.

## I-2 sign rule

Qualifying cells 24, significant 24, agreeing **24/24**.

## I-3 Squirrel bin-0 shortfall at β' = 1 (need ≥ 0.015)

| model   |   short |   dc0 |    gap |   acc |
|:--------|--------:|------:|-------:|------:|
| gcn     |   0.037 | 0.074 | -0.04  | 0.259 |
| sage    |   0.008 | 0.024 | -0.006 | 0.352 |

## I-4 Mondrian bin-0 within 0.02 of 0.90 at β' = 1 (cells with ≥ 30 bin-0 calibration nodes)

Violations: **1/15**.

| graph    | model   |   cov_lo |     n0 |
|:---------|:--------|---------:|-------:|
| squirrel | mlp     |    0.922 | 32.883 |

## I-5 descriptive

Sign of Δc differs between settings in 1/18 graph × model cells.

| graph            | model   |   inductive |   transductive |   ind − trans |   Δc trans |   Δc ind |
|:-----------------|:--------|------------:|---------------:|--------------:|-----------:|---------:|
| CiteSeer         | gcn     |       0.75  |          0.741 |         0.008 |     -0.016 |   -0.027 |
| CiteSeer         | mlp     |       0.692 |          0.698 |        -0.005 |      0.028 |    0.028 |
| CiteSeer         | sage    |       0.732 |          0.735 |        -0.003 |      0.046 |    0.031 |
| Cora             | gcn     |       0.833 |          0.856 |        -0.023 |     -0.034 |   -0.042 |
| Cora             | mlp     |       0.691 |          0.696 |        -0.005 |     -0.009 |   -0.008 |
| Cora             | sage    |       0.807 |          0.858 |        -0.051 |      0.023 |    0.008 |
| chameleon        | gcn     |       0.328 |          0.501 |        -0.173 |     -0.062 |   -0.058 |
| chameleon        | mlp     |       0.362 |          0.363 |        -0.001 |     -0.007 |   -0.014 |
| chameleon        | sage    |       0.433 |          0.533 |        -0.099 |     -0.01  |   -0.004 |
| csbm_h0.7        | gcn     |       0.947 |          0.957 |        -0.01  |      0.035 |    0.031 |
| csbm_h0.7        | mlp     |       0.614 |          0.615 |        -0.001 |      0.002 |   -0.01  |
| csbm_h0.7        | sage    |       0.9   |          0.952 |        -0.052 |      0.054 |    0.063 |
| csbm_h0.7_n20000 | gcn     |       0.949 |          0.954 |        -0.006 |      0.025 |    0.027 |
| csbm_h0.7_n20000 | mlp     |       0.616 |          0.618 |        -0.002 |     -0.002 |   -0.002 |
| csbm_h0.7_n20000 | sage    |       0.904 |          0.954 |        -0.051 |      0.048 |    0.061 |
| squirrel         | gcn     |       0.259 |          0.368 |        -0.11  |      0.055 |    0.074 |
| squirrel         | mlp     |       0.253 |          0.256 |        -0.003 |      0.082 |    0.084 |
| squirrel         | sage    |       0.352 |          0.381 |        -0.029 |      0.038 |    0.024 |

## Bin-0 shortfall and marginal gap at β' = 1

| ('graph', '')    | ('model', '')   |   ('gap', 'inductive') |   ('gap', 'transductive') |   ('short', 'inductive') |   ('short', 'transductive') |
|:-----------------|:----------------|-----------------------:|--------------------------:|-------------------------:|----------------------------:|
| CiteSeer         | gcn             |                  0.006 |                     0.003 |                   -0.005 |                      -0.003 |
| CiteSeer         | mlp             |                 -0.008 |                    -0.008 |                    0.006 |                       0.008 |
| CiteSeer         | sage            |                 -0.007 |                    -0.012 |                    0.005 |                       0.008 |
| Cora             | gcn             |                  0.012 |                     0.01  |                   -0.01  |                      -0.008 |
| Cora             | mlp             |                 -0     |                     0.001 |                    0.001 |                      -0     |
| Cora             | sage            |                 -0.003 |                    -0.006 |                    0.002 |                       0.007 |
| chameleon        | gcn             |                  0.023 |                     0.023 |                   -0.01  |                      -0.007 |
| chameleon        | mlp             |                  0     |                    -0.001 |                   -0.001 |                       0.001 |
| chameleon        | sage            |                  0.004 |                    -0.001 |                    0.003 |                       0.003 |
| csbm_h0.7        | gcn             |                 -0.006 |                    -0.007 |                    0.004 |                       0.005 |
| csbm_h0.7        | mlp             |                  0.002 |                    -0.002 |                    0     |                       0.004 |
| csbm_h0.7        | sage            |                 -0.015 |                    -0.011 |                    0.012 |                       0.01  |
| csbm_h0.7_n20000 | gcn             |                 -0.005 |                    -0.005 |                    0.005 |                       0.005 |
| csbm_h0.7_n20000 | mlp             |                 -0     |                    -0     |                    0     |                       0.001 |
| csbm_h0.7_n20000 | sage            |                 -0.012 |                    -0.009 |                    0.01  |                       0.009 |
| squirrel         | gcn             |                 -0.04  |                    -0.019 |                    0.037 |                       0.015 |
| squirrel         | mlp             |                 -0.061 |                    -0.063 |                    0.063 |                       0.068 |
| squirrel         | sage            |                 -0.006 |                    -0.014 |                    0.008 |                       0.012 |
