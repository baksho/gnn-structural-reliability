# E6R: tuning on real graphs (Part H)

Seeds per cell: 3 (MLP, GCN, SAGE) / GAT fewer. Selection: validation accuracy (ties by validation NLL). Means over seeds; Δ = tuned − default, paired by seed.

| graph     | model   | sel     |   acc |   ece_ts |    cma |   ece0 |   eceL |   cov_b1 |   bin0_b1 |   bin0_b0 |   mon_bin0_b1 |   n |
|:----------|:--------|:--------|------:|---------:|-------:|-------:|-------:|---------:|----------:|----------:|--------------:|----:|
| CiteSeer  | gat     | default | 0.737 |    0.033 | -0.137 |  0.06  |  0.069 |    0.893 |     0.88  |     0.883 |         0.905 |   3 |
| CiteSeer  | gat     | tuned   | 0.735 |    0.031 | -0.112 |  0.064 |  0.083 |    0.893 |     0.879 |     0.882 |         0.904 |   3 |
| CiteSeer  | gcn     | default | 0.741 |    0.033 | -0.083 |  0.049 |  0.07  |    0.903 |     0.899 |     0.896 |         0.903 |   5 |
| CiteSeer  | gcn     | tuned   | 0.74  |    0.037 | -0.083 |  0.057 |  0.071 |    0.903 |     0.9   |     0.898 |         0.903 |   5 |
| CiteSeer  | mlp     | default | 0.698 |    0.034 | -0.137 |  0.047 |  0.069 |    0.892 |     0.879 |     0.887 |         0.899 |   5 |
| CiteSeer  | mlp     | tuned   | 0.691 |    0.037 | -0.128 |  0.049 |  0.071 |    0.892 |     0.883 |     0.89  |         0.9   |   5 |
| CiteSeer  | sage    | default | 0.735 |    0.031 | -0.034 |  0.06  |  0.066 |    0.888 |     0.87  |     0.879 |         0.904 |   5 |
| CiteSeer  | sage    | tuned   | 0.733 |    0.033 | -0.089 |  0.06  |  0.061 |    0.89  |     0.874 |     0.882 |         0.901 |   5 |
| Cora      | gat     | default | 0.864 |    0.035 | -0.149 |  0.051 |  0.066 |    0.896 |     0.884 |     0.889 |         0.901 |   3 |
| Cora      | gat     | tuned   | 0.859 |    0.035 | -0.077 |  0.052 |  0.061 |    0.895 |     0.881 |     0.886 |         0.899 |   3 |
| Cora      | gcn     | default | 0.856 |    0.033 | -0.118 |  0.05  |  0.072 |    0.91  |     0.909 |     0.9   |         0.901 |   5 |
| Cora      | gcn     | tuned   | 0.853 |    0.037 | -0.085 |  0.045 |  0.075 |    0.908 |     0.905 |     0.9   |         0.9   |   5 |
| Cora      | mlp     | default | 0.696 |    0.04  | -0.109 |  0.049 |  0.086 |    0.901 |     0.902 |     0.902 |         0.901 |   5 |
| Cora      | mlp     | tuned   | 0.693 |    0.042 | -0.063 |  0.055 |  0.081 |    0.902 |     0.904 |     0.903 |         0.902 |   5 |
| Cora      | sage    | default | 0.858 |    0.031 | -0.05  |  0.057 |  0.057 |    0.894 |     0.877 |     0.884 |         0.9   |   5 |
| Cora      | sage    | tuned   | 0.862 |    0.029 | -0.046 |  0.048 |  0.053 |    0.895 |     0.881 |     0.886 |         0.898 |   5 |
| chameleon | gat     | default | 0.49  |    0.06  |  0.043 |  0.147 |  0.081 |    0.9   |     0.894 |     0.898 |         0.929 |   3 |
| chameleon | gat     | tuned   | 0.521 |    0.075 |  0.039 |  0.104 |  0.095 |    0.902 |     0.894 |     0.896 |         0.917 |   3 |
| chameleon | gcn     | default | 0.501 |    0.089 |  0.032 |  0.111 |  0.102 |    0.923 |     0.922 |     0.915 |         0.943 |   5 |
| chameleon | gcn     | tuned   | 0.518 |    0.094 |  0.008 |  0.118 |  0.127 |    0.926 |     0.927 |     0.912 |         0.937 |   5 |
| chameleon | mlp     | default | 0.363 |    0.051 |  0.068 |  0.062 |  0.108 |    0.899 |     0.905 |     0.906 |         0.921 |   5 |
| chameleon | mlp     | tuned   | 0.415 |    0.054 |  0.054 |  0.083 |  0.109 |    0.909 |     0.897 |     0.891 |         0.94  |   5 |
| chameleon | sage    | default | 0.533 |    0.064 | -0.024 |  0.12  |  0.095 |    0.899 |     0.894 |     0.897 |         0.928 |   5 |
| chameleon | sage    | tuned   | 0.544 |    0.063 | -0.017 |  0.113 |  0.109 |    0.903 |     0.885 |     0.885 |         0.925 |   5 |
| squirrel  | gat     | default | 0.372 |    0.059 |  0.035 |  0.082 |  0.082 |    0.885 |     0.824 |     0.839 |         0.907 |   3 |
| squirrel  | gat     | tuned   | 0.372 |    0.059 |  0.035 |  0.082 |  0.082 |    0.885 |     0.824 |     0.839 |         0.907 |   3 |
| squirrel  | gcn     | default | 0.368 |    0.059 |  0.029 |  0.075 |  0.084 |    0.881 |     0.856 |     0.871 |         0.923 |   5 |
| squirrel  | gcn     | tuned   | 0.401 |    0.061 | -0.018 |  0.08  |  0.127 |    0.88  |     0.856 |     0.873 |         0.92  |   5 |
| squirrel  | mlp     | default | 0.256 |    0.046 |  0.054 |  0.101 |  0.066 |    0.837 |     0.802 |     0.87  |         0.921 |   5 |
| squirrel  | mlp     | tuned   | 0.316 |    0.033 | -0.019 |  0.065 |  0.101 |    0.929 |     0.932 |     0.915 |         0.922 |   5 |
| squirrel  | sage    | default | 0.381 |    0.034 |  0.021 |  0.062 |  0.055 |    0.886 |     0.865 |     0.876 |         0.906 |   5 |
| squirrel  | sage    | tuned   | 0.402 |    0.045 | -0.017 |  0.087 |  0.057 |    0.86  |     0.8   |     0.838 |         0.908 |   5 |

## Accuracy gain from tuning (tuned − default)

| graph     | model   |   mean |   ci95 |   max |
|:----------|:--------|-------:|-------:|------:|
| CiteSeer  | gat     | -0.002 |  0.004 | 0     |
| CiteSeer  | gcn     | -0.002 |  0.004 | 0.001 |
| CiteSeer  | mlp     | -0.007 |  0.006 | 0.004 |
| CiteSeer  | sage    | -0.003 |  0.004 | 0.004 |
| Cora      | gat     | -0.005 |  0.006 | 0     |
| Cora      | gcn     | -0.003 |  0.003 | 0     |
| Cora      | mlp     | -0.003 |  0.007 | 0.005 |
| Cora      | sage    |  0.004 |  0.005 | 0.01  |
| chameleon | gat     |  0.031 |  0.011 | 0.036 |
| chameleon | gcn     |  0.017 |  0.025 | 0.068 |
| chameleon | mlp     |  0.052 |  0.02  | 0.092 |
| chameleon | sage    |  0.012 |  0.014 | 0.039 |
| squirrel  | gat     |  0     |  0     | 0     |
| squirrel  | gcn     |  0.032 |  0.021 | 0.074 |
| squirrel  | mlp     |  0.06  |  0.022 | 0.101 |
| squirrel  | sage    |  0.021 |  0.009 | 0.033 |

## H-5 sign of GCN − MLP

Same sign on 4/4 graphs.

| graph     |   GCN−MLP default |   GCN−MLP tuned | same sign   |
|:----------|------------------:|----------------:|:------------|
| CiteSeer  |             0.044 |           0.049 | True        |
| Cora      |             0.16  |           0.16  | True        |
| chameleon |             0.138 |           0.103 | True        |
| squirrel  |             0.112 |           0.085 | True        |

## H-6 gain below 0.03 (all but GAT)

Cells with mean gain ≥ 0.03: 3 of 12.

| graph     | model   |   mean |   ci95 |   max |
|:----------|:--------|-------:|-------:|------:|
| chameleon | mlp     |  0.052 |  0.02  | 0.092 |
| squirrel  | gcn     |  0.032 |  0.021 | 0.074 |
| squirrel  | mlp     |  0.06  |  0.022 | 0.101 |

## H-7 sign of ECE(lowest bin) − ECE(highest bin), GCN

Same sign on 3/4 graphs (needs ≥ 3 of 4).

| graph     |   default |   tuned | same sign   |
|:----------|----------:|--------:|:------------|
| CiteSeer  |    -0.022 |  -0.015 | True        |
| Cora      |    -0.023 |  -0.03  | True        |
| chameleon |     0.01  |  -0.009 | False       |
| squirrel  |    -0.009 |  -0.047 | True        |

## H-8 bin-0 coverage of standard CP at β' = 1, GCN

Within 0.01 of the default on 4/4 graphs; Squirrel tuned bin-0 coverage: 0.856 (needs ≤ 0.885).

| graph     |   default |   tuned |   abs diff | within 0.01   |
|:----------|----------:|--------:|-----------:|:--------------|
| CiteSeer  |     0.899 |   0.9   |      0.001 | True          |
| Cora      |     0.909 |   0.905 |      0.004 | True          |
| chameleon |     0.922 |   0.927 |      0.005 | True          |
| squirrel  |     0.856 |   0.856 |      0     | True          |
