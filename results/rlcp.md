# E16: RLCP baseline (Part N)

Reproduction check: 11840 replayed rows compared with the stored E14/E15 rows on every stored field. Mismatching rows: **0**. Known exception: 200 crawl rows of Chameleon and Squirrel differ in the `degwindow_*` fields only (mean absolute coverage difference 0.0031, maximum 0.0294), because the stored rows come from the repair run whose random stream for degwindow's tie-breaking differs from a full pass; the replay's values are used here so that degwindow and RLCP come from the same pass.

**N-1** RLCP marginal coverage at β' = 0 is ≥ 0.895 in 1.000 of 28 cells (need ≥ 0.90): AGREED. Range 0.900 to 0.910, mean 0.905; degwindow mean 0.905, standard 0.901.

**N-2** RLCP set size exceeds standard CP's by more than 2% at β' = 0 in 0.464 of cells (need ≥ 0.75): DISAGREED. Mean ratio RLCP/standard 1.0391, degwindow/standard 1.0337.

**N-3** mean (reference shortfall − RLCP shortfall) at β' ∈ {1, 2} over 56 cells: mondrian: -0.0000 [-0.0048, +0.0045]; degwindow: -0.0020 [-0.0071, +0.0032]. Prediction was 'RLCP does not beat them' (mean < 0.005, interval contains 0 or lies below): AGREED.

**N-4** RLCP full-set rate ≤ Mondrian-5's in 0.523 of 65 cells where Mondrian-5's exceeds 0.01 (need ≥ 0.75): DISAGREED. Mean full-set rate over all β' = 2 cells: Mondrian 0.1563, degwindow 0.0507, RLCP 0.0590.

**N-5** at β' = 2, in the 15 cells where standard CP is more than 0.01 from 0.90, RLCP's marginal coverage is closer to 0.90 in 1.000 (need ≥ 0.75): AGREED. Mean |coverage − 0.90| there: standard 0.0232, Mondrian 0.0159, degwindow 0.0115, RLCP 0.0093.

## Method comparison (cell means over the grid)

### marginal coverage

|   beta |   standard |   mondrian |   degwindow |   rlcp |
|-------:|-----------:|-----------:|------------:|-------:|
|    0   |     0.9009 |     0.9034 |      0.9055 | 0.9049 |
|    0.5 |     0.8982 |     0.9032 |      0.9046 | 0.9045 |
|    1   |     0.8959 |     0.9045 |      0.9048 | 0.9026 |
|    2   |     0.894  |     0.9138 |      0.8999 | 0.9007 |

### worst-bin shortfall (0.9 − worst 10-bin coverage, floored at 0)

|   beta |   standard |   mondrian |   degwindow |   rlcp |
|-------:|-----------:|-----------:|------------:|-------:|
|    0   |     0.0335 |     0.0144 |      0.0088 | 0.0089 |
|    0.5 |     0.0353 |     0.0176 |      0.0081 | 0.0103 |
|    1   |     0.0361 |     0.0164 |      0.0104 | 0.0152 |
|    2   |     0.0389 |     0.0197 |      0.0217 | 0.0209 |

### set size

|   beta |   standard |   mondrian |   degwindow |   rlcp |
|-------:|-----------:|-----------:|------------:|-------:|
|    0   |     2.5449 |     2.5719 |      2.6131 | 2.6166 |
|    0.5 |     2.5296 |     2.5772 |      2.6115 | 2.6219 |
|    1   |     2.5239 |     2.6084 |      2.6256 | 2.6076 |
|    2   |     2.5213 |     2.7458 |      2.6001 | 2.6099 |

### full-set rate

|   beta |   standard |   mondrian |   degwindow |   rlcp |
|-------:|-----------:|-----------:|------------:|-------:|
|    0   |     0.0434 |     0.054  |      0.0606 | 0.0666 |
|    0.5 |     0.0372 |     0.059  |      0.0619 | 0.0673 |
|    1   |     0.0364 |     0.0756 |      0.065  | 0.0612 |
|    2   |     0.034  |     0.1563 |      0.0507 | 0.059  |

## Decision rule (Part N)

Shortfall reduction by RLCP at β' ∈ {1, 2}: versus Mondrian-5 -0.0000 [-0.0048, +0.0045], versus degwindow -0.0020 [-0.0071, +0.0032]; (a) both ≥ 0.005 with intervals above 0: False. Mean set-size ratio RLCP/Mondrian-5: 0.9920; (b) within 2%: True. **RLCP is reported as a baseline; the recommendation of Part M stands.**

## Crawl labelling (10 cells, descriptive)

| graph     | model   |   standard_cov |   standard_worst |   mondrian_cov |   mondrian_worst |   degwindow_cov |   degwindow_worst |   rlcp_cov |   rlcp_worst |
|:----------|:--------|---------------:|-----------------:|---------------:|-----------------:|----------------:|------------------:|-----------:|-------------:|
| CiteSeer  | gcn     |          0.903 |            0.872 |          0.899 |            0.891 |           0.908 |             0.899 |      0.902 |        0.896 |
| CiteSeer  | mlp     |          0.894 |            0.881 |          0.903 |            0.891 |           0.914 |             0.897 |      0.907 |        0.899 |
| Cora      | gcn     |          0.908 |            0.87  |          0.903 |            0.893 |           0.911 |             0.897 |      0.904 |        0.894 |
| Cora      | mlp     |          0.901 |            0.893 |          0.902 |            0.894 |           0.908 |             0.898 |      0.903 |        0.897 |
| PubMed    | gcn     |          0.923 |            0.865 |          0.903 |            0.896 |           0.902 |             0.896 |      0.902 |        0.899 |
| PubMed    | mlp     |          0.904 |            0.884 |          0.899 |            0.893 |           0.9   |             0.892 |      0.899 |        0.893 |
| chameleon | gcn     |          0.928 |            0.896 |          0.922 |            0.861 |           0.917 |             0.891 |      0.921 |        0.866 |
| chameleon | mlp     |          0.899 |            0.851 |          0.905 |            0.835 |           0.9   |             0.86  |      0.908 |        0.866 |
| squirrel  | gcn     |          0.903 |            0.869 |          0.918 |            0.903 |           0.913 |             0.894 |      0.916 |        0.902 |
| squirrel  | mlp     |          0.863 |            0.804 |          0.898 |            0.881 |           0.897 |             0.874 |      0.898 |        0.862 |

Run time of the RLCP step: mean 0.18 s per draw (max 1.01 s).
