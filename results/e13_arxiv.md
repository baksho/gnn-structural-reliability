# E13: chronological labelling on ogbn-arxiv (Part K)

Models: ['gcn', 'mlp']; seeds per model: {'gcn': 3, 'mlp': 3}; 20 draws per window and variant; calibration 5000 papers; test = 2019 and later (48,603 papers). Test accuracy (mean over seeds): {'gcn': 0.626, 'mlp': 0.39}.

## Audit (plain calibration versus test; diff = mean log(1 + degree), calibration minus test)

| window    |   rej01 |   neg |       z |   diff |
|:----------|--------:|------:|--------:|-------:|
| 2015      |    1    |     1 | -18.872 | -0.251 |
| 2016      |    1    |     1 | -11.855 | -0.158 |
| 2017      |    1    |     1 |  -6.661 | -0.088 |
| 2018      |    0.95 |     1 |  -4.075 | -0.053 |
| 2015-2018 |    1    |     1 |  -8.758 | -0.116 |

**K-1** AGREED (100% rejection at level 0.01 for 2015 to 2017, at least 70% for 2018, calibration below test in every draw).

## Standard-CP gap (test coverage minus calibration coverage), plain calibration, mean over draws

|            |   2015 |   2016 |   2017 |   2018 |   2015-2018 |
|:-----------|-------:|-------:|-------:|-------:|------------:|
| ('gcn', 0) | 0.0244 | 0.0206 | 0.0171 | 0.003  |      0.0137 |
| ('gcn', 1) | 0.0212 | 0.0182 | 0.0147 | 0.0057 |      0.0151 |
| ('gcn', 2) | 0.0232 | 0.0215 | 0.0168 | 0.0078 |      0.0163 |
| ('mlp', 0) | 0.0109 | 0.0133 | 0.0126 | 0.003  |      0.0084 |
| ('mlp', 1) | 0.0113 | 0.0106 | 0.0114 | 0.0041 |      0.0089 |
| ('mlp', 2) | 0.0122 | 0.0122 | 0.0129 | 0.005  |      0.0096 |

**K-2** gap < 0 in 0.00 of 30 cells (need 0.90); |gap(2015)| > |gap(2018)| in 6 of 6 model × seed pairs (need 5 of 6 when 6 pairs): DISAGREED.

## Degree matching: gap after matching the calibration degree mix to the test papers

| window    |   plain |   matched |      EF |
|:----------|--------:|----------:|--------:|
| 2015      |  0.0172 |    0.0164 |  0.1094 |
| 2016      |  0.0161 |    0.0143 |  0.12   |
| 2017      |  0.0142 |    0.0143 |  0.0095 |
| 2018      |  0.0047 |    0.0059 | -0.3304 |
| 2015-2018 |  0.012  |    0.0116 |  0.0668 |

**K-3** median fraction of the gap removed by degree matching over all 30 cells: 0.036 (threshold < 0.5: AGREED). Over the 21 cells with |plain gap| ≥ 0.01: 0.049.

Calibration-only post-stratified prediction of the test coverage (plain calibration): mean |predicted − observed| = K=1: 0.0129, K=5: 0.0125, K=20: 0.0121, K=strata: 0.0119

## K-4 (descriptive): test coverage, worst of 10 degree bins and set size by method

| window    | variant   |   standard cov |   standard worst10 |   standard size |   mondrian cov |   mondrian worst10 |   mondrian size |   degwindow cov |   degwindow worst10 |   degwindow size |   weighted_fine cov |   weighted_fine worst10 |   weighted_fine size |
|:----------|:----------|---------------:|-------------------:|----------------:|---------------:|-------------------:|----------------:|----------------:|--------------------:|-----------------:|--------------------:|------------------------:|---------------------:|
| 2015      | matched   |          0.917 |              0.899 |           8.452 |          0.917 |              0.905 |           8.373 |           0.917 |               0.904 |            8.444 |               0.916 |                   0.898 |                8.394 |
| 2016      | matched   |          0.914 |              0.897 |           8.366 |          0.915 |              0.904 |           8.321 |           0.915 |               0.906 |            8.417 |               0.914 |                   0.897 |                8.357 |
| 2017      | matched   |          0.914 |              0.897 |           8.385 |          0.915 |              0.898 |           8.275 |           0.914 |               0.892 |            8.354 |               0.914 |                   0.897 |                8.383 |
| 2018      | matched   |          0.906 |              0.888 |           7.926 |          0.907 |              0.895 |           7.915 |           0.907 |               0.897 |            8.016 |               0.906 |                   0.888 |                7.928 |
| 2015-2018 | matched   |          0.912 |              0.894 |           8.199 |          0.913 |              0.9   |           8.168 |           0.913 |               0.903 |            8.263 |               0.912 |                   0.894 |                8.187 |
| 2015      | plain     |          0.917 |              0.9   |           8.539 |          0.917 |              0.906 |           8.388 |           0.917 |               0.906 |            8.471 |               0.915 |                   0.897 |                8.37  |
| 2016      | plain     |          0.916 |              0.899 |           8.49  |          0.917 |              0.904 |           8.362 |           0.916 |               0.908 |            8.441 |               0.915 |                   0.897 |                8.391 |
| 2017      | plain     |          0.914 |              0.898 |           8.401 |          0.914 |              0.897 |           8.258 |           0.914 |               0.893 |            8.348 |               0.915 |                   0.897 |                8.399 |
| 2018      | plain     |          0.905 |              0.887 |           7.859 |          0.906 |              0.892 |           7.81  |           0.906 |               0.895 |            7.934 |               0.905 |                   0.887 |                7.841 |
| 2015-2018 | plain     |          0.912 |              0.895 |           8.246 |          0.912 |              0.899 |           8.142 |           0.912 |               0.901 |            8.242 |               0.911 |                   0.894 |                8.187 |
