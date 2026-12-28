# Is the labelling of benchmark graphs degree-biased?

Public Planetoid splits. beta-hat: maximum-likelihood exponent of P(labelled) ∝ (deg+1)^beta with a 95% profile-likelihood interval; p: two-sided class-stratified permutation test of the mean log-degree (2000 permutations).

| graph    | part   |   n_labelled |   n_nodes |   mean_deg_labelled |   mean_deg_all |   median_deg_labelled |   median_deg_all |   beta_hat |   beta_lo |   beta_hi |   mean_logdeg_obs |   mean_logdeg_null |   p_two_sided |
|:---------|:-------|-------------:|----------:|--------------------:|---------------:|----------------------:|-----------------:|-----------:|----------:|----------:|------------------:|-------------------:|--------------:|
| Cora     | train  |          140 |      2708 |               4.557 |          3.898 |                     3 |                3 |      0.358 |      0.07 |      0.62 |             1.523 |              1.43  |         0.022 |
| Cora     | val    |          500 |      2708 |               3.896 |          3.898 |                     3 |                3 |      0.03  |     -0.13 |      0.19 |             1.42  |              1.409 |         0.607 |
| Cora     | test   |         1000 |      2708 |               3.712 |          3.898 |                     3 |                3 |     -0.054 |     -0.17 |      0.06 |             1.397 |              1.411 |         0.29  |
| CiteSeer | train  |          120 |      3327 |               3.033 |          2.736 |                     2 |                2 |      0.274 |     -0.04 |      0.57 |             1.226 |              1.123 |         0.024 |
| CiteSeer | val    |          500 |      3327 |               2.776 |          2.736 |                     2 |                2 |      0.031 |     -0.13 |      0.19 |             1.151 |              1.154 |         0.89  |
| CiteSeer | test   |         1000 |      3327 |               2.79  |          2.736 |                     2 |                2 |      0.103 |     -0.01 |      0.21 |             1.172 |              1.135 |         0.01  |
| PubMed   | train  |           60 |     19717 |               4.95  |          4.496 |                     2 |                2 |      0.151 |     -0.16 |      0.44 |             1.395 |              1.287 |         0.282 |
| PubMed   | val    |          500 |     19717 |               4.406 |          4.496 |                     2 |                2 |     -0.003 |     -0.11 |      0.1  |             1.295 |              1.299 |         0.914 |
| PubMed   | test   |         1000 |     19717 |               4.627 |          4.496 |                     2 |                2 |      0.004 |     -0.07 |      0.08 |             1.299 |              1.298 |         0.968 |
