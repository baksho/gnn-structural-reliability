# E18: why does coverage fail on the ogbn-products tail, and what repairs it? (Part P)

Reproduction of E17 (same models, seeds and draws): 120 draws, max |standard CP coverage - E17| = 2.94e-08; max |m = 5,000 control coverage - E17 control| = 2.97e-08.

## Calibration and uniformity of the true-label APS score (3 seeds; T = temperature fitted on the held-out training tier, T_val and T_tail = NLL-optimal on the validation and test tiers)

|                   |    mlp |    sgc |
|:------------------|-------:|-------:|
| T                 | 0.9333 | 1.0137 |
| T_val             | 0.978  | 1.0865 |
| T_tail            | 1.6108 | 2.0786 |
| ks_val            | 0.0093 | 0.0126 |
| ks_tail           | 0.1104 | 0.1281 |
| ece_heldout_train | 0.0222 | 0.0203 |
| ece_val           | 0.0131 | 0.024  |
| ece_tail          | 0.0808 | 0.1178 |
| acc_val           | 0.7546 | 0.8454 |
| acc_tail          | 0.609  | 0.6472 |
| conf_val          | 0.7485 | 0.8388 |
| conf_tail         | 0.6898 | 0.765  |
| tv_class          | 0.1657 | 0.1657 |

True-label score histogram, 10 equal bins on (0, 1) (uniform = 0.1 each), validation tier then test tier:

|                |     0 |     1 |     2 |     3 |     4 |     5 |     6 |     7 |     8 |     9 |
|:---------------|------:|------:|------:|------:|------:|------:|------:|------:|------:|------:|
| mlp validation | 0.102 | 0.102 | 0.101 | 0.102 | 0.099 | 0.099 | 0.099 | 0.097 | 0.095 | 0.104 |
| sgc validation | 0.103 | 0.103 | 0.102 | 0.103 | 0.099 | 0.101 | 0.098 | 0.096 | 0.092 | 0.105 |
| mlp test       | 0.085 | 0.085 | 0.085 | 0.085 | 0.085 | 0.086 | 0.088 | 0.093 | 0.105 | 0.203 |
| sgc test       | 0.084 | 0.084 | 0.084 | 0.084 | 0.084 | 0.085 | 0.086 | 0.088 | 0.093 | 0.224 |

## Coverage on the long tail (means over seeds and draws; p5, p95 over the draws)

| model   | method                                           |    cov |   cov_p5 |   cov_p95 |    size |   full |   draws |
|:--------|:-------------------------------------------------|-------:|---------:|----------:|--------:|-------:|--------:|
| mlp     | standard CP (best-seller calibration)            | 0.8013 |   0.7928 |    0.8102 |  3.54   | 0      |      60 |
| mlp     | classwise CP                                     | 0.8877 |   0.8761 |    0.896  | 30.601  | 0.0001 |      60 |
| mlp     | label-shift weighting (oracle test class mix)    | 0.8621 |   0.8527 |    0.8739 |  4.9093 | 0      |      60 |
| mlp     | covariate weighting, MLP on features + degree    | 0.8412 |   0.7488 |    0.9408 |  5.4194 | 0.0078 |      60 |
| mlp     | covariate weighting, MLP on confidence summaries | 0.7995 |   0.7831 |    0.8149 |  3.5197 | 0      |      60 |
| mlp     | standard CP, 50 random test-tier labels          | 0.903  |   0.8247 |    0.9628 |  8.0677 | 0.0017 |      60 |
| mlp     | standard CP, 100 random test-tier labels         | 0.8948 |   0.847  |    0.9336 |  6.5865 | 0      |      60 |
| mlp     | standard CP, 200 random test-tier labels         | 0.8964 |   0.8607 |    0.9257 |  6.4902 | 0      |      60 |
| mlp     | standard CP, 500 random test-tier labels         | 0.9015 |   0.88   |    0.9215 |  6.6178 | 0      |      60 |
| mlp     | standard CP, 1000 random test-tier labels        | 0.9013 |   0.8858 |    0.9155 |  6.5728 | 0      |      60 |
| mlp     | standard CP, 5000 random test-tier labels        | 0.901  |   0.8952 |    0.9091 |  6.5176 | 0      |      60 |
| sgc     | standard CP (best-seller calibration)            | 0.7791 |   0.7722 |    0.7875 |  2.6943 | 0      |      60 |
| sgc     | classwise CP                                     | 0.8446 |   0.8349 |    0.8529 | 29.0042 | 0      |      60 |
| sgc     | label-shift weighting (oracle test class mix)    | 0.8189 |   0.8062 |    0.829  |  3.5009 | 0      |      60 |
| sgc     | covariate weighting, MLP on features + degree    | 0.9465 |   0.8923 |    0.9946 | 24.2602 | 0.1332 |      60 |
| sgc     | covariate weighting, MLP on confidence summaries | 0.8117 |   0.7947 |    0.8257 |  3.3353 | 0      |      60 |
| sgc     | standard CP, 50 random test-tier labels          | 0.8965 |   0.8213 |    0.9535 | 11.3976 | 0.0081 |      60 |
| sgc     | standard CP, 100 random test-tier labels         | 0.891  |   0.8439 |    0.9332 |  9.1556 | 0.0003 |      60 |
| sgc     | standard CP, 200 random test-tier labels         | 0.8953 |   0.8585 |    0.926  |  8.9938 | 0      |      60 |
| sgc     | standard CP, 500 random test-tier labels         | 0.899  |   0.8765 |    0.9139 |  9.1473 | 0      |      60 |
| sgc     | standard CP, 1000 random test-tier labels        | 0.9008 |   0.8837 |    0.9143 |  9.2982 | 0      |      60 |
| sgc     | standard CP, 5000 random test-tier labels        | 0.9003 |   0.8933 |    0.9086 |  9.067  | 0      |      60 |

## Standard CP by true class on the long tail

| model   |   classes |   below_085 |   min_cov |   max_cov |   corr_shortfall_vs_accuracy_drop |
|:--------|----------:|------------:|----------:|----------:|----------------------------------:|
| mlp     |        34 |       0.676 |         0 |     0.925 |                            -0.511 |
| sgc     |        34 |       0.853 |         0 |     0.917 |                            -0.291 |

## Predictions

* P-1 (true-label score uniform on the validation tier, KS < 0.03, and KS on the test tier above three times that): **AGREED** (KS validation / test: mlp 0.009 / 0.110; sgc 0.013 / 0.128)
* P-2 (test-tier ECE at least 3x the validation tier's, and T_tail > T): **AGREED** (ECE validation / test: mlp 0.013 / 0.081; sgc 0.024 / 0.118; T / T_tail: mlp 0.93 / 1.61; sgc 1.01 / 2.08)
* P-3 (classwise CP and oracle label-shift weighting both below 0.85): **DISAGREED** (classwise / label-shift: mlp 0.888 / 0.862; sgc 0.845 / 0.819)
* P-4 (both nonlinear covariate weightings below 0.85): **DISAGREED** (features / confidence: mlp 0.841 / 0.799; sgc 0.947 / 0.812)
* P-5 (m >= 200 random tail labels: mean coverage in 0.90 +- 0.01 and 5th percentile >= 0.86): **DISAGREED**

## E18b (exploratory, not pre-registered): spending m random tail labels

Evaluation on 200,000 random test-tier nodes disjoint from the labelled ones. Same randomisation u in all three methods; not digit-for-digit comparable with the table above.

| model   |    m | method                                                   |    cov |   cov_p5 |   cov_sd |    size |        T |   draws |
|:--------|-----:|:---------------------------------------------------------|-------:|---------:|---------:|--------:|---------:|--------:|
| mlp     |  100 | all m labels on the threshold (T from the training tier) | 0.8956 |   0.8525 |   0.0291 |  6.6341 | nan      |      60 |
| mlp     |  100 | m/2 labels on the threshold, no recalibration            | 0.8863 |   0.7831 |   0.0505 |  6.7634 | nan      |      60 |
| mlp     |  100 | m/2 labels fit T, m/2 set the threshold                  | 0.8843 |   0.7792 |   0.0515 |  7.5054 |   1.5767 |      60 |
| mlp     |  200 | all m labels on the threshold (T from the training tier) | 0.8964 |   0.8586 |   0.0227 |  6.4995 | nan      |      60 |
| mlp     |  200 | m/2 labels on the threshold, no recalibration            | 0.9038 |   0.8595 |   0.0303 |  7.1291 | nan      |      60 |
| mlp     |  200 | m/2 labels fit T, m/2 set the threshold                  | 0.9012 |   0.857  |   0.0324 |  7.907  |   1.523  |      60 |
| mlp     |  500 | all m labels on the threshold (T from the training tier) | 0.9017 |   0.8804 |   0.0121 |  6.6313 | nan      |      60 |
| mlp     |  500 | m/2 labels on the threshold, no recalibration            | 0.9045 |   0.8775 |   0.0164 |  6.8685 | nan      |      60 |
| mlp     |  500 | m/2 labels fit T, m/2 set the threshold                  | 0.9022 |   0.8677 |   0.018  |  7.7283 |   1.5756 |      60 |
| mlp     | 1000 | all m labels on the threshold (T from the training tier) | 0.9014 |   0.8844 |   0.0093 |  6.573  | nan      |      60 |
| mlp     | 1000 | m/2 labels on the threshold, no recalibration            | 0.9011 |   0.8757 |   0.0149 |  6.6287 | nan      |      60 |
| mlp     | 1000 | m/2 labels fit T, m/2 set the threshold                  | 0.9014 |   0.8764 |   0.0137 |  7.666  |   1.6133 |      60 |
| sgc     |  100 | all m labels on the threshold (T from the training tier) | 0.892  |   0.8457 |   0.0282 |  9.2013 | nan      |      60 |
| sgc     |  100 | m/2 labels on the threshold, no recalibration            | 0.8907 |   0.8297 |   0.0391 | 10.2798 | nan      |      60 |
| sgc     |  100 | m/2 labels fit T, m/2 set the threshold                  | 0.8909 |   0.8112 |   0.0431 | 12.2311 |   2.0143 |      60 |
| sgc     |  200 | all m labels on the threshold (T from the training tier) | 0.897  |   0.8602 |   0.0188 |  9.1806 | nan      |      60 |
| sgc     |  200 | m/2 labels on the threshold, no recalibration            | 0.8991 |   0.8409 |   0.0334 | 10.726  | nan      |      60 |
| sgc     |  200 | m/2 labels fit T, m/2 set the threshold                  | 0.9055 |   0.8652 |   0.0267 | 13.1367 |   2.0171 |      60 |
| sgc     |  500 | all m labels on the threshold (T from the training tier) | 0.8998 |   0.8762 |   0.0121 |  9.2448 | nan      |      60 |
| sgc     |  500 | m/2 labels on the threshold, no recalibration            | 0.9003 |   0.8704 |   0.0219 |  9.9659 | nan      |      60 |
| sgc     |  500 | m/2 labels fit T, m/2 set the threshold                  | 0.9006 |   0.8686 |   0.0207 | 11.9201 |   2.0493 |      60 |
| sgc     | 1000 | all m labels on the threshold (T from the training tier) | 0.9007 |   0.8851 |   0.0089 |  9.2722 | nan      |      60 |
| sgc     | 1000 | m/2 labels on the threshold, no recalibration            | 0.9026 |   0.8793 |   0.0138 |  9.8363 | nan      |      60 |
| sgc     | 1000 | m/2 labels fit T, m/2 set the threshold                  | 0.9034 |   0.8825 |   0.0136 | 12.0036 |   2.1069 |      60 |

## E18c (exploratory, not pre-registered): classwise CP without the infinite thresholds

Evaluation on 200,000 random test-tier nodes; own randomisation u.

| model   | method                                                                  |    cov |   cov_p5 |   size |   classes_on_fallback |   draws |
|:--------|:------------------------------------------------------------------------|-------:|---------:|-------:|----------------------:|--------:|
| mlp     | standard CP                                                             | 0.8021 |   0.7928 | 3.5565 |               24.7333 |      60 |
| mlp     | classwise CP, standard threshold for classes with < 9 calibration nodes | 0.8521 |   0.8371 | 5.9451 |               24.7333 |      60 |
| sgc     | standard CP                                                             | 0.78   |   0.7709 | 2.7178 |               24.7333 |      60 |
| sgc     | classwise CP, standard threshold for classes with < 9 calibration nodes | 0.81   |   0.7969 | 4.3592 |               24.7333 |      60 |
