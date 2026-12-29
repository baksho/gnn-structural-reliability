# E17: ogbn-products, official sales-rank split (Part O)

Labelled tier = official validation split (products ranked 8% to 9.6% by sales); test = the remaining 90%.

|       |            nodes |   mean log(1 + degree) |   median degree |
|:------|-----------------:|-----------------------:|----------------:|
| train | 196615           |                  4.712 |             113 |
| valid |  39323           |                  4.162 |              75 |
| test  |      2.21309e+06 |                  2.992 |              21 |

Total-variation distance between the class priors of the validation tier and the test tier: 0.166.

## Models (3 seeds)

| model   |   acc_test |   acc_val_tmp |     T |   rho_deg_correct |
|:--------|-----------:|--------------:|------:|------------------:|
| mlp     |      0.609 |         0.777 | 0.933 |            -0.073 |
| sgc     |      0.647 |         0.868 | 1.014 |             0.115 |

Test accuracy by degree decile (all nodes, lowest degrees first):

| model   |   bin0 |   bin1 |   bin2 |   bin3 |   bin4 |   bin5 |   bin6 |   bin7 |   bin8 |   bin9 |
|:--------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
| mlp     |  0.643 |  0.673 |  0.645 |  0.627 |  0.61  |  0.586 |  0.57  |  0.594 |  0.58  |  0.509 |
| sgc     |  0.508 |  0.624 |  0.642 |  0.654 |  0.661 |  0.667 |  0.674 |  0.712 |  0.724 |  0.686 |

## Coverage (means over seeds and draws)

| model   | calibration         |   audit_rej |   audit_diff |   cal_cov |   standard_cov |   pred5 |
|:--------|:--------------------|------------:|-------------:|----------:|---------------:|--------:|
| mlp     | sales-rank labelled |           1 |       1.1673 |    0.9002 |         0.8013 |  0.9024 |
| mlp     | random control      |           0 |      -0.0024 |    0.9002 |         0.901  |  0.9002 |
| sgc     | sales-rank labelled |           1 |       1.1673 |    0.9002 |         0.7791 |  0.8735 |
| sgc     | random control      |           0 |      -0.0024 |    0.9002 |         0.9003 |  0.9002 |

**O-1** audit rejects in mlp 1.000, sgc 1.000 of draws; mean log-degree difference (calibration − test): mlp +1.167, sgc +1.167: AGREED.

**O-2** standard-CP test coverage with sales-rank calibration: mlp 0.8013, sgc 0.7791 (gap from 0.90 > 0.01 needed in both): AGREED.

**O-3** Spearman ρ(log-degree, correct) in the test tier: mlp -0.073, sgc +0.115; sign rule predicts coverage mlp: above, sgc: below 0.90; observed mlp 0.8013, sgc 0.7791: DISAGREED.

**O-4** explained fraction EF_5 of the post-stratified predictor (5 degree bins): mlp -0.022, sgc +0.220 (both < 0.5 needed; predicted coverage mlp 0.9024, sgc 0.8735, calibration coverage mlp 0.9002, sgc 0.9002): AGREED.

**O-5** random calibration from the test tier: standard-CP test coverage mlp 0.9010, sgc 0.9003 (within 0.90 ± 0.01 needed): AGREED.

## O-6 (descriptive): methods under sales-rank calibration

|                   |    mlp |    sgc |
|:------------------|-------:|-------:|
| standard_cov      | 0.8013 | 0.7791 |
| standard_worst10  | 0.7413 | 0.681  |
| standard_size     | 3.54   | 2.6943 |
| standard_full     | 0      | 0      |
| mondrian_cov      | 0.7997 | 0.8147 |
| mondrian_worst10  | 0.7434 | 0.7952 |
| mondrian_size     | 3.5478 | 3.8309 |
| mondrian_full     | 0      | 0      |
| degwindow_cov     | 0.7968 | 0.8079 |
| degwindow_worst10 | 0.7476 | 0.7604 |
| degwindow_size    | 3.5105 | 3.3867 |
| degwindow_full    | 0      | 0      |
| rlcp_cov          | 0.801  | 0.8084 |
| rlcp_worst10      | 0.7453 | 0.7984 |
| rlcp_size         | 3.6135 | 3.7664 |
| rlcp_full         | 0.0009 | 0.0021 |

Mondrian-5 worst coverage on its own 5 bins: mlp 0.7682, sgc 0.8003.

## E17b (exploratory): weighted conformal prediction with a feature-based density ratio

Per-draw standard-CP coverage reproduces E17's in all 120 draws: max abs difference 0.0e+00.

| model   | weights            |    cov |   worst10 |     size |     full |     ess |
|:--------|:-------------------|-------:|----------:|---------:|---------:|--------:|
| mlp     | none (standard CP) | 0.8013 |  nan      | nan      | nan      |  nan    |
| mlp     | features+degree    | 0.8005 |    0.7396 |   3.5363 |   0.0002 | 1491.64 |
| mlp     | degree             | 0.8001 |    0.7394 |   3.5223 |   0      | 1646.19 |
| mlp     | features           | 0.8016 |    0.7415 |   3.5477 |   0.0001 | 4751.24 |
| sgc     | none (standard CP) | 0.7791 |  nan      | nan      | nan      |  nan    |
| sgc     | features+degree    | 0.8215 |    0.7419 |   3.6465 |   0.0019 | 1115.49 |
| sgc     | degree             | 0.81   |    0.7191 |   3.2826 |   0      | 1646.19 |
| sgc     | features           | 0.7821 |    0.6872 |   2.7656 |   0.0008 | 4613.28 |
