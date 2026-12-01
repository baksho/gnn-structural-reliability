"""Statistical tests of the conformal guarantees on synthetic, exchangeable data.

We simulate a 'model' with known softmax outputs, so validity can be checked over
many independent calibration/test draws without training anything.
"""
import math

import pytest
import torch

from gnnrel.conformal import (aps_score_matrix, conformal_quantile, evaluate_sets,
                              predict_sets, score_matrix, weighted_quantiles)

ALPHA = 0.1


def _toy(n, C=5, seed=0, group_hardness=False):
    """Reported probs = softmax(logits). True labels ~ softmax(logits / T_g).
    With group_hardness, T_g = 1 + g: the 'model' is calibrated on group 0 and
    increasingly over-confident on groups 1, 2 (labels noisier than it believes),
    so a single global threshold under-covers group 2."""
    g = torch.Generator().manual_seed(seed)
    groups = torch.randint(0, 3, (n,), generator=g)
    temp = 1.0 + groups.float() if group_hardness else torch.ones(n)
    logits = torch.randn(n, C, generator=g) * 2
    probs = logits.softmax(1)
    y = torch.multinomial((logits / temp.view(-1, 1)).softmax(1), 1, generator=g).squeeze(1)
    return probs, y, groups, g


def test_aps_score_definition():
    p = torch.tensor([[0.5, 0.3, 0.2]])
    S = aps_score_matrix(p)
    torch.testing.assert_close(S, torch.tensor([[0.5, 0.8, 1.0]]))


def test_quantile_finite_sample_rule():
    s = torch.arange(1, 10).float()                     # n = 9
    assert conformal_quantile(s, 0.1) == 9.0            # ceil(10*0.9)=9
    assert math.isinf(conformal_quantile(s[:5], 0.1))   # ceil(6*0.9)=6 > 5


@pytest.mark.parametrize("score", ["aps", "thr"])
def test_marginal_coverage_and_upper_bound(score):
    covs = []
    for r in range(200):
        probs, y, _, g = _toy(600, seed=r)
        S = score_matrix(probs, score, g)
        perm = torch.randperm(600, generator=g)
        cal, te = perm[:300], perm[300:]
        covs.append(evaluate_sets(predict_sets(S, y, cal, te, ALPHA), y[te])["coverage"])
    mean = sum(covs) / len(covs)
    # E[cov] in [1-a, 1-a + 1/(n+1)]; tolerance = 4 standard errors of the mean
    se = (torch.tensor(covs).std() / math.sqrt(len(covs))).item()
    assert 1 - ALPHA - 4 * se <= mean <= 1 - ALPHA + 1 / 301 + 4 * se


def test_mondrian_gives_group_conditional_coverage():
    per_group = {0: [], 1: [], 2: []}
    std_worst = []
    for r in range(150):
        probs, y, groups, g = _toy(1500, seed=r, group_hardness=True)
        S = score_matrix(probs, "thr", g)
        perm = torch.randperm(1500, generator=g)
        cal, te = perm[:750], perm[750:]
        res = evaluate_sets(predict_sets(S, y, cal, te, ALPHA, "mondrian", groups), y[te], groups[te])
        for k, v in res["per_group"].items():
            per_group[k].append(v[0])
        std = evaluate_sets(predict_sets(S, y, cal, te, ALPHA), y[te], groups[te])
        std_worst.append(std["worst_group_coverage"])
    for k, v in per_group.items():
        assert sum(v) / len(v) >= 1 - ALPHA - 0.01, k
    # sanity: the toy problem really does break group-conditional coverage of standard CP
    assert sum(std_worst) / len(std_worst) < 1 - ALPHA - 0.02


def test_weighted_quantile_reduces_to_standard_with_equal_weights():
    s = torch.rand(99)
    q_std = conformal_quantile(s, ALPHA)
    q_w = weighted_quantiles(s, torch.ones(99), torch.ones(3), ALPHA)
    torch.testing.assert_close(q_w, torch.full((3,), q_std))


def test_weighted_conformal_restores_coverage_under_covariate_shift():
    """Calibration over-samples the easy group, test over-samples the hard group."""
    std, wtd = [], []
    for r in range(150):
        probs, y, groups, g = _toy(6000, seed=r, group_hardness=True)
        S = score_matrix(probs, "thr", g)
        sel_p = torch.tensor([0.6, 0.3, 0.05])[groups]              # P(node goes to calibration)
        is_cal = torch.rand(6000, generator=g) < sel_p
        cal, te = torch.nonzero(is_cal).flatten(), torch.nonzero(~is_cal).flatten()
        std.append(evaluate_sets(predict_sets(S, y, cal, te, ALPHA), y[te])["coverage"])
        wtd.append(evaluate_sets(predict_sets(S, y, cal, te, ALPHA, "weighted", groups), y[te])["coverage"])
    assert sum(std) / len(std) < 1 - ALPHA - 0.02          # shift breaks standard CP
    assert abs(sum(wtd) / len(wtd) - (1 - ALPHA)) < 0.01   # weighting fixes it


def test_degree_strata_respects_min_count_and_order():
    from gnnrel.conformal import degree_strata
    g = torch.Generator().manual_seed(0)
    deg = torch.randint(0, 40, (3000,), generator=g)
    calib = torch.randperm(3000, generator=g)[:600]
    s = degree_strata(deg, calib, min_count=20)
    counts = torch.bincount(s[calib])
    assert (counts >= 20).all()
    # strata are contiguous in degree: higher degree never maps to a lower stratum
    order = deg.argsort()
    assert (s[order].diff() >= 0).all()


def test_mondrian_weighted_restores_within_group_coverage_under_within_group_shift():
    """Coarse group 0 contains a hard and an easy sub-type. Calibration
    over-samples the easy sub-type, so plain Mondrian under-covers group 0;
    weighting by the fine covariate inside the group fixes it."""
    plain, fixed = [], []
    for r in range(100):
        g = torch.Generator().manual_seed(r)
        n, C = 8000, 5
        fine = torch.randint(0, 4, (n,), generator=g)          # 'degree': 0,1 hard / 2,3 easy
        coarse = (fine >= 2).long()                             # group 0 = {0,1}, group 1 = {2,3}
        temp = torch.tensor([3.0, 1.0, 1.0, 1.0])[fine]         # sub-type 0 is over-confident
        logits = torch.randn(n, C, generator=g) * 2
        y = torch.multinomial((logits / temp.view(-1, 1)).softmax(1), 1, generator=g).squeeze(1)
        S = score_matrix(logits.softmax(1), "thr", g)
        sel = torch.tensor([0.05, 0.5, 0.3, 0.3])[fine]
        is_cal = torch.rand(n, generator=g) < sel
        cal, te = torch.nonzero(is_cal).flatten(), torch.nonzero(~is_cal).flatten()
        m0 = coarse[te] == 0
        for method, store in (("mondrian", plain), ("mondrian_weighted", fixed)):
            sets = predict_sets(S, y, cal, te, ALPHA, method, coarse, fine)
            store.append(sets[torch.arange(te.numel()), y[te]][m0].float().mean().item())
    assert sum(plain) / len(plain) < 1 - ALPHA - 0.02
    assert abs(sum(fixed) / len(fixed) - (1 - ALPHA)) < 0.015


def test_degree_bins_put_lowest_degrees_in_bin_zero_with_ties():
    from gnnrel.conformal import degree_bins
    deg = torch.tensor([0] * 5 + [1] * 50 + [2] * 20 + [3] * 15 + [10] * 10)
    b = degree_bins(deg, 5)
    assert b.min() == 0 and (b[deg <= 1] == 0).all()    # ties at the 20% quantile stay low
    assert torch.equal(torch.unique(b), torch.arange(int(b.max()) + 1))  # contiguous labels
    order = deg.argsort()
    assert (b[order].diff() >= 0).all()


def test_daps_leaves_isolated_scores_unchanged():
    from gnnrel.conformal import diffuse_scores
    S = torch.rand(4, 3)
    ei = torch.tensor([[0, 1], [1, 0]])                  # nodes 2, 3 isolated
    D = diffuse_scores(S, ei, 0.5)
    torch.testing.assert_close(D[2:], S[2:])
    torch.testing.assert_close(D[0], 0.5 * S[0] + 0.5 * S[1])
