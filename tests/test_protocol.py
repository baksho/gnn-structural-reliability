"""Tests for the degree-window conformal method, the selection audit, the post-stratified coverage estimate and the
crawl sampler (THEORY Parts K, L)."""
import math

import torch

from gnnrel.audit import poststrat_coverage, selection_audit
from gnnrel.conformal import conformal_quantile, window_quantiles, window_size
from gnnrel.data.csbm import make_csbm
from gnnrel.data.splits import build_csr, crawl_calibration, resample_calib_test


def test_window_quantile_matches_bruteforce_nearest_k():
    g = torch.Generator().manual_seed(0)
    n = 300
    deg = torch.randperm(2000, generator=g)[:n] + 1          # distinct degrees: no ties
    s = torch.rand(n, generator=g)
    test_deg = torch.tensor([1, 17, 400, 1000, 1999])
    k = 40
    q = window_quantiles(s, deg, test_deg, 0.1, k=k, gen=g)
    for i, d in enumerate(test_deg.tolist()):
        dist = (torch.log1p(deg.double()) - math.log1p(d)).abs()
        nearest = torch.argsort(dist)[:k]
        # the block window is a contiguous block containing the nearest-k set up to boundary effects: compare the
        # quantile of the brute-force nearest-k set with the block quantile, they coincide when the block is the
        # nearest-k set (interior positions) and differ by at most the neighbouring order statistics at the ends
        qb = conformal_quantile(s[nearest], 0.1)
        if 0 < int(torch.searchsorted(torch.sort(torch.log1p(deg.double())).values, torch.tensor(math.log1p(d)))) < n - k:
            assert abs(q[i].item() - qb) < 0.25


def test_window_size_rule():
    assert window_size(10) == 10 and window_size(200) == 30 and window_size(1000) == 100 and window_size(10**6) == 300


def _toy(g, N=20000):
    deg = (torch.rand(N, generator=g) ** -1.5).long().clamp(max=2000)          # heavy tail, many 1s
    s = torch.rand(N, generator=g) * (1.0 + 0.5 * torch.log1p(deg.double()).float() / 5)   # higher degree = larger score
    return deg, s


def _run(beta, frac, g, reps=30):
    deg, s = _toy(g)
    low, pool = deg <= 3, torch.arange(deg.numel())
    out = {k: [] for k in ("std_low", "win_low", "std_all", "win_all")}
    for _ in range(reps):
        cal, te = resample_calib_test(pool, frac, g, deg, beta=beta)
        q = conformal_quantile(s[cal], 0.1)
        qw = window_quantiles(s[cal], deg[cal], deg[te], 0.1, gen=g)
        out["std_low"].append((s[te] <= q)[low[te]].float().mean().item())
        out["win_low"].append((s[te] <= qw)[low[te]].float().mean().item())
        out["std_all"].append((s[te] <= q).float().mean().item())
        out["win_all"].append((s[te] <= qw).float().mean().item())
    return {k: sum(v) / len(v) for k, v in out.items()}


def test_degwindow_valid_under_exchangeable_calibration():
    m = _run(0.0, 0.1, torch.Generator().manual_seed(1))
    assert abs(m["win_all"] - 0.9) < 0.01, m
    assert abs(m["win_low"] - 0.9) < 0.02, m


def test_degwindow_corrects_low_degree_coverage_under_hub_biased_calibration():
    """Low degree is *easier* here, so hub-biased calibration makes the standard threshold too large for it
    (over-coverage); the window threshold is closer to the target at low degree. It is a smoothed estimate, so it
    keeps some bias where calibration nodes are rare: the test asserts improvement, not exactness."""
    m = _run(1.0, 0.2, torch.Generator().manual_seed(1))
    assert abs(m["win_low"] - 0.9) < abs(m["std_low"] - 0.9) - 0.02, m
    assert abs(m["win_all"] - 0.9) < 0.02, m


def test_audit_false_alarm_rate_and_power():
    g = torch.Generator().manual_seed(2)
    N = 6000
    deg = (torch.rand(N, generator=g) ** -1.5).long().clamp(max=3000)
    pool = torch.arange(N)
    rej0 = sum(selection_audit(deg, *resample_calib_test(pool, 0.2, g, deg, 0.0))["p"] < 0.05 for _ in range(400)) / 400
    rej1 = sum(selection_audit(deg, *resample_calib_test(pool, 0.2, g, deg, 1.0))["p"] < 0.05 for _ in range(100)) / 100
    assert 0.02 <= rej0 <= 0.08, rej0
    assert rej1 > 0.95, rej1


def test_audit_matches_exact_permutation_variance():
    g = torch.Generator().manual_seed(3)
    deg = (torch.rand(500, generator=g) ** -1.5).long().clamp(max=500)
    cal = torch.arange(100)
    te = torch.arange(100, 500)
    ld = torch.log1p(deg.double())
    stats = []
    for _ in range(4000):
        perm = torch.randperm(500, generator=g)
        stats.append((ld[perm[:100]].mean() - ld[perm[100:]].mean()).item())
    sd_perm = torch.tensor(stats).std().item()
    a = selection_audit(deg, cal, te)
    sd_formula = abs(a["diff"] / a["z"])
    assert abs(sd_perm - sd_formula) / sd_perm < 0.05


def test_poststrat_recovers_test_coverage_when_scores_depend_on_group_only():
    g = torch.Generator().manual_seed(4)
    n = 40000
    group = torch.randint(0, 4, (n,), generator=g)
    score = torch.rand(n, generator=g) * (1 + group.float())
    cal = (torch.rand(n, generator=g) < torch.tensor([0.02, 0.05, 0.1, 0.2])[group])
    cal_idx, te_idx = cal.nonzero().flatten(), (~cal).nonzero().flatten()
    q = conformal_quantile(score[cal_idx], 0.1)
    pred = poststrat_coverage(score[cal_idx] <= q, group[cal_idx], group[te_idx], 4)
    obs = (score[te_idx] <= q).float().mean().item()
    naive = (score[cal_idx] <= q).float().mean().item()
    assert abs(pred - obs) < 0.01 and abs(naive - obs) > 0.03


def test_crawl_returns_distinct_pool_nodes_and_is_hub_biased():
    d = make_csbm(n=3000, num_classes=5, avg_degree=10.0, degree_tail=2.5, feature_dim=8, feature_snr=1.5,
                  homophily=0.7, seed=0)
    csr = build_csr(d.edge_index, d.num_nodes)
    pool = torch.arange(300, 3000)
    cal, te = crawl_calibration(csr, pool, 700, seed=0)
    assert cal.numel() == 700 and len(set(cal.tolist())) == 700
    assert bool((cal >= 300).all()) and len(set(cal.tolist()) & set(te.tolist())) == 0
    assert cal.numel() + te.numel() == pool.numel()
    assert selection_audit(d.deg, cal, te)["diff"] > 0          # walks over-sample hubs


# ----------------------------------------------------------------------------------------------- RLCP (THEORY Part N)
from gnnrel.conformal import rlcp_bandwidth, rlcp_thresholds, predict_sets  # noqa: E402


def test_rlcp_weights_match_manual_computation():
    """Tiny case, exact evaluation: weights exp(-(x~ - x_i)^2 / 2h^2), test weight at +inf, weighted quantile."""
    cal_s = torch.tensor([0.1, 0.4, 0.5, 0.8, 0.9])
    cal_deg = torch.tensor([1, 2, 3, 4, 5])
    test_deg = torch.tensor([3])
    h, alpha = 0.5, 0.2
    g = torch.Generator().manual_seed(7)
    q = rlcp_thresholds(cal_s, cal_deg, test_deg, alpha, h=h, gen=g, grid=None)
    g = torch.Generator().manual_seed(7)
    xt = torch.log1p(test_deg.double())
    xc = xt + h * torch.randn(1, generator=g, dtype=torch.double)
    w = torch.exp(-((xc - torch.log1p(cal_deg.double())) ** 2) / (2 * h * h))
    wt = torch.exp(-((xc - xt) ** 2) / (2 * h * h))
    order = torch.argsort(cal_s)
    cs = w[order].cumsum(0)
    target = (1 - alpha) * (w.sum() + wt)
    expect = float("inf") if cs[-1] < target else cal_s[order][int((cs >= target).nonzero()[0])].item()
    assert q.item() == expect


def test_rlcp_grid_agrees_with_exact():
    g = torch.Generator().manual_seed(3)
    deg = (torch.rand(4000, generator=g) ** -1.5).long().clamp(max=2000)
    s = torch.rand(4000, generator=g)
    cal, te = torch.arange(1500), torch.arange(1500, 4000)
    h = rlcp_bandwidth(torch.log1p(deg[cal].double()), torch.log1p(deg[te].double()), 150.0, torch.Generator().manual_seed(1))
    qa = rlcp_thresholds(s[cal], deg[cal], deg[te], 0.1, h=h, gen=torch.Generator().manual_seed(5), grid=None)
    qb = rlcp_thresholds(s[cal], deg[cal], deg[te], 0.1, h=h, gen=torch.Generator().manual_seed(5), grid=1024)
    assert (qa == qb).float().mean() > 0.93
    both = ~torch.isinf(qa) & ~torch.isinf(qb)
    assert abs(qa[both].mean().item() - qb[both].mean().item()) < 0.003
    assert torch.isinf(qa).float().mean() < 0.01


def test_rlcp_bandwidth_gives_enough_effective_sample_size():
    g = torch.Generator().manual_seed(4)
    deg = (torch.rand(5000, generator=g) ** -1.5).long().clamp(max=2000)
    cx, tx = torch.log1p(deg[:2000].double()), torch.log1p(deg[2000:].double())
    h = rlcp_bandwidth(cx, tx, 100.0, torch.Generator().manual_seed(1))
    assert 0.01 < h < 5
    h_small = rlcp_bandwidth(cx, tx, 20.0, torch.Generator().manual_seed(1))
    assert h_small < h


def _rlcp_run(beta, frac, g, reps=25):
    deg, s = _toy(g, 12000)
    low, pool = deg <= 3, torch.arange(deg.numel())
    out = {k: [] for k in ("std_low", "rl_low", "std_all", "rl_all")}
    for _ in range(reps):
        cal, te = resample_calib_test(pool, frac, g, deg, beta=beta)
        q = conformal_quantile(s[cal], 0.1)
        qr = rlcp_thresholds(s[cal], deg[cal], deg[te], 0.1, gen=g)
        out["std_low"].append((s[te] <= q)[low[te]].float().mean().item())
        out["rl_low"].append((s[te] <= qr)[low[te]].float().mean().item())
        out["std_all"].append((s[te] <= q).float().mean().item())
        out["rl_all"].append((s[te] <= qr).float().mean().item())
    return {k: sum(v) / len(v) for k, v in out.items()}


def test_rlcp_valid_and_conservative_under_exchangeable_calibration():
    m = _rlcp_run(0.0, 0.15, torch.Generator().manual_seed(11))
    assert m["rl_all"] >= 0.895, m           # marginal guarantee (expectation), tolerance for 25 draws
    assert m["rl_all"] <= 0.95, m


def test_rlcp_improves_low_degree_coverage_under_hub_biased_calibration():
    m = _rlcp_run(1.0, 0.2, torch.Generator().manual_seed(12))
    assert abs(m["rl_low"] - 0.9) < abs(m["std_low"] - 0.9), m


def test_predict_sets_rlcp_shape_and_requires_deg():
    S = torch.rand(100, 4)
    y = torch.randint(0, 4, (100,))
    cal, te = torch.arange(60), torch.arange(60, 100)
    deg = torch.randint(1, 30, (100,))
    out = predict_sets(S, y, cal, te, 0.1, "rlcp", deg=deg, gen=torch.Generator().manual_seed(0))
    assert out.shape == (40, 4) and out.dtype == torch.bool
    try:
        predict_sets(S, y, cal, te, 0.1, "rlcp")
    except ValueError:
        return
    raise AssertionError("rlcp without deg must raise")
