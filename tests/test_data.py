import torch

from gnnrel.data.csbm import make_csbm
from gnnrel.data.splits import degree_biased_split
from gnnrel.graph_ops import adjusted_homophily, edge_homophily


def test_csbm_is_simple_undirected():
    g = make_csbm(n=500, seed=0)
    ei = g.edge_index
    assert (ei[0] != ei[1]).all()
    fwd = set(map(tuple, ei.t().tolist()))
    assert all((v, u) in fwd for u, v in fwd)
    assert len(fwd) == ei.size(1)


def test_csbm_homophily_knob_is_respected():
    for h in (0.0, 0.3, 0.7, 1.0):
        g = make_csbm(n=2000, homophily=h, seed=0)
        assert abs(edge_homophily(g.edge_index, g.y) - h) < 0.03, h


def test_adjusted_homophily_is_zero_at_chance():
    # with 5 balanced classes, h = 0.2 is chance level
    g = make_csbm(n=3000, num_classes=5, homophily=0.2, seed=0)
    assert abs(adjusted_homophily(g.edge_index, g.y, g.num_nodes)) < 0.03


def test_degree_tail_creates_heterogeneity():
    flat = make_csbm(n=3000, degree_tail=None, seed=0).deg.float()
    heavy = make_csbm(n=3000, degree_tail=2.0, seed=0).deg.float()
    assert heavy.std() / heavy.mean() > 1.5 * flat.std() / flat.mean()


def test_splits_are_disjoint_and_cover():
    deg = make_csbm(n=1000, seed=0).deg
    for beta in (0.0, 2.0):
        s = degree_biased_split(deg, beta=beta, seed=3)
        allidx = torch.cat([s.train, s.val, s.calib, s.test])
        assert allidx.numel() == 1000 and torch.unique(allidx).numel() == 1000


def test_biased_split_oversamples_hubs():
    deg = make_csbm(n=3000, degree_tail=2.0, seed=0).deg.float()
    s = degree_biased_split(deg, beta=1.0, seed=0)
    assert deg[s.calib].mean() > 1.3 * deg[s.test].mean()


def test_biased_resample_keeps_pool_and_bias():
    from gnnrel.data.splits import resample_calib_test
    deg = make_csbm(n=3000, degree_tail=2.0, seed=0).deg
    pool = torch.arange(3000)
    g = torch.Generator().manual_seed(0)
    cal, te = resample_calib_test(pool, 0.3, g, deg, beta=1.0)
    assert torch.unique(torch.cat([cal, te])).numel() == 3000 and cal.numel() == 900
    assert deg[cal].float().mean() > 1.3 * deg[te].float().mean()
    cal0, _ = resample_calib_test(pool, 0.3, g, deg, beta=0.0)
    assert abs(deg[cal0].float().mean() - deg.float().mean()) < 0.1 * deg.float().mean()


def test_dedup_merges_identical_feature_label_pairs_and_remaps_edges():
    from gnnrel.data.real import _dedup
    x = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [1., 0.]])
    y = torch.tensor([0, 0, 1, 1])                      # node 3 has x == node 0 but another label
    ei = torch.tensor([[1, 2, 3], [2, 3, 0]])
    x2, y2, ei2, removed = _dedup(x, y, ei)
    assert removed == 1 and x2.size(0) == 3
    # node 1 is merged into node 0; the others keep their relative order (0, 2, 3 -> 0, 1, 2)
    assert ei2.tolist() == [[0, 1, 2], [1, 2, 0]]
    assert y2.tolist() == [0, 1, 1]
