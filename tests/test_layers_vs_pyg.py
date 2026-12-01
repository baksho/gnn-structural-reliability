"""From-scratch layers must match PyTorch Geometric given identical weights."""
import pytest
import torch

from gnnrel.data.csbm import make_csbm
from gnnrel.graph_ops import segment_softmax
from gnnrel.models import GATConv, GCNConv, SAGEConv

pyg = pytest.importorskip("torch_geometric.nn")


@pytest.fixture(scope="module")
def graph():
    g = make_csbm(n=300, homophily=0.6, avg_degree=6, feature_dim=16, seed=1)
    return g.x, g.edge_index


def test_gcn_matches_pyg(graph):
    x, ei = graph
    ours, ref = GCNConv(16, 8), pyg.GCNConv(16, 8)
    with torch.no_grad():
        ref.lin.weight.copy_(ours.lin.weight)
        ours.bias.normal_()
        ref.bias.copy_(ours.bias)
    torch.testing.assert_close(ours(x, ei), ref(x, ei), atol=1e-5, rtol=1e-5)


def test_sage_matches_pyg(graph):
    x, ei = graph
    ours, ref = SAGEConv(16, 8), pyg.SAGEConv(16, 8, aggr="mean")
    with torch.no_grad():
        ref.lin_l.weight.copy_(ours.lin_l.weight)
        ref.lin_l.bias.copy_(ours.lin_l.bias)
        ref.lin_r.weight.copy_(ours.lin_r.weight)
    torch.testing.assert_close(ours(x, ei), ref(x, ei), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("heads,concat", [(1, True), (4, True), (3, False)])
def test_gat_matches_pyg(graph, heads, concat):
    x, ei = graph
    ours = GATConv(16, 8, heads=heads, concat=concat)
    ref = pyg.GATConv(16, 8, heads=heads, concat=concat)
    with torch.no_grad():
        ours.bias.normal_()
        ref.lin.weight.copy_(ours.lin.weight)
        ref.att_src.copy_(ours.att_src)
        ref.att_dst.copy_(ours.att_dst)
        ref.bias.copy_(ours.bias)
    ours.eval(); ref.eval()
    torch.testing.assert_close(ours(x, ei), ref(x, ei), atol=1e-5, rtol=1e-5)


def test_gradients_flow(graph):
    x, ei = graph
    for layer in (GCNConv(16, 4), SAGEConv(16, 4), GATConv(16, 4, heads=2)):
        layer(x, ei).sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())


def test_segment_softmax_sums_to_one():
    torch.manual_seed(0)
    index = torch.tensor([0, 0, 1, 2, 2, 2])
    a = segment_softmax(torch.randn(6, 2) * 50, index, 3)   # large logits: stability check
    sums = torch.zeros(3, 2).index_add_(0, index, a)
    torch.testing.assert_close(sums, torch.ones(3, 2))


def test_layers_match_pyg_with_isolated_nodes():
    g = make_csbm(n=200, avg_degree=2, feature_dim=16, seed=3)
    x = torch.cat([g.x, torch.randn(5, 16)])          # 5 extra isolated nodes
    ei = g.edge_index
    assert (torch.bincount(ei[1], minlength=205) == 0).sum() >= 5
    ours, ref = SAGEConv(16, 8), pyg.SAGEConv(16, 8)
    gcn, gref = GCNConv(16, 8), pyg.GCNConv(16, 8)
    with torch.no_grad():
        ref.lin_l.weight.copy_(ours.lin_l.weight); ref.lin_l.bias.copy_(ours.lin_l.bias)
        ref.lin_r.weight.copy_(ours.lin_r.weight)
        gref.lin.weight.copy_(gcn.lin.weight)
    torch.testing.assert_close(ours(x, ei), ref(x, ei), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(gcn(x, ei), gref(x, ei), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("kind", ["mlp", "gcn", "sage", "gat"])
def test_sparse_input_equals_dense(kind):
    from gnnrel.models import build_model
    g = make_csbm(n=300, feature_dim=16, seed=2)
    x = g.x * (torch.rand_like(g.x) < 0.1)             # mostly-zero features
    torch.manual_seed(0)
    model = build_model(kind, 16, 5).eval()
    out_d = model(x, g.edge_index)
    out_s = model(x.to_sparse(), g.edge_index)
    torch.testing.assert_close(out_d, out_s, atol=1e-5, rtol=1e-5)
    gd = torch.autograd.grad(out_d.sum(), list(model.parameters()))
    gs = torch.autograd.grad(model(x.to_sparse(), g.edge_index).sum(), list(model.parameters()))
    for a, b in zip(gd, gs):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
