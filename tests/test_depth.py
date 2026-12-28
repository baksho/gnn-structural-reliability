"""num_layers (used by the depth experiment E5) must do exactly what it says."""
import pytest
import torch

from gnnrel.data.csbm import make_csbm
from gnnrel.models import GNN, MLP, build_model


@pytest.fixture(scope="module")
def graph():
    g = make_csbm(n=200, homophily=0.5, avg_degree=6, feature_dim=12, seed=2)
    return g.x, g.edge_index, g.num_classes


def _dense_norm_adj(edge_index, n):
    a = torch.zeros(n, n)
    a[edge_index[1], edge_index[0]] = 1.0          # row = target
    a = a + torch.eye(n)
    d = a.sum(1)
    return d.pow(-0.5).view(-1, 1) * a * d.pow(-0.5).view(1, -1)


def test_one_layer_gcn_is_A_hat_X_W_plus_b(graph):
    x, ei, c = graph
    torch.manual_seed(0)
    model = build_model("gcn", x.size(1), c, num_layers=1).eval()
    assert len(model.convs) == 1
    with torch.no_grad():
        model.convs[0].bias.normal_()
        expected = _dense_norm_adj(ei, x.size(0)) @ x @ model.convs[0].lin.weight.t() + model.convs[0].bias
        torch.testing.assert_close(model(x, ei), expected, atol=1e-5, rtol=1e-5)


def test_two_layer_gcn_is_the_textbook_formula(graph):
    x, ei, c = graph
    torch.manual_seed(0)
    m = build_model("gcn", x.size(1), c, hidden=16).eval()          # default: 2 layers
    assert len(m.convs) == 2
    a = _dense_norm_adj(ei, x.size(0))
    with torch.no_grad():
        h = torch.relu(a @ x @ m.convs[0].lin.weight.t() + m.convs[0].bias)
        expected = a @ h @ m.convs[1].lin.weight.t() + m.convs[1].bias
        torch.testing.assert_close(m(x, ei), expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("kind", ["gcn", "sage"])
@pytest.mark.parametrize("layers", [1, 2, 3])
def test_depth_and_shapes(graph, kind, layers):
    x, ei, c = graph
    m = build_model(kind, x.size(1), c, hidden=16, num_layers=layers).eval()
    assert isinstance(m, GNN) and len(m.convs) == layers
    assert m(x, ei).shape == (x.size(0), c)


def test_receptive_field_equals_depth(graph):
    """Changing a node's feature must change another node's output only if it is
    within L hops. This pins down that L layers really are L propagation steps."""
    x, ei, c = graph
    n = x.size(0)
    adj = torch.zeros(n, n, dtype=torch.bool)
    adj[ei[1], ei[0]] = True
    reach = torch.eye(n, dtype=torch.bool)
    for layers in (1, 2, 3):
        reach = reach | ((reach.float() @ adj.float()) > 0)          # nodes within `layers` hops
        m = build_model("gcn", x.size(1), c, hidden=16, num_layers=layers).eval()
        src = 0
        x2 = x.clone()
        x2[src] += 1.0
        changed = (m(x2, ei) - m(x, ei)).abs().sum(1) > 1e-6
        assert torch.equal(changed, reach[:, src]), f"layers={layers}"


def test_unsupported_depths_raise(graph):
    x, _, c = graph
    with pytest.raises(ValueError):
        build_model("gat", x.size(1), c, num_layers=3)
    with pytest.raises(ValueError):
        build_model("mlp", x.size(1), c, num_layers=3)
    assert isinstance(build_model("mlp", x.size(1), c), MLP)
    with pytest.raises(ValueError):
        build_model("gcn", x.size(1), c, num_layers=0)
