import pytest
import torch

from gnnrel.calibration import ece
from gnnrel.cagcn import CaGCN, calibration_regulariser, fit_cagcn, fit_degree_temperature
from gnnrel.data.csbm import make_csbm
from gnnrel.data.splits import random_split
from gnnrel.conformal import degree_bins


@pytest.fixture(autouse=True)
def single_thread():
    """Scatter-adds are only bit-reproducible on one thread (the experiment runner also pins one)."""
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def _setup(seed=0):
    d = make_csbm(n=600, num_classes=3, avg_degree=8.0, homophily=0.7, feature_dim=8, feature_snr=1.0, seed=seed)
    s = random_split(d.num_nodes, seed=seed)
    g = torch.Generator().manual_seed(seed)
    logits = 3.0 * torch.randn(d.num_nodes, 3, generator=g)          # arbitrary, deliberately over-confident
    logits[torch.arange(d.num_nodes), d.y] += 1.0
    return d, s, logits


def test_regulariser_matches_equation_9_by_hand():
    probs = torch.tensor([[0.7, 0.2, 0.1],     # correct, margin 0.5 -> 1 - 0.5 = 0.5
                          [0.6, 0.3, 0.1],     # wrong,   margin 0.3 -> 0.3
                          [0.1, 0.8, 0.1]])    # correct, margin 0.7 -> 0.3
    y = torch.tensor([0, 1, 1])
    assert abs(calibration_regulariser(probs, y).item() - (0.5 + 0.3 + 0.3) / 3) < 1e-6


def test_positive_temperature_and_argmax_preserved():
    d, s, logits = _setup()
    model, out = fit_cagcn(logits, d.edge_index, d.y, s.val, epochs=30)
    assert (model.temperature(logits, d.edge_index) > 0).all()
    assert torch.equal(out.argmax(1), logits.argmax(1))


def test_deterministic_for_a_seed_and_restores_global_rng():
    d, s, logits = _setup()
    torch.manual_seed(123)
    before = torch.rand(1).item()
    torch.manual_seed(123)
    _, a = fit_cagcn(logits, d.edge_index, d.y, s.val, epochs=20, seed=5)
    after = torch.rand(1).item()
    _, b = fit_cagcn(logits, d.edge_index, d.y, s.val, epochs=20, seed=5)
    assert torch.equal(a, b)
    assert before == after            # fitting did not consume the caller's random stream


def test_reduces_validation_loss_on_overconfident_logits():
    d, s, logits = _setup()
    base = torch.nn.functional.cross_entropy(logits[s.val], d.y[s.val]).item()
    _, out = fit_cagcn(logits, d.edge_index, d.y, s.val, epochs=100)
    assert torch.nn.functional.cross_entropy(out[s.val], d.y[s.val]).item() < base


def test_only_validation_labels_are_used():
    d, s, logits = _setup()
    y2 = d.y.clone()
    mask = torch.ones(d.num_nodes, dtype=torch.bool)
    mask[s.val] = False
    y2[mask] = (y2[mask] + 1) % 3     # scramble every non-validation label
    _, a = fit_cagcn(logits, d.edge_index, d.y, s.val, epochs=20)
    _, b = fit_cagcn(logits, d.edge_index, y2, s.val, epochs=20)
    assert torch.equal(a, b)


def test_degree_temperature_preserves_argmax_and_uses_group_fit():
    d, s, logits = _setup()
    groups = degree_bins(d.deg, 5)
    out = fit_degree_temperature(logits, d.y, s.val, groups)
    assert torch.equal(out.argmax(1), logits.argmax(1))
    assert ece(out[s.test].softmax(1), d.y[s.test]) < ece(logits[s.test].softmax(1), d.y[s.test])
