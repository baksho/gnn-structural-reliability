"""Tests for the E18 diagnostics helpers (experiments/products_diag.py)."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
pd_ = pytest.importorskip("products_diag")


def test_ks_uniform_zero_for_uniform_grid_and_large_for_skew():
    n = 10_000
    grid = (torch.arange(n).double() + 0.5) / n
    assert pd_.ks_uniform(grid) < 1e-3
    assert pd_.ks_uniform(grid ** 3) > 0.3          # strongly non-uniform


def test_ece_zero_when_confidence_equals_accuracy_and_positive_otherwise():
    g = torch.Generator().manual_seed(0)
    conf = torch.rand(200_000, generator=g)
    correct = (torch.rand(200_000, generator=g) < conf).float()
    assert pd_.ece(conf, correct) < 0.01
    assert pd_.ece(conf, torch.zeros_like(correct)) > 0.3


def test_evaluate_scalar_perclass_perrow_and_keep_agree():
    g = torch.Generator().manual_seed(1)
    n, C = 5_000, pd_.C
    S = torch.rand(n, C, generator=g)
    y = torch.randint(0, C, (n,), generator=g)
    a = pd_.evaluate(S, y, 0.9, per_class=True)
    b = pd_.evaluate(S, y, torch.full((C,), 0.9))
    c = pd_.evaluate(S, y, torch.full((n,), 0.9))
    assert a["cov"] == pytest.approx(b["cov"]) == pytest.approx(c["cov"])
    assert a["size"] == pytest.approx(0.9 * C, rel=0.02)
    keep = torch.zeros(n, dtype=torch.bool)
    keep[:1000] = True
    k = pd_.evaluate(S, y, 0.9, keep=keep)
    manual = (S[:1000][torch.arange(1000), y[:1000]] <= 0.9).float().mean().item()
    assert k["cov"] == pytest.approx(manual)
    # per-class coverage averages (weighted by class counts) back to the marginal one
    cnt = torch.bincount(y, minlength=C).double()
    cc = torch.tensor([v if v is not None else 0.0 for v in a["cls_cov"]]).double()
    assert float((cc * cnt).sum() / cnt.sum()) == pytest.approx(a["cov"], abs=1e-6)


def test_domain_weights_recover_density_ratio_on_a_mean_shift():
    g = torch.Generator().manual_seed(2)
    X = torch.randn(40_000, 3, generator=g)
    X[:20_000, 0] += 1.0                                  # first half = "calibration" population
    cal, te = torch.arange(0, 4000), torch.arange(20_000, 40_000)
    wc, wt = pd_.domain_weights(lambda r: X[r], cal, te[:10_000], te, seed=3)
    assert wc.mean().item() == pytest.approx(1.0, abs=0.15)           # E_cal[p_te / p_cal] = 1
    # true density ratio p_te/p_cal on feature 0 is exp(-x + 0.5); the estimate should correlate with it
    true = torch.exp(-X[cal, 0] + 0.5)
    assert torch.corrcoef(torch.stack([wc, true]))[0, 1].item() > 0.8
