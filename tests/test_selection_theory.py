"""Part G (docs/THEORY.md): sign and bound of the coverage gap, checked on synthetic scores with a known F_g."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
from gnnrel.conformal import conformal_quantile  # noqa: E402


def _population(rho, shift, n=200_000, seed=0):
    """Bins 0..4, scores of bin g ~ N(shift*(g-2)... ) so that F_g(q) is monotone in g (shift > 0: low bins easier... see below)."""
    g = torch.Generator().manual_seed(seed)
    bins = torch.randint(0, 5, (n,), generator=g)
    scores = torch.randn(n, generator=g) + shift * bins.float()   # shift > 0: higher bins have larger scores (harder)
    p = torch.tensor(rho)[bins]
    cal = torch.rand(n, generator=g) < p
    return bins, scores, cal


def _gap(bins, scores, cal, alpha=0.1):
    q = conformal_quantile(scores[cal], alpha)
    cov = (scores <= q)
    te = ~cal
    per = [cov[te & (bins == b)].float().mean().item() for b in range(5)]
    return cov[te].float().mean().item() - (1 - alpha), per, torch.bincount(bins[cal], minlength=5).float(), torch.bincount(bins[te], minlength=5).float()


def test_sign_low_degree_harder_undercovers():
    # shift < 0: bin 0 has the largest scores (hardest); selection favours high bins
    bins, scores, cal = _population([0.05, 0.1, 0.2, 0.3, 0.5], shift=-0.5)
    gap, per, _, _ = _gap(bins, scores, cal)
    assert gap < -0.005 and per[0] < per[-1] and per[0] < 0.9


def test_sign_low_degree_easier_overcovers():
    bins, scores, cal = _population([0.05, 0.1, 0.2, 0.3, 0.5], shift=0.5)
    gap, per, _, _ = _gap(bins, scores, cal)
    assert gap > 0.005 and per[0] > 0.9


def test_tv_range_bound_holds():
    for shift in (-0.8, -0.3, 0.3, 0.8):
        bins, scores, cal = _population([0.05, 0.1, 0.2, 0.3, 0.5], shift=shift, seed=1)
        gap, per, c, t = _gap(bins, scores, cal)
        tv = 0.5 * (c / c.sum() - t / t.sum()).abs().sum().item()
        assert abs(gap) <= tv * (max(per) - min(per)) + 0.01


def test_no_selection_no_gap():
    bins, scores, cal = _population([0.3] * 5, shift=-0.5)
    gap, _, _, _ = _gap(bins, scores, cal)
    assert abs(gap) < 0.005
