import torch

from gnnrel.calibration import ece, fit_temperature


def test_ece_zero_for_perfectly_calibrated_sampling():
    g = torch.Generator().manual_seed(0)
    probs = torch.softmax(torch.randn(200000, 4, generator=g), 1)
    y = torch.multinomial(probs, 1, generator=g).squeeze(1)
    assert ece(probs, y) < 0.01


def test_temperature_recovers_known_distortion():
    g = torch.Generator().manual_seed(0)
    true_logits = torch.randn(20000, 5, generator=g) * 2
    y = torch.multinomial(true_logits.softmax(1), 1, generator=g).squeeze(1)
    overconfident = true_logits * 3.0                       # model is 3x too sharp
    T = fit_temperature(overconfident, y)
    assert abs(T - 3.0) < 0.15
    assert ece((overconfident / T).softmax(1), y) < ece(overconfident.softmax(1), y)
