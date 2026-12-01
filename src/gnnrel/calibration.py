"""Calibration metrics and post-hoc temperature scaling."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def ece(probs: torch.Tensor, y: torch.Tensor, n_bins: int = 15) -> float:
    """Top-label expected calibration error with equal-width confidence bins."""
    if y.numel() == 0:
        return float("nan")
    conf, pred = probs.max(1)
    correct = (pred == y).float()
    edges = torch.linspace(0, 1, n_bins + 1)
    # bin index in 0..n_bins-1; conf == 1.0 goes to the last bin
    b = torch.clamp(torch.bucketize(conf, edges[1:-1], right=True), max=n_bins - 1)
    tot = 0.0
    for k in range(n_bins):
        m = b == k
        if m.any():
            tot += m.float().mean().item() * abs(conf[m].mean().item() - correct[m].mean().item())
    return tot


def fit_temperature(logits: torch.Tensor, y: torch.Tensor, max_iter: int = 200) -> float:
    """Single temperature T > 0 minimising NLL on held-out nodes (Guo et al., 2017).
    Optimised in log-space so T stays positive."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")
    logits, y = logits.detach(), y.detach()

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp())


def reliability_curve(probs: torch.Tensor, y: torch.Tensor, n_bins: int = 10):
    conf, pred = probs.max(1)
    correct = (pred == y).float()
    edges = torch.linspace(0, 1, n_bins + 1)
    b = torch.clamp(torch.bucketize(conf, edges[1:-1], right=True), max=n_bins - 1)
    out = []
    for k in range(n_bins):
        m = b == k
        if m.any():
            out.append((conf[m].mean().item(), correct[m].mean().item(), int(m.sum())))
    return out
