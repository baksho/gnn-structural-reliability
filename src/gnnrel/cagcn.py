"""CaGCN: a graph-aware, node-wise temperature for post-hoc calibration.

Wang, Liu, Shi, Yang. "Be Confident! Towards Trustworthy Graph Neural Networks via
Confidence Calibration", NeurIPS 2021 (arXiv:2109.14285). Checked against the full text:

* input  : the frozen base model's pre-softmax logits and the graph (their Eq. 5);
* model  : a 2-layer GCN, 16 hidden units, softplus output -> one positive temperature t_i per node;
* output : z_i = softmax(v_i / t_i);
* loss   : L = L_nll + lambda * L_cal on the validation nodes, lambda = 0.5 (Eq. 8 to 10), with
           L_cal = (1/n) * ( sum_correct (1 - z_max + z_second) + sum_wrong (z_max - z_second) );
* weight decay 5e-3 (Cora, Citeseer, Pubmed).

Because every t_i > 0, dividing by it never changes the argmax, so accuracy is untouched (their Propositions 1 and 2).

What the paper does not state, and what we chose (see docs/THEORY.md, section 5): the learning rate, number of epochs and
dropout for this model. We use Kipf and Welling's values (Adam, lr 0.01, 200 epochs, dropout 0.5 on the hidden layer) and
no early stopping, since only validation nodes carry labels here. L_nll is averaged over validation nodes and the
undefined normaliser n of L_cal is taken to be the number of validation nodes. "Correct" and "wrong" refer to the base
model's prediction, which the temperature cannot change.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .models import GCNConv, dropout


class CaGCN(nn.Module):
    def __init__(self, num_classes: int, hidden: int = 16, p_drop: float = 0.5):
        super().__init__()
        self.conv1 = GCNConv(num_classes, hidden)
        self.conv2 = GCNConv(hidden, 1)
        self.p_drop = p_drop

    def temperature(self, logits: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.conv1(logits, edge_index))
        h = dropout(h, self.p_drop, self.training)
        return F.softplus(self.conv2(h, edge_index)).squeeze(-1)   # (n,), strictly positive

    def forward(self, logits: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Calibrated logits v_i / t_i."""
        return logits / self.temperature(logits, edge_index).unsqueeze(-1)


def calibration_regulariser(probs: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Eq. 9: push down the margin (max minus second-largest probability) of wrong predictions and push it up for right ones."""
    top2 = probs.topk(2, dim=1).values
    margin = top2[:, 0] - top2[:, 1]                       # z_max - z_second >= 0
    correct = (probs.argmax(1) == y).float()
    return (correct * (1.0 - margin) + (1.0 - correct) * margin).mean()


def fit_cagcn(logits: torch.Tensor, edge_index: torch.Tensor, y: torch.Tensor, val: torch.Tensor,
              lam: float = 0.5, hidden: int = 16, weight_decay: float = 5e-3, lr: float = 0.01,
              epochs: int = 200, p_drop: float = 0.5, seed: int = 0) -> tuple[CaGCN, torch.Tensor]:
    """Train CaGCN on the validation nodes only. Returns (model, calibrated logits for all nodes)."""
    gen_state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    logits = logits.detach().float()
    model = CaGCN(logits.size(1), hidden, p_drop)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        z = model(logits, edge_index)[val]
        loss = F.cross_entropy(z, y[val]) + lam * calibration_regulariser(z.softmax(1), y[val])
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        out = model(logits, edge_index)
    torch.random.set_rng_state(gen_state)
    return model, out


def fit_degree_temperature(logits: torch.Tensor, y: torch.Tensor, val: torch.Tensor,
                           groups: torch.Tensor, min_count: int = 20) -> torch.Tensor:
    """Control baseline: one temperature per degree group (fitted on that group's validation nodes), falling back to the
    global temperature for groups with fewer than ``min_count`` validation nodes. Returns calibrated logits."""
    from .calibration import fit_temperature
    T_all = fit_temperature(logits[val], y[val])
    out = logits / T_all
    for g in torch.unique(groups).tolist():
        m = val[groups[val] == g]
        if m.numel() >= min_count:
            out[groups == g] = logits[groups == g] / fit_temperature(logits[m], y[m])
    return out
