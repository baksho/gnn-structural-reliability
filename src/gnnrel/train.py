"""Full-batch transductive training with early stopping on validation loss."""
from __future__ import annotations

import copy
import random

import numpy as np
import torch
import torch.nn.functional as F

from .data.csbm import GraphData
from .models import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_node_classifier(data: GraphData, train_idx: torch.Tensor, val_idx: torch.Tensor,
                          kind: str = "gcn", hidden: int = 64, dropout: float = 0.5,
                          lr: float = 0.01, weight_decay: float = 5e-4, max_epochs: int = 500,
                          patience: int = 50, seed: int = 0, num_layers: int = 2) -> tuple[torch.nn.Module, torch.Tensor, dict]:
    """Returns (model, logits for all nodes, info). The checkpoint with the lowest
    validation NLL is kept: selecting on loss rather than accuracy avoids picking an
    over-confident late checkpoint, which matters for the calibration analysis."""
    set_seed(seed)
    model = build_model(kind, data.x.size(1), data.num_classes, hidden, dropout, num_layers)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    x, ei, y = data.x, data.edge_index, data.y
    best, best_state, best_epoch, bad = float("inf"), None, 0, 0
    for epoch in range(max_epochs):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(x, ei)[train_idx], y[train_idx])
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            vloss = F.cross_entropy(model(x, ei)[val_idx], y[val_idx]).item()
        if vloss < best - 1e-4:
            best, best_state, best_epoch, bad = vloss, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(x, ei)
    return model, logits, {"best_epoch": best_epoch, "val_nll": best}
