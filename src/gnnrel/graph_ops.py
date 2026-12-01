"""Sparse graph primitives written directly in PyTorch (no PyG dependency).

All graphs are represented by an ``edge_index`` LongTensor of shape [2, E]
holding *directed* edges (src -> dst). Undirected graphs store both directions.
Messages flow from ``edge_index[0]`` (source) to ``edge_index[1]`` (target),
matching the PyG convention so that layers can be checked against PyG.
"""
from __future__ import annotations

import torch
from torch import Tensor


def to_undirected(edge_index: Tensor, num_nodes: int) -> Tensor:
    """Symmetrise, drop self-loops and duplicate edges."""
    row, col = edge_index
    row, col = torch.cat([row, col]), torch.cat([col, row])
    keep = row != col
    row, col = row[keep], col[keep]
    key = torch.unique(row * num_nodes + col)
    return torch.stack([key // num_nodes, key % num_nodes])


def add_self_loops(edge_index: Tensor, num_nodes: int) -> Tensor:
    loops = torch.arange(num_nodes, device=edge_index.device)
    return torch.cat([edge_index, torch.stack([loops, loops])], dim=1)


def remove_self_loops(edge_index: Tensor) -> Tensor:
    return edge_index[:, edge_index[0] != edge_index[1]]


def degree(index: Tensor, num_nodes: int, weight: Tensor | None = None) -> Tensor:
    w = torch.ones(index.numel(), device=index.device) if weight is None else weight
    return torch.zeros(num_nodes, device=index.device).index_add_(0, index, w)


def propagate(edge_index: Tensor, x: Tensor, weight: Tensor | None = None,
              num_nodes: int | None = None) -> Tensor:
    """out[i] = sum_{(j -> i) in E} w_ji * x[j]  (sparse matrix product A^T x)."""
    n = x.size(0) if num_nodes is None else num_nodes
    src, dst = edge_index
    if weight is None:
        msg = x[src]
    else:  # weight is [E] or [E, ...]; broadcast over the trailing feature dims of x
        msg = x[src] * weight.reshape(tuple(weight.shape) + (1,) * (x.dim() - weight.dim()))
    out = torch.zeros((n,) + tuple(x.shape[1:]), dtype=x.dtype, device=x.device)
    return out.index_add_(0, dst, msg)


def gcn_norm(edge_index: Tensor, num_nodes: int) -> tuple[Tensor, Tensor]:
    """Edges + weights of D^{-1/2}(A+I)D^{-1/2} (Kipf & Welling, 2017)."""
    ei = add_self_loops(remove_self_loops(edge_index), num_nodes)
    deg = degree(ei[1], num_nodes)
    dis = deg.pow(-0.5)
    dis[torch.isinf(dis)] = 0.0
    return ei, dis[ei[0]] * dis[ei[1]]


def mean_norm(edge_index: Tensor, num_nodes: int) -> Tensor:
    """Weights of the random-walk operator D^{-1}A (mean over in-neighbours)."""
    deg = degree(edge_index[1], num_nodes)
    return 1.0 / deg.clamp(min=1)[edge_index[1]]


def segment_softmax(scores: Tensor, index: Tensor, num_nodes: int) -> Tensor:
    """Softmax of ``scores`` [E, H] over edges sharing the same target ``index``."""
    h = scores.size(1)
    idx = index.view(-1, 1).expand(-1, h)
    smax = torch.full((num_nodes, h), float("-inf"), device=scores.device, dtype=scores.dtype)
    smax = smax.scatter_reduce(0, idx, scores, reduce="amax", include_self=True)
    ex = (scores - smax[index]).exp()
    denom = torch.zeros((num_nodes, h), device=scores.device, dtype=scores.dtype).index_add_(0, index, ex)
    return ex / denom[index].clamp(min=1e-16)


# --------------------------------------------------------------------- homophily
def edge_homophily(edge_index: Tensor, y: Tensor) -> float:
    """Fraction of edges joining same-label nodes."""
    return (y[edge_index[0]] == y[edge_index[1]]).float().mean().item()


def node_homophily(edge_index: Tensor, y: Tensor, num_nodes: int) -> Tensor:
    """Per-node fraction of same-label neighbours (NaN for isolated nodes)."""
    same = (y[edge_index[0]] == y[edge_index[1]]).float()
    num = torch.zeros(num_nodes).index_add_(0, edge_index[1], same)
    deg = degree(edge_index[1], num_nodes)
    out = num / deg
    out[deg == 0] = float("nan")
    return out


def adjusted_homophily(edge_index: Tensor, y: Tensor, num_nodes: int) -> float:
    """Adjusted homophily (Platonov et al., 2023): edge homophily corrected for
    the value expected under degree-preserving random rewiring. 0 = chance level."""
    h = edge_homophily(edge_index, y)
    deg = degree(edge_index[1], num_nodes)
    C = int(y.max()) + 1
    dk = torch.zeros(C).index_add_(0, y, deg)
    p = dk / (2 * (edge_index.size(1) / 2))
    s = (p ** 2).sum().item()
    return (h - s) / (1 - s)
