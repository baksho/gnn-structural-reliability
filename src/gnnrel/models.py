"""GNN layers implemented from first principles with index_add / scatter.

Each layer is numerically checked against its PyTorch Geometric counterpart in
``tests/test_layers_vs_pyg.py`` (same weights -> same outputs to 1e-5).

    GCNConv  : H' = D^-1/2 (A+I) D^-1/2 H W + b                     (Kipf & Welling 2017)
    SAGEConv : h_i' = W_l mean_{j in N(i)} h_j + b + W_r h_i         (Hamilton et al. 2017)
    GATConv  : h_i' = ||_k sum_{j in N(i) u {i}} a_ij^k W^k h_j + b   (Velickovic et al. 2018)
               a_ij^k = softmax_j LeakyReLU(<a_dst^k, W^k h_i> + <a_src^k, W^k h_j>)
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .graph_ops import add_self_loops, gcn_norm, mean_norm, propagate, remove_self_loops, segment_softmax


def linear(x: Tensor, lin: nn.Linear, bias: bool = True) -> Tensor:
    """x @ W^T (+ b) for dense *or* sparse-COO x. Bag-of-words features are ~1%
    dense, so the sparse path makes training on Cora/CiteSeer/PubMed much faster."""
    out = torch.sparse.mm(x, lin.weight.t()) if x.is_sparse else x @ lin.weight.t()
    return out + lin.bias if (bias and lin.bias is not None) else out


def dropout(x: Tensor, p: float, training: bool) -> Tensor:
    """Dropout that also works on sparse-COO input. Dense dropout leaves zeros at
    zero, so dropping only the stored values is exactly the same operation."""
    if not x.is_sparse:
        return F.dropout(x, p, training)
    if not training or p == 0:
        return x
    x = x.coalesce()
    return torch.sparse_coo_tensor(x.indices(), F.dropout(x.values(), p, True), x.shape)


class GCNConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))
        nn.init.xavier_uniform_(self.lin.weight)
        self._cache: tuple | None = None

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        n = x.size(0)
        if self._cache is None or self._cache[0] is not edge_index:
            ei, w = gcn_norm(edge_index, n)
            self._cache = (edge_index, ei, w)
        _, ei, w = self._cache
        return propagate(ei, linear(x, self.lin), w, n) + self.bias


class SAGEConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin_l = nn.Linear(in_dim, out_dim, bias=True)    # neighbour mean
        self.lin_r = nn.Linear(in_dim, out_dim, bias=False)   # root / ego
        self._cache: tuple | None = None

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        n = x.size(0)
        if self._cache is None or self._cache[0] is not edge_index:
            self._cache = (edge_index, mean_norm(edge_index, n))
        # W_l mean(x) = mean(x W_l^T) by linearity: transform first (works for sparse
        # x, cheaper when out_dim < in_dim), then add the bias once after aggregation.
        agg = propagate(edge_index, linear(x, self.lin_l, bias=False), self._cache[1], n)
        return agg + self.lin_l.bias + linear(x, self.lin_r)


class GATConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, heads: int = 1, concat: bool = True,
                 negative_slope: float = 0.2, attn_dropout: float = 0.0):
        super().__init__()
        self.h, self.c, self.concat = heads, out_dim, concat
        self.neg, self.attn_dropout = negative_slope, attn_dropout
        self.lin = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, heads, out_dim))
        self.att_dst = nn.Parameter(torch.empty(1, heads, out_dim))
        self.bias = nn.Parameter(torch.zeros(heads * out_dim if concat else out_dim))
        nn.init.xavier_uniform_(self.lin.weight)
        for a in (self.att_src, self.att_dst):
            bound = math.sqrt(6.0 / (a.size(-2) + a.size(-1)))
            nn.init.uniform_(a, -bound, bound)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        n = x.size(0)
        ei = add_self_loops(remove_self_loops(edge_index), n)
        src, dst = ei
        z = linear(x, self.lin).view(n, self.h, self.c)
        a_s = (z * self.att_src).sum(-1)                       # [n, H]
        a_d = (z * self.att_dst).sum(-1)
        e = F.leaky_relu(a_s[src] + a_d[dst], self.neg)        # [E, H]
        alpha = segment_softmax(e, dst, n)
        alpha = F.dropout(alpha, self.attn_dropout, self.training)
        out = propagate(ei, z, alpha.unsqueeze(-1), n)         # [n, H, C]
        out = out.reshape(n, -1) if self.concat else out.mean(1)
        return out + self.bias


class MLP(nn.Module):
    """Graph-agnostic baseline with the same depth/width as the GNNs."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, dropout: float = 0.5):
        super().__init__()
        self.l1, self.l2, self.p = nn.Linear(in_dim, hidden), nn.Linear(hidden, out_dim), dropout

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        x = dropout(x, self.p, self.training)
        x = F.dropout(F.relu(linear(x, self.l1)), self.p, self.training)
        return self.l2(x)


class GNN(nn.Module):
    """Two-layer GNN: dropout -> conv -> ReLU -> dropout -> conv."""

    def __init__(self, kind: str, in_dim: int, hidden: int, out_dim: int, dropout: float = 0.5,
                 heads: int = 8):
        super().__init__()
        self.p = dropout
        if kind == "gcn":
            self.c1, self.c2 = GCNConv(in_dim, hidden), GCNConv(hidden, out_dim)
        elif kind == "sage":
            self.c1, self.c2 = SAGEConv(in_dim, hidden), SAGEConv(hidden, out_dim)
        elif kind == "gat":
            assert hidden % heads == 0
            self.c1 = GATConv(in_dim, hidden // heads, heads=heads, attn_dropout=dropout)
            self.c2 = GATConv(hidden, out_dim, heads=1, attn_dropout=dropout)
        else:
            raise ValueError(kind)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        x = dropout(x, self.p, self.training)
        x = F.dropout(F.relu(self.c1(x, edge_index)), self.p, self.training)
        return self.c2(x, edge_index)


MODELS = ("mlp", "gcn", "sage", "gat")


def build_model(kind: str, in_dim: int, out_dim: int, hidden: int = 64, dropout: float = 0.5) -> nn.Module:
    if kind == "mlp":
        return MLP(in_dim, hidden, out_dim, dropout)
    return GNN(kind, in_dim, hidden, out_dim, dropout)
