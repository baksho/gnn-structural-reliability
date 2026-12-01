"""Degree-corrected contextual stochastic block model (DC-CSBM).

A synthetic graph where the quantities we want to study are *knobs*:

* ``homophily`` h   - probability that an edge stays inside its class.
                      Cross-class edges land uniformly on the other C-1 classes.
* ``avg_degree``    - expected mean degree.
* ``degree_tail``   - Pareto shape a of node propensities theta_i. Smaller a =
                      heavier tail (more hubs, more degree-1 nodes). ``None``
                      gives a homogeneous (non-degree-corrected) SBM.
* ``feature_snr``   - norm of class means relative to unit isotropic noise.

Generation (vectorised):
    1. y_i ~ Uniform{0..C-1};  theta_i ~ Pareto(a) normalised to mean 1.
    2. Draw m = n * avg_degree / 2 source endpoints u ~ theta.
    3. For each, with prob h draw v ~ theta restricted to class y_u, otherwise
       draw a class c != y_u uniformly and v ~ theta restricted to class c.
    4. Symmetrise and drop self-loops / duplicates.
    5. x_i = mu_{y_i} + eps_i, eps_i ~ N(0, I_d), ||mu_c|| = feature_snr.

Duplicate removal makes realised edge homophily differ slightly from ``h``; the
realised value is always measured and reported rather than assumed.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..graph_ops import to_undirected


@dataclass
class GraphData:
    x: torch.Tensor
    y: torch.Tensor
    edge_index: torch.Tensor
    num_classes: int
    name: str = "graph"

    @property
    def num_nodes(self) -> int:
        return self.x.size(0)

    @property
    def deg(self) -> torch.Tensor:
        return torch.bincount(self.edge_index[1], minlength=self.num_nodes)


def _sample_in_class(theta: torch.Tensor, members: list[torch.Tensor], cls: torch.Tensor,
                     gen: torch.Generator) -> torch.Tensor:
    out = torch.empty_like(cls)
    for c, idx in enumerate(members):
        mask = cls == c
        k = int(mask.sum())
        if k:
            pick = torch.multinomial(theta[idx], k, replacement=True, generator=gen)
            out[mask] = idx[pick]
    return out


def make_csbm(n: int = 3000, num_classes: int = 5, homophily: float = 0.5,
              avg_degree: float = 10.0, degree_tail: float | None = 2.5,
              feature_dim: int = 32, feature_snr: float = 1.0, seed: int = 0) -> GraphData:
    if not 0.0 <= homophily <= 1.0:
        raise ValueError("homophily must be in [0, 1]")
    gen = torch.Generator().manual_seed(seed)
    C = num_classes
    y = torch.randint(0, C, (n,), generator=gen)

    if degree_tail is None:
        theta = torch.ones(n)
    else:  # Pareto(a, x_m=1) via inverse CDF, then normalise to mean 1
        u = torch.rand(n, generator=gen).clamp(min=1e-12)
        theta = u.pow(-1.0 / degree_tail)
        theta = theta / theta.mean()

    members = [torch.nonzero(y == c).flatten() for c in range(C)]
    m = int(round(n * avg_degree / 2))
    u_nodes = torch.multinomial(theta, m, replacement=True, generator=gen)
    same = torch.rand(m, generator=gen) < homophily
    shift = torch.randint(1, C, (m,), generator=gen)        # uniform over other classes
    target_cls = torch.where(same, y[u_nodes], (y[u_nodes] + shift) % C)
    v_nodes = _sample_in_class(theta, members, target_cls, gen)
    edge_index = to_undirected(torch.stack([u_nodes, v_nodes]), n)

    mu = torch.randn(C, feature_dim, generator=gen)
    mu = feature_snr * mu / mu.norm(dim=1, keepdim=True)
    x = mu[y] + torch.randn(n, feature_dim, generator=gen)
    return GraphData(x=x, y=y, edge_index=edge_index, num_classes=C,
                     name=f"csbm_h{homophily:.2f}")
