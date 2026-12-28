"""Loaders for public benchmarks. PyG is used *only* for downloading/parsing.

Heterophilous graphs: Platonov et al. (ICLR 2023, "A critical look at the evaluation
of GNNs under heterophily") showed the standard chameleon/squirrel graphs contain
many duplicate nodes that leak across splits, and released filtered versions plus
new benchmarks (Roman-empire, Amazon-ratings, ...). Those files could not be
downloaded from our build environment (HTTP 403), so we deduplicate chameleon and
squirrel ourselves: nodes with identical feature vectors *and* label are merged
into the first one. This approximates, but is not, their filtered version. Actor
(film co-occurrence) has no such duplication problem and is used as distributed.
"""
from __future__ import annotations

import os

import torch

from ..graph_ops import to_undirected
from .csbm import GraphData

DATA_ROOT = os.environ.get("GNNREL_DATA", os.path.join(os.path.dirname(__file__), "../../../data"))
REAL_DATASETS = ("Cora", "CiteSeer", "PubMed", "chameleon", "squirrel", "actor")
ARXIV_DIR_ENV = "GNNREL_ARXIV_DIR"   # directory holding the unzipped ogbn-arxiv release (raw/, split/, mapping/)
HETEROPHILOUS = ("chameleon", "squirrel", "actor")


def _dedup(x: torch.Tensor, y: torch.Tensor, edge_index: torch.Tensor):
    key = torch.cat([x, y.view(-1, 1).float()], dim=1)
    _, inverse = torch.unique(key, dim=0, return_inverse=True)
    n = x.size(0)
    first = torch.full((int(inverse.max()) + 1,), n, dtype=torch.long)
    first = first.scatter_reduce(0, inverse, torch.arange(n), reduce="amin")
    keep = torch.zeros(n, dtype=torch.bool)
    keep[first] = True
    # remap edges of removed duplicates onto their representative
    rep = first[inverse]
    new_id = torch.full((n,), -1, dtype=torch.long)
    new_id[keep] = torch.arange(int(keep.sum()))
    ei = new_id[rep[edge_index]]
    return x[keep], y[keep], ei, int((~keep).sum())


def load_ogbn_arxiv(root: str | None = None):
    """ogbn-arxiv (Hu et al., NeurIPS 2020) from the unzipped OGB release, read with pandas, no `ogb` package.

    The official download host could not be reached from the build environment, so the release folder is supplied
    by the user and located through `root` or the environment variable GNNREL_ARXIV_DIR. Citations are symmetrised
    (the usual practice) and duplicate edges removed. Features are the 128-d skip-gram embeddings of the release.
    Returns (GraphData, year, official_time_split) where the split is a dict of index tensors."""
    import numpy as np
    import pandas as pd
    root = root or os.environ.get(ARXIV_DIR_ENV)
    if not root or not os.path.isdir(os.path.join(root, "raw")):
        raise FileNotFoundError(f"set {ARXIV_DIR_ENV} to the unzipped ogbn-arxiv folder (containing raw/ and split/)")
    rd = lambda *p: pd.read_csv(os.path.join(root, *p), header=None).to_numpy()
    x = torch.from_numpy(rd("raw", "node-feat.csv").astype(np.float32))
    y = torch.from_numpy(rd("raw", "node-label.csv").reshape(-1).astype(np.int64))
    year = torch.from_numpy(rd("raw", "node_year.csv").reshape(-1).astype(np.int64))
    ei = torch.from_numpy(rd("raw", "edge.csv").T.astype(np.int64))
    n = x.size(0)
    assert int(open(os.path.join(root, "raw", "num-node-list.csv")).read().split()[0]) == n
    ei = to_undirected(ei, n)
    split = {k: torch.from_numpy(rd("split", "time", f"{k}.csv").reshape(-1).astype(np.int64)) for k in ("train", "valid", "test")}
    return GraphData(x=x, y=y, edge_index=ei, num_classes=int(y.max()) + 1, name="ogbn-arxiv"), year, split


def load_real(name: str, root: str | None = None) -> GraphData:
    if name == "ogbn-arxiv":
        return load_ogbn_arxiv()[0]
    root = root or DATA_ROOT
    if name in ("Cora", "CiteSeer", "PubMed"):
        from torch_geometric.datasets import Planetoid
        d = Planetoid(root, name)[0]
        x, y, ei = d.x, d.y, d.edge_index
    elif name in ("chameleon", "squirrel"):
        from torch_geometric.datasets import WikipediaNetwork
        d = WikipediaNetwork(root, name, geom_gcn_preprocess=True)[0]
        x, y, ei = d.x, d.y, d.edge_index
        x, y, ei, removed = _dedup(x, y, ei)
        print(f"[{name}] removed {removed} duplicate nodes")
    elif name == "actor":
        from torch_geometric.datasets import Actor
        d = Actor(os.path.join(root, "actor"))[0]
        x, y, ei = d.x, d.y, d.edge_index
    else:
        raise ValueError(f"unknown dataset {name}; choose from {REAL_DATASETS}")
    n = x.size(0)
    ei = to_undirected(ei, n)
    x = x / x.sum(1, keepdim=True).clamp(min=1) if name not in ("chameleon", "squirrel") else x
    x = x.float()
    if (x != 0).float().mean() < 0.2:      # bag-of-words: store sparse (same maths, much faster)
        x = x.to_sparse()
    return GraphData(x=x, y=y.long(), edge_index=ei,
                     num_classes=int(y.max()) + 1, name=name)
