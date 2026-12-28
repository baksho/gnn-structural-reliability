import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
from inductive import induced  # noqa: E402

from gnnrel.data.csbm import GraphData  # noqa: E402


def test_induced_subgraph_relabels_and_drops_edges():
    ei = torch.tensor([[0, 1, 1, 2, 3, 3], [1, 0, 2, 1, 0, 2]])
    d = GraphData(x=torch.arange(8.).view(4, 2), y=torch.tensor([0, 1, 0, 1]), edge_index=ei, num_classes=2)
    keep = torch.tensor([0, 1, 2])
    sub, nid = induced(d, keep)
    assert sub.num_nodes == 3 and nid.tolist() == [0, 1, 2, -1]
    assert sorted(map(tuple, sub.edge_index.t().tolist())) == [(0, 1), (1, 0), (1, 2), (2, 1)]
    assert torch.equal(sub.x, d.x[keep]) and torch.equal(sub.y, d.y[keep])
