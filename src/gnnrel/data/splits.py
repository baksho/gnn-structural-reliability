"""Node splits, including a label-selection-bias split.

``degree_biased_split`` models a common real-world mechanism: the nodes that get
labelled are not a uniform sample - well-connected nodes (popular papers, highly
studied genes/proteins) are more likely to be annotated. Labelled nodes are drawn
without replacement with probability proportional to (deg + 1) ** beta; beta = 0
recovers a uniform random split. The labelled pool is split uniformly into
train / val / calibration; *all* remaining nodes form the test set.

Because selection depends on the node only through its degree, the shift between
calibration and test nodes is a covariate shift in degree: P(y | x, graph) is
unchanged, only the mix of degrees differs.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Split:
    train: torch.Tensor
    val: torch.Tensor
    calib: torch.Tensor
    test: torch.Tensor


def degree_biased_split(deg: torch.Tensor, frac_train: float = 0.2, frac_val: float = 0.1,
                        frac_calib: float = 0.2, beta: float = 0.0, seed: int = 0) -> Split:
    n = deg.numel()
    gen = torch.Generator().manual_seed(seed)
    k = [int(round(f * n)) for f in (frac_train, frac_val, frac_calib)]
    w = (deg.float() + 1.0).pow(beta)
    labelled = torch.multinomial(w, sum(k), replacement=False, generator=gen)
    labelled = labelled[torch.randperm(labelled.numel(), generator=gen)]
    tr, va, ca = torch.split(labelled, k)
    mask = torch.ones(n, dtype=torch.bool)
    mask[labelled] = False
    te = torch.nonzero(mask).flatten()
    return Split(tr, va, ca, te)


def random_split(n: int, **kw) -> Split:
    return degree_biased_split(torch.zeros(n), beta=0.0, **kw)


def resample_calib_test(pool: torch.Tensor, frac_calib: float, gen: torch.Generator,
                        deg: torch.Tensor | None = None, beta: float = 0.0):
    """Re-split a node pool into calibration/test with the model held fixed.

    beta = 0: uniform re-split (exchangeable setting).
    beta > 0: calibration nodes are re-drawn from the pool with the *same*
    hub-biased selection rule, P ∝ (deg+1)^beta, and the rest are test nodes.
    Averaging over many such draws estimates the expected coverage of the
    selection mechanism instead of the coverage of a single random draw, which is
    very noisy for small calibration groups."""
    k = int(round(frac_calib * pool.numel()))
    if beta == 0.0 or deg is None:
        perm = pool[torch.randperm(pool.numel(), generator=gen)]
        return perm[:k], perm[k:]
    w = (deg[pool].float() + 1.0).pow(beta)
    pick = torch.multinomial(w, k, replacement=False, generator=gen)
    mask = torch.zeros(pool.numel(), dtype=torch.bool)
    mask[pick] = True
    return pool[mask], pool[~mask]


def build_csr(edge_index: torch.Tensor, n: int):
    """CSR adjacency (indptr, indices) as numpy arrays, for the crawl sampler."""
    import numpy as np
    src, dst = edge_index[0], edge_index[1]
    order = torch.argsort(src, stable=True)
    indices = dst[order].numpy()
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(torch.bincount(src, minlength=n).numpy(), out=indptr[1:])
    return indptr, indices


def crawl_calibration(csr, pool: torch.Tensor, n_cal: int, seed: int, restart: float = 0.1,
                      max_steps_factor: int = 200):
    """Labelling by crawling: a random walk that restarts at a uniformly random pool node with probability
    ``restart`` and otherwise moves to a uniformly random neighbour. The first ``n_cal`` distinct pool nodes it
    visits are the labelled (calibration) nodes; the remaining pool nodes are the test nodes. A walk visits a node
    with probability roughly proportional to its degree, and the visited nodes are clustered in the graph, so
    selection depends on graph position and not on degree alone (THEORY Part K)."""
    import numpy as np
    indptr, indices = csr
    n = indptr.shape[0] - 1
    rng = np.random.default_rng(seed)
    in_pool = np.zeros(n, dtype=bool)
    in_pool[pool.numpy()] = True
    pool_np = pool.numpy()
    seen = np.zeros(n, dtype=bool)
    chosen = []
    cur = int(pool_np[rng.integers(pool_np.size)])
    steps, cap = 0, max_steps_factor * n_cal
    while len(chosen) < n_cal and steps < cap:
        u = rng.random(4096)
        r = rng.integers(0, 2**31 - 1, 4096)
        rs = pool_np[rng.integers(pool_np.size, size=4096)]
        for j in range(4096):
            steps += 1
            lo, hi = indptr[cur], indptr[cur + 1]
            if u[j] < restart or hi == lo:
                cur = int(rs[j])
            else:
                cur = int(indices[lo + r[j] % (hi - lo)])
            if in_pool[cur] and not seen[cur]:
                seen[cur] = True
                chosen.append(cur)
                if len(chosen) >= n_cal:
                    break
    cal = torch.tensor(chosen, dtype=torch.long)
    mask = torch.zeros(n, dtype=torch.bool)
    mask[cal] = True
    test = pool[~mask[pool]]
    return cal, test
