"""Split-conformal prediction sets for node classification.

Methods
-------
standard  : split conformal (Vovk et al. 2005; Angelopoulos & Bates 2021).
            Guarantee: P(y_test in C(x_test)) >= 1 - alpha if calibration and
            test nodes are exchangeable. In the transductive GNN setting this holds
            for a uniformly random calib/test split of nodes the model was not
            trained on, because training is permutation-equivariant
            (Huang et al., NeurIPS 2023, "Conformalized GNNs").
mondrian  : group-conditional conformal (Vovk et al. 2003). One quantile per group
            (here: degree bin). Guarantee holds *within each group* provided
            calib/test are exchangeable within the group. Cost: groups with few
            calibration nodes get wide (possibly trivial) sets.
weighted  : weighted conformal under covariate shift (Tibshirani et al. 2019)
            with likelihood ratio w(deg) = p_test(bin) / p_calib(bin) estimated
            from degree histograms (degrees of test nodes are observed in the
            transductive setting). Marginal guarantee under the shift if w is
            correct and nodes are independent - the latter is only approximately
            true on a graph, which is why we check coverage empirically.
degwindow : degree-window conformal. For a test node the threshold is the conformal quantile of the k calibration
            nodes nearest to it in log(1 + degree) (a one-dimensional k-nearest-neighbour window, so it never runs
            out of calibration data: sparse degree regions borrow from the nearest degrees). This is the
            deterministic "baseLCP" form of localized conformal prediction (Guan 2023; Hore and Barber 2023, who
            add a randomised window centre to restore exact marginal validity) with degree as the only covariate.
            Under selection that depends on degree only, calibration and test nodes of (nearly) equal degree are
            exchangeable, so the window threshold targets coverage at each degree without bins. Not exactly valid in
            finite samples: the guarantee is approximate and checked empirically (THEORY Part L).
rlcp      : randomized localized conformal prediction (Hore and Barber 2023, Section 3), unsmoothed, with x = log(1 + degree)
            and a Gaussian kernel. Each test node draws its own centre x~ ~ N(x_test, h^2); calibration node i gets weight
            exp(-(x~ - x_i)^2 / 2h^2) and the test node itself exp(-(x~ - x_test)^2 / 2h^2) at +infinity; the threshold is
            the (1 - alpha) quantile of that weighted distribution. Marginally valid under exchangeability for any h
            (conservative without their smoothing step) and approximately locally valid. The bandwidth is set from degrees
            only so that the effective sample size of the weights equals the degwindow window size (THEORY Part N).
daps      : diffusion-adaptive scores (Zargarbashi et al., ICML 2023): scores are
            smoothed over the graph, S <- (1-l) S + l D^-1 A S, then standard split
            conformal is applied. Valid under exchangeability (the diffusion is a
            permutation-equivariant function of all nodes' scores).

Scores: APS (Romano et al. 2020), randomised by default, and THR/LAC = 1 - p_y
(Sadinle et al. 2019).
"""
from __future__ import annotations

import math

import torch

from .graph_ops import mean_norm, propagate


# ------------------------------------------------------------------- scores
def aps_score_matrix(probs: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
    """S[i, y] = sum of probabilities strictly larger than p_iy  +  u_i * p_iy.
    u = 1 gives the deterministic (conservative) APS score."""
    n, C = probs.shape
    if u is None:
        u = torch.ones(n)
    sorted_p, order = probs.sort(dim=1, descending=True)
    cum_before = sorted_p.cumsum(1) - sorted_p          # mass of strictly-higher-ranked classes
    S = torch.empty_like(probs)
    S.scatter_(1, order, cum_before)
    return S + u.view(-1, 1) * probs


def thr_score_matrix(probs: torch.Tensor) -> torch.Tensor:
    return 1.0 - probs


def score_matrix(probs: torch.Tensor, score: str = "aps", gen: torch.Generator | None = None) -> torch.Tensor:
    if score == "aps":
        return aps_score_matrix(probs, torch.rand(probs.size(0), generator=gen))
    if score == "aps_det":
        return aps_score_matrix(probs)
    if score == "thr":
        return thr_score_matrix(probs)
    raise ValueError(score)


def diffuse_scores(S: torch.Tensor, edge_index: torch.Tensor, lam: float = 0.5) -> torch.Tensor:
    """S <- (1 - lam) S + lam * (neighbour mean of S). Isolated nodes keep their own
    score: a zero 'neighbour mean' would shrink their scores towards 0 and force
    full prediction sets on them."""
    n = S.size(0)
    neigh = propagate(edge_index, S, mean_norm(edge_index, n), n)
    iso = torch.bincount(edge_index[1], minlength=n) == 0
    neigh[iso] = S[iso]
    return (1 - lam) * S + lam * neigh


# ---------------------------------------------------------------- quantiles
def conformal_quantile(cal_scores: torch.Tensor, alpha: float) -> float:
    """ceil((n+1)(1-alpha))-th smallest calibration score; +inf if n is too small."""
    n = cal_scores.numel()
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return float("inf")
    return cal_scores.sort().values[k - 1].item()


def weighted_quantiles(cal_scores: torch.Tensor, cal_w: torch.Tensor, test_w: torch.Tensor,
                       alpha: float) -> torch.Tensor:
    """Per-test-node quantile of sum_i p_i delta_{s_i} + p_test delta_{+inf},
    p_i = w_i / (W + w_test), p_test = w_test / (W + w_test)."""
    s, order = cal_scores.sort()
    cw = cal_w[order].cumsum(0)
    W = cw[-1]
    target = (1 - alpha) * (W + test_w)                 # need cumulative weight >= target
    idx = torch.searchsorted(cw, target)                # first index with cw >= target
    q = torch.full_like(test_w, float("inf"))
    ok = idx < s.numel()
    q[ok] = s[idx[ok]]
    return q


# ------------------------------------------------------------------- groups
def degree_bins(deg: torch.Tensor, n_bins: int = 5) -> torch.Tensor:
    """Assign every node to a degree-quantile bin computed over *all* nodes
    (label-free, so the grouping does not depend on the split). Bin k holds
    degrees in (q_{k-1}, q_k]; tied degrees stay in one bin, so heavily discrete
    degree distributions give fewer than ``n_bins`` bins. Labels are contiguous
    0..K-1 with 0 = lowest degrees."""
    qs = torch.quantile(deg.float(), torch.linspace(0, 1, n_bins + 1)[1:-1])
    raw = torch.bucketize(deg.float(), torch.unique(qs), right=False)
    return torch.unique(raw, return_inverse=True)[1]


def degree_strata(deg: torch.Tensor, calib: torch.Tensor, min_count: int = 20) -> torch.Tensor:
    """Fine covariate strata for likelihood-ratio estimation: exact degree values,
    merged in increasing order until each stratum holds >= ``min_count``
    calibration nodes (a trailing remainder joins the last stratum). Uses only
    degrees - never labels - so it is a legitimate input to weighted conformal.
    Returns a stratum id for every node."""
    degs = torch.unique(deg)
    cnt = torch.zeros(degs.numel(), dtype=torch.long)
    pos = torch.searchsorted(degs, deg[calib])
    cnt.index_add_(0, pos, torch.ones_like(pos))
    sid, acc, cur = torch.empty(degs.numel(), dtype=torch.long), 0, 0
    for i in range(degs.numel()):
        sid[i] = cur
        acc += int(cnt[i])
        if acc >= min_count:
            cur, acc = cur + 1, 0
    if acc > 0 and cur > 0:                 # remainder too small: merge into previous stratum
        sid[sid == cur] = cur - 1
    return sid[torch.searchsorted(degs, deg)]


def _likelihood_ratio(strata: torch.Tensor, calib: torch.Tensor, test: torch.Tensor):
    G = int(strata.max()) + 1
    p_cal = torch.bincount(strata[calib], minlength=G).float() / max(calib.numel(), 1)
    p_te = torch.bincount(strata[test], minlength=G).float() / max(test.numel(), 1)
    ratio = torch.where(p_cal > 0, p_te / p_cal.clamp(min=1e-12), torch.full_like(p_cal, float("inf")))
    return ratio[strata[calib]], ratio[strata[test]]


def _weighted_sets(cal_s, S_test, strata, calib, test, alpha):
    cal_w, test_w = _likelihood_ratio(strata, calib, test)
    q = weighted_quantiles(cal_s, cal_w, test_w, alpha)
    q[torch.isinf(test_w)] = float("inf")       # stratum never calibrated: abstain (full set)
    return S_test <= q.view(-1, 1)


def window_size(n_cal: int) -> int:
    """Default window: 10% of the calibration nodes, at least 30 and at most 300 (never more than n_cal)."""
    return min(n_cal, int(min(max(round(0.1 * n_cal), 30), 300)))


def window_quantiles(cal_s: torch.Tensor, cal_deg: torch.Tensor, test_deg: torch.Tensor, alpha: float,
                     k: int | None = None, gen: torch.Generator | None = None) -> torch.Tensor:
    """Threshold for every test node from the k calibration nodes nearest in log(1 + degree).

    Calibration nodes are sorted by log-degree (ties in a random order); the window of a test node is the block of
    k consecutive calibration nodes centred on its position (clamped at the ends), which is the nearest-k set in one
    dimension up to ties at the boundary. One quantile is computed per distinct test degree."""
    n = cal_s.numel()
    k = window_size(n) if k is None else min(int(k), n)
    key = torch.log1p(cal_deg.double())
    jit = torch.rand(n, generator=gen, dtype=torch.double) * 1e-9
    order = torch.argsort(key + jit)
    ks, ss = key[order], cal_s[order]
    ud, inv = torch.unique(test_deg, return_inverse=True)
    pos = torch.searchsorted(ks, torch.log1p(ud.double()))
    lo = (pos - k // 2).clamp(0, n - k)
    win = ss[lo.view(-1, 1) + torch.arange(k).view(1, -1)].sort(dim=1).values
    r = math.ceil((k + 1) * (1 - alpha))
    q_u = win[:, r - 1] if r <= k else torch.full((ud.numel(),), float("inf"), dtype=ss.dtype)
    return q_u[inv]



def _ess_low(h: float, cal_x: torch.Tensor, probe_x: torch.Tensor, z: torch.Tensor, q: float = 0.10) -> float:
    """q-quantile over probe nodes of the effective sample size (sum w)^2 / sum w^2 of their calibration weights."""
    xt = probe_x + h * z
    w = torch.exp(-((xt.view(-1, 1) - cal_x.view(1, -1)) ** 2) / (2 * h * h))
    ess = (w.sum(1) ** 2) / (w ** 2).sum(1).clamp(min=1e-300)
    return torch.quantile(ess, q).item()


def rlcp_bandwidth(cal_x: torch.Tensor, test_x: torch.Tensor, target: float, gen: torch.Generator | None = None,
                   n_probe: int = 200, q: float = 0.10) -> float:
    """Smallest bandwidth h (in log(1 + degree) units) at which at least a share 1 - q of ``n_probe`` random test nodes,
    each with its own random centre, has calibration-weight effective sample size (sum w)^2 / sum w^2 >= ``target``.
    Uses degrees only. A rule on the mean effective sample size collapses to h -> 0 when many nodes share one degree
    (a tied node already has hundreds of equal-degree neighbours), leaving the rare high degrees with no weight at all;
    a low quantile asks that nearly every node, rare degrees included, has enough calibration data.
    Bisection on log h (the quantile increases with h)."""
    n_probe = min(n_probe, test_x.numel())
    idx = torch.randperm(test_x.numel(), generator=gen)[:n_probe]
    probe = test_x[idx].double()
    z = torch.randn(n_probe, generator=gen, dtype=torch.double)
    cx = cal_x.double()
    lo, hi = math.log(1e-3), math.log(20.0)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if _ess_low(math.exp(mid), cx, probe, z, q) < target:
            lo = mid
        else:
            hi = mid
    return math.exp(0.5 * (lo + hi))


def rlcp_thresholds(cal_s: torch.Tensor, cal_deg: torch.Tensor, test_deg: torch.Tensor, alpha: float,
                    h: float | None = None, k: int | None = None, gen: torch.Generator | None = None,
                    grid: int | None = 1024) -> torch.Tensor:
    """Per-test-node RLCP threshold (see module docstring). ``grid=None`` evaluates the weights exactly for every test
    node (chunked); an integer snaps each random centre to that many equally spaced values for the *calibration*
    weights only (the test node's own weight stays exact), which makes the cost independent of the test-set size."""
    n = cal_s.numel()
    cx, tx = torch.log1p(cal_deg.double()), torch.log1p(test_deg.double())
    k = window_size(n) if k is None else k
    if h is None:
        h = rlcp_bandwidth(cx, tx, float(k), gen)
    xc = tx + h * torch.randn(tx.numel(), generator=gen, dtype=torch.double)       # random centres
    wt = torch.exp(-((xc - tx) ** 2) / (2 * h * h))                                 # test node's own weight
    s, order = cal_s.double().sort()
    xs = cx[order]
    out = torch.full((tx.numel(),), float("inf"), dtype=torch.double)
    if grid is None:
        step = max(1, int(2e7 // max(n, 1)))
        for a in range(0, tx.numel(), step):
            sl = slice(a, a + step)
            cs = torch.exp(-((xc[sl].view(-1, 1) - xs.view(1, -1)) ** 2) / (2 * h * h)).cumsum(1)
            target = (1 - alpha) * (cs[:, -1] + wt[sl])
            ok = cs[:, -1] >= target
            idx = (cs >= target.view(-1, 1)).int().argmax(1)
            out[sl] = torch.where(ok, s[idx], out[sl])
        return out.float()
    lo, hi = float(xc.min()) - 1e-9, float(xc.max()) + 1e-9
    grid = int(min(4096, max(grid, 4 * (hi - lo) / h)))        # spacing at most h / 4
    gx = torch.linspace(lo, hi, grid, dtype=torch.double)
    cg = torch.exp(-((gx.view(-1, 1) - xs.view(1, -1)) ** 2) / (2 * h * h)).cumsum(1)          # [grid, n]
    Wg = cg[:, -1]
    gi = ((xc - lo) / (hi - lo) * (grid - 1)).round().long().clamp(0, grid - 1)
    off = float(Wg.max()) + 1.0
    flat = (cg + off * torch.arange(grid, dtype=torch.double).view(-1, 1)).reshape(-1)
    target = (1 - alpha) * (Wg[gi] + wt)
    pos = torch.searchsorted(flat, target + off * gi.double())
    col = pos - gi * n
    ok = (target <= Wg[gi]) & (col < n)
    out[ok] = s[col[ok].clamp(max=n - 1)]
    return out.float()

# ------------------------------------------------------------------ methods
METHODS = ("standard", "daps", "mondrian", "weighted", "weighted_fine", "mondrian_weighted")


def predict_sets(S: torch.Tensor, y: torch.Tensor, calib: torch.Tensor, test: torch.Tensor,
                 alpha: float = 0.1, method: str = "standard",
                 groups: torch.Tensor | None = None, deg: torch.Tensor | None = None,
                 min_count: int = 20, k_window: int | None = None,
                 gen: torch.Generator | None = None) -> torch.Tensor:
    """Returns a boolean [len(test), C] prediction-set matrix.

    S:      [n, C] nonconformity score of every candidate label for every node.
    groups: [n] coarse group id per node (degree quintile) - 'mondrian', 'weighted',
            'mondrian_weighted'.
    deg:    [n] node degree - 'weighted_fine', 'mondrian_weighted'.

    weighted          : likelihood ratio estimated on the coarse groups.
    weighted_fine     : likelihood ratio on fine degree strata (``degree_strata``).
    mondrian_weighted : Mondrian over coarse groups, and *inside* each group weighted
                        conformal with fine-strata likelihood ratios - targets coverage
                        within each group when selection shifts degrees inside it.
    """
    cal_s = S[calib, y[calib]]
    if method in ("standard", "daps"):
        q = conformal_quantile(cal_s, alpha)
        return S[test] <= q
    if method == "degwindow":
        if deg is None:
            raise ValueError("degwindow needs deg")
        q = window_quantiles(cal_s, deg[calib], deg[test], alpha, k_window, gen)
        return S[test] <= q.view(-1, 1)
    if method == "rlcp":
        if deg is None:
            raise ValueError("rlcp needs deg")
        q = rlcp_thresholds(cal_s, deg[calib], deg[test], alpha, k=k_window, gen=gen)
        return S[test] <= q.view(-1, 1)
    if method == "weighted_fine":
        if deg is None:
            raise ValueError("weighted_fine needs deg")
        return _weighted_sets(cal_s, S[test], degree_strata(deg, calib, min_count), calib, test, alpha)
    if groups is None:
        raise ValueError(f"method {method} needs groups")
    if method == "mondrian":
        q = torch.empty(test.numel())
        for g in torch.unique(groups[test]):
            m_cal = groups[calib] == g
            q[groups[test] == g] = conformal_quantile(cal_s[m_cal], alpha)
        return S[test] <= q.view(-1, 1)
    if method == "weighted":
        return _weighted_sets(cal_s, S[test], groups, calib, test, alpha)
    if method == "mondrian_weighted":
        if deg is None:
            raise ValueError("mondrian_weighted needs deg")
        out = torch.ones(test.numel(), S.size(1), dtype=torch.bool)
        for g in torch.unique(groups[test]):
            mc, mt = groups[calib] == g, groups[test] == g
            cal_g, te_g = calib[mc], test[mt]
            if cal_g.numel() == 0:
                continue                         # no calibration data: full sets
            strata = degree_strata(deg, cal_g, min_count)
            out[mt] = _weighted_sets(cal_s[mc], S[te_g], strata, cal_g, te_g, alpha)
        return out
    raise ValueError(method)


def evaluate_sets(sets: torch.Tensor, y_test: torch.Tensor, groups_test: torch.Tensor | None = None) -> dict:
    covered = sets[torch.arange(y_test.numel()), y_test].float()
    size = sets.sum(1).float()
    out = {"coverage": covered.mean().item(), "size": size.mean().item(),
           "singleton_rate": (size == 1).float().mean().item(),
           "empty_rate": (size == 0).float().mean().item()}
    if groups_test is not None:
        per = {}
        for g in torch.unique(groups_test).tolist():
            m = groups_test == g
            per[g] = (covered[m].mean().item(), size[m].mean().item(), int(m.sum()))
        out["per_group"] = per
        out["worst_group_coverage"] = min(v[0] for v in per.values())
    return out
