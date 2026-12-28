"""One place that turns (graph, split, logits) into every reliability metric."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .calibration import ece, fit_temperature
from .conformal import METHODS, degree_bins, diffuse_scores, evaluate_sets, predict_sets, score_matrix
from .data.csbm import GraphData
from .data.splits import Split, resample_calib_test



def calibrate(logits: torch.Tensor, y: torch.Tensor, val: torch.Tensor) -> tuple[torch.Tensor, float]:
    T = fit_temperature(logits[val], y[val])
    return (logits / T).softmax(1), T


def point_metrics(data: GraphData, split: Split, logits: torch.Tensor, n_bins: int = 5) -> tuple[dict, list[dict]]:
    """Accuracy / NLL / ECE before and after temperature scaling, overall and per degree bin."""
    y, te = data.y, split.test
    probs_raw = logits.softmax(1)
    probs_ts, T = calibrate(logits, y, split.val)
    overall = {
        "acc": (probs_raw[te].argmax(1) == y[te]).float().mean().item(),
        "nll": F.cross_entropy(logits[te], y[te]).item(),
        "ece_raw": ece(probs_raw[te], y[te]),
        "ece_ts": ece(probs_ts[te], y[te]),
        "temperature": T,
        "mean_conf_raw": probs_raw[te].max(1).values.mean().item(),
    }
    bins = degree_bins(data.deg, n_bins)
    per_bin = []
    for b in torch.unique(bins).tolist():
        m = te[bins[te] == b]
        if m.numel() == 0:
            continue
        per_bin.append({
            "bin": b, "n": m.numel(), "mean_deg": data.deg[m].float().mean().item(),
            "acc": (probs_raw[m].argmax(1) == y[m]).float().mean().item(),
            "ece_raw": ece(probs_raw[m], y[m]), "ece_ts": ece(probs_ts[m], y[m]),
            "conf_raw": probs_raw[m].max(1).values.mean().item(),
        })
    return overall, per_bin


def conformal_suite(data: GraphData, split: Split, logits: torch.Tensor, alpha: float = 0.1,
                    n_bins: int = 5, score: str = "aps", daps_lambda: float = 0.5,
                    methods=METHODS, n_resamples: int = 0, seed: int = 0,
                    beta: float = 0.0, probs: torch.Tensor | None = None) -> list[dict]:
    """Run every conformal method. If ``n_resamples`` > 0, the calibration and test
    nodes are pooled and re-split that many times with the model held fixed:
    uniformly if beta = 0, or with the hub-biased rule P ∝ (deg+1)^beta otherwise.
    If ``n_resamples`` = 0, the given split is used as is.
    ``probs`` replaces the default temperature-scaled probabilities (used to test other calibrators)."""
    gen = torch.Generator().manual_seed(seed)
    if probs is None:
        probs, _ = calibrate(logits, data.y, split.val)
    groups = degree_bins(data.deg, n_bins)
    S = score_matrix(probs, score, gen)
    S_daps = diffuse_scores(S, data.edge_index, daps_lambda)
    if n_resamples > 0:
        pool = torch.cat([split.calib, split.test])
        frac = split.calib.numel() / pool.numel()
        draws = [resample_calib_test(pool, frac, gen, data.deg, beta) for _ in range(n_resamples)]
    else:
        draws = [(split.calib, split.test)]
    rows = []
    for r, (cal, te) in enumerate(draws):
        for method in methods:
            sets = predict_sets(S_daps if method == "daps" else S, data.y, cal, te, alpha,
                                "standard" if method == "daps" else method, groups, data.deg)
            res = evaluate_sets(sets, data.y[te], groups[te])
            row = {"method": method, "resample": r, "coverage": res["coverage"], "size": res["size"],
                   "singleton_rate": res["singleton_rate"], "worst_bin_coverage": res["worst_group_coverage"]}
            for g, (cov, size, cnt) in res["per_group"].items():
                row[f"cov_bin{g}"], row[f"size_bin{g}"], row[f"n_bin{g}"] = cov, size, cnt
            row["n_calib_low_bin"] = int((groups[cal] == 0).sum())
            rows.append(row)
    return rows
