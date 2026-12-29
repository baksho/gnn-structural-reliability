"""Label-free audit of how the calibration nodes were chosen, and a calibration-only estimate of test coverage.

Both use only node degrees and the index sets (calibration, test), plus - for the coverage estimate - the calibration
labels. Nothing here looks at test labels.

selection_audit : two-sample test of mean log(1 + degree), calibration versus test nodes. Under uniformly random
                  labelling (calibration drawn without replacement from the pool of calibration and test nodes) the
                  statistic has mean 0 and the exact permutation variance s^2 (1/n_c + 1/n_t); we use the normal
                  approximation to that permutation distribution, which is accurate for the sizes used here (n_c >= 100)
                  and costs O(n), where an explicit permutation test costs O(n * permutations).
poststrat_coverage : direct standardisation. F_g = share of calibration nodes of group g whose true-label score is at
                  most q; estimate = sum_g share_test(g) * F_g. This is the plug-in version of THEORY Proposition 1.
"""
from __future__ import annotations

import math

import torch


def selection_audit(deg: torch.Tensor, cal: torch.Tensor, test: torch.Tensor) -> dict:
    """Two-sample z-test on mean log(1+deg). Returns diff (calibration minus test), z and a two-sided p-value."""
    ld = torch.log1p(deg.double())
    a, b = ld[cal], ld[test]
    n1, n2 = a.numel(), b.numel()
    pooled = torch.cat([a, b])
    var = pooled.var(unbiased=True).item() * (1.0 / n1 + 1.0 / n2)
    diff = (a.mean() - b.mean()).item()
    z = diff / math.sqrt(var) if var > 0 else 0.0
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return {"diff": diff, "z": z, "p": p}


def total_variation(groups: torch.Tensor, cal: torch.Tensor, test: torch.Tensor, n_groups: int) -> float:
    pc = torch.bincount(groups[cal], minlength=n_groups).float() / max(cal.numel(), 1)
    pt = torch.bincount(groups[test], minlength=n_groups).float() / max(test.numel(), 1)
    return 0.5 * (pc - pt).abs().sum().item()


def poststrat_coverage(cal_covered: torch.Tensor, cal_groups: torch.Tensor, test_groups: torch.Tensor,
                       n_groups: int) -> float:
    """cal_covered: bool, true-label score <= q for each calibration node. Groups of the test nodes that no
    calibration node falls in are dropped and the remaining test shares renormalised."""
    n_c = torch.bincount(cal_groups, minlength=n_groups).double()
    hit = torch.bincount(cal_groups, weights=cal_covered.double(), minlength=n_groups)
    n_t = torch.bincount(test_groups, minlength=n_groups).double()
    ok = n_c > 0
    if not bool(ok.any()):
        return float("nan")
    F = hit[ok] / n_c[ok]
    w = n_t[ok] / n_t[ok].sum().clamp(min=1)
    return float((w * F).sum())
