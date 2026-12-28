"""Task 2 evidence: are the labelled nodes of standard benchmarks biased toward high-degree nodes?

For each Planetoid graph the public split (Yang et al. 2016) marks 20 labelled nodes per class for training.
We fit the selection model used in this repo, P(node i is labelled) proportional to (deg_i + 1)^beta, by maximum
likelihood (conditional-logit with sampling without replacement approximated by with-replacement, which is
accurate for a labelled fraction of a few percent), and report beta-hat with a 95% profile-likelihood interval.
We also compare the mean log-degree of the labelled set with a class-stratified permutation null (same class counts,
labels fixed), because degree differs by class.

    python experiments/selection_evidence.py        # writes results/selection_evidence.{csv,md}
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from scipy.stats import chi2
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import degree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def loglik(beta, logd, idx):
    """Conditional-logit log-likelihood of the labelled set idx under P ~ (d+1)^beta (with replacement)."""
    s = beta * logd
    return float(s[idx].sum() - len(idx) * np.log(np.exp(s - s.max()).sum()) - len(idx) * s.max())


def fit_beta(logd, idx):
    r = minimize_scalar(lambda b: -loglik(b, logd, idx), bounds=(-3, 6), method="bounded")
    b = r.x
    ll = -r.fun
    grid = np.linspace(-3, 6, 901)
    ok = [g for g in grid if 2 * (ll - loglik(g, logd, idx)) <= chi2.ppf(0.95, 1)]
    return b, min(ok), max(ok)


def stratified_null(logd, y, idx, n_perm, rng):
    counts = {c: int((y[idx] == c).sum()) for c in np.unique(y[idx])}
    pools = {c: np.nonzero(y == c)[0] for c in counts}
    obs = logd[idx].mean()
    null = np.empty(n_perm)
    for k in range(n_perm):
        s = np.concatenate([rng.choice(pools[c], counts[c], replace=False) for c in counts])
        null[k] = logd[s].mean()
    return obs, null


def main():
    rng = np.random.default_rng(0)
    rows = []
    for name in ["Cora", "CiteSeer", "PubMed"]:
        ds = Planetoid(os.path.join(ROOT, "data"), name, split="public")
        d = ds[0]
        deg = degree(d.edge_index[0], d.num_nodes).numpy()
        logd = np.log(deg + 1.0)
        y = d.y.numpy()
        for part, mask in [("train", d.train_mask), ("val", d.val_mask), ("test", d.test_mask)]:
            idx = np.nonzero(mask.numpy())[0]
            b, lo, hi = fit_beta(logd, idx)
            obs, null = stratified_null(logd, y, idx, 2000, rng)
            p = float((np.abs(null - null.mean()) >= abs(obs - null.mean())).mean())
            rows.append(dict(graph=name, part=part, n_labelled=len(idx), n_nodes=len(deg),
                             mean_deg_labelled=float(deg[idx].mean()), mean_deg_all=float(deg.mean()),
                             median_deg_labelled=float(np.median(deg[idx])), median_deg_all=float(np.median(deg)),
                             beta_hat=b, beta_lo=lo, beta_hi=hi, mean_logdeg_obs=float(obs),
                             mean_logdeg_null=float(null.mean()), p_two_sided=p))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "results", "selection_evidence.csv"), index=False)
    md = ["# Is the labelling of benchmark graphs degree-biased?",
          "", "Public Planetoid splits. beta-hat: maximum-likelihood exponent of P(labelled) ∝ (deg+1)^beta with a 95% profile-likelihood interval; "
          "p: two-sided class-stratified permutation test of the mean log-degree (2000 permutations).", "",
          df.round(3).to_markdown(index=False)]
    open(os.path.join(ROOT, "results", "selection_evidence.md"), "w").write("\n".join(md) + "\n")
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
