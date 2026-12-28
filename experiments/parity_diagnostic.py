"""Why do 1- and 3-layer GCNs sit near chance near h* while 2 layers do not? (E5 follow-up)

Hypothesis H-parity (post hoc: formulated AFTER seeing the E5 table, so it is a mechanism
test, not a pre-registered prediction):

  With self-loops, one propagation step multiplies the class signal of a node of degree d by
      kappa(h, d) = [1 + d (C h - 1)/(C - 1)] / (d + 1)          (docs/THEORY.md)
  which is positive for small d and NEGATIVE for large d when h < 1/C (at h = 0.15, C = 5: d > 16).
  After k steps the signal scales roughly like kappa^k, so
    * odd k : sign differs between low- and high-degree nodes; one linear read-out cannot fit both,
              so hubs are mis-classified and overall accuracy sits near chance;
    * even k: the sign is positive for every degree, so one read-out fits all nodes.

This script tests the mechanism on the propagation operator alone, with no neural network:
for k = 0..3 it builds Z_k = A_hat^k X (A_hat = D^-1/2 (A+I) D^-1/2, as in the GCN layers),
(1) fits a multinomial logistic regression on a random 20% of nodes and reports test accuracy by
    degree group, and
(2) measures the sign of the class signal per degree group as the cosine between the centred
    class-centroid matrix of Z_k in that group and that of X (k = 0), over ALL nodes. A negative
    cosine means the operator has flipped the class signal for that group.

Supports H-parity if: (1) at h = 0.15 accuracy for degree >= 16 is at or below chance for k = 1, 3 but
above chance for k = 2; (2) the cosine is negative for degree >= 16 at k = 1, 3 and positive at k = 2.
Outputs: results/e5_parity_diagnostic.csv and results/e5_parity_diagnostic.md.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from gnnrel import graph_ops as go
from gnnrel.data.csbm import make_csbm
from gnnrel.data.splits import random_split

torch.set_num_threads(1)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
CSBM = dict(n=3000, num_classes=5, avg_degree=10.0, degree_tail=2.5, feature_dim=32, feature_snr=1.5)
HS, KS, SEEDS = (0.10, 0.15, 0.70), (0, 1, 2, 3), range(20)
GROUPS = [(0, 3), (4, 7), (8, 15), (16, 31), (32, 10**6)]


def gname(lo, hi):
    return f"{lo}-{hi}" if hi < 10**5 else f">={lo}"


def class_centroids(z, y, mask, C):
    """Centred class-mean matrix (C x dim) of the nodes in `mask`; NaN if a class is absent."""
    zz, yy = z[mask], y[mask]
    out = np.full((C, z.shape[1]), np.nan)
    for c in range(C):
        if (yy == c).sum() > 0:
            out[c] = zz[yy == c].mean(0)
    return out - np.nanmean(out, axis=0, keepdims=True)


def cosine(a, b):
    ok = ~np.isnan(a).any(1) & ~np.isnan(b).any(1)
    if ok.sum() < 2:
        return np.nan
    a, b = a[ok].ravel(), b[ok].ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def run():
    rows = []
    for h in HS:
        for seed in SEEDS:
            g = make_csbm(homophily=h, seed=seed, **CSBM)
            n, C = g.num_nodes, g.num_classes
            ei, w = go.gcn_norm(g.edge_index, n)
            zs = [g.x]
            for _ in range(max(KS)):
                zs.append(go.propagate(ei, zs[-1], w))
            zs = [z.numpy().astype(np.float64) for z in zs]
            y, deg = g.y.numpy(), g.deg.numpy()
            sp = random_split(n, seed=seed)
            tr, te = sp.train.numpy(), sp.test.numpy()
            ref = {gr: class_centroids(zs[0], y, (deg >= gr[0]) & (deg <= gr[1]), C) for gr in GROUPS}
            for k in KS:
                sc = StandardScaler().fit(zs[k][tr])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    clf = LogisticRegression(max_iter=1000).fit(sc.transform(zs[k][tr]), y[tr])
                pred = clf.predict(sc.transform(zs[k][te]))
                ok = pred == y[te]
                rows.append(dict(h=h, seed=seed, k=k, group="all", acc=ok.mean(), cos=np.nan, n_test=len(te)))
                for gr in GROUPS:
                    m = (deg[te] >= gr[0]) & (deg[te] <= gr[1])
                    cos = cosine(class_centroids(zs[k], y, (deg >= gr[0]) & (deg <= gr[1]), C), ref[gr])
                    rows.append(dict(h=h, seed=seed, k=k, group=gname(*gr), acc=ok[m].mean() if m.any() else np.nan,
                                     cos=cos, n_test=int(m.sum())))
    return pd.DataFrame(rows)


def ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


def main():
    df = run()
    df.to_csv(os.path.join(RES, "e5_parity_diagnostic.csv"), index=False)
    order = ["all"] + [gname(*gr) for gr in GROUPS]
    agg = df.groupby(["h", "k", "group"]).agg(acc=("acc", "mean"), acc_ci=("acc", ci), cos=("cos", "mean"),
                                              cos_ci=("cos", ci), test_nodes=("n_test", "sum")).reset_index()
    agg["group"] = pd.Categorical(agg["group"], order, ordered=True)
    agg = agg.sort_values(["h", "k", "group"])
    md = ["### E5 follow-up (post hoc mechanism test): linear read-out of A_hat^k X, no neural network\n",
          "Test accuracy of a logistic regression on A_hat^k X (20 seeds, chance = 0.20), and cosine between the "
          "class-centroid pattern of A_hat^k X and that of X within each degree group (negative = the operator "
          "flipped the class signal). Degree = node degree in the graph.\n",
          agg.round(3).to_markdown(index=False), ""]
    open(os.path.join(RES, "e5_parity_diagnostic.md"), "w").write("\n".join(md))
    print("\n".join(md[:2]))
    for h in HS:
        sub = agg[agg.h == h].pivot(index="group", columns="k", values="acc").loc[order]
        csub = agg[agg.h == h].pivot(index="group", columns="k", values="cos").loc[order[1:]]
        print(f"\nh={h}  accuracy by k\n{sub.round(3).to_string()}\ncosine by k\n{csub.round(2).to_string()}")


if __name__ == "__main__":
    main()
