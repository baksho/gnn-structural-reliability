"""E17b (exploratory, NOT pre-registered): is the sales-rank coverage failure on ogbn-products a covariate shift in the
node features that likelihood-ratio weighting can repair?

Same models, seeds and calibration draws as E17 (the model is re-trained with the same procedure; the standard-CP
coverage per draw is compared with the E17 rows as a check). For each draw a logistic domain classifier is fitted on
the 5,000 calibration nodes (label 1) against 20,000 random test nodes (label 0) using only node features and/or
log-degree (never labels); w(x) = (n_cal / n_te) * exp(-logit(x)) is the density-ratio estimate, and weighted conformal
prediction (Tibshirani et al. 2019) is run with it for all test nodes. Written to results/raw/e17b.jsonl.

    python experiments/products_weighted.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import products as P  # noqa: E402
from gnnrel.calibration import fit_temperature  # noqa: E402
from gnnrel.conformal import degree_bins, evaluate_sets, predict_sets, score_matrix, weighted_quantiles  # noqa: E402

OUT = os.path.join(P.ROOT, "results", "raw", "e17b.jsonl")


def domain_weights(F, cal, te_sample, te_all, l2=1e-2):
    """Logistic domain classifier on features F(idx) -> [len(idx), d]; returns density-ratio weights for cal and for every
    test node."""
    idx = torch.cat([cal, te_sample])
    Z = F(idx)
    t = torch.cat([torch.ones(len(cal)), torch.zeros(len(te_sample))])
    w = torch.zeros(Z.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, t) + l2 * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        ratio = len(cal) / len(te_sample)
        wc = ratio * torch.exp(-(F(cal) @ w + b).clamp(-8, 8))
        wt = torch.cat([ratio * torch.exp(-(F(te_all[i:i + 500_000]) @ w + b).clamp(-8, 8)) for i in range(0, len(te_all), 500_000)])
    return wc, wt


def main():
    torch.set_num_threads(2)
    y = torch.from_numpy(np.load(f"{P.CACHE}/y.npy").astype(np.int64))
    deg = torch.from_numpy(np.load(f"{P.CACHE}/deg.npy").astype(np.int64))
    tr, va, te_all = (torch.from_numpy(np.load(f"{P.CACHE}/{s}.npy")) for s in ("train", "valid", "test"))
    g10 = degree_bins(deg, 10)
    ld = torch.log1p(deg.float())
    ld = ((ld - ld[tr].mean()) / ld[tr].std()).view(-1, 1)
    old = {}
    for l in open(P.OUT):
        d = json.loads(l)
        if d["sel"] == "beta":
            old[(d["model"], d["seed"], d["draw"])] = d["standard_cov"]
    done = set()
    if os.path.exists(OUT):
        done = {(json.loads(l)["model"], json.loads(l)["seed"]) for l in open(OUT)}
    f = open(OUT, "a")
    for model in ("mlp", "sgc"):
        X = torch.from_numpy(np.load(f"{P.CACHE}/{'X' if model == 'mlp' else 'AX'}.npy"))
        mu, sd = X[tr].mean(0), X[tr].std(0).clamp(min=1e-6)
        X -= mu
        X /= sd
        feats = {"features+degree": lambda i: torch.cat([X[i], ld[i]], 1), "degree": lambda i: ld[i], "features": lambda i: X[i]}
        for seed in P.SEEDS:
            if (model, seed) in done:
                continue
            t0 = time.time()
            gen = torch.Generator().manual_seed(seed)
            p = tr[torch.randperm(len(tr), generator=gen)]
            ntr = int(0.7 * len(p))
            fit_idx, tmp_idx = p[:ntr], p[ntr:]
            net, _ = P.fit(X[fit_idx], y[fit_idx], X[tmp_idx], y[tmp_idx], 256 if model == "mlp" else 0, seed)
            T = fit_temperature(P.logits_of(net, X, tmp_idx), y[tmp_idx])
            pool = torch.cat([va, te_all])
            probs = torch.zeros(len(y), 47)
            probs[pool] = torch.softmax(P.logits_of(net, X, pool) / T, 1)
            S = torch.zeros(len(y), 47)
            S[pool] = score_matrix(probs[pool], "aps", gen)
            del probs
            import gc
            gc.collect()
            for r in range(P.N_DRAWS):
                gd = torch.Generator().manual_seed(100_000 * seed + r)
                cal = va[torch.randperm(len(va), generator=gd)[:P.N_CAL]]
                cal_s = S[cal, y[cal]]
                ts = te_all[torch.randperm(len(te_all), generator=gd)[:20_000]]
                row = dict(model=model, seed=seed, draw=r)
                sets = predict_sets(S, y, cal, te_all, P.ALPHA, "standard")
                res = evaluate_sets(sets, y[te_all], g10[te_all])
                row["standard_cov"], row["standard_e17"] = res["coverage"], old.get((model, seed, r))
                for name, F in feats.items():
                    wc, wt = domain_weights(F, cal, ts, te_all)
                    q = weighted_quantiles(cal_s, wc, wt, P.ALPHA)
                    sets = S[te_all] <= q.view(-1, 1)
                    res = evaluate_sets(sets, y[te_all], g10[te_all])
                    del q
                    row[f"{name}_cov"] = res["coverage"]
                    row[f"{name}_size"] = res["size"]
                    row[f"{name}_full"] = sets.all(1).float().mean().item()
                    row[f"{name}_bin"] = [res["per_group"].get(k, (None,))[0] for k in range(10)]
                    row[f"{name}_ess"] = float(wc.sum() ** 2 / (wc ** 2).sum())
                f.write(json.dumps(row) + "\n")
                f.flush()
            print(model, seed, f"{time.time() - t0:.0f}s", flush=True)
    f.close()


if __name__ == "__main__":
    main()
