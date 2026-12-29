"""E18b (exploratory, NOT pre-registered, written after E18 was read): with m random long-tail labels, is it better to spend them all on
the conformal threshold (E18's "budget" rows), or to split them, fit a new temperature on one half and calibrate the threshold on
the other (recalibrate-then-conformalise)?

Same models and seeds as E17 and E18. The true-label randomisation u of the APS score is drawn here with its own generator, so
the E18 numbers are not reproduced digit for digit; both methods below use the same u, the same labelled nodes and the same
200,000 evaluation nodes (a random subset of the test tier, never containing the labelled nodes), so they are comparable with
each other. Written to results/raw/e18b.jsonl.

    python experiments/products_recal.py
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import products as P  # noqa: E402
from gnnrel.calibration import fit_temperature  # noqa: E402
from gnnrel.conformal import aps_score_matrix, conformal_quantile  # noqa: E402

OUT = os.path.join(P.ROOT, "results", "raw", "e18b.jsonl")
BUDGETS = (100, 200, 500, 1000)
N_EVAL = 200_000


def true_score(logits, y, T, u):
    S = aps_score_matrix(torch.softmax(logits / T, 1), u)
    return S, S.gather(1, y.view(-1, 1)).squeeze(1)


def cov_size(S, y, q):
    sets = S <= q
    return sets[torch.arange(len(y)), y].float().mean().item(), sets.sum(1).float().mean().item()


def main():
    torch.set_num_threads(2)
    y = torch.from_numpy(np.load(f"{P.CACHE}/y.npy").astype(np.int64))
    tr, va, te_all = (torch.from_numpy(np.load(f"{P.CACHE}/{s}.npy")) for s in ("train", "valid", "test"))
    nt = len(te_all)
    done = set()
    if os.path.exists(OUT):
        done = {(json.loads(l)["model"], json.loads(l)["seed"]) for l in open(OUT) if json.loads(l)["sel"] == "done"}
    f = open(OUT, "a")
    for model in ("mlp", "sgc"):
        X = torch.from_numpy(np.load(f"{P.CACHE}/{'X' if model == 'mlp' else 'AX'}.npy"))
        mu, sd = X[tr].mean(0), X[tr].std(0).clamp(min=1e-6)
        X -= mu
        X /= sd
        for seed in P.SEEDS:
            if (model, seed) in done:
                continue
            t0 = time.time()
            gen = torch.Generator().manual_seed(seed)
            p = tr[torch.randperm(len(tr), generator=gen)]
            ntr = int(0.7 * len(p))
            fit_idx, tmp_idx = p[:ntr], p[ntr:]
            net, _ = P.fit(X[fit_idx], y[fit_idx], X[tmp_idx], y[tmp_idx], 256 if model == "mlp" else 0, seed)
            T0 = fit_temperature(P.logits_of(net, X, tmp_idx), y[tmp_idx])
            lg = P.logits_of(net, X, te_all)          # test-tier logits only
            yt = y[te_all]
            u = torch.rand(nt, generator=torch.Generator().manual_seed(500 + seed))
            for r in range(P.N_DRAWS):
                gc_ = torch.Generator().manual_seed(100_000 * seed + 1000 + r)       # same labelled nodes as the E17 control and E18 budgets
                pm = torch.randperm(nt, generator=gc_)[:5000]
                ge = torch.Generator().manual_seed(9_000_000 + 100_000 * seed + r)
                ev = torch.randperm(nt, generator=ge)[:N_EVAL + 5000]
                ev = ev[~torch.isin(ev, pm)][:N_EVAL]
                row = dict(sel="draw", model=model, seed=seed, draw=r)
                S_ev0, _ = true_score(lg[ev], yt[ev], T0, u[ev])
                _, st0 = true_score(lg[pm[:1000]], yt[pm[:1000]], T0, u[pm[:1000]])
                for m in BUDGETS:
                    q = conformal_quantile(st0[:m], P.ALPHA)
                    c, s = cov_size(S_ev0, yt[ev], q)
                    row[f"direct_{m}"] = dict(cov=c, size=s)
                    h = m // 2
                    A, B = pm[:h], pm[h:m]
                    T1 = fit_temperature(lg[A], yt[A])
                    S_ev1, _ = true_score(lg[ev], yt[ev], T1, u[ev])
                    _, stB = true_score(lg[B], yt[B], T1, u[B])
                    q1 = conformal_quantile(stB, P.ALPHA)
                    c1, s1 = cov_size(S_ev1, yt[ev], q1)
                    row[f"recal_{m}"] = dict(cov=c1, size=s1, T=float(T1))
                    # same split but the conformal half only (no recalibration): isolates the cost of halving the threshold set
                    _, stB0 = true_score(lg[B], yt[B], T0, u[B])
                    c2, s2 = cov_size(S_ev0, yt[ev], conformal_quantile(stB0, P.ALPHA))
                    row[f"half_{m}"] = dict(cov=c2, size=s2)
                f.write(json.dumps(row) + "\n")
                f.flush()
            f.write(json.dumps(dict(sel="done", model=model, seed=seed, T0=float(T0))) + "\n")
            f.flush()
            print(model, seed, f"{time.time() - t0:.0f}s", flush=True)
            del lg, S_ev0
            gc.collect()
        del X
        gc.collect()
    f.close()


if __name__ == "__main__":
    main()
