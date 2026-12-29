"""E18c (exploratory, NOT pre-registered, written after E18 and after reading Ding et al. 2023): classwise CP in E18 sets the
threshold of every class with fewer than 9 calibration nodes to +infinity (the exact finite-sample rule), which puts those classes
in every set. This variant gives such classes the standard-CP threshold instead (the "null cluster" rule of clustered CP in Ding et
al.), keeping classwise thresholds only for classes with at least 9 calibration nodes. Same models, seeds and calibration draws
as E17/E18; evaluation on 200,000 random test-tier nodes; own APS randomisation u (not digit-for-digit comparable with E18).
Written to results/raw/e18c.jsonl.

    python experiments/products_cw.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import products as P  # noqa: E402
from gnnrel.calibration import fit_temperature  # noqa: E402
from gnnrel.conformal import aps_score_matrix, conformal_quantile  # noqa: E402

OUT = os.path.join(P.ROOT, "results", "raw", "e18c.jsonl")
C = 47


def main():
    torch.set_num_threads(2)
    y = torch.from_numpy(np.load(f"{P.CACHE}/y.npy").astype(np.int64))
    tr, va, te_all = (torch.from_numpy(np.load(f"{P.CACHE}/{s}.npy")) for s in ("train", "valid", "test"))
    nt, nv = len(te_all), len(va)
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
            gen = torch.Generator().manual_seed(seed)
            p = tr[torch.randperm(len(tr), generator=gen)]
            ntr = int(0.7 * len(p))
            fit_idx, tmp_idx = p[:ntr], p[ntr:]
            net, _ = P.fit(X[fit_idx], y[fit_idx], X[tmp_idx], y[tmp_idx], 256 if model == "mlp" else 0, seed)
            T = fit_temperature(P.logits_of(net, X, tmp_idx), y[tmp_idx])
            ge = torch.Generator().manual_seed(9_000_000 + seed)
            ev = te_all[torch.randperm(nt, generator=ge)[:200_000]]
            u = torch.rand(len(ev) + nv, generator=torch.Generator().manual_seed(600 + seed))
            S_ev = aps_score_matrix(torch.softmax(P.logits_of(net, X, ev) / T, 1), u[:len(ev)])
            S_va = aps_score_matrix(torch.softmax(P.logits_of(net, X, va) / T, 1), u[len(ev):])
            st_va = S_va.gather(1, y[va].view(-1, 1)).squeeze(1)
            yv, ye = y[va], y[ev]
            for r in range(P.N_DRAWS):
                gd = torch.Generator().manual_seed(100_000 * seed + r)
                cal = torch.randperm(nv, generator=gd)[:P.N_CAL]
                cs, yc = st_va[cal], yv[cal]
                q = conformal_quantile(cs, P.ALPHA)
                qc = torch.tensor([conformal_quantile(cs[yc == c], P.ALPHA) if (yc == c).sum() >= 9 else q for c in range(C)])
                row = dict(sel="draw", model=model, seed=seed, draw=r, n_fallback=int(((torch.bincount(yc, minlength=C)) < 9).sum()))
                for name, th in (("standard", torch.full((C,), q)), ("classwise_fallback", qc)):
                    sets = S_ev <= th.view(1, C)
                    hit = sets[torch.arange(len(ye)), ye].float()
                    row[name] = dict(cov=hit.mean().item(), size=sets.sum(1).float().mean().item(),
                                     cov_by_class=[hit[ye == c].mean().item() if (ye == c).any() else None for c in range(C)])
                f.write(json.dumps(row) + "\n")
            f.write(json.dumps(dict(sel="done", model=model, seed=seed)) + "\n")
            f.flush()
            print(model, seed, "done", flush=True)
        del X
    f.close()


if __name__ == "__main__":
    main()
