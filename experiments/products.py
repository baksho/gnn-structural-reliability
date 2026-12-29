"""E17: ogbn-products with its official sales-rank split (THEORY Part O).

Labels exist for the best-selling products (train: top 8% by sales rank; validation: next 1.6%); the remaining 90% are
the long tail. Calibration nodes come from the validation tier, test nodes are the whole long tail.

    python experiments/products.py prep  ZIP     # parse the archive once into a cache of .npy files (default /tmp/products_cache)
    python experiments/products.py run           # E17 -> results/raw/e17.jsonl (resumable by model and seed)

The archive is the Hugging Face mirror zkchen/OGBProducts of the OGB release; ``prep`` prints the node, edge and split
counts so they can be compared with the OGB documentation before anything is trained.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import sys
import time
import zipfile

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gnnrel.audit import poststrat_coverage, selection_audit  # noqa: E402
from gnnrel.calibration import fit_temperature  # noqa: E402
from gnnrel.conformal import (conformal_quantile, degree_bins, evaluate_sets, predict_sets,  # noqa: E402
                              score_matrix)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.environ.get("PRODUCTS_CACHE", "/tmp/products_cache")
OUT = os.path.join(ROOT, "results", "raw", "e17.jsonl")
BASE = "content/products_node/ogbn_products/"
N_CAL, N_DRAWS, SEEDS, ALPHA = 5000, 20, (0, 1, 2), 0.1
METHODS = ("standard", "mondrian", "degwindow", "rlcp")


# --------------------------------------------------------------------------------------------------------- prep
def prep(zip_path: str) -> None:
    os.makedirs(CACHE, exist_ok=True)
    z = zipfile.ZipFile(zip_path)

    def csv(name, **kw):
        with z.open(BASE + name) as f:
            return pd.read_csv(io.BufferedReader(f), header=None, compression="gzip", **kw)

    t0 = time.time()
    y = csv("raw/node-label.csv.gz", dtype=np.int16)[0].values
    N = len(y)
    split = {s: csv(f"split/sales_ranking/{s}.csv.gz", dtype=np.int64)[0].values for s in ("train", "valid", "test")}
    print("nodes", N, "classes", int(y.max()) + 1, {k: len(v) for k, v in split.items()}, f"{time.time() - t0:.0f}s", flush=True)
    src, dst = [], []
    with z.open(BASE + "raw/edge.csv.gz") as f:
        for ch in pd.read_csv(io.BufferedReader(f), header=None, compression="gzip", dtype=np.int32, chunksize=4_000_000):
            src.append(ch[0].values)
            dst.append(ch[1].values)
    src, dst = np.concatenate(src), np.concatenate(dst)
    out_deg, in_deg = np.bincount(src, minlength=N), np.bincount(dst, minlength=N)
    print("edge rows", len(src), "out==in degree for all nodes:", bool((out_deg == in_deg).all()),
          "(the raw file lists each undirected edge once, so the graph is symmetrised below)", f"{time.time() - t0:.0f}s", flush=True)
    import scipy.sparse as sp
    A = sp.csr_matrix((np.ones(len(src), np.float32), (src, dst)), shape=(N, N))
    del src, dst
    A = A + A.T                      # undirected: neighbours of either direction
    A.setdiag(0)
    A.eliminate_zeros()
    A.data[:] = 1.0                  # an edge listed in both directions counts once
    deg = np.diff(A.indptr).astype(np.int32)
    print("undirected edges", A.nnz // 2, "mean degree", float(deg.mean()), "isolated", int((deg == 0).sum()), f"{time.time() - t0:.0f}s", flush=True)
    np.save(f"{CACHE}/y.npy", y)
    np.save(f"{CACHE}/deg.npy", deg)
    for s, v in split.items():
        np.save(f"{CACHE}/{s}.npy", v)
    chunks = []
    with z.open(BASE + "raw/node-feat.csv.gz") as f:
        for ch in pd.read_csv(io.BufferedReader(f), header=None, compression="gzip", dtype=np.float32, chunksize=200_000):
            chunks.append(ch.values)
    X = np.concatenate(chunks)
    del chunks
    print("features", X.shape, f"{time.time() - t0:.0f}s", flush=True)
    np.save(f"{CACHE}/X.npy", X)
    # one-hop mean aggregation including the node itself: (x_i + sum_j x_j) / (deg_i + 1)
    AX = A @ X
    AX += X
    AX /= (deg.astype(np.float32) + 1.0).reshape(-1, 1)
    np.save(f"{CACHE}/AX.npy", AX)
    print("aggregated", f"{time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------------------------------------------------- run
class Net(torch.nn.Module):
    def __init__(self, d, c, hidden):
        super().__init__()
        if hidden:
            self.f = torch.nn.Sequential(torch.nn.Linear(d, hidden), torch.nn.ReLU(), torch.nn.Dropout(0.3),
                                         torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Dropout(0.3),
                                         torch.nn.Linear(hidden, c))
        else:
            self.f = torch.nn.Linear(d, c)

    def forward(self, x):
        return self.f(x)


def fit(Xtr, ytr, Xva, yva, hidden, seed, epochs=30):
    torch.manual_seed(seed)
    net = Net(Xtr.shape[1], 47, hidden)
    opt = torch.optim.Adam(net.parameters(), 3e-3 if hidden else 1e-2, weight_decay=1e-5)
    best, best_state = -1.0, None
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(Xtr.shape[0], generator=g)
        for i in range(0, len(perm), 2048):
            b = perm[i:i + 2048]
            opt.zero_grad()
            torch.nn.functional.cross_entropy(net(Xtr[b]), ytr[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            acc = (net(Xva).argmax(1) == yva).float().mean().item()
        if acc > best:
            best, best_state = acc, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    return net, best


def logits_of(net, X, idx, bs=200_000):
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            out.append(net(X[idx[i:i + bs]]))
    return torch.cat(out)


def run() -> None:
    torch.set_num_threads(2)
    y = torch.from_numpy(np.load(f"{CACHE}/y.npy").astype(np.int64))
    deg = torch.from_numpy(np.load(f"{CACHE}/deg.npy").astype(np.int64))
    tr, va, te_all = (torch.from_numpy(np.load(f"{CACHE}/{s}.npy")) for s in ("train", "valid", "test"))
    g5, g10 = degree_bins(deg, 5), degree_bins(deg, 10)
    # descriptive tier summary
    desc = dict(sel="tiers", n=dict(train=len(tr), valid=len(va), test=len(te_all)),
                mean_logdeg={k: float(torch.log1p(deg[v].double()).mean()) for k, v in (("train", tr), ("valid", va), ("test", te_all))},
                median_deg={k: float(deg[v].median()) for k, v in (("train", tr), ("valid", va), ("test", te_all))},
                class_prior_tv=float(0.5 * (torch.bincount(y[va], minlength=47) / len(va) - torch.bincount(y[te_all], minlength=47) / len(te_all)).abs().sum()))
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            d = json.loads(l)
            done.add((d["sel"], d.get("model"), d.get("seed")))
    f = open(OUT, "a")
    if ("tiers", None, None) not in done:
        f.write(json.dumps(desc) + "\n")
        f.flush()
    print(desc, flush=True)
    for model in ("mlp", "sgc"):
        X = torch.from_numpy(np.load(f"{CACHE}/{'X' if model == 'mlp' else 'AX'}.npy", mmap_mode="r")[:])
        mu, sd = X[tr].mean(0), X[tr].std(0).clamp(min=1e-6)
        X = (X - mu) / sd
        for seed in SEEDS:
            if ("done", model, seed) in done:
                continue
            t0 = time.time()
            gen = torch.Generator().manual_seed(seed)
            p = tr[torch.randperm(len(tr), generator=gen)]
            ntr = int(0.7 * len(p))
            fit_idx, tmp_idx = p[:ntr], p[ntr:]
            net, vacc = fit(X[fit_idx], y[fit_idx], X[tmp_idx], y[tmp_idx], 256 if model == "mlp" else 0, seed)
            T = fit_temperature(logits_of(net, X, tmp_idx), y[tmp_idx])
            pool = torch.cat([va, te_all])
            probs = torch.zeros(len(y), 47)
            probs[pool] = torch.softmax(logits_of(net, X, pool) / T, 1)
            S = torch.zeros(len(y), 47)
            S[pool] = score_matrix(probs[pool], "aps", gen)
            correct = (probs[te_all].argmax(1) == y[te_all]).float()
            acc_te = correct.mean().item()
            rho = float(spearmanr(torch.log1p(deg[te_all].double()).numpy(), correct.numpy())[0])
            print(model, seed, f"fit {time.time() - t0:.0f}s tier acc: tmp {vacc:.3f} test {acc_te:.3f} rho(deg, correct) {rho:+.3f} T {T:.2f}", flush=True)
            f.write(json.dumps(dict(sel="model", model=model, seed=seed, acc_test=acc_te, acc_val_tmp=vacc, T=float(T), rho_deg_correct=rho)) + "\n")
            # accuracy by degree decile in the long tail
            f.write(json.dumps(dict(sel="acc_by_bin", model=model, seed=seed,
                                    acc=[float(correct[g10[te_all] == k].mean()) for k in range(10)])) + "\n")
            for ctrl in (False, True):
                for r in range(N_DRAWS):
                    gd = torch.Generator().manual_seed(100_000 * seed + 1000 * int(ctrl) + r)
                    if ctrl:                                           # random calibration from the long tail, removed from test
                        pm = torch.randperm(len(te_all), generator=gd)
                        cal, te = te_all[pm[:N_CAL]], te_all[pm[N_CAL:]]
                    else:                                              # best sellers: random 5,000 of the validation tier
                        cal, te = va[torch.randperm(len(va), generator=gd)[:N_CAL]], te_all
                    row = dict(sel="ctrl" if ctrl else "beta", model=model, seed=seed, draw=r, n_cal=int(cal.numel()), n_te=int(te.numel()),
                               audit=selection_audit(deg, cal, te))
                    cal_s = S[cal, y[cal]]
                    hit = cal_s <= conformal_quantile(cal_s, ALPHA)
                    row["cal_cov"] = hit.float().mean().item()
                    row["pred5"] = poststrat_coverage(hit, g5[cal], g5[te], 5)
                    for meth in METHODS:
                        gm = torch.Generator().manual_seed(gd.initial_seed() + 7)
                        sets = predict_sets(S, y, cal, te, ALPHA, meth, g5, deg, gen=gm)
                        res = evaluate_sets(sets, y[te], g10[te])
                        row[f"{meth}_cov"], row[f"{meth}_size"] = res["coverage"], res["size"]
                        row[f"{meth}_full"] = sets.all(1).float().mean().item()
                        row[f"{meth}_bin"] = [res["per_group"].get(k, (None,))[0] for k in range(10)]
                        if meth == "mondrian":
                            row["mondrian_bin5"] = [evaluate_sets(sets, y[te], g5[te])["per_group"].get(k, (None,))[0] for k in range(5)]
                    f.write(json.dumps(row) + "\n")
                f.flush()
            f.write(json.dumps(dict(sel="done", model=model, seed=seed)) + "\n")
            f.flush()
            print(model, seed, f"done {time.time() - t0:.0f}s", flush=True)
    f.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "run"])
    ap.add_argument("zip", nargs="?", default="/tmp/prod_dl/ogbn_products.zip")
    a = ap.parse_args()
    prep(a.zip) if a.cmd == "prep" else run()
