"""E11 (selection on ogbn-arxiv, Part J), E12 (time split, descriptive) and E13 (chronological labelling, Part K).

    GNNREL_ARXIV_DIR=/path/to/ogbn-arxiv python experiments/arxiv.py e11 --part 0 --parts 2
    GNNREL_ARXIV_DIR=/path/to/ogbn-arxiv python experiments/arxiv.py e12
    GNNREL_ARXIV_DIR=/path/to/ogbn-arxiv python experiments/arxiv.py e13 --part 0 --parts 2

E11 reuses the E10 protocol (experiments/inductive.py) with a 200-epoch cap and patience 20, MLP / GCN / GraphSAGE,
3 seeds, standard and Mondrian CP only. Results: results/raw/e11_p<part>.jsonl, e12.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar

import inductive as ind
import protocol as proto
from gnnrel.audit import selection_audit
from gnnrel.calibration import fit_temperature
from gnnrel.conformal import degree_bins, score_matrix
from gnnrel.data.real import load_ogbn_arxiv
from gnnrel.evaluate import point_metrics
from gnnrel.data.splits import Split
from gnnrel.train import train_node_classifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_KW = dict(max_epochs=200, patience=20)
METHODS = ("standard", "mondrian")


def e11(part, parts):
    out = os.path.join(ROOT, "results", "raw", f"e11_p{part}.jsonl")
    done = set()
    if os.path.exists(out):
        done = {(d["model"], d["seed"]) for d in map(json.loads, open(out))}
    jobs = [(m, s) for s in range(3) for m in ("gcn", "sage", "mlp")]
    jobs = [j for i, j in enumerate(jobs) if i % parts == part and j not in done]
    ind.get_graph = lambda name, seed: load_ogbn_arxiv()[0]
    cache = {}
    for model, seed in jobs:
        rows, sec = ind.run("ogbn-arxiv", model, seed, cache, train_kw=TRAIN_KW, methods=METHODS)
        with open(out, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"[e11] {model} s{seed} ({sec:.0f}s)", flush=True)


E13_WINDOWS = {"2015": (2015, 2015), "2016": (2016, 2016), "2017": (2017, 2017), "2018": (2018, 2018),
               "2015-2018": (2015, 2018)}
E13_NCAL = 5000
E13_DRAWS = 20


def e13(part, parts):
    """THEORY Part K. Train and validate on papers up to 2014, calibrate on 5000 papers from one later window
    (plain, and degree-matched to the 2019+ test papers), test on all papers from 2019 on."""
    torch.set_num_threads(1)
    out = os.path.join(ROOT, "results", "raw", f"e13_p{part}.jsonl")
    done = set()
    if os.path.exists(out):
        done = {(d["model"], d["seed"]) for d in map(json.loads, open(out))}
    jobs = [(m, s) for m in ("mlp", "gcn") for s in range(3)]
    jobs = [j for i, j in enumerate(jobs) if i % parts == part and j not in done]
    data, year, _ = load_ogbn_arxiv()
    year = torch.as_tensor(year).view(-1)
    deg, y = data.deg, data.y
    g5, g10, g20 = degree_bins(deg, 5), degree_bins(deg, 10), degree_bins(deg, 20)
    test = (year >= 2019).nonzero().flatten()
    old = (year <= 2014).nonzero().flatten()
    pi_te = torch.bincount(g20[test], minlength=20).double() / test.numel()
    os.makedirs(os.path.join(ROOT, "results", "logits", "e13"), exist_ok=True)
    for model, seed in jobs:
        gen = torch.Generator().manual_seed(seed)
        perm = old[torch.randperm(old.numel(), generator=gen)]
        n_tr = int(0.7 * perm.numel())
        tr, va = perm[:n_tr], perm[n_tr:]
        t0 = time.time()
        _, logits, info = train_node_classifier(data, tr, va, model, seed=seed, **TRAIN_KW)
        torch.save(dict(logits=logits.half(), train=tr, val=va), os.path.join(ROOT, "results", "logits", "e13",
                                                                              f"{model}_s{seed}.pt"))
        T = fit_temperature(logits[va], y[va])
        S = score_matrix(torch.softmax(logits / T, 1), "aps", gen)
        acc = float((logits[test].argmax(1) == y[test]).float().mean())
        rows = []
        for wname, (y0, y1) in E13_WINDOWS.items():
            W = ((year >= y0) & (year <= y1)).nonzero().flatten()
            pi_w = torch.bincount(g20[W], minlength=20).double() / W.numel()
            w_node = (pi_te / pi_w.clamp(min=1e-12))[g20[W]]
            for variant in ("plain", "matched"):
                for r in range(E13_DRAWS):
                    if variant == "plain":
                        cal = W[torch.randperm(W.numel(), generator=gen)[:E13_NCAL]]
                    else:
                        cal = W[torch.multinomial(w_node, E13_NCAL, replacement=False, generator=gen)]
                    row = dict(model=model, seed=seed, window=wname, variant=variant, draw=r, acc_test=acc,
                               best_epoch=info["best_epoch"], audit=selection_audit(deg, cal, test))
                    proto.eval_methods(S, y, deg, g5, g10, cal, test, gen, row)
                    proto.poststrat_all(S, y, deg, cal, test, g5, row)
                    rows.append(row)
        with open(out, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"[e13] {model} s{seed} acc {acc:.3f} ({time.time() - t0:.0f}s)", flush=True)


def fit_beta(logd, idx):
    s = logd
    lse = lambda b: np.log(np.exp(b * s - (b * s).max()).sum()) + (b * s).max()
    nll = lambda b: -(b * s[idx].sum() - len(idx) * lse(b))
    r = minimize_scalar(nll, bounds=(-3, 6), method="bounded")
    return float(r.x)


def e12():
    torch.set_num_threads(1)
    data, year, sp = load_ogbn_arxiv()
    deg = data.deg.numpy()
    logd = np.log(deg + 1.0)
    res = {"beta_hat": {k: fit_beta(logd, v.numpy()) for k, v in sp.items()},
           "mean_degree": {**{k: float(deg[v.numpy()].mean()) for k, v in sp.items()}, "all": float(deg.mean())}}
    print(res, flush=True)
    # GCN trained on the time-split training papers; calibration = 2018 validation papers, test = 2019+ papers.
    net, logits, info = train_node_classifier(data, sp["train"], sp["valid"], "gcn", seed=0, **TRAIN_KW)
    split = Split(sp["train"], sp["valid"], sp["valid"], sp["test"])     # calibration set = validation papers
    from gnnrel.evaluate import conformal_suite
    rows = conformal_suite(data, split, logits, methods=("standard", "mondrian"), n_resamples=0, seed=0, beta=0.0)
    res["conformal"] = rows
    res["accuracy_test"] = float((logits[sp["test"]].argmax(1) == data.y[sp["test"]]).float().mean())
    json.dump(res, open(os.path.join(ROOT, "results", "raw", "e12.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["e11", "e12", "e13"])
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    a = ap.parse_args()
    {"e11": lambda: e11(a.part, a.parts), "e12": e12, "e13": lambda: e13(a.part, a.parts)}[a.which]()
