"""E11 (selection on ogbn-arxiv, Part J) and E12 (time split, descriptive).

    GNNREL_ARXIV_DIR=/path/to/ogbn-arxiv python experiments/arxiv.py e11 --part 0 --parts 2
    GNNREL_ARXIV_DIR=/path/to/ogbn-arxiv python experiments/arxiv.py e12

E11 reuses the E10 protocol (experiments/inductive.py) with a 200-epoch cap and patience 20, MLP / GCN / GraphSAGE,
3 seeds, standard and Mondrian CP only. Results: results/raw/e11_p<part>.jsonl, e12.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar

import inductive as ind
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
    ap.add_argument("which", choices=["e11", "e12"])
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    a = ap.parse_args()
    e11(a.part, a.parts) if a.which == "e11" else e12()
