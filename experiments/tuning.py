"""E6: do the E1 findings survive hyperparameter tuning? (pre-registered in docs/THEORY.md, Part E)

    python experiments/tuning.py

DC-CSBM as in E1; h in {0.1, 0.3, 0.7}; seeds 0..2; models mlp/gcn/sage/gat; the same grid for every model:
weight decay x dropout (9 configurations, including the default 5e-4 / 0.5). Every configuration is trained and
evaluated; the selection rule is applied afterwards in experiments/analyze.py using validation data only.
"""
from __future__ import annotations

import itertools
import json
import os
import time
from multiprocessing import get_context

import torch
import torch.nn.functional as F

from gnnrel.data.csbm import make_csbm
from gnnrel.data.splits import degree_biased_split
from gnnrel.evaluate import point_metrics
from gnnrel.models import MODELS
from gnnrel.train import train_node_classifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw")
CSBM = dict(n=3000, num_classes=5, avg_degree=10.0, degree_tail=2.5, feature_dim=32, feature_snr=1.5)
HS = [0.1, 0.3, 0.7]
SEEDS = list(range(10))   # seeds 0-2 were run first (Part E); 3-9 added for Part H
WDS = [5e-5, 5e-4, 5e-3]
DROPS = [0.2, 0.5, 0.8]
DEFAULT = (5e-4, 0.5)


def key(j):
    return (j["h"], j["model"], j["seed"], j["wd"], j["drop"])


def run_job(job):
    torch.set_num_threads(1)
    t0 = time.time()
    data = make_csbm(homophily=job["h"], seed=job["seed"], **CSBM)
    split = degree_biased_split(data.deg, beta=0.0, seed=job["seed"])
    _, logits, info = train_node_classifier(data, split.train, split.val, job["model"], seed=job["seed"],
                                            weight_decay=job["wd"], dropout=job["drop"])
    overall, per_bin = point_metrics(data, split, logits)
    va = split.val
    return {**job, **overall, "per_bin": per_bin, "best_epoch": info["best_epoch"],
            "val_acc": (logits[va].argmax(1) == data.y[va]).float().mean().item(),
            "val_nll": F.cross_entropy(logits[va], data.y[va]).item(), "seconds": time.time() - t0}


def main():
    os.makedirs(RAW, exist_ok=True)
    path = os.path.join(RAW, "e6.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {key(json.loads(l)) for l in f if l.strip()}
    todo = [{"h": h, "model": m, "seed": s, "wd": wd, "drop": dr}
            for h, m, s, wd, dr in itertools.product(HS, MODELS, SEEDS, WDS, DROPS)]
    todo = [j for j in todo if key(j) not in done]
    todo.sort(key=lambda j: j["model"] != "gat")
    print(f"[e6] {len(todo)} jobs ({len(done)} done)", flush=True)
    with get_context("fork").Pool(2) as pool, open(path, "a") as f:
        for i, row in enumerate(pool.imap_unordered(run_job, todo), 1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"[e6] {i}/{len(todo)} h{row['h']} {row['model']} s{row['seed']} wd{row['wd']} p{row['drop']} "
                  f"val={row['val_acc']:.3f} test={row['acc']:.3f} ({row['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
