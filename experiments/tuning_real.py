"""E6R: tuning on real graphs, with conformal coverage under hub-biased calibration (docs/THEORY.md, Part H).

    python experiments/tuning_real.py [--graphs Cora CiteSeer chameleon squirrel] [--seeds 5] [--gat-seeds 3]

Same grid as experiments/tuning.py. Every configuration is trained on a random split (beta = 0) and evaluated; the
calibration set is then re-drawn 20 times under selection beta' = 1 for the conformal rows. The configuration is
selected later, in the analysis, from validation data only. Rows go to results/raw/e6r.jsonl; the script resumes.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from multiprocessing import get_context

import torch
import torch.nn.functional as F

from gnnrel.data.real import load_real
from gnnrel.data.splits import degree_biased_split
from gnnrel.evaluate import conformal_suite, point_metrics
from gnnrel.models import MODELS
from gnnrel.train import train_node_classifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw")
WDS = [5e-5, 5e-4, 5e-3]
DROPS = [0.2, 0.5, 0.8]
_CACHE = {}


def key(j):
    return (j["graph"], j["model"], j["seed"], j["wd"], j["drop"])


def run_job(job):
    torch.set_num_threads(1)
    t0 = time.time()
    if job["graph"] not in _CACHE:
        _CACHE[job["graph"]] = load_real(job["graph"])
    data = _CACHE[job["graph"]]
    split = degree_biased_split(data.deg, beta=0.0, seed=job["seed"])
    _, logits, info = train_node_classifier(data, split.train, split.val, job["model"], seed=job["seed"],
                                            weight_decay=job["wd"], dropout=job["drop"])
    overall, per_bin = point_metrics(data, split, logits)
    va = split.val
    row = {**job, **overall, "per_bin": per_bin, "best_epoch": info["best_epoch"],
           "val_acc": (logits[va].argmax(1) == data.y[va]).float().mean().item(),
           "val_nll": F.cross_entropy(logits[va], data.y[va]).item()}
    for beta in (0.0, 1.0):
        rows = conformal_suite(data, split, logits, methods=("standard", "mondrian"), n_resamples=20, seed=job["seed"], beta=beta)
        for meth in ("standard", "mondrian"):
            r = [x for x in rows if x["method"] == meth]
            row[f"{meth}_cov_b{beta:g}"] = sum(x["coverage"] for x in r) / len(r)
            row[f"{meth}_bin0_b{beta:g}"] = sum(x["cov_bin0"] for x in r) / len(r)
    row["seconds"] = time.time() - t0
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", nargs="+", default=["Cora", "CiteSeer", "chameleon", "squirrel"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--gat-seeds", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(RAW, exist_ok=True)
    path = os.path.join(RAW, "e6r.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {key(json.loads(l)) for l in f if l.strip()}
    todo = [{"graph": g, "model": m, "seed": s, "wd": wd, "drop": dr}
            for g, m, s, wd, dr in itertools.product(a.graphs, MODELS, range(a.seeds), WDS, DROPS)
            if not (m == "gat" and s >= a.gat_seeds)]
    todo = [j for j in todo if key(j) not in done]
    todo.sort(key=lambda j: (j["graph"], j["model"] != "gat"))
    print(f"[e6r] {len(todo)} jobs ({len(done)} done)", flush=True)
    with get_context("fork").Pool(2) as pool, open(path, "a") as f:
        for i, row in enumerate(pool.imap_unordered(run_job, todo), 1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"[e6r] {i}/{len(todo)} {row['graph']} {row['model']} s{row['seed']} wd{row['wd']} p{row['drop']} "
                  f"val={row['val_acc']:.3f} test={row['acc']:.3f} ({row['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
