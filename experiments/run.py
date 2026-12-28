"""Experiment driver. Every job is (experiment, graph, model, seed, beta) -> rows.

    python experiments/run.py --exp e1     # homophily sweep on DC-CSBM
    python experiments/run.py --exp e3     # label-selection bias on DC-CSBM
    python experiments/run.py --exp e4     # real benchmarks
    python experiments/run.py --exp all --workers 2

Results are appended as JSON lines to results/raw/<exp>.jsonl as jobs finish, so
an interrupted run resumes where it stopped. ``--quick`` runs a tiny smoke version.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from multiprocessing import get_context

import torch

from gnnrel.data.csbm import make_csbm
from gnnrel.data.splits import degree_biased_split
from gnnrel.conformal import METHODS
from gnnrel.evaluate import conformal_suite, point_metrics
from gnnrel.graph_ops import adjusted_homophily, edge_homophily
from gnnrel.models import MODELS
from gnnrel.train import train_node_classifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw")

CSBM = dict(n=3000, num_classes=5, avg_degree=10.0, degree_tail=2.5, feature_dim=32, feature_snr=1.5)
H_GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
ALPHA = 0.1
DEG_GROUPS = [(0, 3), (4, 7), (8, 15), (16, 31), (32, 10**6)]


def jobs_for(exp: str, quick: bool):
    seeds = range(2) if quick else range(5)
    if exp == "e1":
        hs = [0.1, 0.7] if quick else H_GRID
        for h, m, s in itertools.product(hs, MODELS, seeds):
            yield {"exp": "e1", "graph": f"csbm_h{h}", "h": h, "model": m, "seed": s, "beta": 0.0}
    elif exp == "e3":
        seeds = range(2) if quick else range(10)
        for b, m, s in itertools.product([0.0, 1.0, 2.0], MODELS, seeds):
            yield {"exp": "e3", "graph": "csbm_h0.7", "h": 0.7, "model": m, "seed": s, "beta": b}
    elif exp == "e4":
        names = ["Cora"] if quick else ["Cora", "CiteSeer", "PubMed", "chameleon", "squirrel", "actor"]
        seeds = range(2) if quick else range(10)    # seeds 5 to 9 were added after the first five (resumable)
        for d, b, m, s in itertools.product(names, [0.0, 1.0], MODELS, seeds):
            yield {"exp": "e4", "graph": d, "model": m, "seed": s, "beta": b}
    elif exp == "e5":   # depth test for P4 (docs/THEORY.md, section 3); pre-registered
        n_seeds = range(2) if quick else range(20)
        hs = [0.15] if quick else [0.10, 0.15, 0.70]
        for h, (m, L), s in itertools.product(hs, [("mlp", 2), ("gcn", 1), ("gcn", 2), ("gcn", 3)], n_seeds):
            yield {"exp": "e5", "graph": f"csbm_h{h}", "h": h, "model": m, "layers": L, "seed": s, "beta": 0.0}
    else:
        raise ValueError(exp)


def key(job):
    return (job["exp"], job["graph"], job["model"], job["seed"], job["beta"], job.get("layers", 2))


_GRAPH_CACHE: dict = {}


def get_graph(job):
    if job["exp"] == "e4":
        if job["graph"] not in _GRAPH_CACHE:
            from gnnrel.data.real import load_real
            _GRAPH_CACHE[job["graph"]] = load_real(job["graph"])
        return _GRAPH_CACHE[job["graph"]]
    # the graph instance varies with the seed: we average over graph *and* training randomness
    return make_csbm(homophily=job["h"], seed=job["seed"], **CSBM)


def run_job(job):
    torch.set_num_threads(1)
    t0 = time.time()
    data = get_graph(job)
    split = degree_biased_split(data.deg, beta=job["beta"], seed=job["seed"])
    layers = job.get("layers", 2)
    _, logits, info = train_node_classifier(data, split.train, split.val, job["model"], seed=job["seed"],
                                            num_layers=layers)
    overall, per_bin = point_metrics(data, split, logits)
    # keep logits + split so every conformal/calibration analysis can be redone without retraining
    ldir = os.path.join(ROOT, "results", "logits", job["exp"])
    os.makedirs(ldir, exist_ok=True)
    torch.save({"logits": logits.half(), "train": split.train, "val": split.val, "calib": split.calib,
                "test": split.test}, os.path.join(ldir, "{graph}_{model}_L{layers}_s{seed}_b{beta}.pt".format(**{"layers": layers, **job})))
    conf = [] if job["exp"] == "e5" else conformal_suite(data, split, logits, alpha=ALPHA, seed=job["seed"],
                           methods=("standard", "daps") if job["exp"] == "e1" else METHODS,
                           n_resamples=20, beta=job["beta"])
    extra = {}
    if job["exp"] == "e5":   # exploratory: accuracy by fixed degree groups (not pre-registered)
        te, pred = split.test, logits.argmax(1)
        extra["deg_groups"] = [{"lo": lo, "hi": hi, "n": int(m.sum()),
                                "acc": ((pred[te] == data.y[te])[m].float().mean().item() if m.any() else None)}
                               for lo, hi in DEG_GROUPS
                               for m in [(data.deg[te] >= lo) & (data.deg[te] <= hi)]]
    graph_stats = {"edge_hom": edge_homophily(data.edge_index, data.y),
                   "adj_hom": adjusted_homophily(data.edge_index, data.y, data.num_nodes),
                   "n_nodes": data.num_nodes, "n_edges": data.edge_index.size(1) // 2,
                   "calib_mean_deg": data.deg[split.calib].float().mean().item(),
                   "test_mean_deg": data.deg[split.test].float().mean().item()}
    return {**job, **extra, **graph_stats, **overall, **info, "per_bin": per_bin, "conformal": conf,
            "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--graphs", nargs="*", default=None, help="restrict e4 to these dataset names")
    args = ap.parse_args()
    os.makedirs(RAW, exist_ok=True)
    exps = ["e1", "e3", "e4", "e5"] if args.exp == "all" else [args.exp]
    for exp in exps:
        path = os.path.join(RAW, f"{exp}{'_quick' if args.quick else ''}.jsonl")
        done = set()
        if os.path.exists(path):
            with open(path) as f:
                done = {key(json.loads(l)) for l in f if l.strip()}
        todo = [j for j in jobs_for(exp, args.quick) if key(j) not in done
                and (args.graphs is None or exp != "e4" or j["graph"] in args.graphs)]
        # slow GAT jobs first so the pool tail is short
        todo.sort(key=lambda j: j["model"] != "gat")
        print(f"[{exp}] {len(todo)} jobs to run ({len(done)} already done)", flush=True)
        if exp == "e4":  # download once in the parent before forking workers
            from gnnrel.data.real import load_real
            for name in {j["graph"] for j in todo}:
                load_real(name)
        with get_context("fork").Pool(args.workers) as pool, open(path, "a") as f:
            for i, row in enumerate(pool.imap_unordered(run_job, todo), 1):
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(f"[{exp}] {i}/{len(todo)} {row['graph']} {row['model']}{row.get('layers', '')} s{row['seed']} "
                      f"b{row['beta']} acc={row['acc']:.3f} ({row['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
