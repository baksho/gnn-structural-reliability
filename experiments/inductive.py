"""E10: inductive versus transductive training, conformal coverage under hub-biased calibration (THEORY Part I).

    python experiments/inductive.py

For each graph, model and seed: one random 20/10/20/50 split. The model is trained (a) transductively on the full
graph and (b) inductively on the subgraph induced by the train and validation nodes, with identical settings, then
evaluated on the full graph. The calibration set is re-drawn under selection beta' in {0, 1, 2}, 20 draws, model fixed.
Rows go to results/raw/e10.jsonl (resumable).
"""
from __future__ import annotations

import itertools
import json
import os
import time

import torch

from gnnrel.data.csbm import GraphData, make_csbm
from gnnrel.data.real import load_real
from gnnrel.data.splits import degree_biased_split
from gnnrel.evaluate import conformal_suite, point_metrics
from gnnrel.train import train_node_classifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "raw", "e10.jsonl")
CSBM = dict(n=3000, num_classes=5, avg_degree=10.0, degree_tail=2.5, feature_dim=32, feature_snr=1.5)
GRAPHS = ["csbm_h0.7", "csbm_h0.7_n20000", "Cora", "CiteSeer", "chameleon", "squirrel"]
MODELS = ["mlp", "gcn", "sage"]
SEEDS = range(5)
BETAS = (0.0, 1.0, 2.0)
METHODS = ("standard", "mondrian", "weighted")


def get_graph(name, seed):
    if name.startswith("csbm"):
        kw = dict(CSBM)
        if name.endswith("n20000"):
            kw["n"] = 20000
        return make_csbm(homophily=0.7, seed=seed, **kw)
    return load_real(name)


def induced(data: GraphData, keep: torch.Tensor):
    """Subgraph on `keep` (sorted node ids) and the map old id -> new id (-1 if dropped)."""
    new_id = torch.full((data.num_nodes,), -1, dtype=torch.long)
    new_id[keep] = torch.arange(keep.numel())
    s, t = data.edge_index
    m = (new_id[s] >= 0) & (new_id[t] >= 0)
    x = data.x.index_select(0, keep) if data.x.is_sparse else data.x[keep]
    sub = GraphData(x=x, y=data.y[keep], edge_index=torch.stack([new_id[s[m]], new_id[t[m]]]),
                    num_classes=data.num_classes, name=data.name + "_train")
    return sub, new_id


def run(graph, model, seed, cache, train_kw=None, methods=METHODS):
    torch.set_num_threads(1)
    train_kw = train_kw or {}
    t0 = time.time()
    if cache.get("key") != (graph, seed if graph.startswith("csbm") else 0):
        cache["key"] = (graph, seed if graph.startswith("csbm") else 0)
        cache["data"] = get_graph(graph, seed)
    data = cache["data"]
    split = degree_biased_split(data.deg, beta=0.0, seed=seed)
    rows = []
    for mode in ("transductive", "inductive"):
        if mode == "transductive":
            _, logits, info = train_node_classifier(data, split.train, split.val, model, seed=seed, **train_kw)
        else:
            keep = torch.sort(torch.cat([split.train, split.val])).values
            sub, nid = induced(data, keep)
            net, _, info = train_node_classifier(sub, nid[split.train], nid[split.val], model, seed=seed, **train_kw)
            with torch.no_grad():
                logits = net(data.x, data.edge_index)
        overall, per_bin = point_metrics(data, split, logits)
        base = dict(graph=graph, model=model, seed=seed, mode=mode, acc=overall["acc"], ece_ts=overall["ece_ts"],
                    acc_bin0=per_bin[0]["acc"], acc_binlast=per_bin[-1]["acc"], best_epoch=info["best_epoch"])
        for beta in BETAS:
            cs = conformal_suite(data, split, logits, methods=methods, n_resamples=20, seed=seed, beta=beta)
            for meth in methods:
                r = [x for x in cs if x["method"] == meth]
                nb = max(int(k[7:]) for k in r[0] if k.startswith("cov_bin"))
                row = dict(base, beta=beta, method=meth, coverage=sum(x["coverage"] for x in r) / len(r),
                           size=sum(x["size"] for x in r) / len(r),
                           n_cal_bin0=sum(x["n_calib_low_bin"] for x in r) / len(r))
                for g in range(nb + 1):
                    row[f"cov_bin{g}"] = sum(x[f"cov_bin{g}"] for x in r) / len(r)
                rows.append(row)
    return rows, time.time() - t0


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            d = json.loads(l)
            done.add((d["graph"], d["model"], d["seed"]))
    cache = {}
    for graph, model, seed in itertools.product(GRAPHS, MODELS, SEEDS):
        if (graph, model, seed) in done:
            continue
        rows, sec = run(graph, model, seed, cache)
        with open(OUT, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"[e10] {graph} {model} s{seed} ({sec:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
