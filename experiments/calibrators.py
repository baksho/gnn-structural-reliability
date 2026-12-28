"""E7: temperature scaling versus CaGCN (and a per-degree-bin temperature control) on the saved base-model logits.

    python experiments/calibrators.py --src e1     # homophily sweep, no retraining needed
    python experiments/calibrators.py --src e4     # real benchmarks (also runs conformal sets, see below)

The base models are the ones trained by experiments/run.py; this script only re-calibrates their logits, so every
calibrator sees identical base predictions and the comparison is paired by construction. Pre-registered in
docs/THEORY.md, section 5. Rows are appended to results/raw/e7_<src>.jsonl and the script resumes where it stopped.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import get_context

import torch
import torch.nn.functional as F

from gnnrel.cagcn import fit_cagcn, fit_degree_temperature
from gnnrel.calibration import ece, fit_temperature
from gnnrel.conformal import degree_bins
from gnnrel.data.csbm import make_csbm
from gnnrel.data.splits import Split
from gnnrel.evaluate import conformal_suite

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw")
CSBM = dict(n=3000, num_classes=5, avg_degree=10.0, degree_tail=2.5, feature_dim=32, feature_snr=1.5)
ALPHA = 0.1
CALIBRATORS = ("raw", "ts", "cagcn", "degts")
CONFORMAL_METHODS = ("standard", "mondrian")


def _graph(src: str, name: str, h, seed: int):
    if src == "e1":
        return make_csbm(homophily=h, seed=seed, **CSBM)
    from gnnrel.data.real import load_real
    return load_real(name)


def calibrated_logits(data, split, logits, seed):
    """All calibrators fitted on the validation nodes only."""
    T = fit_temperature(logits[split.val], data.y[split.val])
    _, cag = fit_cagcn(logits, data.edge_index, data.y, split.val, seed=seed)
    groups = degree_bins(data.deg, 5)
    return {"raw": logits, "ts": logits / T, "cagcn": cag, "degts": fit_degree_temperature(logits, data.y, split.val, groups)}


def run_one(job):
    torch.set_num_threads(1)
    t0 = time.time()
    src, name, model, seed, beta, h = job["src"], job["graph"], job["model"], job["seed"], job["beta"], job.get("h")
    fn = job["file"]   # E1 and the first E4 logits were saved before the depth option added "_L2" to the name
    blob = torch.load(os.path.join(ROOT, "results", "logits", src, fn))
    logits = blob["logits"].float()
    data = _graph(src, name, h, seed)
    split = Split(blob["train"], blob["val"], blob["calib"], blob["test"])
    y, te = data.y, split.test
    groups = degree_bins(data.deg, 5)
    out = {}
    for cal, lg in calibrated_logits(data, split, logits, seed).items():
        p = lg.softmax(1)
        bins = []
        for b in torch.unique(groups).tolist():
            m = te[groups[te] == b]
            if m.numel():
                bins.append({"bin": b, "n": int(m.numel()), "acc": (p[m].argmax(1) == y[m]).float().mean().item(),
                             "conf": p[m].max(1).values.mean().item(), "ece": ece(p[m], y[m]),
                             "nll": F.nll_loss(p[m].clamp_min(1e-12).log(), y[m]).item()})
        entry = {"acc": (p[te].argmax(1) == y[te]).float().mean().item(), "ece": ece(p[te], y[te]),
                 "nll": F.nll_loss(p[te].clamp_min(1e-12).log(), y[te]).item(), "conf": p[te].max(1).values.mean().item(),
                 "per_bin": bins}
        if src == "e4" and cal in ("ts", "cagcn", "degts"):
            entry["conformal"] = conformal_suite(data, split, lg, alpha=ALPHA, seed=seed, methods=CONFORMAL_METHODS,
                                                 n_resamples=20, beta=beta, probs=p)
        out[cal] = entry
    return {"src": src, "graph": name, "h": h, "model": model, "seed": seed, "beta": beta, "cal": out,
            "seconds": time.time() - t0}


def jobs(src: str):
    d = os.path.join(ROOT, "results", "logits", src)
    for fn in sorted(os.listdir(d)):
        stem = fn[:-3]
        g_m, _, rest = stem.rpartition("_s")
        g_m = g_m[:-3] if g_m.endswith("_L2") else g_m
        seed_s, _, beta_s = rest.partition("_b")
        name, _, model = g_m.rpartition("_")
        job = {"src": src, "graph": name, "model": model, "seed": int(seed_s), "beta": float(beta_s), "file": fn}
        if src == "e1":
            job["h"] = float(name.replace("csbm_h", ""))
        yield job


def key(j):
    return (j["graph"], j["model"], j["seed"], j["beta"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, choices=["e1", "e4"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--graphs", nargs="*", default=None, help="restrict to these graph names")
    args = ap.parse_args()
    os.makedirs(RAW, exist_ok=True)
    path = os.path.join(RAW, f"e7_{args.src}.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {key(json.loads(l)) for l in f if l.strip()}
    todo = [j for j in jobs(args.src) if key(j) not in done and (args.graphs is None or j["graph"] in args.graphs)]
    print(f"[e7:{args.src}] {len(todo)} jobs ({len(done)} done)", flush=True)
    if args.src == "e4":
        from gnnrel.data.real import load_real
        for g in {j["graph"] for j in todo}:
            load_real(g)
    with get_context("fork").Pool(args.workers) as pool, open(path, "a") as f:
        for i, row in enumerate(pool.imap_unordered(run_one, todo), 1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            c = row["cal"]
            print(f"[e7:{args.src}] {i}/{len(todo)} {row['graph']} {row['model']} s{row['seed']} b{row['beta']} "
                  f"ece ts={c['ts']['ece']:.3f} cagcn={c['cagcn']['ece']:.3f} degts={c['degts']['ece']:.3f} "
                  f"({row['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
