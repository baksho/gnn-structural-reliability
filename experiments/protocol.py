"""E14 and E15 in one pass over the stored E3/E4 logits (THEORY Parts L and M).

For every stored model (seeds 0-4) and every selection strength beta' the calibration set is re-drawn from the
calib+test pool (hub-biased successive sampling, as in E8). Per draw we record
  * the label-free audit (mean log-degree difference, z, p);
  * standard, Mondrian-5, degwindow and weighted_fine: marginal coverage, mean set size, full-set rate and
    coverage in 10 degree-quantile evaluation bins;
  * E14a: the calibration-only post-stratified prediction of test coverage with K = 2, 5, 10, 20 groups and with
    exact-degree strata, next to the observed test coverage of standard CP.
E14b (within-bin Spearman of log-degree and score, first draw at beta' = 0) and E14c (random-walk crawl labelling,
five graphs x MLP/GCN) are written to the same file with sel = "crawl".

    python experiments/protocol.py [--limit N]        # appends to results/raw/protocol.jsonl, resumable
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time

import torch
from scipy.stats import spearmanr

from gnnrel.audit import poststrat_coverage, selection_audit
from gnnrel.calibration import fit_temperature
from gnnrel.conformal import (conformal_quantile, degree_bins, degree_strata, evaluate_sets, predict_sets,
                              score_matrix)
from gnnrel.data.csbm import make_csbm
from gnnrel.data.real import load_real
from gnnrel.data.splits import Split, build_csr, crawl_calibration, resample_calib_test

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "raw", "protocol.jsonl")
BETAS = (0.0, 0.5, 1.0, 2.0)
N_DRAWS = 20
N_CRAWL = 10
SEEDS = range(5)
ALPHA = 0.1
METHODS = ("standard", "mondrian", "degwindow", "weighted_fine")
CRAWL_GRAPHS = ("cora", "citeseer", "pubmed", "chameleon", "squirrel")      # compared lower-case
CRAWL_MODELS = ("gcn", "mlp")
CSBM = dict(n=3000, num_classes=5, avg_degree=10.0, degree_tail=2.5, feature_dim=32, feature_snr=1.5)
KS = (2, 5, 10, 20)


def jobs():
    out = []
    for fn in sorted(os.listdir(os.path.join(ROOT, "results/logits/e4"))):
        m = re.fullmatch(r"(.+?)_(gcn|sage|gat|mlp)(?:_L2)?_s(\d+)_b0\.0\.pt", fn)
        if m and int(m[3]) in SEEDS:
            out.append(dict(src="e4", graph=m[1], model=m[2], seed=int(m[3]), file=fn))
    for fn in sorted(os.listdir(os.path.join(ROOT, "results/logits/e3"))):
        m = re.fullmatch(r"csbm_h0\.7_(gcn|sage|gat|mlp)(?:_L2)?_s(\d+)_b0\.0\.pt", fn)
        if m and int(m[2]) in SEEDS:
            out.append(dict(src="e3", graph="csbm_h0.7", model=m[1], seed=int(m[2]), file=fn))
    return out


def eval_methods(S, y, deg, g5, g10, cal, te, gen, row):
    for meth in METHODS:
        sets = predict_sets(S, y, cal, te, ALPHA, meth, g5, deg, gen=gen)
        res = evaluate_sets(sets, y[te], g10[te])
        per = {g: v[0] for g, v in res["per_group"].items()}
        row[f"{meth}_cov"] = res["coverage"]
        row[f"{meth}_size"] = res["size"]
        row[f"{meth}_full"] = sets.all(1).float().mean().item()
        row[f"{meth}_bin"] = [per.get(g) for g in range(10)]
        if meth == "mondrian":
            p5 = evaluate_sets(sets, y[te], g5[te])["per_group"]
            row["mondrian_bin5"] = [p5[g][0] if g in p5 else None for g in range(5)]
        if meth == "standard":
            p5 = evaluate_sets(sets, y[te], g5[te])["per_group"]
            row["standard_bin5"] = [p5[g][0] if g in p5 else None for g in range(5)]


def poststrat_all(S, y, deg, cal, te, g5, row):
    cal_s = S[cal, y[cal]]
    q = conformal_quantile(cal_s, ALPHA)
    hit = cal_s <= q
    row["cal_cov"] = hit.float().mean().item()
    pred = {"1": row["cal_cov"]}
    for K in KS:
        g = g5 if K == 5 else degree_bins(deg, K)
        pred[str(K)] = poststrat_coverage(hit, g[cal], g[te], K)
    st = degree_strata(deg, cal, 20)
    pred["strata"] = poststrat_coverage(hit, st[cal], st[te], int(st.max()) + 1)
    row["pred"] = pred


def one(job, cache, out_f, only_crawl=False):
    torch.set_num_threads(1)
    blob = torch.load(os.path.join(ROOT, "results/logits", job["src"], job["file"]))
    key = (job["graph"], job["seed"] if job["src"] == "e3" else 0)
    if key not in cache:
        cache.clear()
        cache[key] = (make_csbm(homophily=0.7, seed=job["seed"], **CSBM) if job["src"] == "e3"
                      else load_real(job["graph"]))
    data = cache[key]
    split = Split(blob["train"], blob["val"], blob["calib"], blob["test"])
    logits = blob["logits"].float()
    T = fit_temperature(logits[split.val], data.y[split.val])
    probs = torch.softmax(logits / T, 1)
    gen = torch.Generator().manual_seed(job["seed"])
    S = score_matrix(probs, "aps", gen)
    g5, g10 = degree_bins(data.deg, 5), degree_bins(data.deg, 10)
    pool = torch.cat([split.calib, split.test])
    frac = split.calib.numel() / pool.numel()
    n = 0

    def emit(row):
        nonlocal n
        out_f.write(json.dumps(row) + "\n")
        n += 1

    # E14b: within-bin dependence of the true-label score on log-degree, one draw at beta' = 0
    cal0, te0 = resample_calib_test(pool, frac, gen, data.deg, 0.0)
    s0, ld0, b0 = S[cal0, data.y[cal0]], torch.log1p(data.deg[cal0].double()), g5[cal0]
    rho = []
    for g in range(5):
        m = b0 == g
        rho.append(float(spearmanr(ld0[m].numpy(), s0[m].numpy())[0]) if int(m.sum()) >= 30 else None)
    if not only_crawl:
        emit(dict(job, sel="e14b", rho_bin=rho))

    for beta in () if only_crawl else BETAS:
        for r in range(N_DRAWS):
            cal, te = resample_calib_test(pool, frac, gen, data.deg, beta)
            row = dict(job, sel="beta", beta=beta, draw=r, n_cal=int(cal.numel()),
                       audit=selection_audit(data.deg, cal, te))
            eval_methods(S, data.y, data.deg, g5, g10, cal, te, gen, row)
            poststrat_all(S, data.y, data.deg, cal, te, g5, row)
            emit(row)

    if job["graph"].lower() in CRAWL_GRAPHS and job["model"] in CRAWL_MODELS:
        csr = build_csr(data.edge_index, data.num_nodes)
        for r in range(N_CRAWL):
            cal, te = crawl_calibration(csr, pool, int(cal0.numel()), seed=1000 * job["seed"] + r)
            row = dict(job, sel="crawl", draw=r, n_cal=int(cal.numel()),
                       audit=selection_audit(data.deg, cal, te))
            eval_methods(S, data.y, data.deg, g5, g10, cal, te, gen, row)
            poststrat_all(S, data.y, data.deg, cal, te, g5, row)
            emit(row)
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--crawl-for", nargs="*", default=None,
                    help="append only crawl rows for these (lower-case) graphs; used to repair a run")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    a = ap.parse_args()
    out = OUT if a.parts == 1 else OUT.replace(".jsonl", f".part{a.part}.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = set()
    if os.path.exists(out):
        for l in open(out):
            d = json.loads(l)
            if d["sel"] == "e14b":
                done.add(d["file"] + d["src"])
    cache, t0, k = {}, time.time(), 0
    for i, job in enumerate(jobs()):
        if a.crawl_for is not None:
            if job["graph"].lower() in a.crawl_for and job["model"] in CRAWL_MODELS:
                with open(out, "a") as f:
                    n = one(job, cache, f, only_crawl=True)
                print(i, job["graph"], job["model"], job["seed"], n, flush=True)
            continue
        if i % a.parts != a.part or job["file"] + job["src"] in done:
            continue
        with open(out, "a") as f:
            n = one(job, cache, f)
        k += 1
        print(i, job["graph"], job["model"], job["seed"], n, f"{time.time() - t0:.0f}s", flush=True)
        if a.limit and k >= a.limit:
            break
