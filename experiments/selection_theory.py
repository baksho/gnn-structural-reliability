"""E8: dose-response of calibration-label selection and check of THEORY Part G (G-1 ... G-4).

Models trained under a random split (beta = 0, files *_b0.0.pt) are held fixed; the calibration set is re-drawn
from the calib+test pool with selection P ~ (deg+1)^beta', beta' in BETAS, N_DRAWS times. For every draw we record
standard and Mondrian-by-degree-bin coverage, the total variation distance between the calibration and test
degree-bin distributions and the spread R of per-bin test coverage of the standard method.

    python experiments/selection_theory.py            # appends to results/raw/e8.jsonl, resumable
Pre-registered in docs/THEORY.md, Part G.
"""
from __future__ import annotations

import json
import os
import re

import torch

from gnnrel.calibration import fit_temperature
from gnnrel.conformal import degree_bins, predict_sets, evaluate_sets, score_matrix
from gnnrel.data.csbm import make_csbm
from gnnrel.data.real import load_real
from gnnrel.data.splits import Split, resample_calib_test

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "raw", "e8.jsonl")
BETAS = (0.0, 0.25, 0.5, 1.0, 2.0)
N_DRAWS = 20
ALPHA = 0.1
CSBM = dict(n=3000, num_classes=5, avg_degree=10.0, degree_tail=2.5, feature_dim=32, feature_snr=1.5)


def jobs():
    out = []
    for fn in sorted(os.listdir(os.path.join(ROOT, "results/logits/e4"))):
        m = re.fullmatch(r"(.+?)_(gcn|sage|gat|mlp)(?:_L2)?_s(\d+)_b0\.0\.pt", fn)
        if m:
            out.append(dict(src="e4", graph=m[1], model=m[2], seed=int(m[3]), file=fn))
    for fn in sorted(os.listdir(os.path.join(ROOT, "results/logits/e3"))):
        m = re.fullmatch(r"csbm_h0\.7_(gcn|sage|gat|mlp)(?:_L2)?_s(\d+)_b0\.0\.pt", fn)
        if m:
            out.append(dict(src="e3", graph="csbm_h0.7", model=m[1], seed=int(m[2]), file=fn))
    return out


def one(job, cache):
    torch.set_num_threads(1)
    blob = torch.load(os.path.join(ROOT, "results/logits", job["src"], job["file"]))
    key = (job["graph"], job["seed"] if job["src"] == "e3" else 0)
    if key not in cache:
        cache.clear()
        cache[key] = make_csbm(homophily=0.7, seed=job["seed"], **CSBM) if job["src"] == "e3" else load_real(job["graph"])
    data = cache[key]
    split = Split(blob["train"], blob["val"], blob["calib"], blob["test"])
    logits = blob["logits"].float()
    T = fit_temperature(logits[split.val], data.y[split.val])
    probs = torch.softmax(logits / T, 1)
    gen = torch.Generator().manual_seed(job["seed"])
    S = score_matrix(probs, "aps", gen)
    groups = degree_bins(data.deg, 5)
    B = int(groups.max()) + 1
    pool = torch.cat([split.calib, split.test])
    frac = split.calib.numel() / pool.numel()
    rows = []
    for beta in BETAS:
        for r in range(N_DRAWS):
            cal, te = resample_calib_test(pool, frac, gen, data.deg, beta)
            share_c = torch.bincount(groups[cal], minlength=B).float() / cal.numel()
            share_t = torch.bincount(groups[te], minlength=B).float() / te.numel()
            tv = 0.5 * (share_c - share_t).abs().sum().item()
            row = dict(job, beta=beta, draw=r, tv=tv, n_cal_bin0=int((groups[cal] == 0).sum()))
            for meth in ("standard", "mondrian"):
                sets = predict_sets(S, data.y, cal, te, ALPHA, meth, groups, data.deg)
                res = evaluate_sets(sets, data.y[te], groups[te])
                covs = {g: v[0] for g, v in res["per_group"].items()}
                row[f"{meth}_cov"] = res["coverage"]
                row[f"{meth}_size"] = res["size"]
                row[f"{meth}_bin"] = [covs.get(g) for g in range(B)]
                row[f"{meth}_R"] = max(covs.values()) - min(covs.values())
            # inclusion-probability monotonicity (A2) check: share of pool in each bin that was selected
            pool_bin = torch.bincount(groups[pool], minlength=B).float()
            sel_bin = torch.bincount(groups[cal], minlength=B).float()
            row["incl_prob_bin"] = (sel_bin / pool_bin.clamp(min=1)).tolist()
            rows.append(row)
    return rows


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            d = json.loads(l)
            done.add(d["file"] + d["src"])
    cache = {}
    for i, job in enumerate(jobs()):
        if job["file"] + job["src"] in done:
            continue
        rows = one(job, cache)
        with open(OUT, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(i, job["graph"], job["model"], job["seed"], flush=True)
