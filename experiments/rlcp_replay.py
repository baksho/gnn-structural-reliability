"""E16: replay of the E14/E15 pass (experiments/protocol.py) with RLCP added (THEORY Part N).

The protocol functions are reused unchanged; `eval_methods` is wrapped so that the four earlier methods consume the
shared random stream exactly as before and RLCP uses its own generator, seeded from the row's identity. The earlier
methods' fields must therefore reproduce the stored rows exactly: `experiments/analyze_rlcp.py` checks this first.

    python experiments/rlcp_replay.py [--part P --parts N]     # appends to results/raw/rlcp[.partP].jsonl, resumable
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import zlib

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol as proto  # noqa: E402
from gnnrel.conformal import evaluate_sets, predict_sets  # noqa: E402

ORIG_EVAL = proto.eval_methods


def eval_with_rlcp(S, y, deg, g5, g10, cal, te, gen, row):
    ORIG_EVAL(S, y, deg, g5, g10, cal, te, gen, row)
    ident = f"{row['file'].replace('_L2_', '_')}|{row['src']}|{row['sel']}|{row.get('beta')}|{row['draw']}"
    g = torch.Generator().manual_seed(zlib.crc32(ident.encode()))
    t0 = time.time()
    sets = predict_sets(S, y, cal, te, proto.ALPHA, "rlcp", g5, deg, gen=g)
    res = evaluate_sets(sets, y[te], g10[te])
    per = {k: v[0] for k, v in res["per_group"].items()}
    row["rlcp_cov"] = res["coverage"]
    row["rlcp_size"] = res["size"]
    row["rlcp_full"] = sets.all(1).float().mean().item()
    row["rlcp_bin"] = [per.get(k) for k in range(10)]
    row["rlcp_sec"] = time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    a = ap.parse_args()
    proto.eval_methods = eval_with_rlcp
    out = os.path.join(proto.ROOT, "results", "raw", "rlcp.jsonl" if a.parts == 1 else f"rlcp.part{a.part}.jsonl")
    done = set()
    if os.path.exists(out):
        import json
        for l in open(out):
            d = json.loads(l)
            if d["sel"] == "e14b":
                done.add(d["file"] + d["src"])
    cache, t0, k = {}, time.time(), 0
    for i, job in enumerate(proto.jobs()):
        if i % a.parts != a.part or job["file"] + job["src"] in done:
            continue
        with open(out, "a") as f:
            n = proto.one(job, cache, f)
        k += 1
        print(i, job["graph"], job["model"], job["seed"], n, f"{time.time() - t0:.0f}s", flush=True)
        if a.limit and k >= a.limit:
            break
