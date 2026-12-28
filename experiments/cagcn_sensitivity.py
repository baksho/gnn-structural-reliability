"""E7b: is CaGCN's result an artefact of the training details the paper leaves open?

Re-fits CaGCN on the saved GCN logits with a grid over learning rate, epochs and dropout (the three settings the paper
does not state) and reports test ECE next to temperature scaling. Exploratory, not pre-registered.

    python experiments/cagcn_sensitivity.py
"""
from __future__ import annotations

import itertools
import json
import os

import numpy as np
import pandas as pd
import torch

from gnnrel.cagcn import fit_cagcn
from gnnrel.calibration import ece, fit_temperature
from gnnrel.data.splits import Split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRAPHS = ["Cora", "CiteSeer", "squirrel", "chameleon"]
GRID = list(itertools.product([0.001, 0.01], [50, 200, 500], [0.0, 0.5]))   # lr, epochs, dropout


def main():
    from gnnrel.data.real import load_real
    torch.set_num_threads(1)
    rows = []
    for g in GRAPHS:
        data = load_real(g)
        for seed in range(5):
            fn = next(f for f in os.listdir(os.path.join(ROOT, "results/logits/e4"))
                      if f.startswith(f"{g}_gcn_") and f.endswith(f"_s{seed}_b0.0.pt"))
            blob = torch.load(os.path.join(ROOT, "results/logits/e4", fn))
            lg = blob["logits"].float()
            sp = Split(blob["train"], blob["val"], blob["calib"], blob["test"])
            te = sp.test
            T = fit_temperature(lg[sp.val], data.y[sp.val])
            rows.append({"graph": g, "seed": seed, "cfg": "ts", "ece": ece((lg / T)[te].softmax(1), data.y[te])})
            for lr, ep, dr in GRID:
                _, out = fit_cagcn(lg, data.edge_index, data.y, sp.val, lr=lr, epochs=ep, p_drop=dr, seed=seed)
                rows.append({"graph": g, "seed": seed, "cfg": f"lr{lr}_ep{ep}_dr{dr}", "ece": ece(out[te].softmax(1), data.y[te])})
        print("done", g, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "results", "e7b_cagcn_sensitivity.csv"), index=False)
    m = df.groupby(["graph", "cfg"]).ece.mean().unstack("graph")
    ts = m.loc["ts"]
    lines = ["# E7b: CaGCN sensitivity to learning rate, epochs and dropout (GCN base model, β = 0, 5 seeds, test ECE)\n",
             "| config | " + " | ".join(GRAPHS) + " |", "|---|" + "---|" * len(GRAPHS)]
    for cfg in ["ts"] + [f"lr{lr}_ep{ep}_dr{dr}" for lr, ep, dr in GRID]:
        lines.append(f"| {cfg} | " + " | ".join(f"{m.loc[cfg, g]:.3f}" for g in GRAPHS) + " |")
    best = m.drop(index="ts").min()
    lines.append("| best CaGCN config (oracle, picked on test; optimistic) | " + " | ".join(f"{best[g]:.3f}" for g in GRAPHS) + " |")
    open(os.path.join(ROOT, "results", "e7b_cagcn_sensitivity.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
