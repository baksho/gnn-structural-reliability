"""Scores H-5 ... H-8 (docs/THEORY.md, Part H) from results/raw/e6r.jsonl. Selection uses validation data only."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ci95(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")


def main():
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "results/raw/e6r.jsonl"))]
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "per_bin"} | {
        "ece_bin0": r["per_bin"][0]["ece_ts"], "ece_binlast": r["per_bin"][-1]["ece_ts"]} for r in rows])
    df = df.rename(columns={"drop": "dropout"})
    df["conf_minus_acc"] = df.mean_conf_raw - df.acc
    keys = ["graph", "model", "seed"]
    default = df[(df.wd == 5e-4) & (df.dropout == 0.5)]
    tuned = df.sort_values(["val_acc", "val_nll"], ascending=[False, True]).groupby(keys).head(1)
    out = pd.concat([default.assign(sel="default"), tuned.assign(sel="tuned")])
    out.to_csv(os.path.join(ROOT, "results/e6r_selected.csv"), index=False)
    md = ["# E6R: tuning on real graphs (Part H)\n",
          f"Seeds per cell: {df.groupby(['graph','model']).seed.nunique().min()} (MLP, GCN, SAGE) / GAT fewer. Selection: validation accuracy (ties by validation NLL). "
          "Means over seeds; Δ = tuned − default, paired by seed.\n"]
    g = out.groupby(["graph", "model", "sel"]).agg(acc=("acc", "mean"), ece_ts=("ece_ts", "mean"), cma=("conf_minus_acc", "mean"),
                                                   ece0=("ece_bin0", "mean"), eceL=("ece_binlast", "mean"),
                                                   cov_b1=("standard_cov_b1", "mean"), bin0_b1=("standard_bin0_b1", "mean"),
                                                   bin0_b0=("standard_bin0_b0", "mean"), mon_bin0_b1=("mondrian_bin0_b1", "mean"),
                                                   n=("seed", "nunique")).round(3).reset_index()
    md.append(g.to_markdown(index=False) + "\n")
    t = out[out.sel == "tuned"].set_index(keys)
    d = out[out.sel == "default"].set_index(keys)
    t = t.loc[d.index.intersection(t.index)]
    d = d.loc[t.index]
    delta = (t.acc - d.acc).groupby(["graph", "model"]).agg(["mean", ci95, "max"])
    md.append("## Accuracy gain from tuning (tuned − default)\n\n" + delta.round(3).reset_index().to_markdown(index=False) + "\n")
    # H-5
    res = []
    for graph in sorted(set(out.graph)):
        def diff(sel):
            q = out[(out.graph == graph) & (out.sel == sel)].pivot_table(index="seed", columns="model", values="acc")
            return (q["gcn"] - q["mlp"]).mean()
        a, b = diff("default"), diff("tuned")
        res.append((graph, a, b, np.sign(a) == np.sign(b)))
    r5 = pd.DataFrame(res, columns=["graph", "GCN−MLP default", "GCN−MLP tuned", "same sign"]).round(3)
    md.append(f"## H-5 sign of GCN − MLP\n\nSame sign on {int(r5['same sign'].sum())}/{len(r5)} graphs.\n\n" + r5.to_markdown(index=False) + "\n")
    # H-6
    nm = delta.drop("gat", level="model", errors="ignore")
    big = nm[nm["mean"] >= 0.03]
    md.append(f"## H-6 gain below 0.03 (all but GAT)\n\nCells with mean gain ≥ 0.03: {len(big)} of {len(nm)}.\n\n" + (big.round(3).reset_index().to_markdown(index=False) if len(big) else "none") + "\n")
    # H-7
    gc = out[out.model == "gcn"].assign(gapece=lambda x: x.ece_bin0 - x.ece_binlast)
    s = gc.groupby(["graph", "sel"]).gapece.mean().unstack()
    s["same sign"] = np.sign(s["default"]) == np.sign(s["tuned"])
    md.append(f"## H-7 sign of ECE(lowest bin) − ECE(highest bin), GCN\n\nSame sign on {int(s['same sign'].sum())}/{len(s)} graphs (needs ≥ 3 of 4).\n\n" + s.round(3).reset_index().to_markdown(index=False) + "\n")
    # H-8
    c = gc.groupby(["graph", "sel"]).standard_bin0_b1.mean().unstack()
    c["abs diff"] = (c.tuned - c.default).abs()
    c["within 0.01"] = c["abs diff"] <= 0.01
    md.append(f"## H-8 bin-0 coverage of standard CP at β' = 1, GCN\n\nWithin 0.01 of the default on {int(c['within 0.01'].sum())}/{len(c)} graphs; Squirrel tuned bin-0 coverage: {c.loc['squirrel','tuned'] if 'squirrel' in c.index else float('nan'):.3f} (needs ≤ 0.885).\n\n" + c.round(3).reset_index().to_markdown(index=False) + "\n")
    open(os.path.join(ROOT, "results/e6r_tuning.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
