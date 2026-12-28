"""Scores I-1 ... I-5 (docs/THEORY.md, Part I) from results/raw/e10.jsonl."""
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
    d = pd.DataFrame([json.loads(l) for l in open(os.path.join(ROOT, "results/raw/e10.jsonl"))])
    binc = sorted([c for c in d.columns if c.startswith("cov_bin")], key=lambda c: int(c[7:]))
    d["cov_lo"] = d.cov_bin0
    d["cov_hi"] = d[binc].ffill(axis=1).iloc[:, -1]
    s = d[d.method == "standard"]
    r0 = s[s.beta == 0.0].set_index(["graph", "model", "seed", "mode"])
    s = s.join(r0[["cov_lo", "cov_hi"]].rename(columns={"cov_lo": "lo0", "cov_hi": "hi0"}), on=["graph", "model", "seed", "mode"])
    s["gap"] = s.coverage - 0.9
    s["short"] = s.lo0 - s.cov_lo
    md = ["# E10: inductive versus transductive (Part I)\n"]
    cell = s.groupby(["graph", "model", "mode", "beta"]).agg(acc=("acc", "mean"), cov=("coverage", "mean"), gap=("gap", "mean"),
                                                             gap_ci=("gap", ci95), lo0=("lo0", "mean"), hi0=("hi0", "mean"),
                                                             short=("short", "mean"), cov_lo=("cov_lo", "mean"),
                                                             n0=("n_cal_bin0", "mean"), n=("seed", "nunique")).reset_index()
    cell["dc0"] = cell.hi0 - cell.lo0
    cell.to_csv(os.path.join(ROOT, "results/e10_inductive_cells.csv"), index=False)
    ind = cell[cell["mode"] == "inductive"]
    # I-1
    i1 = ind[ind.beta == 0.0]
    bad = i1[(i1["cov"] - 0.9).abs() > 0.01]
    md.append(f"## I-1 marginal coverage at β' = 0 within 0.90 ± 0.01 (inductive)\n\nViolations: **{len(bad)}/{len(i1)}** cells.\n")
    if len(bad):
        md.append(bad[["graph", "model", "cov"]].round(3).to_markdown(index=False) + "\n")
    # I-2
    g = ind[ind.beta.isin([1.0, 2.0]) & (ind.dc0.abs() > 0.02)].copy()
    g["sig"] = g.gap.abs() > g.gap_ci
    g["agree"] = np.sign(g.gap) == -np.sign(g.dc0)
    t = g[g.sig]
    md.append(f"## I-2 sign rule\n\nQualifying cells {len(g)}, significant {len(t)}, agreeing **{int(t.agree.sum())}/{len(t)}**.\n")
    if len(t) and (~t.agree).any():
        md.append(t[~t.agree][["graph", "model", "beta", "dc0", "gap", "gap_ci"]].round(3).to_markdown(index=False) + "\n")
    # I-3
    q = ind[(ind.graph == "squirrel") & (ind.beta == 1.0) & ind.model.isin(["gcn", "sage"])]
    md.append("## I-3 Squirrel bin-0 shortfall at β' = 1 (need ≥ 0.015)\n\n" + q[["model", "short", "dc0", "gap", "acc"]].round(3).to_markdown(index=False) + "\n")
    # I-4
    m = d[(d.method == "mondrian") & (d.beta == 1.0) & (d["mode"] == "inductive") & (d.n_cal_bin0 >= 30)]
    mm = m.groupby(["graph", "model"]).agg(cov_lo=("cov_lo", "mean"), n0=("n_cal_bin0", "mean")).reset_index()
    badm = mm[(mm.cov_lo - 0.9).abs() > 0.02]
    md.append(f"## I-4 Mondrian bin-0 within 0.02 of 0.90 at β' = 1 (cells with ≥ 30 bin-0 calibration nodes)\n\nViolations: **{len(badm)}/{len(mm)}**.\n")
    if len(badm):
        md.append(badm.round(3).to_markdown(index=False) + "\n")
    # I-5
    a = cell[cell.beta == 0.0].pivot_table(index=["graph", "model"], columns="mode", values="acc")
    a["ind − trans"] = a.inductive - a.transductive
    dc = cell[cell.beta == 0.0].pivot_table(index=["graph", "model"], columns="mode", values="dc0")
    a["Δc trans"], a["Δc ind"] = dc.transductive, dc.inductive
    flips = int((np.sign(dc.transductive) != np.sign(dc.inductive)).sum())
    md.append(f"## I-5 descriptive\n\nSign of Δc differs between settings in {flips}/{len(dc)} graph × model cells.\n\n" + a.round(3).reset_index().to_markdown(index=False) + "\n")
    # headline
    h = cell[cell.beta == 1.0].pivot_table(index=["graph", "model"], columns="mode", values=["short", "gap"]).round(3)
    md.append("## Bin-0 shortfall and marginal gap at β' = 1\n\n" + h.reset_index().to_markdown(index=False) + "\n")
    open(os.path.join(ROOT, "results/e10_inductive.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
