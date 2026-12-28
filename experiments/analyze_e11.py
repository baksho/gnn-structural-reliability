"""Scores J-1 ... J-5 (docs/THEORY.md, Part J) from results/raw/e11_p*.jsonl, and summarises E12."""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ci_t(x):
    x = np.asarray(x, float)
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


def main():
    d = pd.DataFrame([json.loads(l) for f in sorted(glob.glob(os.path.join(ROOT, "results/raw/e11_p*.jsonl"))) for l in open(f)])
    binc = sorted([c for c in d.columns if c.startswith("cov_bin") and d[c].notna().any()], key=lambda c: int(c[7:]))
    d["cov_lo"], d["cov_hi"] = d.cov_bin0, d[binc].ffill(axis=1).iloc[:, -1]
    s = d[d.method == "standard"].copy()
    r0 = s[s.beta == 0.0].set_index(["model", "seed", "mode"])
    s = s.join(r0[["cov_lo", "cov_hi"]].rename(columns={"cov_lo": "lo0", "cov_hi": "hi0"}), on=["model", "seed", "mode"])
    s["gap"], s["short"], s["dc"] = s.coverage - 0.9, s.lo0 - s.cov_lo, s.hi0 - s.lo0
    cell = s.groupby(["model", "mode", "beta"]).agg(acc=("acc", "mean"), cov=("coverage", "mean"), gap=("gap", "mean"), gap_ci=("gap", ci_t),
                                                    short=("short", "mean"), dc0=("dc", "mean"), n0=("n_cal_bin0", "mean"),
                                                    best_epoch=("best_epoch", "mean"), n=("seed", "nunique")).reset_index()
    cell.to_csv(os.path.join(ROOT, "results/e11_arxiv_cells.csv"), index=False)
    md = ["# E11: ogbn-arxiv (Part J)\n", f"Seeds: {int(cell.n.min())}. Intervals: t distribution. Training cap 200 epochs; mean best epoch listed.\n",
          "## Accuracy, coverage, bin-0 shortfall and gap by selection exponent\n", cell.round(3).to_markdown(index=False) + "\n"]
    c0 = cell[cell.beta == 0.0]
    bad = c0[(c0["cov"] - 0.9).abs() > 0.01]
    md.append(f"## J-1 marginal coverage at β' = 0 within 0.90 ± 0.01\n\nViolations: **{len(bad)}/{len(c0)}**.\n")
    g = cell[cell.beta.isin([1.0, 2.0]) & (cell.dc0.abs() > 0.02)].copy()
    g["sig"] = g.gap.abs() > g.gap_ci
    g["agree"] = np.sign(g.gap) == -np.sign(g.dc0)
    t = g[g.sig]
    md.append(f"## J-2 sign rule\n\nQualifying cells (|Δc| > 0.02, β' ∈ {{1, 2}}): {len(g)}; significant: {len(t)}; agreeing: **{int(t.agree.sum())}/{len(t)}**." + (" (Untested if 0 qualify.)" if len(t) == 0 else "") + "\n")
    c1 = cell[cell.beta == 1.0]
    md.append(f"## J-3 bin-0 shortfall at β' = 1 below 0.015\n\nCells at or above 0.015: **{int((c1.short >= 0.015).sum())}/{len(c1)}**.\n\n" + c1[["model", "mode", "short", "gap", "n0"]].round(3).to_markdown(index=False) + "\n")
    m = d[(d.method == "mondrian") & (d.beta <= 2.0)].groupby(["model", "mode", "beta"]).cov_lo.mean().reset_index()
    badm = m[(m.cov_lo - 0.9).abs() > 0.02]
    md.append(f"## J-4 Mondrian bin-0 within 0.02 of 0.90 (β' ≤ 2)\n\nViolations: **{len(badm)}/{len(m)}**.\n" + (badm.round(3).to_markdown(index=False) + "\n" if len(badm) else ""))
    dc = cell[cell.beta == 0.0].pivot_table(index="model", columns="mode", values="dc0")
    same = int((np.sign(dc.transductive) == np.sign(dc.inductive)).sum())
    md.append(f"## J-5 sign of Δc same in both settings\n\n{same}/{len(dc)} models.\n\n" + dc.round(3).reset_index().to_markdown(index=False) + "\n")
    f12 = os.path.join(ROOT, "results/raw/e12.json")
    if os.path.exists(f12):
        r = json.load(open(f12))
        md.append("## E12 (time split, descriptive)\n\nβ̂ of P(labelled) ∝ (deg+1)^β against all papers: " + ", ".join(f"{k} {v:.2f}" for k, v in r["beta_hat"].items()) +
                  "; mean degree: " + ", ".join(f"{k} {v:.1f}" for k, v in r["mean_degree"].items()) + f". GCN test accuracy (2019+): {r['accuracy_test']:.3f}.\n")
        rows = pd.DataFrame(r["conformal"])
        cols = ["method", "coverage", "size"] + [c for c in rows.columns if c.startswith("cov_bin") or c.startswith("n_bin")]
        md.append(rows[cols].round(3).to_markdown(index=False) + "\n")
    open(os.path.join(ROOT, "results/e11_arxiv.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
