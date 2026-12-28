"""Scores the pre-registered predictions G-1 ... G-4 (docs/THEORY.md, Part G) from results/raw/e8.jsonl."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALPHA = 0.1


def load():
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "results/raw/e8.jsonl"))]
    recs = []
    for r in rows:
        sb, mb = r["standard_bin"], r["mondrian_bin"]
        recs.append(dict(src=r["src"], graph=r["graph"], model=r["model"], seed=r["seed"], beta=r["beta"], draw=r["draw"],
                         tv=r["tv"], R=r["standard_R"], std_cov=r["standard_cov"], mon_cov=r["mondrian_cov"],
                         std_lo=sb[0], std_hi=[v for v in sb if v is not None][-1],
                         mon_lo=mb[0], n_cal_bin0=r["n_cal_bin0"],
                         incl=r["incl_prob_bin"], size_std=r["standard_size"], size_mon=r["mondrian_size"]))
    return pd.DataFrame(recs)


def ci95(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


def main():
    d = load()
    d["gap"] = d.std_cov - (1 - ALPHA)
    d["bound"] = d.tv * d.R
    d["viol"] = d.gap.abs() > d.bound + 0.01
    # --- per (graph, model, beta): mean over draws within seed, then over seeds
    ps = d.groupby(["graph", "model", "beta", "seed"]).agg(gap=("gap", "mean"), lo=("std_lo", "mean"), hi=("std_hi", "mean"),
                                                           tv=("tv", "mean"), R=("R", "mean"), mon_lo=("mon_lo", "mean"),
                                                           n0=("n_cal_bin0", "mean"), absgap=("gap", lambda x: x.abs().mean()),
                                                           bound=("bound", "mean"), viol=("viol", "mean")).reset_index()
    cell = ps.groupby(["graph", "model", "beta"]).agg(gap=("gap", "mean"), gap_ci=("gap", ci95), lo=("lo", "mean"), hi=("hi", "mean"),
                                                      tv=("tv", "mean"), R=("R", "mean"), mon_lo=("mon_lo", "mean"), n0=("n0", "mean"),
                                                      bound=("bound", "mean"), viol=("viol", "mean"), n_seeds=("seed", "nunique")).reset_index()
    base = cell[cell.beta == 0.0].set_index(["graph", "model"])
    cell["dc0"] = [base.loc[(g, m), "hi"] - base.loc[(g, m), "lo"] for g, m in zip(cell.graph, cell.model)]
    cell["lo0"] = [base.loc[(g, m), "lo"] for g, m in zip(cell.graph, cell.model)]
    cell["lo_short"] = cell.lo0 - cell.lo                      # shortfall of lowest-bin coverage vs random split
    cell["ratio"] = cell.gap.abs() / cell.bound.replace(0, np.nan)
    cell.to_csv(os.path.join(ROOT, "results/e8_selection_theory_cells.csv"), index=False)

    out = []
    # ---- G-1 sign
    g1 = cell[cell.beta.isin([1.0, 2.0]) & (cell.dc0.abs() > 0.02)].copy()
    g1["sig"] = g1.gap.abs() > g1.gap_ci
    g1["agree"] = np.sign(g1.gap) == -np.sign(g1.dc0)
    t = g1[g1.sig]
    out.append(f"## G-1 (sign)\n\nCells with |Δc| > 0.02 at β'=0 and β' ∈ {{1, 2}}: {len(g1)}; of these with the 95% interval of the gap excluding 0: {len(t)}. "
               f"Agreement with the predicted sign: **{int(t.agree.sum())}/{len(t)}** ({100*t.agree.mean():.0f}%). Success threshold 90%.\n")
    dis = t[~t.agree]
    if len(dis):
        out.append("Disagreements:\n\n" + dis[["graph", "model", "beta", "dc0", "gap", "gap_ci"]].round(3).to_markdown(index=False) + "\n")
    # per graph summary
    gs = g1.groupby("graph").apply(lambda x: pd.Series(dict(cells=len(x), sig=int(x.sig.sum()), agree_of_sig=int((x.agree & x.sig).sum()),
                                                            mean_dc0=x.dc0.mean(), mean_gap=x.gap.mean()))).round(3)
    out.append("Per graph (averaged over models and β' ∈ {1, 2}):\n\n" + gs.reset_index().to_markdown(index=False) + "\n")
    # ---- G-2 bound
    c = cell[cell.beta > 0]
    cviol = (c.gap.abs() > c.bound + 0.01)
    out.append(f"## G-2 (bound)\n\nCell level (graph × model × β' > 0, {len(c)} cells): cells with |mean gap| > mean(TV·R) + 0.01: **{int(cviol.sum())}**. "
               f"Per-draw level: share of the {int((d.beta>0).sum())} draws with |gap| > TV·R + 0.01: **{100*d[d.beta>0].viol.mean():.1f}%**. "
               f"Tightness |gap|/(TV·R), median over cells with TV·R > 0.005: {c[c.bound>0.005].ratio.median():.2f} (max {c[c.bound>0.005].ratio.max():.2f}).\n")
    if cviol.any():
        out.append(c[cviol][["graph", "model", "beta", "gap", "tv", "R", "bound"]].round(3).to_markdown(index=False) + "\n")
    # ---- G-3 dose-response
    viol3 = []
    for (g, m), x in cell.groupby(["graph", "model"]):
        x = x.sort_values("beta")
        for col, name in [("gap", "|gap|"), ("lo_short", "bin-0 shortfall")]:
            v = x[col].abs().values if col == "gap" else x[col].values
            hw = x.gap_ci.values if col == "gap" else np.full(len(x), 0.01)
            if any(v[i + 1] < v[i] - hw[i + 1] - hw[i] for i in range(len(v) - 1)):
                viol3.append((g, m, name))
    ncell = cell.groupby(["graph", "model"]).ngroups
    nv = len({(a, b) for a, b, _ in viol3})
    out.append(f"## G-3 (dose-response)\n\nCells (graph × model) with a decrease larger than the combined 95% half-widths in |gap| or in the bin-0 shortfall (half-width 0.01 used for the shortfall): **{nv}/{ncell}** ({100*nv/ncell:.0f}%). Success threshold: ≤ 10%.\n")
    if viol3:
        out.append(pd.DataFrame(viol3, columns=["graph", "model", "quantity"]).to_markdown(index=False) + "\n")
    # ---- G-4 Mondrian fix
    m = cell[cell.beta <= 1.0]
    m = m.assign(dev=(m.mon_lo - (1 - ALPHA)).abs())
    worst = m.groupby("graph").agg(max_dev=("dev", "max"), min_n0=("n0", "min")).round(3)
    nbad = int((m.dev > 0.02).sum())
    out.append(f"## G-4 (Mondrian keeps bin 0 within 0.02 of 0.90, β' ≤ 1)\n\nCells violating: **{nbad}/{len(m)}**. Worst deviation and smallest mean number of bin-0 calibration nodes per graph:\n\n" + worst.reset_index().to_markdown(index=False) + "\n")
    # ---- A2 monotone inclusion probability
    # bins may vary in number; compare adjacent bins where defined
    ok = np.mean([(np.diff(np.array(v)) >= -0.02).all() for v in d[d.beta > 0].incl])
    out.append(f"## A2 check\n\nShare of draws (β' > 0) in which the realised inclusion share per bin is nondecreasing in degree bin up to 0.02 sampling slack: {100*ok:.1f}%.\n")
    # ---- headline table at β'=1
    h = cell[cell.beta == 1.0].groupby("graph").agg(dc0=("dc0", "mean"), gap=("gap", "mean"), lo0=("lo0", "mean"), lo=("lo", "mean"), mon_lo=("mon_lo", "mean"), tv=("tv", "mean"), R=("R", "mean")).round(3)
    out.append("## Headline (β' = 1, mean over models)\n\n" + h.reset_index().to_markdown(index=False) + "\n")
    md = "# E8: theory check (Part G)\n\nColumns: dc0 = coverage(top degree bin) − coverage(bottom bin) under a random split; gap = marginal test coverage − 0.90 of standard CP; lo0 / lo = bottom-bin coverage under random split / under β'; mon_lo = bottom-bin coverage of Mondrian.\n\n" + "\n".join(out)
    open(os.path.join(ROOT, "results/e8_selection_theory.md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
