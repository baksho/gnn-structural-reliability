"""Scores L-1 ... L-5 and M-1 ... M-5 (docs/THEORY.md, Parts L and M) from results/raw/protocol.jsonl[.gz].

Cell = graph x model (seeds and draws averaged) at one selection exponent beta'. Worst-bin coverage is the minimum
over the 10 degree-quantile evaluation bins of the draw- and seed-averaged bin coverage (5-bin version reported as
sensitivity for the crawl)."""
from __future__ import annotations

import gzip
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METH = ("standard", "mondrian", "degwindow", "weighted_fine", "gated")
KS = ("2", "5", "10", "20", "strata")


def load():
    p = os.path.join(ROOT, "results/raw/protocol.jsonl")
    op = open if os.path.exists(p) else gzip.open
    p = p if os.path.exists(p) else p + ".gz"
    return [json.loads(l) for l in op(p, "rt")]


def bin_mean(rows, key):
    a = np.array([[np.nan if v is None else v for v in r[key]] for r in rows], float)
    return np.nanmean(a, axis=0) if np.isfinite(a).any() else a[0]


def boot_ci(x, n=4000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    R = load()
    B = pd.DataFrame([r for r in R if r["sel"] == "beta"])
    # audit-gated degwindow: per draw, degwindow if p < 0.05 else standard
    rows = []
    for r in R:
        if r["sel"] == "beta":
            use = "degwindow" if r["audit"]["p"] < 0.05 else "standard"
            r["gated_cov"], r["gated_size"], r["gated_full"], r["gated_bin"] = (r[f"{use}_{k}"] for k in ("cov", "size", "full", "bin"))
    out, md = {}, ["# E14 and E15: A1 tests and a practical protocol (Parts L, M)\n"]

    # ---- per cell x beta summary
    cells = []
    for (g, m, b), rs in pd.DataFrame([r for r in R if r["sel"] == "beta"]).groupby(["graph", "model", "beta"]):
        rs = [r for r in R if r["sel"] == "beta" and r["graph"] == g and r["model"] == m and r["beta"] == b]
        c = dict(graph=g, model=m, beta=b, n_cal=np.mean([r["n_cal"] for r in rs]),
                 audit_rej=np.mean([r["audit"]["p"] < 0.05 for r in rs]), cal_cov=np.mean([r["cal_cov"] for r in rs]))
        for meth in METH:
            c[f"{meth}_cov"] = np.mean([r[f"{meth}_cov"] for r in rs])
            c[f"{meth}_size"] = np.mean([r[f"{meth}_size"] for r in rs])
            c[f"{meth}_full"] = np.mean([r[f"{meth}_full"] for r in rs])
            wb = np.nanmin(bin_mean(rs, f"{meth}_bin"))
            c[f"{meth}_worst"] = wb
            c[f"{meth}_short"] = max(0.0, 0.9 - wb)
        for K in ("1",) + KS:
            c[f"pred{K}"] = np.mean([r["pred"][K] for r in rs])
        cells.append(c)
    C = pd.DataFrame(cells)
    C.to_csv(os.path.join(ROOT, "results/protocol_cells.csv"), index=False)

    # ---- L-1, L-2
    q = C[C.beta.isin([1.0, 2.0])].copy()
    q["err1"] = q.pred1 - q.standard_cov
    q = q[q.err1.abs() >= 0.01]
    ef = {}
    for K in KS:
        ef[K] = 1 - (q[f"pred{K}"] - q.standard_cov).abs() / q.err1.abs()
        q[f"EF{K}"] = ef[K]
    md += [f"## E14a: explained fraction of the standard-CP gap (β' ∈ {{1, 2}}, |gap| ≥ 0.01: {len(q)} cells)\n",
           q[[f"EF{K}" for K in KS]].describe().loc[["mean", "50%", "min", "max"]].round(3).to_markdown() + "\n"]
    med = {K: float(np.median(ef[K])) for K in KS}
    l1 = med["5"] >= 0.80
    l2 = (med["strata"] - med["5"] >= -0.02) and (med["20"] - med["5"] >= -0.05)
    md.append(f"**L-1** median EF_5 = {med['5']:.3f}: {'AGREED' if l1 else 'DISAGREED'} (threshold 0.80). Share of cells with EF_5 ≥ 0.8: {(ef['5'] >= 0.8).mean():.2f}.\n")
    md.append(f"**L-2** median EF_strata − EF_5 = {med['strata'] - med['5']:+.3f}, EF_20 − EF_5 = {med['20'] - med['5']:+.3f}: {'AGREED' if l2 else 'DISAGREED'}.\n")
    worst = q.sort_values("EF5").head(6)[["graph", "model", "beta", "err1", "pred5", "standard_cov", "EF5", "EF20", "EFstrata"]]
    md += ["Cells with the lowest EF_5:\n", worst.round(3).to_markdown(index=False) + "\n"]
    out["L1"] = dict(median_EF=med, n_cells=int(len(q)), agreed=bool(l1)); out["L2"] = dict(agreed=bool(l2))
    # mean absolute prediction error over all beta' cells
    allerr = {K: float((C[f"pred{K}"] - C.standard_cov).abs().mean()) for K in ("1",) + KS}
    md.append("Mean |predicted − observed test coverage| over all cells and β' ∈ {0, 0.5, 1, 2}: " + ", ".join(f"K={k}: {v:.4f}" for k, v in allerr.items()) + "\n")
    out["abs_err_all"] = allerr

    # ---- L-3 descriptive
    rho = pd.DataFrame([dict(graph=r["graph"], model=r["model"], **{f"bin{i}": v for i, v in enumerate(r["rho_bin"])}) for r in R if r["sel"] == "e14b"])
    md += ["## E14b: within-bin Spearman correlation of log-degree and true-label score (β' = 0, one draw per model and seed)\n",
           rho.groupby("graph")[[f"bin{i}" for i in range(5)]].mean().round(3).to_markdown() + "\n",
           f"Median |ρ| over all graphs, models, seeds and bins: {np.nanmedian(np.abs(rho[[f'bin{i}' for i in range(5)]].values.astype(float))):.3f}\n"]

    # ---- L-4, L-5 (crawl)
    cr = [r for r in R if r["sel"] == "crawl"]
    rej = np.mean([r["audit"]["p"] < 0.05 for r in cr])
    cc = []
    for (g, m), _ in pd.DataFrame(cr).groupby(["graph", "model"]):
        rs = [r for r in cr if r["graph"] == g and r["model"] == m]
        c = dict(graph=g, model=m, audit_rej=np.mean([r["audit"]["p"] < 0.05 for r in rs]), z=np.mean([r["audit"]["z"] for r in rs]),
                 n_cal=np.mean([r["n_cal"] for r in rs]))
        for meth in ("standard", "mondrian", "degwindow", "weighted_fine"):
            c[f"{meth}_cov"] = np.mean([r[f"{meth}_cov"] for r in rs])
            c[f"{meth}_worst10"] = np.nanmin(bin_mean(rs, f"{meth}_bin"))
        c["standard_worst5"] = np.nanmin(bin_mean(rs, "standard_bin5"))
        c["mondrian_worst5"] = np.nanmin(bin_mean(rs, "mondrian_bin5"))
        cc.append(c)
    CC = pd.DataFrame(cc)
    CC.to_csv(os.path.join(ROOT, "results/protocol_crawl_cells.csv"), index=False)
    imp = (CC.mondrian_worst10 > CC.standard_worst10).mean()
    low = (CC.mondrian_worst10 < 0.88)
    l4, l5 = rej >= 0.90, (imp >= 0.70) and bool(low.any())
    md += [f"## E14c: crawl labelling ({len(CC)} graph × model cells, {len(cr)} crawls)\n", CC.round(3).to_markdown(index=False) + "\n",
           f"**L-4** audit rejects in {rej:.3f} of crawls: {'AGREED' if l4 else 'DISAGREED'} (threshold 0.90).\n",
           f"**L-5** Mondrian-5 raises 10-bin worst coverage over standard in {imp:.2f} of cells (threshold 0.70); cells with Mondrian worst-bin coverage < 0.88: {int(low.sum())} ({', '.join(CC[low].graph + '/' + CC[low].model) or 'none'}): {'AGREED' if l5 else 'DISAGREED'}. 5-bin sensitivity: Mondrian above standard in {(CC.mondrian_worst5 > CC.standard_worst5).mean():.2f} of cells.\n"]
    out["L4"] = dict(rate=float(rej), agreed=bool(l4)); out["L5"] = dict(improve=float(imp), n_below_088=int(low.sum()), agreed=bool(l5))

    # ---- M-1 .. M-5
    c0 = C[C.beta == 0.0]
    m1v = ((c0.degwindow_cov - 0.9).abs() <= 0.01)
    md += ["## E15\n", f"**M-1** degwindow marginal coverage at β' = 0 within 0.90 ± 0.01 in {m1v.mean():.3f} of {len(c0)} cells (need ≥ 0.90): {'AGREED' if m1v.mean() >= 0.9 else 'DISAGREED'}. "
           f"Range {c0.degwindow_cov.min():.3f} to {c0.degwindow_cov.max():.3f}; cells outside: " + (", ".join(f"{a}/{b} {v:.3f}" for a, b, v in zip(c0[~m1v].graph, c0[~m1v].model, c0[~m1v].degwindow_cov)) or "none") + ".\n"]
    mo = C[C.mondrian_full > 0.01]
    m2a = bool((mo.degwindow_full <= mo.mondrian_full + 1e-9).all())
    sq = C[(C.beta == 2.0) & C.graph.str.lower().isin(["chameleon", "squirrel"]) & (C.mondrian_full > 0.01)]
    m2b = bool(len(sq) > 0 and (sq.degwindow_full < sq.mondrian_full).all())
    md.append(f"**M-2** cells with Mondrian full-set rate > 0.01: {len(mo)}; degwindow ≤ Mondrian in all of them: {m2a}; strictly lower in all {len(sq)} Chameleon/Squirrel β' = 2 cells with Mondrian > 0.01: {m2b}. {'AGREED' if (m2a and m2b) else 'DISAGREED'}. "
              f"Mean full-set rate at β' = 2: Mondrian {C[C.beta == 2.0].mondrian_full.mean():.4f}, degwindow {C[C.beta == 2.0].degwindow_full.mean():.4f}, weighted_fine {C[C.beta == 2.0].weighted_fine_full.mean():.4f}.\n")
    h = C[C.beta.isin([1.0, 2.0])]
    m3 = (h.degwindow_worst >= h.mondrian_worst - 0.005).mean()
    md.append(f"**M-3** degwindow worst-bin ≥ Mondrian − 0.005 in {m3:.3f} of {len(h)} cells (need ≥ 0.75): {'AGREED' if m3 >= 0.75 else 'DISAGREED'}.\n")
    fa = np.mean([r["audit"]["p"] < 0.05 for r in R if r["sel"] == "beta" and r["beta"] == 0.0])
    pw = [r for r in R if r["sel"] == "beta" and r["beta"] == 1.0 and r["n_cal"] >= 500]
    pwr = np.mean([r["audit"]["p"] < 0.05 for r in pw])
    c1 = C[(C.beta == 1.0) & (C.n_cal >= 500)]
    m4 = (fa <= 0.07) and bool((c1.audit_rej >= 0.9).all())
    md.append(f"**M-4** audit false-alarm rate at β' = 0: {fa:.3f} (≤ 0.07 needed). Power at β' = 1 (n_cal ≥ 500): pooled {pwr:.3f}; cells with power ≥ 0.9: {(c1.audit_rej >= 0.9).sum()}/{len(c1)}. {'AGREED' if m4 else 'DISAGREED'} (needs every such cell).\n")
    c1s = c1.sort_values("audit_rej").head(8)[["graph", "model", "n_cal", "audit_rej"]]
    md += ["Lowest-power cells at β' = 1:\n", c1s.round(3).to_markdown(index=False) + "\n"]
    inc = ((c0.degwindow_size / c0.standard_size - 1) <= 0.02).mean()
    md.append(f"**M-5** at β' = 0 degwindow set size ≤ 1.02 × standard in {inc:.3f} of cells (need ≥ 0.75): {'AGREED' if inc >= 0.75 else 'DISAGREED'}. Mean ratio {(c0.degwindow_size / c0.standard_size).mean():.4f}.\n")
    out.update(M1=float(m1v.mean()), M2=dict(a=m2a, b=m2b), M3=float(m3), M4=dict(fa=float(fa), power=float(pwr)), M5=float(inc))

    # ---- decision rule and method comparison
    md.append("## Method comparison (cell means; shortfall = max(0, 0.9 − worst 10-bin coverage))\n")
    tab = C.groupby("beta")[[f"{m}_{k}" for m in METH for k in ("cov", "short", "size", "full")]].mean()
    for k, name in (("cov", "marginal coverage"), ("short", "worst-bin shortfall"), ("size", "set size"), ("full", "full-set rate")):
        md += [f"### {name}\n", tab[[f"{m}_{k}" for m in METH]].rename(columns=lambda c: c.split("_")[0]).round(4).to_markdown() + "\n"]
    d = (h.mondrian_short - h.degwindow_short).values
    lo, hi = boot_ci(d)
    ratio = (h.degwindow_size / h.mondrian_size).mean()
    cond_a = (d.mean() >= 0.005 and lo > 0) or (m2a and m2b)
    cond_b = ratio <= 1.02
    cond_c = m1v.mean() >= 0.9
    md.append(f"## Decision rule (Part M)\n\nMondrian − degwindow worst-bin shortfall at β' ∈ {{1, 2}}: mean {d.mean():+.4f}, 95% bootstrap interval over {len(d)} cells [{lo:+.4f}, {hi:+.4f}]. "
              f"(a) {cond_a}; mean set-size ratio degwindow/Mondrian {ratio:.4f}: (b) {cond_b}; (c) M-1 {cond_c}. "
              f"**{'Recommend degwindow over Mondrian-5' if (cond_a and cond_b and cond_c) else 'Do not recommend degwindow over Mondrian-5; recommend Mondrian with a minimum-count rule'}.**\n")
    out["decision"] = dict(mean_diff=float(d.mean()), ci=[lo, hi], size_ratio=float(ratio), a=bool(cond_a), b=bool(cond_b), c=bool(cond_c))
    gd = (h.gated_short - h.degwindow_short)
    md.append(f"Audit-gated degwindow vs always-degwindow, worst-bin shortfall at β' ∈ {{1, 2}}: mean {gd.mean():+.4f}; at β' = 0 gated size / standard size = {(c0.gated_size / c0.standard_size).mean():.4f}, always-degwindow / standard = {(c0.degwindow_size / c0.standard_size).mean():.4f}.\n")
    open(os.path.join(ROOT, "results/protocol.md"), "w").write("\n".join(md))
    json.dump(out, open(os.path.join(ROOT, "results/protocol_summary.json"), "w"), indent=1, default=float)
    print("\n".join(md))


if __name__ == "__main__":
    main()
