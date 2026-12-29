"""Scores K-1 ... K-4 (docs/THEORY.md, Part K) from results/raw/e13_p*.jsonl[.gz]. Writes results/e13_arxiv.md."""
from __future__ import annotations

import glob
import gzip
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METH = ("standard", "mondrian", "degwindow", "weighted_fine")
WINS = ["2015", "2016", "2017", "2018", "2015-2018"]


def load():
    fs = sorted(glob.glob(os.path.join(ROOT, "results/raw/e13_p*.jsonl")))
    if fs:
        return [json.loads(l) for f in fs for l in open(f)]
    return [json.loads(l) for f in sorted(glob.glob(os.path.join(ROOT, "results/raw/e13_p*.jsonl.gz"))) for l in gzip.open(f, "rt")]


def main():
    R = load()
    rows = []
    for r in R:
        d = dict(model=r["model"], seed=r["seed"], window=r["window"], variant=r["variant"], draw=r["draw"], acc=r["acc_test"],
                 p=r["audit"]["p"], diff=r["audit"]["diff"], z=r["audit"]["z"], cal_cov=r["cal_cov"])
        for K, v in r["pred"].items():
            d[f"pred{K}"] = v
        for m in METH:
            d[f"{m}_cov"], d[f"{m}_size"] = r[f"{m}_cov"], r[f"{m}_size"]
            d[f"{m}_bin"] = r[f"{m}_bin"]
        rows.append(d)
    D = pd.DataFrame(rows)
    md = ["# E13: chronological labelling on ogbn-arxiv (Part K)\n",
          f"Models: {sorted(D.model.unique())}; seeds per model: {D.groupby('model').seed.nunique().to_dict()}; 20 draws per window and variant; calibration 5000 papers; test = 2019 and later (48,603 papers). "
          f"Test accuracy (mean over seeds): {D.groupby('model').acc.mean().round(3).to_dict()}.\n"]
    P = D[D.variant == "plain"]
    # K-1
    k1 = P.groupby("window").agg(rej01=("p", lambda x: (x < 0.01).mean()), neg=("diff", lambda x: (x < 0).mean()), z=("z", "mean"), diff=("diff", "mean")).reindex(WINS)
    ok1 = bool((k1.loc[["2015", "2016", "2017"], "rej01"] == 1.0).all() and k1.loc["2018", "rej01"] >= 0.70 and (k1.neg == 1.0).all())
    md += ["## Audit (plain calibration versus test; diff = mean log(1 + degree), calibration minus test)\n", k1.round(3).to_markdown() + "\n",
           f"**K-1** {'AGREED' if ok1 else 'DISAGREED'} (100% rejection at level 0.01 for 2015 to 2017, at least 70% for 2018, calibration below test in every draw).\n"]
    # cell means over draws
    agg = {c: "mean" for c in D.columns if c not in ("model", "seed", "window", "variant", "draw") and not c.endswith("_bin")}
    cells = D.groupby(["model", "seed", "window", "variant"]).agg(agg).reset_index()
    cells["gap"] = cells.standard_cov - cells.cal_cov
    pc = cells[cells.variant == "plain"].copy()
    neg = (pc.gap < 0).mean()
    pair = pc.pivot_table(index=["model", "seed"], columns="window", values="gap")
    mono = int((pair["2015"].abs() > pair["2018"].abs()).sum())
    ok2 = neg >= 0.9 and mono >= 5
    md += ["## Standard-CP gap (test coverage minus calibration coverage), plain calibration, mean over draws\n",
           pair[WINS].round(4).to_markdown() + "\n",
           f"**K-2** gap < 0 in {neg:.2f} of {len(pc)} cells (need 0.90); |gap(2015)| > |gap(2018)| in {mono} of {len(pair)} model × seed pairs (need 5 of 6 when 6 pairs): {'AGREED' if ok2 else 'DISAGREED'}.\n"]
    # K-3
    pm = cells.pivot_table(index=["model", "seed", "window"], columns="variant", values="gap")
    pm["EF"] = 1 - pm.matched.abs() / pm.plain.abs()
    allmed = float(pm.EF.median())
    big = pm[pm.plain.abs() >= 0.01]
    bigmed = float(big.EF.median()) if len(big) else float("nan")
    ok3 = allmed < 0.5
    md += ["## Degree matching: gap after matching the calibration degree mix to the test papers\n",
           pm.groupby("window")[["plain", "matched", "EF"]].mean().reindex(WINS).round(4).to_markdown() + "\n",
           f"**K-3** median fraction of the gap removed by degree matching over all {len(pm)} cells: {allmed:.3f} (threshold < 0.5: {'AGREED' if ok3 else 'DISAGREED'}). Over the {len(big)} cells with |plain gap| ≥ 0.01: {bigmed:.3f}.\n"]
    # post-stratified prediction on plain cells
    pc["err1"] = pc.pred1 - pc.standard_cov
    pr = {K: float((pc[f"pred{K}"] - pc.standard_cov).abs().mean()) for K in ("1", "5", "20", "strata")}
    md.append("Calibration-only post-stratified prediction of the test coverage (plain calibration): mean |predicted − observed| = " + ", ".join(f"K={k}: {v:.4f}" for k, v in pr.items()) + "\n")
    # K-4 descriptive
    out = []
    for (w, v), g in D.groupby(["window", "variant"]):
        rec = dict(window=w, variant=v)
        for m in METH:
            rec[f"{m} cov"] = g[f"{m}_cov"].mean()
            rec[f"{m} worst10"] = np.nanmin(np.nanmean(np.array([[np.nan if x is None else x for x in b] for b in g[f"{m}_bin"]], float), axis=0))
            rec[f"{m} size"] = g[f"{m}_size"].mean()
        out.append(rec)
    T = pd.DataFrame(out)
    T["w"] = T.window.map({k: i for i, k in enumerate(WINS)})
    T = T.sort_values(["variant", "w"]).drop(columns="w")
    md += ["## K-4 (descriptive): test coverage, worst of 10 degree bins and set size by method\n", T.round(3).to_markdown(index=False) + "\n"]
    open(os.path.join(ROOT, "results/e13_arxiv.md"), "w").write("\n".join(md))
    pm.reset_index().to_csv(os.path.join(ROOT, "results/e13_arxiv_cells.csv"), index=False)
    json.dump(dict(K1=ok1, K2=dict(neg=float(neg), mono=mono, agreed=bool(ok2)), K3=dict(median_all=allmed, median_big=bigmed, agreed=bool(ok3)), abs_err=pr),
              open(os.path.join(ROOT, "results/e13_summary.json"), "w"), indent=1, default=float)
    print("\n".join(md))


if __name__ == "__main__":
    main()
