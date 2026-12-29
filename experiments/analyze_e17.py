"""Scores O-1 ... O-6 (docs/THEORY.md, Part O) from results/raw/e17.jsonl[.gz]: ogbn-products, official sales-rank split."""
from __future__ import annotations

import gzip
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METH = ("standard", "mondrian", "degwindow", "rlcp")


def load():
    p = os.path.join(ROOT, "results/raw/e17.jsonl")
    op, p = (open, p) if os.path.exists(p) else (gzip.open, p + ".gz")
    return [json.loads(l) for l in op(p, "rt")]


def main():
    R = load()
    tiers = [r for r in R if r["sel"] == "tiers"][0]
    md = ["# E17: ogbn-products, official sales-rank split (Part O)\n",
          "Labelled tier = official validation split (products ranked 8% to 9.6% by sales); test = the remaining 90%.\n",
          pd.DataFrame({"nodes": tiers["n"], "mean log(1 + degree)": tiers["mean_logdeg"], "median degree": tiers["median_deg"]}).round(3).to_markdown() + "\n",
          f"Total-variation distance between the class priors of the validation tier and the test tier: {tiers['class_prior_tv']:.3f}.\n"]
    out = dict(tiers=tiers)
    rows = []
    for model in ("mlp", "sgc"):
        for sel, name in (("beta", "sales-rank labelled"), ("ctrl", "random control")):
            rs = [r for r in R if r["sel"] == sel and r["model"] == model]
            if not rs:
                continue
            c = dict(model=model, calibration=name, draws=len(rs), audit_rej=np.mean([r["audit"]["p"] < 0.05 for r in rs]),
                     audit_diff=np.mean([r["audit"]["diff"] for r in rs]), cal_cov=np.mean([r["cal_cov"] for r in rs]),
                     pred5=np.mean([r["pred5"] for r in rs]))
            for m in METH:
                c[f"{m}_cov"] = np.mean([r[f"{m}_cov"] for r in rs])
                c[f"{m}_size"] = np.mean([r[f"{m}_size"] for r in rs])
                c[f"{m}_full"] = np.mean([r[f"{m}_full"] for r in rs])
                a = np.array([[np.nan if v is None else v for v in r[f"{m}_bin"]] for r in rs], float)
                c[f"{m}_worst10"] = float(np.nanmin(np.nanmean(a, 0)))
            a5 = np.array([[np.nan if v is None else v for v in r["mondrian_bin5"]] for r in rs], float)
            c["mondrian_worst5"] = float(np.nanmin(np.nanmean(a5, 0)))
            rows.append(c)
    C = pd.DataFrame(rows)
    C.to_csv(os.path.join(ROOT, "results/e17_cells.csv"), index=False)
    M = [r for r in R if r["sel"] == "model"]
    mm = pd.DataFrame(M).groupby("model")[["acc_test", "acc_val_tmp", "T", "rho_deg_correct"]].mean()
    md += ["## Models (3 seeds)\n", mm.round(3).to_markdown() + "\n"]
    ab = pd.DataFrame([dict(model=r["model"], seed=r["seed"], **{f"bin{i}": v for i, v in enumerate(r["acc"])}) for r in R if r["sel"] == "acc_by_bin"])
    md += ["Test accuracy by degree decile (all nodes, lowest degrees first):\n", ab.groupby("model")[[f"bin{i}" for i in range(10)]].mean().round(3).to_markdown() + "\n"]
    md += ["## Coverage (means over seeds and draws)\n", C[["model", "calibration", "audit_rej", "audit_diff", "cal_cov", "standard_cov", "pred5"]].round(4).to_markdown(index=False) + "\n"]
    b = C[C.calibration == "sales-rank labelled"].set_index("model")
    k = C[C.calibration == "random control"].set_index("model")
    ok = lambda x: "AGREED" if x else "DISAGREED"
    rho = mm.rho_deg_correct
    o1 = bool((b.audit_rej >= 0.95).all() and (b.audit_diff > 0).all())
    o2 = bool(((b.standard_cov - 0.9).abs() > 0.01).all())
    o3d = {}
    for m in b.index:
        r = rho[m]
        o3d[m] = ("above" if r < -0.05 else "below" if r > 0.05 else "none")
    o3 = all((o3d[m] == "none") or (o3d[m] == "below" and b.standard_cov[m] < 0.9) or (o3d[m] == "above" and b.standard_cov[m] > 0.9) for m in b.index)
    ef = {m: 1 - abs(b.pred5[m] - b.standard_cov[m]) / abs(b.cal_cov[m] - b.standard_cov[m]) for m in b.index}
    o4 = all(v < 0.5 for v in ef.values())
    o5 = bool(((k.standard_cov - 0.9).abs() <= 0.01).all()) if len(k) else None
    md.append(f"**O-1** audit rejects in {', '.join(f'{m} {b.audit_rej[m]:.3f}' for m in b.index)} of draws; mean log-degree difference (calibration − test): {', '.join(f'{m} {b.audit_diff[m]:+.3f}' for m in b.index)}: {ok(o1)}.\n")
    md.append(f"**O-2** standard-CP test coverage with sales-rank calibration: {', '.join(f'{m} {b.standard_cov[m]:.4f}' for m in b.index)} (gap from 0.90 > 0.01 needed in both): {ok(o2)}.\n")
    md.append(f"**O-3** Spearman ρ(log-degree, correct) in the test tier: {', '.join(f'{m} {rho[m]:+.3f}' for m in b.index)}; sign rule predicts coverage {', '.join(f'{m}: {o3d[m]}' for m in b.index)} 0.90; observed {', '.join(f'{m} {b.standard_cov[m]:.4f}' for m in b.index)}: {ok(o3)}.\n")
    md.append(f"**O-4** explained fraction EF_5 of the post-stratified predictor (5 degree bins): {', '.join(f'{m} {ef[m]:+.3f}' for m in ef)} (both < 0.5 needed; predicted coverage {', '.join(f'{m} {b.pred5[m]:.4f}' for m in b.index)}, calibration coverage {', '.join(f'{m} {b.cal_cov[m]:.4f}' for m in b.index)}): {ok(o4)}.\n")
    if o5 is not None:
        md.append(f"**O-5** random calibration from the test tier: standard-CP test coverage {', '.join(f'{m} {k.standard_cov[m]:.4f}' for m in k.index)} (within 0.90 ± 0.01 needed): {ok(o5)}.\n")
    md += ["## O-6 (descriptive): methods under sales-rank calibration\n"]
    t = b[[f"{m}_{x}" for m in METH for x in ("cov", "worst10", "size", "full")]]
    md += [t.round(4).T.to_markdown() + "\n", f"Mondrian-5 worst coverage on its own 5 bins: {', '.join(f'{m} {b.mondrian_worst5[m]:.4f}' for m in b.index)}.\n"]
    pb = os.path.join(ROOT, "results/raw/e17b.jsonl")
    pb = pb if os.path.exists(pb) else pb + ".gz"
    if os.path.exists(pb):
        W = [json.loads(l) for l in (open if pb.endswith("jsonl") else lambda q: gzip.open(q, "rt"))(pb)]
        md += ["## E17b (exploratory): weighted conformal prediction with a feature-based density ratio\n",
               f"Per-draw standard-CP coverage reproduces E17's in all {len(W)} draws: max abs difference {max(abs(r['standard_cov'] - r['standard_e17']) for r in W):.1e}.\n"]
        rows = []
        for m in ("mlp", "sgc"):
            rs = [r for r in W if r["model"] == m]
            rows.append(dict(model=m, weights="none (standard CP)", cov=np.mean([r["standard_cov"] for r in rs])))
            for k in ("features+degree", "degree", "features"):
                a_ = np.array([[np.nan if v is None else v for v in r[f"{k}_bin"]] for r in rs], float)
                rows.append(dict(model=m, weights=k, cov=np.mean([r[f"{k}_cov"] for r in rs]), worst10=float(np.nanmin(np.nanmean(a_, 0))),
                                 size=np.mean([r[f"{k}_size"] for r in rs]), full=np.mean([r[f"{k}_full"] for r in rs]),
                                 ess=np.mean([r[f"{k}_ess"] for r in rs])))
        md += [pd.DataFrame(rows).round(4).to_markdown(index=False) + "\n"]
    out.update(O1=o1, O2=o2, O3=dict(directions=o3d, agreed=o3), O4=dict(ef=ef, agreed=o4), O5=o5)
    open(os.path.join(ROOT, "results/e17_products.md"), "w").write("\n".join(md))
    json.dump(out, open(os.path.join(ROOT, "results/e17_summary.json"), "w"), indent=1, default=float)
    print("\n".join(md))


if __name__ == "__main__":
    main()
