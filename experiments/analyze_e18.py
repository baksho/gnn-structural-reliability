"""Scores P-1 ... P-5 (docs/THEORY.md, Part P) from results/raw/e18.jsonl[.gz]: why coverage fails on the ogbn-products tail."""
from __future__ import annotations

import gzip
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUDGETS = (50, 100, 200, 500, 1000, 5000)
METHODS = [("standard", "standard CP (best-seller calibration)"), ("classwise", "classwise CP"),
           ("labelshift_oracle", "label-shift weighting (oracle test class mix)"), ("dom_features", "covariate weighting, MLP on features + degree"),
           ("dom_conf", "covariate weighting, MLP on confidence summaries")] + [(f"budget_{m}", f"standard CP, {m} random test-tier labels") for m in BUDGETS]


def load():
    p = os.path.join(ROOT, "results/raw/e18.jsonl")
    op, p = (open, p) if os.path.exists(p) else (gzip.open, p + ".gz")
    return [json.loads(l) for l in op(p, "rt")]


def main():
    R = load()
    cells = pd.DataFrame([r for r in R if r["sel"] == "cell"])
    draws = [r for r in R if r["sel"] == "draw"]
    # reproduction of E17
    d_std = max(abs(r["standard"]["cov"] - r["standard"]["e17_cov"]) for r in draws)
    d_ctl = max(abs(r["budget_5000"]["cov"] - r["budget_5000"]["e17_ctrl_cov"]) for r in draws)
    md = ["# E18: why does coverage fail on the ogbn-products tail, and what repairs it? (Part P)\n",
          f"Reproduction of E17 (same models, seeds and draws): {len(draws)} draws, max |standard CP coverage - E17| = {d_std:.2e}; "
          f"max |m = 5,000 control coverage - E17 control| = {d_ctl:.2e}.\n"]
    ok = lambda x: "AGREED" if x else "DISAGREED"  # noqa: E731
    cm = cells.groupby("model")[["T", "T_val", "T_tail", "ks_val", "ks_tail", "ece_heldout_train", "ece_val", "ece_tail", "acc_val", "acc_tail", "conf_val", "conf_tail", "tv_class"]].mean()
    md += ["## Calibration and uniformity of the true-label APS score (3 seeds; T = temperature fitted on the held-out training tier, T_val and T_tail = NLL-optimal on the validation and test tiers)\n",
           cm.round(4).T.to_markdown() + "\n"]
    hv = np.array(cells.groupby("model")["score_hist_val"].apply(lambda s: np.mean(np.array(list(s)), 0)).tolist())
    ht = np.array(cells.groupby("model")["score_hist_tail"].apply(lambda s: np.mean(np.array(list(s)), 0)).tolist())
    names = sorted(cells.model.unique())
    md += ["True-label score histogram, 10 equal bins on (0, 1) (uniform = 0.1 each), validation tier then test tier:\n",
           pd.DataFrame(np.vstack([hv, ht]), index=[f"{m} validation" for m in names] + [f"{m} test" for m in names]).round(3).to_markdown() + "\n"]
    rows = []
    for model in names:
        rs = [r for r in draws if r["model"] == model]
        for key, name in METHODS:
            cov = np.array([r[key]["cov"] for r in rs])
            rows.append(dict(model=model, method=name, key=key, cov=cov.mean(), cov_p5=np.percentile(cov, 5), cov_p95=np.percentile(cov, 95),
                             size=np.mean([r[key]["size"] for r in rs]), full=np.mean([r[key]["full"] for r in rs]), draws=len(rs)))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(ROOT, "results/e18_cells.csv"), index=False)
    md += ["## Coverage on the long tail (means over seeds and draws; p5, p95 over the draws)\n",
           T.drop(columns="key").round(4).to_markdown(index=False) + "\n"]
    g = lambda model, key, col: float(T[(T.model == model) & (T.key == key)][col].iloc[0])  # noqa: E731
    # per-class view of standard CP
    pc = []
    for model in names:
        rs = [r for r in draws if r["model"] == model]
        a = np.array([[np.nan if v is None else v for v in r["standard"]["cls_cov"]] for r in rs], float).mean(0)
        ca = cells[cells.model == model]
        at = np.nanmean(np.array([[np.nan if v is None else v for v in x] for x in ca.cls_acc_tail], float), 0)
        av = np.nanmean(np.array([[np.nan if v is None else v for v in x] for x in ca.cls_acc_val], float), 0)
        sh = 0.9 - a
        ok_ = ~np.isnan(sh) & ~np.isnan(at) & ~np.isnan(av)
        pc.append(dict(model=model, classes=int(ok_.sum()), below_085=float((a[ok_] < 0.85).mean()), min_cov=float(np.nanmin(a)), max_cov=float(np.nanmax(a)),
                       corr_shortfall_vs_accuracy_drop=float(np.corrcoef(sh[ok_], (av - at)[ok_])[0, 1])))
    PC = pd.DataFrame(pc)
    md += ["## Standard CP by true class on the long tail\n", PC.round(3).to_markdown(index=False) + "\n"]
    # predictions
    p1 = all(cm.loc[m, "ks_val"] < 0.03 and cm.loc[m, "ks_tail"] > 3 * cm.loc[m, "ks_val"] for m in names)
    p2 = all(cm.loc[m, "ece_tail"] >= 3 * cm.loc[m, "ece_val"] and cm.loc[m, "T_tail"] > cm.loc[m, "T"] for m in names)
    p3 = all(g(m, "classwise", "cov") < 0.85 and g(m, "labelshift_oracle", "cov") < 0.85 for m in names)
    p4 = all(g(m, "dom_features", "cov") < 0.85 and g(m, "dom_conf", "cov") < 0.85 for m in names)
    p5 = all(abs(g(m, f"budget_{b}", "cov") - 0.9) <= 0.01 and g(m, f"budget_{b}", "cov_p5") >= 0.86 for m in names for b in BUDGETS if b >= 200)
    out = dict(reproduction=dict(standard=d_std, control=d_ctl), P1=p1, P2=p2, P3=p3, P4=p4, P5=p5, calibration=cm.round(4).to_dict(), table=T.drop(columns="key").round(4).to_dict("records"), per_class=PC.round(3).to_dict("records"))
    md += ["## Predictions\n",
           f"* P-1 (true-label score uniform on the validation tier, KS < 0.03, and KS on the test tier above three times that): **{ok(p1)}** (KS validation / test: " + "; ".join(f"{m} {cm.loc[m, 'ks_val']:.3f} / {cm.loc[m, 'ks_tail']:.3f}" for m in names) + ")",
           f"* P-2 (test-tier ECE at least 3x the validation tier's, and T_tail > T): **{ok(p2)}** (ECE validation / test: " + "; ".join(f"{m} {cm.loc[m, 'ece_val']:.3f} / {cm.loc[m, 'ece_tail']:.3f}" for m in names) + "; T / T_tail: " + "; ".join(f"{m} {cm.loc[m, 'T']:.2f} / {cm.loc[m, 'T_tail']:.2f}" for m in names) + ")",
           f"* P-3 (classwise CP and oracle label-shift weighting both below 0.85): **{ok(p3)}** (classwise / label-shift: " + "; ".join(f"{m} {g(m, 'classwise', 'cov'):.3f} / {g(m, 'labelshift_oracle', 'cov'):.3f}" for m in names) + ")",
           f"* P-4 (both nonlinear covariate weightings below 0.85): **{ok(p4)}** (features / confidence: " + "; ".join(f"{m} {g(m, 'dom_features', 'cov'):.3f} / {g(m, 'dom_conf', 'cov'):.3f}" for m in names) + ")",
           f"* P-5 (m >= 200 random tail labels: mean coverage in 0.90 +- 0.01 and 5th percentile >= 0.86): **{ok(p5)}**", ""]
    # E18b (exploratory): recalibrate-then-conformalise with a split of m tail labels
    pb = os.path.join(ROOT, "results/raw/e18b.jsonl")
    pb = pb if os.path.exists(pb) else pb + ".gz"
    if os.path.exists(pb):
        op = gzip.open if pb.endswith(".gz") else open
        RB = [json.loads(l) for l in op(pb, "rt")]
        DB = [r for r in RB if r["sel"] == "draw"]
        rows = []
        for model in names:
            rs = [r for r in DB if r["model"] == model]
            for m in (100, 200, 500, 1000):
                for key, name in ((f"direct_{m}", "all m labels on the threshold (T from the training tier)"), (f"half_{m}", "m/2 labels on the threshold, no recalibration"),
                                  (f"recal_{m}", "m/2 labels fit T, m/2 set the threshold")):
                    cv = np.array([r[key]["cov"] for r in rs])
                    rows.append(dict(model=model, m=m, method=name, cov=cv.mean(), cov_p5=np.percentile(cv, 5), cov_sd=cv.std(), size=np.mean([r[key]["size"] for r in rs]),
                                     T=np.mean([r[key]["T"] for r in rs]) if key.startswith("recal") else np.nan, draws=len(rs)))
        TB = pd.DataFrame(rows)
        TB.to_csv(os.path.join(ROOT, "results/e18b_cells.csv"), index=False)
        md += ["## E18b (exploratory, not pre-registered): spending m random tail labels\n",
               "Evaluation on 200,000 random test-tier nodes disjoint from the labelled ones. Same randomisation u in all three methods; not digit-for-digit comparable with the table above.\n",
               TB.round(4).to_markdown(index=False) + "\n"]
        out["e18b"] = TB.round(4).to_dict("records")
    # E18c (exploratory): classwise CP with the standard threshold for classes with fewer than 9 calibration nodes
    pcw = os.path.join(ROOT, "results/raw/e18c.jsonl")
    pcw = pcw if os.path.exists(pcw) else pcw + ".gz"
    if os.path.exists(pcw):
        op = gzip.open if pcw.endswith(".gz") else open
        DC = [r for r in (json.loads(l) for l in op(pcw, "rt")) if r["sel"] == "draw"]
        rows = []
        for model in names:
            rs = [r for r in DC if r["model"] == model]
            for key, name in (("standard", "standard CP"), ("classwise_fallback", "classwise CP, standard threshold for classes with < 9 calibration nodes")):
                cv = np.array([r[key]["cov"] for r in rs])
                rows.append(dict(model=model, method=name, cov=cv.mean(), cov_p5=np.percentile(cv, 5), size=np.mean([r[key]["size"] for r in rs]),
                                 classes_on_fallback=np.mean([r["n_fallback"] for r in rs]), draws=len(rs)))
        TC = pd.DataFrame(rows)
        md += ["## E18c (exploratory, not pre-registered): classwise CP without the infinite thresholds\n",
               "Evaluation on 200,000 random test-tier nodes; own randomisation u.\n", TC.round(4).to_markdown(index=False) + "\n"]
        out["e18c"] = TC.round(4).to_dict("records")
    open(os.path.join(ROOT, "results/e18_products_diag.md"), "w").write("\n".join(md))
    json.dump(out, open(os.path.join(ROOT, "results/e18_summary.json"), "w"), indent=1, default=float)
    print("\n".join(md))


if __name__ == "__main__":
    main()
