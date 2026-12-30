"""Turn results/raw/*.jsonl into tidy CSVs, figures and markdown tables.

    python experiments/analyze.py
"""
from __future__ import annotations

import gzip
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW, RES, FIG = (os.path.join(ROOT, p) for p in ("results/raw", "results", "figures"))

# Validated categorical palettes (light mode); identity is also carried by marker + label.
MODEL_STYLE = {"mlp": ("#257de0", "o", "MLP"), "gcn": ("#f47230", "s", "GCN"),
               "sage": ("#00b894", "^", "GraphSAGE"), "gat": ("#f2a600", "D", "GAT")}
METHOD_STYLE = {"standard": ("#6a4ce2", "o", "Standard CP"), "mondrian": ("#008a17", "s", "Mondrian (degree)"),
                "weighted": ("#ec4647", "^", "Weighted CP"), "daps": ("#f2a600", "D", "DAPS"),
                "mondrian_weighted": ("#00b894", "v", "Mondrian + within-bin weights", "--")}
METHOD_ORDER = ("standard", "daps", "weighted", "weighted_fine", "mondrian", "mondrian_weighted")
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
                     "font.size": 10, "svg.fonttype": "none", "axes.titleweight": "bold", "figure.titleweight": "bold", "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
                     "figure.dpi": 130, "savefig.bbox": "tight"})


def _raw_path(exp):
    """Prefer a fresh .jsonl from a local run; fall back to the committed .jsonl.gz."""
    for ext in (".jsonl", ".jsonl.gz"):
        path = os.path.join(RAW, exp + ext)
        if os.path.exists(path):
            return path
    return None


def load(exp):
    path = _raw_path(exp)
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def ci95(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def agg(df, by, cols):
    g = df.groupby(by)
    out = g[cols].mean()
    for c in cols:
        out[c + "_ci"] = g[c].apply(ci95)
    out["n_seeds"] = g.size()
    return out.reset_index()


def tidy(rows):
    base, bins, conf = [], [], []
    for r in rows:
        meta = {k: r[k] for k in ("exp", "graph", "model", "seed", "beta") if k in r}
        meta["h"] = r.get("h", np.nan)
        base.append({k: v for k, v in r.items() if k not in ("per_bin", "conformal")})
        for b in r["per_bin"]:
            bins.append({**meta, **b})
        c = pd.DataFrame(r["conformal"])
        c = c.drop(columns="resample").groupby("method").mean(numeric_only=True).reset_index()
        for rec in c.to_dict("records"):
            conf.append({**meta, **rec})
    return pd.DataFrame(base), pd.DataFrame(bins), pd.DataFrame(conf)


def errline(ax, x, y, e, style, label=True):
    color, marker, name = style[:3]
    ls = style[3] if len(style) > 3 else "-"
    if len(x) == 0:
        return
    ax.plot(x, y, color=color, marker=marker, ms=5, lw=2, ls=ls, label=name)
    ax.fill_between(x, y - e, y + e, color=color, alpha=0.15, lw=0)
    if label:
        ax.annotate(name, (x[-1], y[-1]), xytext=(5, 0), textcoords="offset points",
                    color=INK, fontsize=8, va="center")


# ------------------------------------------------------------------ E1
def e1(md):
    base, bins, conf = tidy(load("e1"))
    base.to_csv(os.path.join(RES, "e1_overall.csv"), index=False)
    bins.to_csv(os.path.join(RES, "e1_degree_bins.csv"), index=False)
    conf.to_csv(os.path.join(RES, "e1_conformal.csv"), index=False)
    a = agg(base, ["model", "h"], ["acc", "ece_raw", "ece_ts", "edge_hom", "adj_hom", "temperature"])

    # Fig 1: accuracy vs homophily with theory markers
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for m, st in MODEL_STYLE.items():
        d = a[a.model == m].sort_values("h")
        errline(ax, d.edge_hom.values, d.acc.values, d.acc_ci.values, st, label=False)
    for xv, txt, yv in [(0.12, "P1: GCN min predicted at h*≈0.12", 0.315), (0.2, "P3: SAGE min predicted at 1/C=0.2", 0.285),
                        (0.39, "P2: GCN > MLP predicted for h>0.39", 0.255)]:
        ax.axvline(xv, color=MUTED, ls="--", lw=1)
        ax.text(xv + 0.008, yv, txt, fontsize=7.5, color=MUTED)
    ax.set(xlabel="realised edge homophily", ylabel="test accuracy",
           title="E1. Accuracy vs homophily on DC-CSBM (C=5, mean degree 10); mean ± 95% CI, 5 seeds")
    ax.title.set_fontsize(9.5)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.24, 1.03)
    fig.savefig(os.path.join(FIG, "e1_accuracy_vs_homophily.svg"))
    plt.close(fig)

    # P1/P3 check: argmin locations per seed
    rows = []
    for m in MODEL_STYLE:
        d = base[base.model == m]
        mins = d.loc[d.groupby("seed").acc.idxmin(), "h"].values
        rows.append(f"| {MODEL_STYLE[m][2]} | {', '.join(f'{v:g}' for v in mins)} |")
    md.append("### E1: homophily location of the accuracy minimum (per seed)\n\n| model | argmin h per seed |\n|---|---|\n"
              + "\n".join(rows) + "\n")
    # P2: smallest h at which GCN > MLP (mean)
    piv = a.pivot(index="h", columns="model", values="acc")
    md.append("### E1: mean accuracy by homophily\n\n" + (piv[list(MODEL_STYLE)].round(3)
              .rename(columns={k: v[2] for k, v in MODEL_STYLE.items()}).to_markdown()) + "\n")

    # Fig 2: degree-bin accuracy, P4 (sign flip)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=False)
    for ax, h in zip(axes, [0.1, 0.15, 0.4, 0.7]):
        bh = bins[bins.h == h]
        ab = agg(bh, ["model", "bin"], ["acc", "mean_deg"])
        for m in ("mlp", "gcn", "sage"):
            d = ab[ab.model == m].sort_values("bin")
            errline(ax, d.mean_deg.values, d.acc.values, d.acc_ci.values, MODEL_STYLE[m], label=False)
        ax.set_xscale("log")
        ax.set_xticks([4, 6, 10, 20])
        ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set(title=f"h = {h}", xlabel="mean degree of quintile (log)")
    axes[0].set_ylabel("test accuracy")
    axes[0].legend(fontsize=8)
    fig.suptitle("E1. Accuracy by node-degree quintile at four homophily levels (P4); mean ± 95% CI, 5 seeds", fontsize=10, y=1.03)
    fig.savefig(os.path.join(FIG, "e1_accuracy_by_degree.svg"))
    plt.close(fig)
    slopes = []
    for h in (0.0, 0.1, 0.15, 0.4, 0.7, 0.9):
        for m in ("mlp", "gcn", "sage"):
            d = bins[(bins.h == h) & (bins.model == m)]
            lo, hi = d[d.bin == d.bin.min()].acc, d[d.bin == d.bin.max()].acc
            slopes.append({"h": h, "model": MODEL_STYLE[m][2], "acc_lowest_deg_bin": lo.mean(),
                           "acc_highest_deg_bin": hi.mean(), "diff(high-low)": hi.mean() - lo.mean(),
                           "diff_ci": ci95(hi.values - lo.values)})
    md.append("### E1: degree effect (highest minus lowest degree quintile)\n\n"
              + pd.DataFrame(slopes).round(3).to_markdown(index=False) + "\n")

    # Fig 3: calibration vs homophily
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, col, ttl in zip(axes, ["ece_raw", "ece_ts"], ["before temperature scaling", "after temperature scaling"]):
        for m, st in MODEL_STYLE.items():
            d = a[a.model == m].sort_values("h")
            errline(ax, d.edge_hom.values, d[col].values, d[col + "_ci"].values, st, label=False)
        ax.set(title=ttl, xlabel="realised edge homophily")
    axes[0].set_ylabel("ECE (15 bins)")
    axes[1].legend(fontsize=8)
    fig.suptitle("E1. Expected calibration error vs homophily", fontsize=10, y=1.02)
    fig.savefig(os.path.join(FIG, "e1_calibration.svg"))
    plt.close(fig)
    md.append("### E1: ECE before/after temperature scaling and fitted T (mean over h grid)\n\n"
              + base.groupby("model")[["ece_raw", "ece_ts", "temperature"]].mean().round(3).to_markdown() + "\n")

    # conformal under exchangeability: marginal OK, conditional per degree bin?
    c = conf[conf.method == "standard"]
    covcols = sorted([k for k in c.columns if k.startswith("cov_bin")])
    t = c.groupby(["h", "model"])[["coverage", "size"] + covcols].mean().reset_index()
    t = t[t.h.isin([0.1, 0.7])]
    md.append("### E1: standard split CP (alpha=0.1, APS, random split, 20 re-splits): marginal vs per-degree-bin coverage\n\n"
              + t.round(3).to_markdown(index=False) + "\n")
    return base


# ------------------------------------------------------------------ E3 / E4 shared
def conformal_table(conf, keys):
    """Per-bin coverages are averaged over seeds/resamples *first*; the worst bin is
    the minimum of those averages. (The minimum of per-draw coverages is biased low
    because it picks the luckiest-bad bin in every draw.)"""
    bincols = sorted(c for c in conf.columns if c.startswith("cov_bin"))
    cols = ["coverage", "cov_bin0", "size", "size_bin0", "n_calib_low_bin"]
    g = conf.groupby(keys + ["method"])
    out = g[cols].mean()
    out["cov_bin0_ci"] = g["cov_bin0"].apply(ci95)
    out["worst_bin_cov"] = g[bincols].mean().min(axis=1)
    out = out.reset_index()
    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    return out.sort_values(keys + ["method"], key=lambda s: s.map(order) if s.name == "method" else s)


def e3(md):
    base, bins, conf = tidy(load("e3"))
    base.to_csv(os.path.join(RES, "e3_overall.csv"), index=False)
    conf.to_csv(os.path.join(RES, "e3_conformal.csv"), index=False)
    tab = conformal_table(conf, ["model", "beta"])
    tab.to_csv(os.path.join(RES, "e3_summary.csv"), index=False)

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.4), sharex=True)
    for row, model in enumerate(("gcn", "sage")):
        for ax, col, ttl in zip(axes[row], ["coverage", "cov_bin0", "size"],
                                ["marginal coverage", "coverage, lowest-degree quintile", "mean set size"]):
            for meth, st in METHOD_STYLE.items():
                d = conf[(conf.model == model) & (conf.method == meth)]
                ag = d.groupby("beta")[col].agg(["mean", ci95]).reset_index()
                errline(ax, ag.beta.values, ag["mean"].values, ag["ci95"].values, st, label=False)
            if col != "size":
                ax.axhline(0.9, color=INK, lw=1, ls=":")
            ax.set_title(f"{MODEL_STYLE[model][2]}: {ttl}", fontsize=9)
            if row == 1:
                ax.set_xlabel("selection bias β")
            ax.set_xticks([0, 1, 2])
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("E3. Conformal prediction under hub-biased labelling, P(labelled) ∝ (deg+1)^β; DC-CSBM h=0.7, α=0.1 (dotted = target 0.9);\n"
                 "mean ± 95% CI over 10 seeds × 20 calibration re-draws",
                 fontsize=10, y=1.02)
    fig.savefig(os.path.join(FIG, "e3_selection_bias.svg"))
    plt.close(fig)

    acc = agg(base, ["model", "beta"], ["acc", "ece_raw", "ece_ts", "calib_mean_deg", "test_mean_deg"])
    md.append("### E3: model quality under selection bias\n\n" + acc.round(3).to_markdown(index=False) + "\n")
    md.append("### E3: conformal methods under selection bias (alpha=0.1)\n\n" + tab.round(3).to_markdown(index=False) + "\n")


def e4(md):
    base, bins, conf = tidy(load("e4"))
    base.to_csv(os.path.join(RES, "e4_overall.csv"), index=False)
    bins.to_csv(os.path.join(RES, "e4_degree_bins.csv"), index=False)
    conf.to_csv(os.path.join(RES, "e4_conformal.csv"), index=False)
    stats_ = base.groupby("graph")[["n_nodes", "n_edges", "edge_hom", "adj_hom"]].first()
    md.append("### E4: datasets\n\n" + stats_.round(3).to_markdown() + "\n")
    acc = agg(base[base.beta == 0], ["graph", "model"], ["acc", "ece_raw", "ece_ts"])
    md.append("### E4: accuracy / calibration, random split\n\n" + acc.round(3).to_markdown(index=False) + "\n")
    lowhigh = []
    for (g, m), d in bins[bins.beta == 0].groupby(["graph", "model"]):
        lo, hi = d[d.bin == d.bin.min()], d[d.bin == d.bin.max()]
        lowhigh.append({"graph": g, "model": m, "acc_low_deg": lo.acc.mean(), "acc_high_deg": hi.acc.mean(),
                        "ece_ts_low_deg": lo.ece_ts.mean(), "ece_ts_high_deg": hi.ece_ts.mean()})
    md.append("### E4: lowest vs highest degree quintile (random split)\n\n"
              + pd.DataFrame(lowhigh).round(3).to_markdown(index=False) + "\n")
    tab = conformal_table(conf, ["graph", "model", "beta"])
    tab.to_csv(os.path.join(RES, "e4_summary.csv"), index=False)
    md.append("### E4: conformal methods (alpha=0.1)\n\n" + tab.round(3).to_markdown(index=False) + "\n")

    # Fig: low-degree coverage per dataset, GCN and GraphSAGE, beta 0 vs 1
    graphs = list(dict.fromkeys(base.graph))
    fig, axes = plt.subplots(2, len(graphs), figsize=(3.1 * len(graphs), 6.4), sharey=True, sharex=True)
    for row, model in enumerate(("gcn", "sage")):
        for ax, g in zip(axes[row], graphs):
            for meth, st in METHOD_STYLE.items():
                d = conf[(conf.graph == g) & (conf.model == model) & (conf.method == meth)]
                ag = d.groupby("beta")["cov_bin0"].agg(["mean", ci95]).reset_index()
                errline(ax, ag.beta.values, ag["mean"].values, ag["ci95"].values, st, label=False)
            ax.axhline(0.9, color=INK, lw=1, ls=":")
            ax.set_title(f"{MODEL_STYLE[model][2]} · {g}", fontsize=9)
            ax.set_xticks([0, 1])
            if row == 1:
                ax.set_xlabel("selection bias β")
        axes[row, 0].set_ylabel("coverage, lowest-degree bin")
    axes[0, 0].legend(fontsize=7.5, loc="lower left")
    fig.suptitle("E4. Real graphs: coverage of the lowest-degree bin, random (β=0) vs hub-biased (β=1) labels;\n"
                 "α=0.1 (dotted = target), mean ± 95% CI over 5 seeds × 20 calibration re-draws", fontsize=10, y=1.02)
    fig.savefig(os.path.join(FIG, "e4_real_low_degree_coverage.svg"))
    plt.close(fig)


# ------------------------------------------------------------------ E5
def _paired(a, b):
    """mean and 95% half-width of the paired difference a - b (aligned by seed)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    return d.mean(), ci95(d)


def e5(md):
    """Depth test for P4. The decision rule is fixed in docs/THEORY.md, Part C."""
    rows = []
    for r in load("e5"):
        pb = sorted(r["per_bin"], key=lambda b: b["bin"])
        lo, hi = pb[0], pb[-1]
        rows.append({"h": r["h"], "model": r["model"], "layers": r.get("layers", 2), "seed": r["seed"],
                     "acc": r["acc"], "acc_low": lo["acc"], "acc_high": hi["acc"], "deg_low": lo["mean_deg"],
                     "deg_high": hi["mean_deg"], "delta": hi["acc"] - lo["acc"]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "e5_per_seed.csv"), index=False)
    tab = agg(df, ["h", "model", "layers"], ["acc", "acc_low", "acc_high", "delta"])
    tab.to_csv(os.path.join(RES, "e5_depth.csv"), index=False)

    def get(h, model, L):
        return df[(df.h == h) & (df.model == model) & (df.layers == L)].sort_values("seed")

    out = tab.copy()
    out["model"] = out.model.str.upper() + out.layers.map(lambda L: f" (L={L})")
    show = out[["h", "model", "n_seeds", "acc", "acc_low", "acc_high", "delta", "delta_ci"]]
    md.append("## E5: does depth erase the low-degree advantage? (P4 follow-up)\n\n"
              "DC-CSBM, 20 seeds, paired across depth. `delta` = accuracy of the highest minus the lowest "
              "degree quintile; ± is the 95% t-interval over seeds. Pre-registered in `docs/THEORY.md` Part C.\n\n"
              + show.round(3).to_markdown(index=False) + "\n")

    checks = []
    for h in (0.10, 0.15):
        d1, d2, d3 = (get(h, "gcn", L).delta.values for L in (1, 2, 3))
        m1, c1 = d1.mean(), ci95(d1)
        m12, c12 = _paired(d1, d2)
        m32, c32 = _paired(d3, d2)
        checks.append((f"E5-1 h={h}: Δ_1 < 0, interval excludes 0", m1 + c1 < 0, f"Δ_1 = {m1:+.3f} ± {c1:.3f}"))
        checks.append((f"E5-2 h={h}: Δ_1 < Δ_2 (paired)", m12 + c12 < 0, f"Δ_1−Δ_2 = {m12:+.3f} ± {c12:.3f}"))
        checks.append((f"E5-5 h={h} (secondary): Δ_3 ≥ Δ_2", m32 - c32 >= 0 or m32 >= 0,
                       f"Δ_3−Δ_2 = {m32:+.3f} ± {c32:.3f}"))
    for L in (1, 2, 3):
        d = get(0.70, "gcn", L).delta.values
        checks.append((f"E5-3 h=0.70 (control): Δ_{L} > 0", d.mean() - ci95(d) > 0, f"Δ_{L} = {d.mean():+.3f} ± {ci95(d):.3f}"))
    for h in (0.10, 0.15, 0.70):
        d = get(h, "mlp", 2).delta.values
        checks.append((f"E5-4 h={h}: MLP interval includes 0", abs(d.mean()) <= ci95(d), f"Δ = {d.mean():+.3f} ± {ci95(d):.3f}"))
    chk = pd.DataFrame([{"prediction": a, "outcome": "holds" if ok else "does not hold", "estimate": e}
                        for a, ok, e in checks])
    md.append("### E5: pre-registered predictions\n\n" + chk.to_markdown(index=False) + "\n")

    # exploratory (chosen after seeing the table above, not pre-registered): accuracy by degree group
    grp = []
    for r in load("e5"):
        for g in r.get("deg_groups", []):
            if g["n"] > 0:
                grp.append({"h": r["h"], "model": r["model"], "layers": r.get("layers", 2), "seed": r["seed"],
                            "group": f"{g['lo']}-{g['hi']}" if g["hi"] < 10**5 else f">={g['lo']}",
                            "lo": g["lo"], "acc": g["acc"], "n": g["n"]})
    if grp:
        gd = pd.DataFrame(grp)
        t = agg(gd, ["h", "model", "layers", "lo", "group"], ["acc"])
        t["n_test_nodes_total"] = gd.groupby(["h", "model", "layers", "lo", "group"]).n.sum().values
        t = t[(t.h.isin((0.10, 0.15))) & (t.model == "gcn")].sort_values(["h", "layers", "lo"])
        t["vs chance (0.20)"] = np.where(t.acc - t.acc_ci > 0.2, "above",
                                         np.where(t.acc + t.acc_ci < 0.2, "below", "n.s."))
        t.drop(columns=["lo", "model"]).to_csv(os.path.join(RES, "e5_by_degree_group.csv"), index=False)
        md.append("### E5 (exploratory, post hoc): GCN accuracy by degree group near h*\n\n"
                  "Chosen after seeing the table above, so treat it as a lead, not a test. Chance = 0.20 (5 balanced "
                  "classes). The one-layer theory has κ(h, d) change sign at d = 16 for h = 0.15 "
                  "(h = 0.10: d = 8).\n\n"
                  + t[["h", "layers", "group", "n_test_nodes_total", "acc", "acc_ci", "vs chance (0.20)"]]
                  .round(3).to_markdown(index=False) + "\n")

    # figure: degree effect vs depth
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, h in zip(axes, (0.10, 0.15, 0.70)):
        t = tab[(tab.h == h) & (tab.model == "gcn")].sort_values("layers")
        errline(ax, t.layers.values, t.delta.values, t.delta_ci.values, MODEL_STYLE["gcn"], label=False)
        m = tab[(tab.h == h) & (tab.model == "mlp")].iloc[0]
        ax.axhspan(m.delta - m.delta_ci, m.delta + m.delta_ci, color=MODEL_STYLE["mlp"][0], alpha=0.15, lw=0)
        ax.axhline(m.delta, color=MODEL_STYLE["mlp"][0], lw=1.5, ls="--")
        ax.axhline(0, color=MUTED, lw=1)
        ax.set(title=f"h = {h}", xlabel="GCN layers", xticks=[1, 2, 3])
    axes[0].set_ylabel("accuracy: top − bottom degree quintile")
    axes[0].plot([], [], color=MODEL_STYLE["mlp"][0], ls="--", label="MLP (no graph)")
    axes[0].legend(fontsize=8, loc="best")
    fig.suptitle("E5. Degree effect vs depth (negative = low-degree nodes more accurate); mean ± 95% CI, 20 seeds",
                 fontsize=10, y=1.03)
    fig.savefig(os.path.join(FIG, "e5_depth.svg"))
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------- E7
def _t_row(d):
    d = np.asarray(d, float)
    return d.mean(), ci95(d)


def _fmt(m, h):
    return f"{m:+.3f} ± {h:.3f}"


def e7(md):
    """Temperature scaling vs CaGCN vs per-degree-bin temperature (docs/THEORY.md, Part F)."""
    recs, bins, conf = [], [], []
    for src in ("e1", "e4"):
        path = _raw_path(f"e7_{src}")
        if not path:
            continue
        for r in load(f"e7_{src}"):
            g = r["graph"]
            for c, v in r["cal"].items():
                recs.append({"src": src, "graph": g, "h": r["h"], "model": r["model"], "seed": r["seed"], "beta": r["beta"],
                             "cal": c, "acc": v["acc"], "ece": v["ece"], "nll": v["nll"], "conf": v["conf"]})
                for b in v["per_bin"]:
                    bins.append({"src": src, "graph": g, "model": r["model"], "seed": r["seed"], "beta": r["beta"], "cal": c, **b})
                for row in v.get("conformal", []):
                    conf.append({"graph": g, "model": r["model"], "seed": r["seed"], "beta": r["beta"], "cal": c,
                                 "method": row["method"], "coverage": row["coverage"], "cov_bin0": row.get("cov_bin0"),
                                 "worst": row["worst_bin_coverage"], "size": row["size"]})
    df = pd.DataFrame(recs)
    df["h"] = df["h"].fillna(-1.0)       # -1 marks real graphs (no homophily knob); NaN keys would be dropped by pivots
    df.to_csv(os.path.join(RES, "e7_overall.csv"), index=False)
    pd.DataFrame(bins).to_csv(os.path.join(RES, "e7_degree_bins.csv"), index=False)
    md.append("\n## E7: temperature scaling vs CaGCN vs per-degree-bin temperature\n")
    md.append("ECE on test nodes (15 equal-width bins). Δ = CaGCN − TS, paired by seed, mean ± 95% t-interval; negative = CaGCN better. "
              "Accuracy is identical across calibrators in every run (checked below).\n")
    ok = df.pivot_table(index=["src", "graph", "model", "seed", "beta"], columns="cal", values="acc")
    md.append(f"Maximum accuracy difference between raw and CaGCN predictions over all runs: "
              f"{(ok['raw'] - ok['cagcn']).abs().max():.1e}\n")
    p = df.pivot_table(index=["src", "graph", "h", "model", "seed", "beta"], columns="cal", values="ece").reset_index()
    rows = []
    for (src, g, h, m, b), grp in p.groupby(["src", "graph", "h", "model", "beta"]):
        if m == "mlp":
            continue
        d1, h1 = _t_row(grp["cagcn"] - grp["ts"])
        d2, h2 = _t_row(grp["degts"] - grp["ts"])
        rows.append({"src": src, "graph": g, "h": h, "model": m, "beta": b, "n": len(grp), "ece_raw": grp["raw"].mean(),
                     "ece_ts": grp["ts"].mean(), "ece_cagcn": grp["cagcn"].mean(), "ece_degts": grp["degts"].mean(),
                     "d_cagcn_ts": d1, "d_cagcn_ts_ci": h1, "d_degts_ts": d2, "d_degts_ts_ci": h2})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(RES, "e7_summary.csv"), index=False)
    sub = t[(t.src == "e1") & (t.h.isin([0.1, 0.3, 0.7]))]
    if len(sub):
        md.append(f"\n### Synthetic sweep (E1 logits, {int(sub.n.min())} seeds)\n")
        md.append("| h | model | ECE raw | ECE TS | ECE CaGCN | ECE degree-TS | Δ CaGCN−TS | Δ degree-TS−TS |\n|---|---|---|---|---|---|---|---|")
        for _, r in sub.sort_values(["h", "model"]).iterrows():
            md.append(f"| {r.h} | {r.model} | {r.ece_raw:.3f} | {r.ece_ts:.3f} | {r.ece_cagcn:.3f} | {r.ece_degts:.3f} | "
                      f"{_fmt(r.d_cagcn_ts, r.d_cagcn_ts_ci)} | {_fmt(r.d_degts_ts, r.d_degts_ts_ci)} |")
        allh = t[(t.src == "e1")].groupby(["model"]).apply(lambda q: pd.Series({
            "share_h_cagcn_better": (q.d_cagcn_ts < 0).mean(), "mean_d": q.d_cagcn_ts.mean()}), include_groups=False)
        md.append("\nOver all 14 homophily values (descriptive): " + "; ".join(
            f"{m}: CaGCN better at {v.share_h_cagcn_better * 100:.0f}% of h, mean Δ {v.mean_d:+.3f}" for m, v in allh.iterrows()) + "\n")
    real = t[(t.src == "e4") & (t.beta == 0)]
    if len(real):
        md.append(f"\n### Real graphs (β = 0, random labelled nodes, {int(real.n.min())} seeds)\n")
        md.append("| graph | model | ECE raw | ECE TS | ECE CaGCN | ECE degree-TS | Δ CaGCN−TS | Δ degree-TS−TS |\n|---|---|---|---|---|---|---|---|")
        for _, r in real.sort_values(["graph", "model"]).iterrows():
            md.append(f"| {r.graph} | {r.model} | {r.ece_raw:.3f} | {r.ece_ts:.3f} | {r.ece_cagcn:.3f} | {r.ece_degts:.3f} | "
                      f"{_fmt(r.d_cagcn_ts, r.d_cagcn_ts_ci)} | {_fmt(r.d_degts_ts, r.d_degts_ts_ci)} |")
        fig, ax = plt.subplots(figsize=(7.2, 3.4))
        graphs = [g for g in ("Cora", "CiteSeer", "PubMed", "chameleon", "squirrel", "actor") if g in set(real.graph)]
        for k, m in enumerate(("gcn", "sage", "gat")):
            q = real[real.model == m].set_index("graph").reindex(graphs)
            style = MODEL_STYLE[m]
            ax.errorbar(np.arange(len(graphs)) + (k - 1) * 0.18, q.d_cagcn_ts, yerr=q.d_cagcn_ts_ci, fmt=style[1],
                        color=style[0], capsize=3, label=style[2])
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xticks(range(len(graphs)), graphs)
        ax.set_ylabel("ECE(CaGCN) − ECE(TS)")
        ax.set_title("Per-node temperature versus one temperature (negative = CaGCN better)")
        ax.legend(ncol=3, loc="best")
        fig.savefig(os.path.join(FIG, "e7_cagcn_vs_ts.svg"))
        plt.close(fig)
    cf = pd.DataFrame(conf)
    if len(cf):
        c1 = cf[cf.beta == 1.0].groupby(["graph", "model", "cal", "method", "seed"])[["coverage", "cov_bin0", "worst", "size"]].mean().reset_index()
        c1 = c1.groupby(["graph", "model", "cal", "method"])[["coverage", "cov_bin0", "worst", "size"]].agg(["mean"]).droplevel(1, axis=1).reset_index()
        c1.to_csv(os.path.join(RES, "e7_conformal.csv"), index=False)
        md.append("\n### Conformal coverage after each calibrator (β = 1, hub-biased labels, target 0.90, APS)\n")
        md.append("Coverage of the lowest-degree quintile (and overall), mean over seeds and 20 calibration resamples.\n")
        md.append("| graph | model | calibrator | method | coverage | lowest-degree bin | worst bin |\n|---|---|---|---|---|---|---|")
        for _, r in c1[c1.graph.isin(["squirrel", "chameleon"])].sort_values(["graph", "model", "method", "cal"]).iterrows():
            md.append(f"| {r.graph} | {r.model} | {r.cal} | {r.method} | {r.coverage:.3f} | {r.cov_bin0:.3f} | {r.worst:.3f} |")

# ---------------------------------------------------------------------------------------------------------- E6
def e6(md):
    """Hyperparameter tuning (docs/THEORY.md, Part E). Selection uses validation data only."""
    raw = load("e6")
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "per_bin"} | {
        "ece_ts_bin0": next(b["ece_ts"] for b in r["per_bin"] if b["bin"] == 0),
        "ece_ts_bin4": next(b["ece_ts"] for b in r["per_bin"] if b["bin"] == 4)} for r in raw])
    df = df.rename(columns={"drop": "dropout"})
    df["conf_minus_acc"] = df["mean_conf_raw"] - df["acc"]
    keys = ["h", "model", "seed"]
    picked = {"default": df[(df.wd == 5e-4) & (df.dropout == 0.5)],
              "tuned (val acc)": df.sort_values(["val_acc", "val_nll"], ascending=[False, True]).groupby(keys).head(1),
              "tuned (val NLL)": df.sort_values("val_nll").groupby(keys).head(1)}
    out = pd.concat([v.assign(selection=k) for k, v in picked.items()])
    out.to_csv(os.path.join(RES, "e6_selected.csv"), index=False)
    n_cfg = df.groupby(keys).size().min()
    md.append("\n## E6: do the findings survive hyperparameter tuning?\n")
    md.append(f"DC-CSBM, h ∈ {{0.1, 0.3, 0.7}}, {df.seed.nunique()} seeds, grid of weight decay × dropout "
              f"({n_cfg} configurations per run). Selection uses validation data only. Mean over seeds; "
              f"Δ is tuned (val acc) minus default, paired by seed ({df.seed.nunique()} seeds).\n")
    md.append("| h | model | selection | test acc | confidence − acc | ECE (TS) | ECE (TS), lowest-deg bin | ECE (TS), highest-deg bin | Δ acc vs default |\n|---|---|---|---|---|---|---|---|---|")
    base = picked["default"].set_index(keys)
    for (h, m), _ in out.groupby(["h", "model"]):
        for sel in picked:
            q = out[(out.h == h) & (out.model == m) & (out.selection == sel)].set_index(keys).sort_index()
            dacc = _paired(q.acc.values, base.loc[q.index].acc.values) if sel != "default" else (np.nan, np.nan)
            md.append(f"| {h} | {m} | {sel} | {q.acc.mean():.3f} | {q.conf_minus_acc.mean():+.3f} | {q.ece_ts.mean():.3f} | "
                      f"{q.ece_ts_bin0.mean():.3f} | {q.ece_ts_bin4.mean():.3f} | "
                      f"{'' if sel == 'default' else _fmt(*dacc)} |")
    t = out[out.selection == "tuned (val acc)"]
    d = picked["default"]
    md.append("\n### Pre-registered predictions\n")
    for h in (0.1, 0.3):
        q = t[(t.model == "gcn") & (t.h == h)].conf_minus_acc
        md.append(f"E6-1. GCN, h = {h}: tuned confidence − accuracy = {q.mean():+.3f} (per seed {', '.join(f'{x:+.3f}' for x in q)}).")
    for m in ("mlp", "gcn", "sage", "gat"):
        a = t[(t.model == m) & (t.h == 0.1)].set_index("seed").acc
        b = d[(d.model == m) & (d.h == 0.1)].set_index("seed").acc
        md.append(f"E6-2. {m}, h = 0.1: accuracy gain from tuning = {(a - b).mean():+.3f} (max over seeds {(a - b).max():+.3f}).")
    for h in (0.1, 0.3, 0.7):
        for lab, src in (("default", d), ("tuned", t)):
            g = src[(src.model == "gcn") & (src.h == h)].set_index("seed").acc
            mm = src[(src.model == "mlp") & (src.h == h)].set_index("seed").acc
            md.append(f"E6-3. h = {h}, {lab}: GCN − MLP accuracy = {(g - mm).mean():+.3f}.")
    q = t[(t.model == "gcn") & (t.h == 0.7)]
    md.append(f"E6-4. GCN, h = 0.7, tuned: ECE (TS) lowest-degree bin {q.ece_ts_bin0.mean():.3f} vs highest-degree bin {q.ece_ts_bin4.mean():.3f}.")
    sel = df.groupby(keys).apply(lambda g: pd.Series({"best_wd": g.loc[g.val_acc.idxmax()].wd, "best_drop": g.loc[g.val_acc.idxmax()].dropout}),
                                 include_groups=False).reset_index()
    md.append("\nChosen configurations (val acc), count over runs: " + "; ".join(
        f"wd {w:g} / dropout {dr:g}: {c}" for (w, dr), c in sel.groupby(["best_wd", "best_drop"]).size().items()) + "\n")


def main():
    os.makedirs(FIG, exist_ok=True)
    md = ["# Auto-generated result tables\n\nGenerated by `experiments/analyze.py` from `results/raw/*.jsonl`. "
          "Bins are degree quintiles over all nodes (bin 0 = lowest degree).\n"]
    for name, fn in (("e1", e1), ("e3", e3), ("e4", e4), ("e5", e5), ("e7_e1", e7), ("e6", e6)):
        if _raw_path(name):
            fn(md)
    with open(os.path.join(RES, "summary.md"), "w") as f:
        f.write("\n".join(md))
    print("wrote results/summary.md and figures/")


if __name__ == "__main__":
    main()
