"""Figure for E16 and E17: RLCP versus the other methods across selection strength, and the ogbn-products sales-rank result."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
                     "font.size": 10, "svg.fonttype": "none", "axes.titleweight": "bold", "figure.titleweight": "bold", "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
                     "figure.dpi": 130, "savefig.bbox": "tight"})
STY = {"standard": ("#6a4ce2", "o", "Standard CP"), "mondrian": ("#008a17", "s", "Mondrian (5 bins)"),
       "degwindow": ("#ec4647", "^", "Degree window"), "rlcp": ("#f2a600", "D", "RLCP")}

fig, ax = plt.subplots(1, 3, figsize=(14, 3.7))
C = pd.read_csv(os.path.join(ROOT, "results/rlcp_cells.csv"))
C = C[C.sel == "beta"]
g = C.groupby("beta")
for m, (col, mk, lab) in STY.items():
    ax[0].plot(g[f"{m}_short"].mean().index, g[f"{m}_short"].mean().values, color=col, marker=mk, lw=1.6, ms=5, label=lab)
ax[0].set_xlabel("selection strength β'")
ax[0].set_ylabel("mean worst-bin shortfall (0.90 − worst bin)")
ax[0].set_title("E16: 28 cells; RLCP is not better", fontsize=10, color=INK)
ax[0].legend(fontsize=8)

R = [json.loads(l) for l in open(os.path.join(ROOT, "results/raw/e17.jsonl"))]
x = np.arange(1, 11)
for m, col in (("mlp", "#6a4ce2"), ("sgc", "#ec4647")):
    for sel, ls, lab in (("beta", "-", "best-seller labels"), ("ctrl", "--", "random labels")):
        rs = [r for r in R if r["sel"] == sel and r["model"] == m]
        a = np.nanmean(np.array([[np.nan if v is None else v for v in r["standard_bin"]] for r in rs], float), 0)
        ax[1].plot(x, a, ls=ls, color=col, marker="o", ms=3.5, lw=1.5, label=f"{m.upper()}, {lab}")
ax[1].axhline(0.9, color=MUTED, lw=1)
ax[1].set_xlabel("degree decile of the test node (1 = lowest)")
ax[1].set_ylabel("standard-CP coverage")
ax[1].set_title("E17: ogbn-products, coverage by degree", fontsize=10, color=INK)
ax[1].set_ylim(0.55, 0.96)
ax[1].legend(fontsize=7.5, loc="lower center", ncol=2)

names = [("standard", "standard"), ("mondrian", "Mondrian-5"), ("degwindow", "deg. window"), ("rlcp", "RLCP")]
p17b = os.path.join(ROOT, "results/raw/e17b.jsonl")
W = [json.loads(l) for l in open(p17b)] if os.path.exists(p17b) else []
labels = [n for _, n in names] + (["features\nweighted"] if W else [])
w = 0.38
for j, (m, col) in enumerate((("mlp", "#6a4ce2"), ("sgc", "#ec4647"))):
    rs = [r for r in R if r["sel"] == "beta" and r["model"] == m]
    v = [np.mean([r[f"{k}_cov"] for r in rs]) for k, _ in names]
    if W:
        v.append(np.mean([r["features+degree_cov"] for r in W if r["model"] == m]))
    ax[2].bar(np.arange(len(v)) + (j - 0.5) * w, v, w, color=col, label=m.upper(), alpha=0.9)
ax[2].axhline(0.9, color=INK, lw=1)
ax[2].set_ylim(0.7, 0.93)
ax[2].set_xticks(np.arange(len(labels)))
ax[2].set_xticklabels(labels, fontsize=8)
ax[2].set_ylabel("marginal test coverage (target 0.90)")
ax[2].set_title("E17: no tested correction repairs it", fontsize=10, color=INK)
ax[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "figures/e16_e17_rlcp_products.svg"))
print("saved")
