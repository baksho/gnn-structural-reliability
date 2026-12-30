"""Figure for E13: audit statistic and coverage gap by calibration window, plain versus degree-matched."""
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
C = pd.read_csv(os.path.join(ROOT, "results/e13_arxiv_cells.csv"))
W = ["2015", "2016", "2017", "2018", "2015-2018"]
C["window"] = C.window.astype(str)
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.5))
x = np.arange(len(W))
for j, (m, mk) in enumerate((("gcn", "o"), ("mlp", "s"))):
    d = C[C.model == m]
    for v, c, ls in (("plain", "#6a4ce2", "-"), ("matched", "#ec4647", "--")):
        g = d.groupby("window")[v].agg(["mean", "std"]).reindex(W)
        ax[0].errorbar(x + (j - 0.5) * 0.12, g["mean"], yerr=g["std"], color=c, marker=mk, ls=ls, lw=1.4, ms=5, capsize=2,
                       label=f"{m.upper()} {v}")
ax[0].set_xticks(x); ax[0].set_xticklabels(W, fontsize=8.5)
ax[0].axhline(0, color=MUTED, lw=0.8)
ax[0].set_xlabel("calibration window (papers published in)"); ax[0].set_ylabel("test − calibration coverage")
ax[0].set_title("(a) The gap is positive and shrinks toward the test years", fontsize=9.5, loc="left")
ax[0].legend(fontsize=8, ncol=2)
ef = C.pivot_table(index=["model", "seed", "window"], values=["plain", "matched"]).reset_index()
ax[1].scatter(ef.plain, ef.matched, c=np.where(ef.model == "gcn", "#6a4ce2", "#ec4647"), s=22, alpha=0.8, lw=0)
lim = [0, 0.03]
ax[1].plot(lim, lim, color=MUTED, lw=1, ls=":")
ax[1].set_xlim(lim); ax[1].set_ylim(lim)
ax[1].set_xlabel("gap, plain calibration"); ax[1].set_ylabel("gap, degree-matched calibration")
ax[1].set_title("(b) Matching the degree mix removes little", fontsize=9.5, loc="left")
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "figures/e13_chronological.svg"))
