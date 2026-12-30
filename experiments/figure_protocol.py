"""Figure for E14 and E15: explained fraction by number of groups, and method comparison by selection strength."""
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
       "degwindow": ("#ec4647", "^", "Degree window"), "weighted_fine": ("#f2a600", "D", "Weighted (fine strata)")}

C = pd.read_csv(os.path.join(ROOT, "results/protocol_cells.csv"))
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
q = C[C.beta.isin([1.0, 2.0])].copy()
q["err1"] = q.pred1 - q.standard_cov
q = q[q.err1.abs() >= 0.01]
Ks = ["2", "5", "10", "20", "strata"]
ef = [1 - (q[f"pred{K}"] - q.standard_cov).abs() / q.err1.abs() for K in Ks]
rng = np.random.default_rng(0)
for i, e in enumerate(ef):
    ax[0].scatter(i + rng.uniform(-0.12, 0.12, len(e)), e.clip(-0.5, 1.05), s=14, color="#6a4ce2", alpha=0.55, lw=0)
    ax[0].hlines(np.median(e), i - 0.25, i + 0.25, color=INK, lw=2)
ax[0].axhline(0.8, color="#ec4647", ls="--", lw=1)
ax[0].set_xticks(range(5)); ax[0].set_xticklabels(["2", "5", "10", "20", "exact\nstrata"])
ax[0].set_xlabel("number of degree groups"); ax[0].set_ylabel("explained fraction of the gap")
ax[0].set_title(f"(a) Degree explains most, not all ({len(q)} cells; dashed: 0.8)", fontsize=9.5, loc="left")
betas = sorted(C.beta.unique())
for panel, (key, lab) in zip((1, 2), (("short", "worst-bin shortfall"), ("full", "full-set rate"))):
    for m, (c, mk, name) in STY.items():
        ax[panel].plot(betas, [C[C.beta == b][f"{m}_{key}"].mean() for b in betas], color=c, marker=mk, label=name, lw=1.6, ms=5)
    ax[panel].set_xlabel("selection exponent β'"); ax[panel].set_ylabel(lab)
ax[1].set_title("(b) Worst of 10 degree bins (0.9 − coverage)", fontsize=10, loc="left")
ax[2].set_title("(c) Share of test nodes given every class", fontsize=10, loc="left")
ax[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "figures/e15_protocol.svg"))
