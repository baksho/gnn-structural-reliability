"""Figure for E18 (Part P): why coverage fails on the ogbn-products tail, which corrections do not repair it, and what does.
Serif text throughout; saved as SVG."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman", "serif"], "mathtext.fontset": "dejavuserif",
                     "svg.fonttype": "none", "axes.titleweight": "bold", "figure.titleweight": "bold", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "legend.frameon": False, "savefig.bbox": "tight"})
COL = {"mlp": "#6a4ce2", "sgc": "#ec4647"}


def load(name):
    return [json.loads(l) for l in open(os.path.join(ROOT, f"results/raw/{name}.jsonl"))]


R, RC = load("e18"), load("e18c")
cells = [r for r in R if r["sel"] == "cell"]
draws = [r for r in R if r["sel"] == "draw"]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.1))

# (a) true-label score histogram
x = np.arange(10) + 0.5
for m in ("mlp", "sgc"):
    for tier, ls in (("val", "-"), ("tail", "--")):
        h = np.mean([c[f"score_hist_{tier}"] for c in cells if c["model"] == m], 0)
        ax[0].plot(x / 10, h, ls=ls, color=COL[m], marker="o", ms=3.5, lw=1.5, label=f"{m.upper()}, {'best sellers' if tier == 'val' else 'long tail'}")
ax[0].axhline(0.1, color=INK, lw=1)
ax[0].set_xlabel("randomised APS score of the true label")
ax[0].set_ylabel("share of nodes per bin of width 0.1")
ax[0].set_title("(a) uniform on best sellers, piled up on the tail", fontsize=10, color=INK)
ax[0].legend(fontsize=8, loc="upper left")

# (b) coverage by method
names = [("standard", "standard\n(best sellers)"), ("labelshift_oracle", "label-shift\nweights\n(oracle)"), ("classwise", "classwise\n(exact)"),
         ("cwf", "classwise\n(fallback)"), ("dom_features", "covariate\nweights\n(features)"), ("dom_conf", "covariate\nweights\n(confidence)"), ("budget_200", "200 random\ntail labels")]
w = 0.38
for j, m in enumerate(("mlp", "sgc")):
    cov, size = [], []
    for k, _ in names:
        if k == "cwf":
            rs = [r for r in RC if r["sel"] == "draw" and r["model"] == m]
            cov.append(np.mean([r["classwise_fallback"]["cov"] for r in rs]))
            size.append(np.mean([r["classwise_fallback"]["size"] for r in rs]))
        else:
            rs = [r for r in draws if r["model"] == m]
            cov.append(np.mean([r[k]["cov"] for r in rs]))
            size.append(np.mean([r[k]["size"] for r in rs]))
    xs = np.arange(len(names)) + (j - 0.5) * w
    ax[1].bar(xs, cov, w, color=COL[m], alpha=0.9, label=m.upper())
    for xx, c, s in zip(xs, cov, size):
        ax[1].text(xx, c + 0.004, f"{s:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK, rotation=90)
ax[1].axhline(0.9, color=INK, lw=1)
ax[1].set_ylim(0.7, 0.99)
ax[1].set_xticks(np.arange(len(names)))
ax[1].set_xticklabels([n for _, n in names], fontsize=6.8)
ax[1].set_ylabel("coverage on the long tail (target 0.90)")
ax[1].set_title("(b) best-seller-only fixes fail or inflate sets (number: mean set size)", fontsize=9.5, color=INK)
ax[1].legend(fontsize=8, loc="upper left")

# (c) coverage versus number of random tail labels
ms = [50, 100, 200, 500, 1000, 5000]
for m in ("mlp", "sgc"):
    rs = [r for r in draws if r["model"] == m]
    mean = [np.mean([r[f"budget_{b}"]["cov"] for r in rs]) for b in ms]
    lo = [np.percentile([r[f"budget_{b}"]["cov"] for r in rs], 5) for b in ms]
    hi = [np.percentile([r[f"budget_{b}"]["cov"] for r in rs], 95) for b in ms]
    ax[2].plot(ms, mean, color=COL[m], marker="o", ms=4, lw=1.6, label=m.upper())
    ax[2].fill_between(ms, lo, hi, color=COL[m], alpha=0.15, lw=0)
    ax[2].axhline(np.mean([r["standard"]["cov"] for r in rs]), color=COL[m], ls=":", lw=1.2)
ax[2].axhline(0.9, color=INK, lw=1)
ax[2].set_xscale("log")
ax[2].set_xticks(ms)
ax[2].set_xticklabels([str(b) for b in ms])
ax[2].set_xlabel("random long-tail labels used for calibration")
ax[2].set_ylabel("coverage on the rest of the tail")
ax[2].set_title("(c) 5th to 95th percentile band; dotted = best-seller calibration", fontsize=9.5, color=INK)
ax[2].legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "figures/e18_products_diagnosis.svg"))
fig.savefig("/tmp/e18_preview.png", dpi=110, format="png")
print("saved")
