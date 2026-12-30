"""Scores N-1 ... N-5 (docs/THEORY.md, Part N) from the RLCP replay (results/raw/rlcp*.jsonl[.gz]).

First the replay is checked against the stored E14/E15 rows: every field of the four earlier methods, the audit and the
post-stratified predictions must be identical, row by row (matched on file, source, selection type, beta' and draw).
Cells and worst-bin definitions are those of analyze_protocol.py."""
from __future__ import annotations

import glob
import gzip
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results/raw")
METH = ("standard", "mondrian", "degwindow", "rlcp")


def read(paths):
    out = []
    for p in paths:
        op = gzip.open if p.endswith(".gz") else open
        out += [json.loads(l) for l in op(p, "rt")]
    return out


def key(r):
    return (r["file"], r["src"], r["sel"], r.get("beta"), r.get("draw"))


def bin_mean(rs, k):
    a = np.array([[np.nan if v is None else v for v in r[k]] for r in rs], float)
    return np.nanmean(a, axis=0)


def boot_ci(x, n=4000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    paths = sorted(glob.glob(os.path.join(RAW, "rlcp*.jsonl"))) or sorted(glob.glob(os.path.join(RAW, "rlcp*.jsonl.gz")))
    new = read(paths)
    old = {key(r): r for r in read([os.path.join(RAW, "protocol.jsonl.gz")])}
    bad, exc, diffs = 0, 0, []
    for r in new:
        o = old[key(r)]
        keys = [k for k, v in o.items() if r.get(k) != v]
        if not keys:
            continue
        # The stored crawl rows of Chameleon and Squirrel come from a repair run (a casing bug had skipped them) in which
        # the shared random stream was not advanced by the beta' draws; only degwindow's random tie-breaking uses it.
        if r["sel"] == "crawl" and r["graph"] in ("chameleon", "squirrel") and all(k.startswith("degwindow_") for k in keys):
            exc += 1
            diffs.append(abs(r["degwindow_cov"] - o["degwindow_cov"]))
        else:
            bad += 1
    md = ["# E16: RLCP baseline (Part N)\n",
          f"Reproduction check: {len(new)} replayed rows compared with the stored E14/E15 rows on every stored field. Mismatching rows: **{bad}**. "
          + (f"Known exception: {exc} crawl rows of Chameleon and Squirrel differ in the `degwindow_*` fields only (mean absolute coverage difference {np.mean(diffs):.4f}, maximum {np.max(diffs):.4f}), because the stored rows come from the repair run whose random stream for degwindow's tie-breaking differs from a full pass; the replay's values are used here so that degwindow and RLCP come from the same pass.\n"
             if exc else "The stored rows come from a full clean pass of `protocol.py`, so there is no exception: every field of every row is reproduced.\n")]
    assert bad == 0, "replay does not reproduce the stored rows"
    R = [r for r in new if r["sel"] in ("beta", "crawl")]
    cells = []
    for sel in ("beta", "crawl"):
        df = pd.DataFrame([r for r in R if r["sel"] == sel])
        if df.empty:
            continue
        gb = ["graph", "model", "beta"] if sel == "beta" else ["graph", "model"]
        for k, _ in df.groupby(gb):
            k = k if isinstance(k, tuple) else (k,)
            rs = [r for r in R if r["sel"] == sel and r["graph"] == k[0] and r["model"] == k[1] and (sel == "crawl" or r["beta"] == k[2])]
            c = dict(sel=sel, graph=k[0], model=k[1], beta=(k[2] if sel == "beta" else np.nan), n_cal=np.mean([r["n_cal"] for r in rs]))
            for m in METH:
                c[f"{m}_cov"] = np.mean([r[f"{m}_cov"] for r in rs])
                c[f"{m}_size"] = np.mean([r[f"{m}_size"] for r in rs])
                c[f"{m}_full"] = np.mean([r[f"{m}_full"] for r in rs])
                wb = np.nanmin(bin_mean(rs, f"{m}_bin"))
                c[f"{m}_worst"], c[f"{m}_short"] = wb, max(0.0, 0.9 - wb)
            c["rlcp_sec"] = np.mean([r["rlcp_sec"] for r in rs])
            cells.append(c)
    C = pd.DataFrame(cells)
    C.to_csv(os.path.join(ROOT, "results/rlcp_cells.csv"), index=False)
    B = C[C.sel == "beta"]
    c0 = B[B.beta == 0.0]
    out = {}

    n1 = (c0.rlcp_cov >= 0.895).mean()
    n2 = ((c0.rlcp_size / c0.standard_size - 1) > 0.02).mean()
    md.append(f"**N-1** RLCP marginal coverage at β' = 0 is ≥ 0.895 in {n1:.3f} of {len(c0)} cells (need ≥ 0.90): {'AGREED' if n1 >= 0.9 else 'DISAGREED'}. Range {c0.rlcp_cov.min():.3f} to {c0.rlcp_cov.max():.3f}, mean {c0.rlcp_cov.mean():.3f}; degwindow mean {c0.degwindow_cov.mean():.3f}, standard {c0.standard_cov.mean():.3f}.\n")
    md.append(f"**N-2** RLCP set size exceeds standard CP's by more than 2% at β' = 0 in {n2:.3f} of cells (need ≥ 0.75): {'AGREED' if n2 >= 0.75 else 'DISAGREED'}. Mean ratio RLCP/standard {(c0.rlcp_size / c0.standard_size).mean():.4f}, degwindow/standard {(c0.degwindow_size / c0.standard_size).mean():.4f}.\n")
    h = B[B.beta.isin([1.0, 2.0])]
    rows3 = {}
    for ref in ("mondrian", "degwindow"):
        d = (h[f"{ref}_short"] - h.rlcp_short).values
        lo, hi = boot_ci(d)
        rows3[ref] = (d.mean(), lo, hi)
    n3 = all(v[0] < 0.005 and (v[1] <= 0 or v[2] < 0.005) for v in rows3.values())
    md.append("**N-3** mean (reference shortfall − RLCP shortfall) at β' ∈ {1, 2} over " + f"{len(h)} cells: " + "; ".join(f"{k}: {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]" for k, v in rows3.items()) + f". Prediction was 'RLCP does not beat them' (mean < 0.005, interval contains 0 or lies below): {'AGREED' if n3 else 'DISAGREED'}.\n")
    mo = B[B.mondrian_full > 0.01]
    n4 = (mo.rlcp_full <= mo.mondrian_full + 1e-9).mean()
    md.append(f"**N-4** RLCP full-set rate ≤ Mondrian-5's in {n4:.3f} of {len(mo)} cells where Mondrian-5's exceeds 0.01 (need ≥ 0.75): {'AGREED' if n4 >= 0.75 else 'DISAGREED'}. Mean full-set rate over all β' = 2 cells: Mondrian {B[B.beta == 2.0].mondrian_full.mean():.4f}, degwindow {B[B.beta == 2.0].degwindow_full.mean():.4f}, RLCP {B[B.beta == 2.0].rlcp_full.mean():.4f}.\n")
    b2 = B[(B.beta == 2.0) & ((B.standard_cov - 0.9).abs() > 0.01)]
    n5 = ((b2.rlcp_cov - 0.9).abs() < (b2.standard_cov - 0.9).abs()).mean()
    md.append(f"**N-5** at β' = 2, in the {len(b2)} cells where standard CP is more than 0.01 from 0.90, RLCP's marginal coverage is closer to 0.90 in {n5:.3f} (need ≥ 0.75): {'AGREED' if n5 >= 0.75 else 'DISAGREED'}. Mean |coverage − 0.90| there: standard {(b2.standard_cov - 0.9).abs().mean():.4f}, Mondrian {(b2.mondrian_cov - 0.9).abs().mean():.4f}, degwindow {(b2.degwindow_cov - 0.9).abs().mean():.4f}, RLCP {(b2.rlcp_cov - 0.9).abs().mean():.4f}.\n")

    md.append("## Method comparison (cell means over the grid)\n")
    tab = B.groupby("beta")[[f"{m}_{k}" for m in METH for k in ("cov", "short", "size", "full")]].mean()
    for k, name in (("cov", "marginal coverage"), ("short", "worst-bin shortfall (0.9 − worst 10-bin coverage, floored at 0)"), ("size", "set size"), ("full", "full-set rate")):
        md += [f"### {name}\n", tab[[f"{m}_{k}" for m in METH]].rename(columns=lambda c: c.split("_")[0]).round(4).to_markdown() + "\n"]
    ratio = (h.rlcp_size / h.mondrian_size).mean()
    cond_a = all(v[0] >= 0.005 and v[1] > 0 for v in rows3.values())
    cond_b = ratio <= 1.02
    md.append(f"## Decision rule (Part N)\n\nShortfall reduction by RLCP at β' ∈ {{1, 2}}: versus Mondrian-5 {rows3['mondrian'][0]:+.4f} [{rows3['mondrian'][1]:+.4f}, {rows3['mondrian'][2]:+.4f}], versus degwindow {rows3['degwindow'][0]:+.4f} [{rows3['degwindow'][1]:+.4f}, {rows3['degwindow'][2]:+.4f}]; (a) both ≥ 0.005 with intervals above 0: {cond_a}. Mean set-size ratio RLCP/Mondrian-5: {ratio:.4f}; (b) within 2%: {cond_b}. "
              f"**{'RLCP replaces degwindow in the recipe' if (cond_a and cond_b) else 'RLCP is reported as a baseline; the recommendation of Part M stands'}.**\n")
    cr = C[C.sel == "crawl"]
    if len(cr):
        md += [f"## Crawl labelling ({len(cr)} cells, descriptive)\n", cr[["graph", "model"] + [f"{m}_{k}" for m in METH for k in ("cov", "worst")]].round(3).to_markdown(index=False) + "\n"]
    md.append(f"Run time of the RLCP step: mean {C.rlcp_sec.mean():.2f} s per draw (max {C.rlcp_sec.max():.2f} s).\n")
    out.update(reproduction_mismatches=bad, N1=float(n1), N2=float(n2), N3={k: list(map(float, v)) for k, v in rows3.items()}, N4=float(n4), N5=float(n5),
               decision=dict(a=bool(cond_a), b=bool(cond_b), size_ratio=float(ratio)))
    open(os.path.join(ROOT, "results/rlcp.md"), "w").write("\n".join(md))
    json.dump(out, open(os.path.join(ROOT, "results/rlcp_summary.json"), "w"), indent=1, default=float)
    print("\n".join(md))


if __name__ == "__main__":
    main()
