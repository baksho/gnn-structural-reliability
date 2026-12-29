"""E18 (THEORY Part P, pre-registered): why does coverage fail on the ogbn-products long tail, and what repairs it?

Same models, seeds and calibration draws as E17 (the model is re-trained by the same code path; the standard-CP coverage of
every draw, and of the random-calibration control with m = 5,000, is compared with the E17 rows as a check). Written to
results/raw/e18.jsonl, resumable by (model, seed).

Per (model, seed): uniformity of the true-label APS score on the validation tier and on the test tier, top-label calibration
error and the NLL-optimal temperature on each tier.
Per draw (5,000 random validation-tier calibration nodes): standard CP; classwise CP; oracle label-shift weighting;
nonlinear covariate weighting on features and on confidence summaries; and standard CP calibrated on m random test-tier
nodes, m in {50, 100, 200, 500, 1000, 5000}.

    python experiments/products_diag.py
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import products as P  # noqa: E402
from gnnrel.calibration import fit_temperature  # noqa: E402
from gnnrel.conformal import conformal_quantile, score_matrix, weighted_quantiles  # noqa: E402

OUT = os.path.join(P.ROOT, "results", "raw", "e18.jsonl")
BUDGETS = (50, 100, 200, 500, 1000, 5000)
C = 47


def ks_uniform(x: torch.Tensor) -> float:
    x, _ = x.double().sort()
    n = x.numel()
    i = torch.arange(1, n + 1, dtype=torch.float64)
    return float(max((i / n - x).max(), (x - (i - 1) / n).max()))


def ece(conf: torch.Tensor, correct: torch.Tensor, bins: int = 15) -> float:
    b = (conf * bins).long().clamp(max=bins - 1)
    tot, e = conf.numel(), 0.0
    for k in range(bins):
        m = b == k
        if m.any():
            e += m.sum().item() / tot * abs(correct[m].mean().item() - conf[m].mean().item())
    return e


def evaluate(S: torch.Tensor, y: torch.Tensor, q, keep: torch.Tensor | None = None, per_class: bool = False, bs: int = 400_000) -> dict:
    """Coverage / size / full-set rate of {c : S[i, c] <= q} on the rows of S (optionally only rows with keep).
    q: float, a per-class vector [C], or a per-row vector [n]."""
    n = S.shape[0]
    hit_sum = size_sum = full_sum = cnt = 0.0
    cls_hit, cls_cnt = torch.zeros(C, dtype=torch.float64), torch.zeros(C, dtype=torch.float64)
    for i in range(0, n, bs):
        s = S[i:i + bs]
        yy = y[i:i + bs]
        if isinstance(q, float):
            qq = q
        elif q.numel() == C and q.dim() == 1 and n != C:
            qq = q.view(1, C)
        else:
            qq = q[i:i + bs].view(-1, 1)
        sets = s <= qq
        hit = sets[torch.arange(len(yy)), yy].double()
        sz = sets.sum(1).double()
        fu = sets.all(1).double()
        if keep is not None:
            k = keep[i:i + bs].double()
        else:
            k = torch.ones(len(yy), dtype=torch.float64)
        hit_sum += (hit * k).sum().item()
        size_sum += (sz * k).sum().item()
        full_sum += (fu * k).sum().item()
        cnt += k.sum().item()
        if per_class:
            cls_hit += torch.bincount(yy, weights=hit * k, minlength=C)
            cls_cnt += torch.bincount(yy, weights=k, minlength=C)
    out = dict(cov=hit_sum / cnt, size=size_sum / cnt, full=full_sum / cnt)
    if per_class:
        out["cls_cov"] = [float(a) if b > 0 else None for a, b in zip((cls_hit / cls_cnt.clamp(min=1)).tolist(), cls_cnt.tolist())]
    return out


def domain_weights(F, rows_cal, rows_te_sample, rows_te_all, seed, hidden=32, steps=100, wd=1e-3):
    """Cross-fitted MLP domain classifier (calibration = 1, test = 0). F(rows) -> [len(rows), d].
    Weights of calibration nodes come from the classifier not trained on them; test weights are the mean of the two folds."""
    g = torch.Generator().manual_seed(seed)
    pc, pt = torch.randperm(len(rows_cal), generator=g), torch.randperm(len(rows_te_sample), generator=g)
    halves_c = [rows_cal[pc[: len(pc) // 2]], rows_cal[pc[len(pc) // 2:]]]
    halves_t = [rows_te_sample[pt[: len(pt) // 2]], rows_te_sample[pt[len(pt) // 2:]]]
    wc = torch.zeros(len(rows_cal))
    inv = torch.empty(len(rows_cal), dtype=torch.long)
    wt = torch.zeros(len(rows_te_all))
    pos = {int(r): k for k, r in enumerate(rows_cal.tolist())}
    for k in (0, 1):
        torch.manual_seed(seed * 7 + k)
        Zc, Zt = F(halves_c[k]), F(halves_t[k])
        Z = torch.cat([Zc, Zt])
        t = torch.cat([torch.ones(len(Zc)), torch.zeros(len(Zt))])
        net = torch.nn.Sequential(torch.nn.Linear(Z.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1))
        opt = torch.optim.Adam(net.parameters(), 1e-2, weight_decay=wd)
        for _ in range(steps):
            opt.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(net(Z).squeeze(1), t).backward()
            opt.step()
        ratio = len(Zc) / len(Zt)
        with torch.no_grad():
            other = halves_c[1 - k]
            w_other = ratio * torch.exp(-net(F(other)).squeeze(1).clamp(-8, 8))
            for r, w in zip(other.tolist(), w_other.tolist()):
                wc[pos[int(r)]] = w
            for i in range(0, len(rows_te_all), 500_000):
                wt[i:i + 500_000] += 0.5 * ratio * torch.exp(-net(F(rows_te_all[i:i + 500_000])).squeeze(1).clamp(-8, 8))
    return wc, wt


def main():
    torch.set_num_threads(2)
    y = torch.from_numpy(np.load(f"{P.CACHE}/y.npy").astype(np.int64))
    deg = torch.from_numpy(np.load(f"{P.CACHE}/deg.npy").astype(np.int64))
    tr, va, te_all = (torch.from_numpy(np.load(f"{P.CACHE}/{s}.npy")) for s in ("train", "valid", "test"))
    nv, nt = len(va), len(te_all)
    pool = torch.cat([va, te_all])
    yp = y[pool]
    yv, yt = yp[:nv], yp[nv:]
    ld = torch.log1p(deg.float())
    ld = ((ld - ld[tr].mean()) / ld[tr].std()).view(-1, 1)
    p_tail = torch.bincount(yt, minlength=C).double() / nt
    e17 = {}
    for l in open(P.OUT):
        d = json.loads(l)
        if d["sel"] in ("beta", "ctrl"):
            e17[(d["sel"], d["model"], d["seed"], d["draw"])] = d["standard_cov"]
    done = set()
    if os.path.exists(OUT):
        done = {(json.loads(l)["model"], json.loads(l)["seed"]) for l in open(OUT) if json.loads(l)["sel"] == "done"}
    f = open(OUT, "a")
    for model in ("mlp", "sgc"):
        X = torch.from_numpy(np.load(f"{P.CACHE}/{'X' if model == 'mlp' else 'AX'}.npy"))
        mu, sd = X[tr].mean(0), X[tr].std(0).clamp(min=1e-6)
        X -= mu
        X /= sd
        for seed in P.SEEDS:
            if (model, seed) in done:
                continue
            t0 = time.time()
            gen = torch.Generator().manual_seed(seed)
            p = tr[torch.randperm(len(tr), generator=gen)]
            ntr = int(0.7 * len(p))
            fit_idx, tmp_idx = p[:ntr], p[ntr:]
            net, _ = P.fit(X[fit_idx], y[fit_idx], X[tmp_idx], y[tmp_idx], 256 if model == "mlp" else 0, seed)
            lt_tmp = P.logits_of(net, X, tmp_idx)
            T = fit_temperature(lt_tmp, y[tmp_idx])
            logits = P.logits_of(net, X, pool)
            sub = torch.randperm(nt, generator=torch.Generator().manual_seed(seed))[:200_000] + nv
            T_tail = fit_temperature(logits[sub], yp[sub])
            T_val = fit_temperature(logits[:nv], yv)
            probs = torch.softmax(logits / T, 1)
            del logits
            conf, pred = probs.max(1)
            ent = -(probs * probs.clamp(min=1e-12).log()).sum(1)
            S = score_matrix(probs, "aps", gen)
            tmp_probs = torch.softmax(lt_tmp / T, 1)
            del probs
            gc.collect()
            S_va, S_te = S[:nv], S[nv:]
            st_va = S_va.gather(1, yv.view(-1, 1)).squeeze(1)
            st_te = S_te.gather(1, yt.view(-1, 1)).squeeze(1)
            ok = (pred == yp).float()
            cc = conf[:nv], conf[nv:]
            cell = dict(sel="cell", model=model, seed=seed, T=float(T), T_val=float(T_val), T_tail=float(T_tail),
                        ks_val=ks_uniform(st_va), ks_tail=ks_uniform(st_te),
                        ece_val=ece(cc[0], ok[:nv]), ece_tail=ece(cc[1], ok[nv:]),
                        ece_heldout_train=ece(tmp_probs.max(1).values, (tmp_probs.argmax(1) == y[tmp_idx]).float()),
                        acc_val=float(ok[:nv].mean()), acc_tail=float(ok[nv:].mean()),
                        conf_val=float(cc[0].mean()), conf_tail=float(cc[1].mean()),
                        score_hist_val=torch.histc(st_va, 10, 0, 1).div(nv).tolist(), score_hist_tail=torch.histc(st_te, 10, 0, 1).div(nt).tolist(),
                        tv_class=float(0.5 * (torch.bincount(yv, minlength=C).double() / nv - p_tail).abs().sum()),
                        cls_acc_tail=[float(ok[nv:][yt == c].mean()) if (yt == c).any() else None for c in range(C)],
                        cls_acc_val=[float(ok[:nv][yv == c].mean()) if (yv == c).any() else None for c in range(C)])
            f.write(json.dumps(cell) + "\n")
            f.flush()
            print(model, seed, f"fit+scores {time.time() - t0:.0f}s", {k: round(v, 4) for k, v in cell.items() if isinstance(v, float)}, flush=True)
            # domain-classifier inputs
            cf = torch.stack([conf, ent, ld[pool].squeeze(1)], 1)
            cf = (cf - cf[:nv].mean(0)) / cf[:nv].std(0).clamp(min=1e-6)
            F_feat = lambda rows: torch.cat([X[pool[rows]], ld[pool[rows]]], 1)  # noqa: E731
            F_conf = lambda rows: cf[rows]  # noqa: E731
            tail_rows = torch.arange(nv, nv + nt)
            for r in range(P.N_DRAWS):
                gd = torch.Generator().manual_seed(100_000 * seed + r)
                cal = torch.randperm(nv, generator=gd)[:P.N_CAL]            # rows (= validation-tier positions)
                cal_s, ycal = st_va[cal], yv[cal]
                row = dict(sel="draw", model=model, seed=seed, draw=r)
                q = conformal_quantile(cal_s, P.ALPHA)
                res = evaluate(S_te, yt, q, per_class=True)
                row["standard"] = dict(res, q=q, e17_cov=e17.get(("beta", model, seed, r)))
                row["cal_cov"] = float((cal_s <= q).float().mean())
                # classwise CP
                qc = torch.tensor([conformal_quantile(cal_s[ycal == c], P.ALPHA) if (ycal == c).sum() >= 1 else float("inf") for c in range(C)], dtype=torch.float32)
                row["classwise"] = dict(evaluate(S_te, yt, qc, per_class=True), n_inf=int(torch.isinf(qc).sum()))
                # oracle label shift
                pc = (torch.bincount(ycal, minlength=C).double() + 1) / (len(ycal) + C)
                w = (p_tail / pc).float()
                wcal = w[ycal]
                qls = weighted_quantiles(cal_s, wcal, w.mean().view(1), P.ALPHA)
                row["labelshift_oracle"] = dict(evaluate(S_te, yt, float(qls[0])), ess=float(wcal.sum() ** 2 / (wcal ** 2).sum()))
                # nonlinear covariate weighting
                gs = torch.Generator().manual_seed(7_000_000 + 100_000 * seed + r)
                ts = tail_rows[torch.randperm(nt, generator=gs)[:20_000]]
                for name, F in (("dom_features", F_feat), ("dom_conf", F_conf)):
                    wc_, wt_ = domain_weights(F, cal, ts, tail_rows, seed=1000 * seed + r)
                    qq = weighted_quantiles(cal_s, wc_, wt_, P.ALPHA)
                    row[name] = dict(evaluate(S_te, yt, qq), ess=float(wc_.sum() ** 2 / (wc_ ** 2).sum()), wmax=float(wc_.max() / wc_.mean()))
                    del qq, wt_
                # label budget: m random test-tier nodes, removed from the test set (same draws as the E17 control)
                gc_ = torch.Generator().manual_seed(100_000 * seed + 1000 + r)
                pm = torch.randperm(nt, generator=gc_)[:5000]
                keep = torch.ones(nt, dtype=torch.bool)
                keep[pm] = False
                for m in BUDGETS:
                    qm = conformal_quantile(st_te[pm[:m]], P.ALPHA)
                    row[f"budget_{m}"] = dict(evaluate(S_te, yt, qm, keep=keep), q=qm)
                row["budget_5000"]["e17_ctrl_cov"] = e17.get(("ctrl", model, seed, r))
                f.write(json.dumps(row) + "\n")
                f.flush()
            f.write(json.dumps(dict(sel="done", model=model, seed=seed)) + "\n")
            f.flush()
            print(model, seed, f"done {time.time() - t0:.0f}s", flush=True)
            del S, S_va, S_te, conf, pred, ent, cf, st_va, st_te, ok, tmp_probs
            gc.collect()
        del X
        gc.collect()
    f.close()


if __name__ == "__main__":
    main()
