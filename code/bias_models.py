# -*- coding: utf-8 -*-
"""Re-estimation of the pathways under explicit models of bias (Table A.9).

  A. Spatial confounding: spatial+ deconfounding. Moran eigenvector maps
     (MEMs) of the crash locations are used (i) to remove the spatially
     structured part of every built-environment exposure, which can be
     confounded with unmeasured spatial factors, and (ii) as spatial filters
     in every equation (Dupont et al. 2022; Griffith and Peres-Neto 2006).
  B. Damage misclassification: the damage equation is estimated with a
     misclassification-corrected likelihood,
        P(observed j | x) = sum_k psi_kj P(true k | x),
     where psi moves a crash to an adjacent grade with probability pi. The
     profile likelihood over pi shows how much misclassification the data
     support, and the pathways are re-estimated on the true-grade scale.
  C. Negative controls: joint association of the built-environment variables
     with outcomes that they cannot cause.

Measurement error of the map layer is treated in simex.py.
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from scipy import stats

from common import (N_WORK, CATS, MED_EQS, OUT, OUT_REGS, POI, SEED, GSEM, _design,
                    firth_logit, load)
from gsem_bootstrap import quantities

BE = POI + ["Traffic_signals"]
B = int(os.environ.get("N_BOOT_CHECKS", 400))


# ===================================================== A. spatial+ (MEMs)
def mems(df, k=20, bw_km=1.0, cut_km=4.0):
    lat0 = np.radians(df.Latitude.mean())
    x = df.Longitude.to_numpy() * 111.32 * np.cos(lat0)
    y = df.Latitude.to_numpy() * 110.57
    D = np.sqrt((x[:, None] - x[None]) ** 2 + (y[:, None] - y[None]) ** 2)
    W = np.exp(-(D / bw_km) ** 2) * (D < cut_km)
    np.fill_diagonal(W, 0)
    n = len(df)
    C = np.eye(n) - np.ones((n, n)) / n
    ev, V = np.linalg.eigh(C @ W @ C)
    order = np.argsort(ev)[::-1]
    ev, V = ev[order], V[:, order]
    moran = ev * n / W.sum()
    keep = np.where(moran > 0.25)[0][:k]
    return V[:, keep], moran[keep]


def spatial_plus(df, k_filter=10):
    d = df.copy()
    E, mi = mems(d)
    Z = np.column_stack([np.ones(len(d)), E])
    share = {}
    for x in BE:
        v = d[x].to_numpy(float)
        b = np.linalg.lstsq(Z, v, rcond=None)[0]
        r = v - Z @ b
        share[x] = 1 - r.var() / v.var()
        d[x] = r + v.mean()
    names = []
    for j in range(min(k_filter, E.shape[1])):
        d["MEM%d" % (j + 1)] = E[:, j] * np.sqrt(len(d))
        names.append("MEM%d" % (j + 1))
    med = {m: (r + names if m != "Slowing_Stopping" else r) for m, r in MED_EQS.items()}
    return d, dict(med_eqs=med, out_regs=OUT_REGS + names), share, mi


# ======================================= B. misclassification-corrected MNL
def psi_matrix(pi, K=4):
    P = np.eye(K) * (1 - pi)
    for k in range(K):
        nb = [j for j in (k - 1, k + 1) if 0 <= j < K]
        for j in nb:
            P[k, j] = pi / len(nb)
    return P


def mnl_misclass(X, y, K, ref, pi, iters=200, b0=None, firth=True, ridge=1e-3):
    Xt = torch.as_tensor(X)
    n, p = X.shape
    Psi = torch.as_tensor(psi_matrix(pi, K))
    order = [ref] + [k for k in range(K) if k != ref]
    perm = torch.as_tensor(order)
    Y = torch.zeros(n, K)
    Y[torch.arange(n), torch.as_tensor(y)] = 1.0
    theta = torch.zeros((K - 1) * p) if b0 is None else torch.as_tensor(b0).clone()
    theta.requires_grad_(True)

    def parts():
        B = theta.view(K - 1, p)
        eta_o = torch.cat([torch.zeros(n, 1), Xt @ B.T], 1)       # columns in `order`
        P_o = torch.softmax(eta_o, 1)
        P = torch.zeros(n, K)
        P[:, perm] = P_o                                           # true-grade probs
        Q = P @ Psi                                                # observed-grade probs
        return P_o, P, Q

    def obj():
        P_o, P, Q = parts()
        ll = (Y * torch.log(Q.clamp_min(1e-300))).sum()
        if not firth:
            return -(ll - 0.5 * ridge * (theta ** 2).sum()), ll
        # Jeffreys (Firth-type) penalty of the corrected model: expected
        # information G_i = (Psi' W_i)' diag(1/q_i) (Psi' W_i) per crash
        Wfull = torch.diag_embed(P_o) - P_o[:, :, None] * P_o[:, None, :]
        Wn = Wfull[:, :, 1:]                                       # d p_order / d eta_nonref
        Wt = torch.zeros(n, K, K - 1)
        Wt[:, perm, :] = Wn
        A = torch.einsum("kj,ika->ija", Psi, Wt)                    # d q / d eta
        G = torch.einsum("ija,ij,ijb->iab", A, 1 / Q.clamp_min(1e-12), A)
        I = torch.einsum("iab,ij,ik->ajbk", G, Xt, Xt).reshape((K - 1) * p, (K - 1) * p)
        return -(ll + 0.5 * torch.linalg.slogdet(I)[1]), ll

    opt = torch.optim.LBFGS([theta], lr=1, max_iter=iters, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-9, tolerance_change=1e-12, history_size=50)

    def cl():
        opt.zero_grad()
        f, _ = obj()
        f.backward()
        return f
    for _ in range(4):
        opt.step(cl)
    with torch.no_grad():
        f, ll = obj()
    Bfull = np.zeros((K, p))
    Bn = theta.detach().view(K - 1, p).numpy()
    for j, k in enumerate(order[1:]):
        Bfull[k] = Bn[j]
    return dict(B=Bfull, theta=theta.detach().numpy(), ll=float(ll), pll=-float(f), order=order)


class GSEMMis(GSEM):
    """GSEM whose damage equation uses the misclassification-corrected
    likelihood; p_out returns true-grade probabilities."""

    def __init__(self, pi, **kw):
        super().__init__(**kw)
        self.pi = pi

    def fit(self, df, w=None, warm=None):
        self.med = {}
        for m, regs in self.med_eqs.items():
            self.med[m] = firth_logit(_design(df, regs), df[m].to_numpy(float))
        X = _design(df, self.out_regs)
        b0 = warm.out["theta"] if warm is not None else None
        self.out = mnl_misclass(X, df["y"].to_numpy(), len(self.cats),
                                self.cats.index(self.ref), self.pi, b0=b0)
        self.df = df
        return self


# ================================================== bootstrap helper
_S = {}


def _init(kind, arg):
    torch.set_num_threads(1)
    df = load()
    if kind == "spatial_plus":
        d, kw, _, _ = spatial_plus(df)
        _S.update(df=d, kw=kw, model=lambda: GSEM(**kw))
    else:
        _S.update(df=df, kw={}, model=lambda: GSEMMis(arg))
    _S["ref"] = _S["model"]().fit(_S["df"])


def _boot(seed):
    rng = np.random.default_rng(seed)
    d = _S["df"].iloc[rng.integers(0, len(_S["df"]), len(_S["df"]))].reset_index(drop=True)
    try:
        g = _S["model"]().fit(d, warm=_S["ref"])
        return quantities(g, d, light=True)
    except Exception:
        return {}


def boot_summary(kind, arg, est, tag):
    seeds = [int(s) for s in np.random.SeedSequence(SEED + len(tag)).generate_state(B)]
    with Pool(N_WORK, initializer=_init, initargs=(kind, arg)) as pool:
        bs = pool.map(_boot, seeds, chunksize=4)
    rows = []
    for k, th in est.items():
        if k.startswith("check"):
            continue
        b = np.array([x.get(k, np.nan) for x in bs], float)
        b = b[np.isfinite(b)]
        lo, hi = np.quantile(b, [0.025, 0.975])
        p = max(2 * min(np.mean(b <= 0), np.mean(b >= 0)), 1 / len(b))
        rows.append(dict(scenario=tag, key=k, est=th, lo=lo, hi=hi, p=p))
    return pd.DataFrame(rows)


def main():
    which = sys.argv[1:] or ["spatial", "misclass", "negctl"]
    df = load()
    if "spatial" in which:
        d, kw, share, mi = spatial_plus(df)
        g = GSEM(**kw).fit(d)
        est = quantities(g, d, light=True)
        res = boot_summary("spatial_plus", None, est, "spatial_plus")
        res.to_csv(os.path.join(OUT, "spatial_plus.csv"), index=False)
        pd.DataFrame({"x": list(share), "spatial_share": list(share.values())}).to_csv(
            os.path.join(OUT, "spatial_plus_shares.csv"), index=False)
        print("spatial+ done; MEMs used:", len(mi), "Moran I range", mi.min().round(2),
              mi.max().round(2), flush=True)
    if "misclass" in which:
        rows = []
        prev = None
        for pi in (0.0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20):
            g = GSEMMis(pi).fit(df, warm=prev)
            prev = g
            q = quantities(g, df, light=True)
            Xd = _design(df, OUT_REGS)
            ml = mnl_misclass(Xd, df["y"].to_numpy(), 4, CATS.index("MINOR"), pi, firth=False,
                              b0=g.out["theta"])
            rows.append(dict(pi=pi, ll=g.out["ll"], pll=g.out["pll"], ll_ml=ml["ll"],
                             **{k: v for k, v in q.items() if k.startswith(("ame|", "ind|"))}))
            print("pi", pi, "ll", round(g.out["ll"], 3), flush=True)
        prof = pd.DataFrame(rows)
        prof.to_csv(os.path.join(OUT, "misclassification_profile.csv"), index=False)
        for pi, tag in ((0.05, "misclass_pi05"), (0.10, "misclass_pi10")):
            g = GSEMMis(pi).fit(df)
            est = quantities(g, df, light=True)
            res = boot_summary("misclass", pi, est, tag)
            res.to_csv(os.path.join(OUT, "%s.csv" % tag), index=False)
        print("misclassification done", flush=True)
    if "negctl" in which:
        from penalized_lr_tests import pen_fit
        rows = []
        n = len(df)
        ctrl = [r for r in OUT_REGS if r not in BE + ["Mutiple_lane_numbers", "Weather",
                                                       "Quarter2", "Quarter4"]]
        for out_name, yv in (("Clear weather", df["Weather"]), ("Second quarter", df["Quarter2"]),
                             ("Fourth quarter", df["Quarter4"])):
            regs = ctrl + BE
            X = np.column_stack([np.ones(n), df[regs].to_numpy(float)])
            p = X.shape[1]
            full = pen_fit(X, yv.to_numpy().astype(int), 0, 2, np.ones(p, bool))
            mask = np.array([j == 0 or regs[j - 1] not in BE for j in range(p)])
            res_ = pen_fit(X, yv.to_numpy().astype(int), 0, 2, mask)
            lr = 2 * (full - res_)
            dfree = int((~mask).sum())
            rows.append(dict(outcome=out_name, lr=lr, df=dfree, p=stats.chi2.sf(lr, dfree)))
            print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "negative_controls.csv"), index=False)


if __name__ == "__main__":
    main()
