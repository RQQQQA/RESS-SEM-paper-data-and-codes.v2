# -*- coding: utf-8 -*-
"""Penalized likelihood-ratio tests (Heinze and Ploner 2003) for the nested
comparisons of Table 4. The restricted model is fitted by maximizing the
full model's penalized log-likelihood, l(b) + 0.5 log|I_full(b)|, with the
tested coefficients fixed at zero, so that both fits use the same penalty
and the statistic has an asymptotic chi-square distribution. Unpenalized ML
cannot be used because the VRU equation is quasi-separated."""
import os
import numpy as np
import pandas as pd
import torch
from scipy import stats
torch.set_num_threads(8)
from common import BE_MED, CATS, MED_EQS, OUT, OUT_REGS, POI, _mnl_info, load

df = load()
n = len(df)


def pen_fit(X, y, ref, K, free):
    """free: boolean mask over (K-1)*p contrast coefficients."""
    Xt = torch.as_tensor(X)
    p = X.shape[1]
    order = [ref] + [k for k in range(K) if k != ref]
    yy = torch.as_tensor(np.array([order.index(v) for v in y]))
    Y = torch.zeros(n, K)
    Y[torch.arange(n), yy] = 1.0
    freet = torch.as_tensor(free)
    theta = torch.zeros(int(free.sum()), requires_grad=True)

    def full():
        t = torch.zeros((K - 1) * p)
        t = t.masked_scatter(freet, theta)
        return t

    def obj():
        B = full().view(K - 1, p)
        eta = torch.cat([torch.zeros(n, 1), Xt @ B.T], 1)
        logP = torch.log_softmax(eta, 1)
        I = _mnl_info(Xt, torch.exp(logP))
        return -((Y * logP).sum() + 0.5 * torch.linalg.slogdet(I)[1])
    opt = torch.optim.LBFGS([theta], lr=1, max_iter=300, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-10, tolerance_change=1e-14)

    def cl():
        opt.zero_grad()
        f = obj()
        f.backward()
        return f
    for _ in range(5):
        opt.step(cl)
    return -float(obj())


rows = []
tot, tdf = 0.0, 0
for m, regs in MED_EQS.items():
    X = np.column_stack([np.ones(n), df[regs].to_numpy(float)])
    y = df[m].to_numpy().astype(int)
    p = X.shape[1]
    full = pen_fit(X, y, 0, 2, np.ones(p, bool))
    mask = np.zeros(p, bool)
    mask[0] = True
    res = pen_fit(X, y, 0, 2, mask)
    lr = 2 * (full - res)
    tot += lr
    tdf += p - 1
    rows.append(dict(test="mediator slopes: %s" % m, lr=lr, df=p - 1,
                     p=stats.chi2.sf(lr, p - 1)))
rows.append(dict(test="all mediator slopes (restricted model)", lr=tot, df=tdf,
                 p=stats.chi2.sf(tot, tdf)))
# built-environment slopes only (H1), other regressors kept free
tbe, tbdf = 0.0, 0
for m in ("regular_crossing", "VRU"):
    regs = MED_EQS[m]
    X = np.column_stack([np.ones(n), df[regs].to_numpy(float)])
    y = df[m].to_numpy().astype(int)
    p = X.shape[1]
    full = pen_fit(X, y, 0, 2, np.ones(p, bool))
    mask = np.array([True] + [r not in BE_MED for r in regs])
    res = pen_fit(X, y, 0, 2, mask)
    lr = 2 * (full - res)
    k = int((~mask).sum())
    tbe, tbdf = tbe + lr, tbdf + k
    rows.append(dict(test="built-environment slopes: %s" % m, lr=lr, df=k, p=stats.chi2.sf(lr, k)))
rows.append(dict(test="built-environment slopes of the mediator equations", lr=tbe, df=tbdf,
                 p=stats.chi2.sf(tbe, tbdf)))
X = np.column_stack([np.ones(n), df[OUT_REGS].to_numpy(float)])
y = df["y"].to_numpy()
p = X.shape[1]
be = set(POI + ["Traffic_signals", "Mutiple_lane_numbers"])
full = pen_fit(X, y, CATS.index("MINOR"), 4, np.ones(3 * p, bool))
mask = np.array([not (j > 0 and OUT_REGS[j - 1] in be) for _ in range(3) for j in range(p)])
res = pen_fit(X, y, CATS.index("MINOR"), 4, mask)
lr = 2 * (full - res)
rows.append(dict(test="built-environment variables in the damage equation", lr=lr,
                 df=int((~mask).sum()), p=stats.chi2.sf(lr, int((~mask).sum()))))
mask = np.array([j == 0 for _ in range(3) for j in range(p)])
res = pen_fit(X, y, CATS.index("MINOR"), 4, mask)
lr = 2 * (full - res)
rows.append(dict(test="all regressors in the damage equation", lr=lr,
                 df=int((~mask).sum()), p=stats.chi2.sf(lr, int((~mask).sum()))))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT, "penalized_lr_tests.csv"), index=False)
print(out.round(4).to_string())
