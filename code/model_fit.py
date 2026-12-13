# -*- coding: utf-8 -*-
"""Model fit and model comparison for the GSEM (Tables 4 and A.7).

Because the GSEM is recursive and its equations have no correlated
disturbances, the joint density of the endogenous variables factorizes:
  f(Y, Z, V, S | X) = f(Y | Z, V, S, X) f(Z | X) f(V | X) f(S | V),
so the system log-likelihood is the sum of the equation log-likelihoods and
the number of free parameters is the sum over equations. The restricted
("direct-effects-only") model keeps all four endogenous variables in the
likelihood and only sets the slopes of the mediator equations to zero; it is
therefore nested in the GSEM and the likelihood-ratio statistic has a
chi-square reference distribution with df = number of restricted slopes.
Penalized log-likelihoods are used for the tests (Heinze and Schemper 2002).
"""
import os

import numpy as np
import torch
torch.set_num_threads(4)
import pandas as pd
from scipy import stats

from common import (CATS, MED_EQS, OUT, OUT_REGS, POI, GSEM, _design, firth_logit,
                       firth_mnl, load)

df = load()
n = len(df)
g = GSEM().fit(df)
rows = []
null_pll = {}
for m, regs in MED_EQS.items():
    f = g.med[m]
    f0 = firth_logit(np.ones((n, 1)), df[m].to_numpy(float))
    null_pll[m] = f0["pll"]
    k = len(regs) + 1
    rows.append(dict(equation=m, link="logit", n=n, events=int(df[m].sum()), k=k,
                     ll=f["ll"], pll=f["pll"], ll0=f0["ll"],
                     mcfadden=1 - f["ll"] / f0["ll"],
                     aic=-2 * f["ll"] + 2 * k, bic=-2 * f["ll"] + np.log(n) * k,
                     lr=2 * (f["pll"] - f0["pll"]), lr_df=len(regs)))
K = len(CATS)
X0 = np.ones((n, 1))
f0 = firth_mnl(X0, df["y"].to_numpy(), CATS.index("MINOR"), K)
k = (K - 1) * (len(OUT_REGS) + 1)
fo = g.out
rows.append(dict(equation="damage severity", link="multinomial logit", n=n,
                 events=int((df.y != 1).sum()), k=k, ll=fo["ll"], pll=fo["pll"],
                 ll0=f0["ll"], mcfadden=1 - fo["ll"] / f0["ll"],
                 aic=-2 * fo["ll"] + 2 * k, bic=-2 * fo["ll"] + np.log(n) * k,
                 lr=2 * (fo["pll"] - f0["pll"]), lr_df=k - (K - 1)))
tab = pd.DataFrame(rows)
tot_k = int(tab.k.sum())
tot_ll = tab.ll.sum()
sysrow = dict(equation="system", link="", n=n, events=np.nan, k=tot_k, ll=tot_ll,
              pll=tab.pll.sum(), ll0=tab.ll0.sum(), mcfadden=np.nan,
              aic=-2 * tot_ll + 2 * tot_k, bic=-2 * tot_ll + np.log(n) * tot_k,
              lr=np.nan, lr_df=np.nan)
tab = pd.concat([tab, pd.DataFrame([sysrow])], ignore_index=True)
tab["lr_p"] = stats.chi2.sf(tab.lr, tab.lr_df)

# restricted model: mediator slopes set to zero, same endogenous variables
lr_med = sum(2 * (g.med[m]["pll"] - null_pll[m]) for m in MED_EQS)
df_med = sum(len(r) for r in MED_EQS.values())
k_res = tot_k - df_med
ll_res = tot_ll - sum(g.med[m]["ll"] for m in MED_EQS) + sum(
    firth_logit(np.ones((n, 1)), df[m].to_numpy(float))["ll"] for m in MED_EQS)
comp = [dict(model="Final GSEM", k=tot_k, ll=tot_ll, aic=-2 * tot_ll + 2 * tot_k,
             bic=-2 * tot_ll + np.log(n) * tot_k, lr=np.nan, df=np.nan, p=np.nan),
        dict(model="Mediator slopes restricted to zero", k=k_res, ll=ll_res,
             aic=-2 * ll_res + 2 * k_res, bic=-2 * ll_res + np.log(n) * k_res,
             lr=lr_med, df=df_med, p=stats.chi2.sf(lr_med, df_med))]

# built-environment direct paths: joint test in the damage equation
be = [r for r in OUT_REGS if r in POI + ["Traffic_signals", "Mutiple_lane_numbers"]]
regs_nobe = [r for r in OUT_REGS if r not in be]
fnb = firth_mnl(_design(df, regs_nobe), df["y"].to_numpy(), CATS.index("MINOR"), K)
lr_be = 2 * (fo["pll"] - fnb["pll"])
df_be = (K - 1) * len(be)
k_nb = k - df_be
comp.append(dict(model="Damage equation without built-environment variables",
                 k=k_nb, ll=fnb["ll"], aic=-2 * fnb["ll"] + 2 * k_nb,
                 bic=-2 * fnb["ll"] + np.log(n) * k_nb, lr=lr_be, df=df_be,
                 p=stats.chi2.sf(lr_be, df_be), block="damage equation only"))
comp = pd.DataFrame(comp)

# ordinal alternative for the damage block: proportional-odds logit with the
# same regressors, ordered none < minor < moderate < major
Xo = torch.as_tensor(df[OUT_REGS].astype(float).to_numpy())
yo = torch.as_tensor(df["y"].to_numpy())
mu, sd = Xo.mean(0), Xo.std(0)
Xs = (Xo - mu) / sd
par = torch.zeros(Xs.shape[1] + K - 1, requires_grad=True)


def ord_nll():
    b = par[:Xs.shape[1]]
    c0 = par[Xs.shape[1]]
    cuts = torch.cat([c0.view(1), c0 + torch.cumsum(torch.exp(par[Xs.shape[1] + 1:]), 0)])
    eta = Xs @ b
    cdf = torch.sigmoid(cuts.view(1, -1) - eta.view(-1, 1))
    cdf = torch.cat([torch.zeros(len(eta), 1), cdf, torch.ones(len(eta), 1)], 1)
    pr = cdf[torch.arange(len(eta)), yo + 1] - cdf[torch.arange(len(eta)), yo]
    return -torch.log(pr.clamp_min(1e-300)).sum()


opt = torch.optim.LBFGS([par], lr=1, max_iter=500, line_search_fn="strong_wolfe",
                        tolerance_grad=1e-10, tolerance_change=1e-14)


def _cl():
    opt.zero_grad()
    f = ord_nll()
    f.backward()
    return f


for _ in range(5):
    opt.step(_cl)


class _OM:
    llf = -float(ord_nll())


om = _OM()
k_o = len(OUT_REGS) + K - 1
ordinal = dict(model="Proportional-odds logit (damage equation)", k=k_o, ll=om.llf,
               aic=-2 * om.llf + 2 * k_o, bic=-2 * om.llf + np.log(n) * k_o)
mnl_ml = firth_mnl(_design(df, OUT_REGS), df["y"].to_numpy(), CATS.index("MINOR"), K,
                   firth=False)
mnl_row = dict(model="Multinomial logit (damage equation, unpenalized ML)", k=k,
               ll=mnl_ml["ll"], aic=-2 * mnl_ml["ll"] + 2 * k,
               bic=-2 * mnl_ml["ll"] + np.log(n) * k)
# Brant-type check: does the effect of each key variable keep one direction
# across the cumulative splits? (estimated by separate binary logits)
splits = {}
for j in (1, 2, 3):
    yb = (df["y"] >= j).astype(float).to_numpy()
    splits[j] = firth_logit(_design(df, OUT_REGS), yb)["b"]
brant = pd.DataFrame({"x": OUT_REGS,
                      ">=minor": splits[1][1:], ">=moderate": splits[2][1:],
                      ">=major": splits[3][1:]})
brant.to_csv(os.path.join(OUT, "cumulative_logit_coefficients.csv"), index=False)

tab.to_csv(os.path.join(OUT, "fit_by_equation.csv"), index=False)
comp.to_csv(os.path.join(OUT, "restricted_model_comparison.csv"), index=False)
pd.DataFrame([mnl_row, ordinal]).to_csv(os.path.join(OUT, "ordinal_vs_multinomial.csv"),
                                        index=False)
pd.set_option("display.width", 220)
print(tab.round(3).to_string())
print(comp.round(3).to_string())
print(pd.DataFrame([mnl_row, ordinal]).round(3).to_string())
print(brant.round(2).to_string())


# standard errors of the proportional-odds benchmark
def _nll_at(q):
    b = q[:Xs.shape[1]]
    c0 = q[Xs.shape[1]]
    cuts = torch.cat([c0.view(1), c0 + torch.cumsum(torch.exp(q[Xs.shape[1] + 1:]), 0)])
    eta = Xs @ b
    cdf = torch.sigmoid(cuts.view(1, -1) - eta.view(-1, 1))
    cdf = torch.cat([torch.zeros(len(eta), 1), cdf, torch.ones(len(eta), 1)], 1)
    pr = cdf[torch.arange(len(eta)), yo + 1] - cdf[torch.arange(len(eta)), yo]
    return -torch.log(pr.clamp_min(1e-300)).sum()


Hm = torch.autograd.functional.hessian(_nll_at, par.detach()).numpy()
cov = np.linalg.inv(Hm)
sdv = sd.numpy()
po = pd.DataFrame({"x": OUT_REGS, "b": par.detach().numpy()[:Xs.shape[1]] / sdv,
                   "se": np.sqrt(np.diag(cov))[:Xs.shape[1]] / sdv})
po["p"] = 2 * stats.norm.sf(np.abs(po.b / po.se))
po.to_csv(os.path.join(OUT, "proportional_odds_coefficients.csv"), index=False)
print(po.round(3).to_string())
