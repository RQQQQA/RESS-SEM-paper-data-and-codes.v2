# -*- coding: utf-8 -*-
"""Verification of the variables and of the estimators (Table A.2).

a. Variable audit: intersection vs crossing-context 2 x 2 table; source of the
   multiple-lane indicator (lane count >= 4).
b. Verification of the Firth estimators:
     - binary Firth logit vs an independent scipy implementation;
     - Firth MNL vs an independent scipy implementation (numerical gradient);
     - Firth MNL with K = 2 vs the binary Firth logit (reference constraint);
     - unpenalized fits vs statsmodels (Logit, MNLogit).
c. Proportional-odds diagnostics: LR test of proportional odds within the MNL
   family and out-of-sample log-loss / Brier score of the MNL and PO models.
d. Bootstrap stability: failed fits and extreme replicates.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats

from common import (CATS, MED_EQS, OUT, OUT_REGS, SEED, _design, firth_logit, firth_mnl, load,
                    mnl_prob)

warnings.filterwarnings("ignore")


# ================================================================ a. audit
def audit():
    df, meta = load(raw_meta=True)
    rows = []
    t = pd.crosstab(df.Intersection, df.regular_crossing)
    rows.append(dict(item="intersection x crossing", a11=int(t.loc[1, 1]), a10=int(t.loc[1, 0]),
                     a01=int(t.loc[0, 1]), a00=int(t.loc[0, 0]),
                     r=float(np.corrcoef(df.Intersection, df.regular_crossing)[0, 1])))
    nl = np.rint(np.exp(df["lanes"])).astype(int)
    lane = pd.crosstab(nl, df.Mutiple_lane_numbers)
    rows.append(dict(item="multiple lanes = lane count >= 4",
                     agree=float(np.mean((nl >= 4).astype(int) == df.Mutiple_lane_numbers))))
    rows.append(dict(item="Mutiple_numbers identical to Mutiple_lane_numbers",
                     agree=float(np.mean(df.Mutiple_numbers == df.Mutiple_lane_numbers))))
    rows.append(dict(item="multiple lanes vs multiple vehicles involved",
                     agree=float(np.mean(df.Mutiple_Vehicles_invovled_ == df.Mutiple_lane_numbers))))
    disc = df.index[(df.Intersection == 0) & (df.regular_crossing == 1)]
    txt = meta.Description.astype(str).str.lower()
    rows.append(dict(item="discordant cases mentioning an intersection/junction/stop sign/turn",
                     a01=int(len(disc)),
                     agree=int(txt[disc].str.contains("intersection|stop sign|turning|red light").sum())))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "variable_audit.csv"), index=False)
    lane.to_csv(os.path.join(OUT, "lane_counts.csv"))
    print(pd.DataFrame(rows).to_string())
    print(lane)


# ======================================================= b. Firth verification
def _ll_logit(b, X, y, firth):
    eta = X @ b
    ll = np.sum(y * eta - np.logaddexp(0, eta))
    if firth:
        p = 1 / (1 + np.exp(-eta))
        I = X.T @ ((p * (1 - p))[:, None] * X)
        ll += 0.5 * np.linalg.slogdet(I)[1]
    return -ll


def _ll_mnl(theta, X, Y, firth, K):
    n, p = X.shape
    B = np.vstack([np.zeros(p), theta.reshape(K - 1, p)])      # row 0 = reference
    eta = X @ B.T
    lse = np.logaddexp.reduce(eta, axis=1)
    ll = np.sum(Y * (eta - lse[:, None]))
    if firth:
        P = np.exp(eta - lse[:, None])[:, 1:]
        # information assembled block by block: I_ab = X' diag(w_ab) X,
        # w_ab = p_a (1[a = b] - p_b)
        m = K - 1
        I = np.zeros((m * p, m * p))
        for a in range(m):
            for b in range(m):
                w = P[:, a] * ((a == b) - P[:, b])
                I[a * p:(a + 1) * p, b * p:(b + 1) * p] = X.T @ (w[:, None] * X)
        ll += 0.5 * np.linalg.slogdet(I)[1]
    return -ll


def verify_firth():
    import statsmodels.api as sm
    df = load()
    rows = []
    # binary equations
    for m, regs in MED_EQS.items():
        X = _design(df, regs)
        y = df[m].to_numpy(float)
        ours = firth_logit(X, y)
        ind = optimize.minimize(_ll_logit, np.zeros(X.shape[1]), args=(X, y, True),
                                method="BFGS", options=dict(gtol=1e-8, maxiter=5000))
        rows.append(dict(check="Firth logit vs independent scipy (%s)" % m,
                         max_abs_diff=float(np.max(np.abs(ours["b"] - ind.x))),
                         pll_ours=ours["pll"], pll_ref=-ind.fun))
        try:
            ml = firth_logit(X, y, firth=False)
            sm_fit = sm.Logit(y, X).fit(disp=0, maxiter=500)
            rows.append(dict(check="ML logit vs statsmodels (%s)" % m,
                             max_abs_diff=float(np.max(np.abs(ml["b"] - sm_fit.params))),
                             pll_ours=ml["ll"], pll_ref=sm_fit.llf))
        except Exception as e:
            rows.append(dict(check="ML logit vs statsmodels (%s): %s" % (m, type(e).__name__)))
    # damage equation, K = 4
    X = _design(df, OUT_REGS)
    y = df["y"].to_numpy()
    K = 4
    ref = CATS.index("MINOR")
    ours = firth_mnl(X, y, ref, K)
    order = ours["order"]
    yy = np.array([order.index(v) for v in y])
    Y = np.eye(K)[yy]
    th0 = ours["theta"] + 0.05 * np.random.default_rng(1).standard_normal(len(ours["theta"]))
    ind = optimize.minimize(_ll_mnl, th0, args=(X, Y, True, K), method="L-BFGS-B",
                            options=dict(maxiter=20000, maxfun=10 ** 7, ftol=1e-14, gtol=1e-7))
    rows.append(dict(check="Firth MNL vs independent numpy/scipy implementation",
                     max_abs_diff=float(np.max(np.abs(ours["theta"] - ind.x))),
                     pll_ours=ours["pll"], pll_ref=-ind.fun))
    Pa = mnl_prob(X, ours["B"])
    Bb = np.zeros_like(ours["B"])
    for j, k in enumerate(order[1:]):
        Bb[k] = ind.x.reshape(K - 1, -1)[j]
    Pb = mnl_prob(X, Bb)
    rows.append(dict(check="Firth MNL fitted probabilities, max abs diff",
                     max_abs_diff=float(np.abs(Pa - Pb).max())))
    # K = 2 reduction: MNL machinery on a binary outcome equals the Firth logit
    yb = ((df.MOD == 1) | (df.MAJOR == 1)).astype(int).to_numpy()
    mb = firth_mnl(X, yb, 0, 2)
    lb = firth_logit(X, yb.astype(float))
    rows.append(dict(check="Firth MNL with K = 2 vs Firth logit (reference constraint)",
                     max_abs_diff=float(np.max(np.abs(mb["B"][1] - lb["b"]))),
                     pll_ours=mb["pll"], pll_ref=lb["pll"]))
    # Unpenalized MNL vs statsmodels on a reduced specification. No crash without
    # damage occurred at night, so the intercept and time-of-day contrasts of that
    # category are not identified; the comparison is made on identified quantities,
    # the log-likelihood and the fitted probabilities.
    regs = ["Headon", "Broadside", "RearEnd", "Morning", "Afternoon", "Evening",
            "Traffic_signals", "Bus_stops_count"]
    Xr = np.asarray(_design(df, regs), float)
    ml = firth_mnl(Xr, y, ref, K, firth=False)
    ycode = np.array([ml["order"].index(v) for v in y])
    smf = sm.MNLogit(ycode, Xr).fit(disp=0, maxiter=50000, method="bfgs", gtol=1e-12)
    E = np.column_stack([np.zeros(len(Xr)), Xr @ ml["theta"].reshape(K - 1, -1).T])
    P = np.exp(E - E.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    rows.append(dict(check="ML MNL vs statsmodels MNLogit (reduced specification), fitted probabilities",
                     max_abs_diff=float(np.abs(smf.predict(Xr) - P).max()),
                     pll_ours=ml["ll"], pll_ref=float(smf.llf)))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "estimator_verification.csv"), index=False)
    print(out.to_string())


# ============================================ c. proportional-odds diagnostics
def _po_fit(X, y, K):
    """Proportional-odds (cumulative logit) model by ML. X without intercept."""
    n, p = X.shape

    def nll(par):
        a = np.cumsum(np.r_[par[0], np.exp(par[1:K - 1])])
        b = par[K - 1:]
        eta = X @ b
        F = 1 / (1 + np.exp(-(a[None, :] - eta[:, None])))
        F = np.column_stack([np.zeros(n), F, np.ones(n)])
        pr = F[np.arange(n), y + 1] - F[np.arange(n), y]
        return -np.sum(np.log(np.clip(pr, 1e-300, None)))
    par0 = np.r_[-1.0, np.zeros(K - 2), np.zeros(p)]
    r = optimize.minimize(nll, par0, method="BFGS", options=dict(maxiter=5000))
    return r.x, -r.fun


def _po_prob(par, X, K):
    n = len(X)
    a = np.cumsum(np.r_[par[0], np.exp(par[1:K - 1])])
    eta = X @ par[K - 1:]
    F = 1 / (1 + np.exp(-(a[None, :] - eta[:, None])))
    F = np.column_stack([np.zeros(n), F, np.ones(n)])
    return np.diff(F, axis=1)


def ordinal():
    df = load()
    y = df["y"].to_numpy()             # 0 none, 1 minor, 2 moderate, 3 major (ordered)
    K = 4
    Xn = df[OUT_REGS].to_numpy(float)
    po, ll_po = _po_fit(Xn, y, K)
    mn = firth_mnl(_design(df, OUT_REGS), y, CATS.index("MINOR"), K, firth=False)
    lr = 2 * (mn["ll"] - ll_po)
    dfree = (K - 1) * (Xn.shape[1] + 1) - (Xn.shape[1] + K - 1)
    rows = [dict(test="LR test of proportional odds within the MNL family (unpenalized)",
                 stat=lr, df=dfree, p=stats.chi2.sf(lr, dfree))]
    # out-of-sample comparison: 10 x 5-fold, stratified
    from sklearn.model_selection import RepeatedStratifiedKFold
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    res = {"Firth MNL": [], "PO logit": []}
    for tr, te in cv.split(Xn, y):
        dtr = df.iloc[tr]
        g = firth_mnl(_design(dtr, OUT_REGS), y[tr], CATS.index("MINOR"), K)
        P1 = mnl_prob(_design(df.iloc[te], OUT_REGS), g["B"])
        par, _ = _po_fit(Xn[tr], y[tr], K)
        P2 = _po_prob(par, Xn[te], K)
        Yte = np.eye(K)[y[te]]
        for nm, P in (("Firth MNL", P1), ("PO logit", P2)):
            P = np.clip(P, 1e-12, 1)
            res[nm].append((-np.mean(np.log(P[np.arange(len(te)), y[te]])),
                            np.mean(np.sum((P - Yte) ** 2, 1))))
    for nm, v in res.items():
        v = np.array(v)
        rows.append(dict(test="out-of-sample " + nm, logloss=v[:, 0].mean(),
                         brier=v[:, 1].mean()))
    d = np.array(res["Firth MNL"]) - np.array(res["PO logit"])
    J, nte, ntr = len(d), len(y) / 5, len(y) * 4 / 5
    for j, nm in enumerate(("logloss", "brier")):
        se = np.sqrt((1 / J + nte / ntr) * d[:, j].var(ddof=1))
        rows.append(dict(test="difference MNL - PO, " + nm, stat=d[:, j].mean(),
                         lo=d[:, j].mean() - stats.t.ppf(.975, J - 1) * se,
                         hi=d[:, j].mean() + stats.t.ppf(.975, J - 1) * se))
    # key category-specific signs: do the cumulative splits reverse?
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "ordinal_diagnostics.csv"), index=False)
    print(out.to_string())


# ========================================= d. bootstrap stability
def stability():
    keys = pd.read_csv(os.path.join(OUT, "gsem_quantity_names.csv")).iloc[:, 0].tolist()
    B = np.load(os.path.join(OUT, "gsem_bootstrap_replicates.npy"))
    ret = pd.read_csv(os.path.join(OUT, "retained_pathways.csv"))
    fail = np.mean(~np.isfinite(B).all(axis=1))
    rows = [dict(item="bootstrap replicates", value=B.shape[0]),
            dict(item="replicates with any non-finite quantity", value=float(fail))]
    # extreme replicates of the retained AMEs: share beyond 5 bootstrap SD
    ks = []
    for _, r in ret.iterrows():
        if r.kind == "direct":
            ks.append("ame|%s|%s" % (r.target, r.x))
        elif r.kind == "mediator":
            ks.append("mame|%s|%s" % (r.target, r.x))
    ext = []
    for k in ks:
        b = B[:, keys.index(k)]
        z = np.abs(b - np.median(b)) / (1.4826 * np.median(np.abs(b - np.median(b))))
        ext.append(np.mean(z > 5))
    rows.append(dict(item="max share of replicates beyond 5 robust SD (retained AMEs)",
                     value=float(np.max(ext))))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "bootstrap_stability.csv"), index=False)
    print(out.to_string())


if __name__ == "__main__":
    which = sys.argv[1:] or ["audit", "firth", "ordinal", "stability"]
    if "audit" in which:
        audit()
    if "firth" in which:
        verify_firth()
    if "ordinal" in which:
        ordinal()
    if "stability" in which:
        stability()
