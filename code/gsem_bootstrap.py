# -*- coding: utf-8 -*-
"""Main model: recursive GSEM (logit mediators, multinomial-logit damage
severity), Firth-penalized, with one inference standard for every reported
quantity: the nonparametric bootstrap of the whole system (B = 2,000
resamples of crashes, BCa intervals, jackknife acceleration).

Quantities stored per replicate:
  coef|<cat>|<x>      log relative-risk ratio vs minor damage
  ame|<cat>|<x>       direct effect (average marginal effect, probability scale)
  mcoef|<m>|<x>       logit coefficient of a mediator equation
  mame|<m>|<x>        average marginal effect on the mediator probability
  ind|<x>|<path>|<cat>  indirect effect (mediation formula, probability scale)
  rr|<cat>|<x>        marginal risk ratio (exposure contrast; for E-values)
  mrr|<m>|<x>         marginal risk ratio on the mediator
"""
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

from common import N_WORK, CATS, MED_EQS, OUT, OUT_REGS, POI, SEED, GSEM, load

B_BOOT = int(os.environ.get("N_BOOT", 2000))
BE = POI + ["Traffic_signals", "Mutiple_lane_numbers"]


def is_bin(s):
    return set(np.unique(s)) <= {0, 1}


def contrast(df, x):
    """Exposure contrast used for risk ratios: 0 -> 1 for binary variables,
    the observed values -> observed + 1 SD for continuous variables."""
    if is_bin(df[x]):
        return None
    return float(df[x].std())


def quantities(g, df, light=False):
    q = {}
    CATS = g.cats
    K = len(CATS)
    OUT_REGS, MED_EQS = g.out_regs, g.med_eqs
    for k in range(K):
        for j, x in enumerate(OUT_REGS):
            q["coef|%s|%s" % (CATS[k], x)] = g.out["B"][k, j + 1]
    for x in OUT_REGS:
        a = g.ame_out(x, df)
        for k in range(K):
            q["ame|%s|%s" % (CATS[k], x)] = a[k]
        if light:
            continue
        sd = contrast(df, x)
        if sd is None:
            p1 = g.p_out(df, **{x: 1.0}).mean(0)
            p0 = g.p_out(df, **{x: 0.0}).mean(0)
        else:
            p1 = g.p_out(df, **{x: df[x] + sd}).mean(0)
            p0 = g.p_out(df).mean(0)
        for k in range(K):
            q["rr|%s|%s" % (CATS[k], x)] = p1[k] / p0[k]
    for m, regs in MED_EQS.items():
        b = g.med[m]["b"]
        for j, x in enumerate(regs):
            q["mcoef|%s|%s" % (m, x)] = b[j + 1]
            q["mame|%s|%s" % (m, x)] = g.ame_med(m, x, df)
            if light:
                continue
            sd = contrast(df, x)
            if sd is None:
                r1 = g.p_med(m, df, **{x: 1.0}).mean()
                r0 = g.p_med(m, df, **{x: 0.0}).mean()
            else:
                r1 = g.p_med(m, df, **{x: df[x] + sd}).mean()
                r0 = g.p_med(m, df).mean()
            q["mrr|%s|%s" % (m, x)] = r1 / r0
    srcs = sorted(set(MED_EQS["regular_crossing"]) | set(MED_EQS["VRU"]))
    for x in srcs:
        ind = g.indirect(x, df)
        for path, v in ind.items():
            for k in range(K):
                q["ind|%s|%s|%s" % (x, path, CATS[k])] = v[k]
    # VRU itself acts on damage through slowing/stopping
    s1 = float(g.p_med("Slowing_Stopping", df.iloc[:1], VRU=1.0)[0])
    s0 = float(g.p_med("Slowing_Stopping", df.iloc[:1], VRU=0.0)[0])
    base = df.copy()
    base["VRU"] = 0.0
    v = ((g.p_out(base, Slowing_Stopping=1.0) - g.p_out(base, Slowing_Stopping=0.0))
         * (s1 - s0)).mean(0)
    for k in range(K):
        q["ind|VRU|Slowing_Stopping|%s" % CATS[k]] = v[k]
    # model-implied category shares (coherence check)
    P = g.p_out(df)
    q["check|sum_of_probabilities_max_dev"] = float(np.abs(P.sum(1) - 1).max())
    return q


_DF = None
_REF = None


def _init(dfp):
    global _DF, _REF
    import torch
    torch.set_num_threads(1)
    _DF = pd.read_pickle(dfp)
    _REF = GSEM().fit(_DF)


def _boot(seed):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(_DF), len(_DF))
    d = _DF.iloc[idx].reset_index(drop=True)
    g = GSEM().fit(d, warm=_REF)
    return quantities(g, d)


def _jack(i):
    d = _DF.drop(index=i).reset_index(drop=True)
    g = GSEM().fit(d, warm=_REF)
    return quantities(g, d)


def bca(theta, boot, jack, alpha=0.05):
    boot = boot[np.isfinite(boot)]
    if len(boot) < 50:
        return np.nan, np.nan, np.nan
    prop = np.mean(boot < theta)
    prop = min(max(prop, 0.5 / len(boot)), 1 - 0.5 / len(boot))
    z0 = stats.norm.ppf(prop)
    jm = jack.mean()
    num = np.sum((jm - jack) ** 3)
    den = 6 * np.sum((jm - jack) ** 2) ** 1.5
    a = num / den if den > 0 else 0.0
    zs = stats.norm.ppf([alpha / 2, 1 - alpha / 2])
    adj = stats.norm.cdf(z0 + (z0 + zs) / (1 - a * (z0 + zs)))
    lo, hi = np.quantile(boot, adj)
    # p-value: smallest alpha at which the BCa interval excludes zero (or one
    # for ratio measures), found by inverting the BCa mapping
    return lo, hi, a


def bca_p(theta, boot, jack, null=0.0):
    boot = boot[np.isfinite(boot)]
    if len(boot) < 50:
        return np.nan
    prop = np.mean(boot < theta)
    prop = min(max(prop, 0.5 / len(boot)), 1 - 0.5 / len(boot))
    z0 = stats.norm.ppf(prop)
    jm = jack.mean()
    den = 6 * np.sum((jm - jack) ** 2) ** 1.5
    a = np.sum((jm - jack) ** 3) / den if den > 0 else 0.0
    # share of bootstrap mass beyond the null value, mapped back through BCa
    q = np.mean(boot <= null)
    q = min(max(q, 0.5 / len(boot)), 1 - 0.5 / len(boot))
    zq = stats.norm.ppf(q)
    # solve adj(z) = q for the nominal z
    w = zq - z0
    z = (w * (1 - a * z0) - z0 * 1 + 0) / (1 + a * w) if (1 + a * w) != 0 else np.nan
    # nominal lower-tail level of the interval endpoint that sits at null
    lev = stats.norm.cdf(z)
    return float(min(1.0, 2 * min(lev, 1 - lev)))


def summarize(est, boots, jacks):
    rows = []
    for k, theta in est.items():
        b = np.array([d.get(k, np.nan) for d in boots], float)
        j = np.array([d.get(k, np.nan) for d in jacks], float)
        null = 1.0 if k.startswith(("rr|", "mrr|")) else 0.0
        if k.startswith("check"):
            rows.append(dict(key=k, est=theta))
            continue
        bb = np.log(b) if null == 1.0 else b
        jj = np.log(j) if null == 1.0 else j
        th = np.log(theta) if null == 1.0 else theta
        lo, hi, a = bca(th, bb, jj)
        p = bca_p(th, bb, jj, 0.0)
        if null == 1.0:
            lo, hi = np.exp(lo), np.exp(hi)
        rows.append(dict(key=k, est=theta, lo=lo, hi=hi, p=p,
                         se_boot=np.nanstd(b), accel=a))
    return pd.DataFrame(rows)


def main():
    df = load()
    dfp = os.path.join(OUT, "analysis_frame.pkl")
    df.to_pickle(dfp)
    t = time.time()
    g = GSEM().fit(df)
    est = quantities(g, df)
    print("point estimates: %d quantities, %.1f s" % (len(est), time.time() - t))
    print("max |sum of probabilities - 1| = %.2e" % est["check|sum_of_probabilities_max_dev"])
    seeds = np.random.SeedSequence(SEED).generate_state(B_BOOT)
    with Pool(N_WORK, initializer=_init, initargs=(dfp,)) as pool:
        t = time.time()
        boots = pool.map(_boot, [int(s) for s in seeds], chunksize=4)
        print("bootstrap %d done in %.0f s" % (len(boots), time.time() - t), flush=True)
        t = time.time()
        jacks = pool.map(_jack, list(range(len(df))), chunksize=4)
        print("jackknife %d done in %.0f s" % (len(jacks), time.time() - t), flush=True)
    keys = list(est)
    np.save(os.path.join(OUT, "gsem_bootstrap_replicates.npy"),
            np.array([[d.get(k, np.nan) for k in keys] for d in boots]))
    np.save(os.path.join(OUT, "gsem_jackknife_replicates.npy"),
            np.array([[d.get(k, np.nan) for k in keys] for d in jacks]))
    pd.Series(keys).to_csv(os.path.join(OUT, "gsem_quantity_names.csv"), index=False)
    res = summarize(est, boots, jacks)
    res.to_csv(os.path.join(OUT, "gsem_results.csv"), index=False)
    print(res[res.p < 0.05].to_string())


if __name__ == "__main__":
    main()
