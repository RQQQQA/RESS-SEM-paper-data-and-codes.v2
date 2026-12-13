# -*- coding: utf-8 -*-
"""Full versus parsimonious specification of the GSEM (Table A.8).

Full GSEM (135 parameters) versus the theory-specified parsimonious GSEM
(79 parameters) and an ordered-logit damage benchmark, compared on
criteria that do not depend on the significance of any pathway:

  1. in-sample fit: log-likelihood, AIC, BIC (sum over the four equations);
  2. out-of-sample log-loss per equation, random 5-fold and spatially blocked
     5-fold (25 k-means clusters of crash coordinates), 10 repetitions each;
  3. precision and stability of the built-environment quantities: ratio of
     bootstrap CI widths and sign agreement (2,000 vs 400 replicates).
"""
import os
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold

from common import (N_WORK, GSEM, MED_EQS, MED_EQS_FULL, OUT, OUT_REGS, OUT_REGS_FULL, SEED,
                    load)

warnings.filterwarnings("ignore")
EPS = 1e-12


def specs():
    # the parsimonious specification is the main model in common.py (MED_EQS, OUT_REGS)
    return {"full": dict(med_eqs=MED_EQS_FULL, out_regs=OUT_REGS_FULL),
            "parsimonious": dict(med_eqs=MED_EQS, out_regs=OUT_REGS)}


def ll_eqs(g, d):
    r = {}
    for m in g.med_eqs:
        p = np.clip(g.p_med(m, d), EPS, 1 - EPS)
        y = d[m].to_numpy(float)
        r[m] = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    P = np.clip(g.p_out(d), EPS, 1)
    yi = d["y"].to_numpy(int)
    r["damage"] = -np.mean(np.log(P[np.arange(len(d)), yi]))
    return r


def ordered_ll(train, test, regs):
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    Xtr = train[regs].astype(float)
    keep = Xtr.columns[Xtr.std() > 0]
    yt = pd.Categorical(train["y"].astype(int), categories=[0, 1, 2, 3], ordered=True)
    m = OrderedModel(yt, Xtr[keep], distr="logit").fit(method="bfgs", disp=False, maxiter=2000)
    P = np.clip(np.asarray(m.model.predict(m.params, exog=test[keep].astype(float))), EPS, 1)
    yi = test["y"].to_numpy(int)
    return -np.mean(np.log(P[np.arange(len(test)), yi]))


def one_split(df, tr, te, sp):
    a, b = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
    res = {}
    for nm, kw in sp.items():
        try:
            g = GSEM(**kw).fit(a)
            for k, v in ll_eqs(g, b).items():
                res["%s|%s" % (nm, k)] = v
        except Exception:
            pass
    try:
        res["ordered|damage"] = ordered_ll(a, b, sp["parsimonious"]["out_regs"])
    except Exception:
        pass
    return res


def main():
    df = load()
    sp = specs()
    rows = []
    for nm, kw in sp.items():
        g = GSEM(**kw).fit(df)
        ll = sum(v["ll"] for v in g.med.values()) + g.out["ll"]
        k = g.n_params()
        rows.append(dict(model=nm, n_params=k, loglik=ll, AIC=-2 * ll + 2 * k,
                         BIC=-2 * ll + np.log(len(df)) * k))
    fit = pd.DataFrame(rows)
    print(fit.round(1).to_string())
    lat = df.Latitude.fillna(df.Latitude.median())
    lon = df.Longitude.fillna(df.Longitude.median())
    jobs = []
    for rep in range(10):
        for tr, te in KFold(5, shuffle=True, random_state=SEED + rep).split(df):
            jobs.append(("random", rep, tr, te))
        cl = KMeans(25, n_init=4, random_state=SEED + rep).fit_predict(np.c_[lat, lon])
        perm = np.random.default_rng(SEED + rep).permutation(25)
        fold = perm[cl] % 5
        for f in range(5):
            jobs.append(("spatial", rep, np.where(fold != f)[0], np.where(fold == f)[0]))
    out = Parallel(n_jobs=N_WORK)(
        delayed(one_split)(df, tr, te, sp) for _, _, tr, te in jobs)
    cv = []
    for (scheme, rep, _, te), r in zip(jobs, out):
        for k, v in r.items():
            m, eq = k.split("|")
            cv.append(dict(scheme=scheme, rep=rep, model=m, equation=eq, logloss=v, n=len(te)))
    cv = pd.DataFrame(cv)
    cv.to_csv(os.path.join(OUT, "model_comparison_cv_folds.csv"), index=False)
    # weighted mean over folds, then mean and SD over repetitions
    w = (cv.assign(wl=cv.logloss * cv.n).groupby(["scheme", "model", "equation", "rep"])
         .apply(lambda d: d.wl.sum() / d.n.sum()).rename("ll").reset_index())
    summ = w.groupby(["scheme", "model", "equation"]).ll.agg(["mean", "std"]).reset_index()
    # paired difference full - parsimonious per repetition
    piv = w.pivot_table(index=["scheme", "equation", "rep"], columns="model", values="ll").reset_index()
    piv["diff_full_minus_pars"] = piv["full"] - piv["parsimonious"]
    dsum = piv.groupby(["scheme", "equation"]).diff_full_minus_pars.agg(
        ["mean", "std", lambda s: (s > 0).mean()]).reset_index()
    dsum.columns = ["scheme", "equation", "diff_mean", "diff_sd", "share_pars_better"]
    summ.to_csv(os.path.join(OUT, "model_comparison_cv.csv"), index=False)
    dsum.to_csv(os.path.join(OUT, "model_comparison_cv_difference.csv"), index=False)
    fit.to_csv(os.path.join(OUT, "model_comparison_fit.csv"), index=False)
    print(summ.round(4).to_string())
    print(dsum.round(4).to_string())
    # precision and stability of the built-environment quantities
    full = pd.read_csv(os.path.join(OUT, "specification_full.csv")).set_index("key")
    pars = pd.read_csv(os.path.join(OUT, "gsem_results.csv")).set_index("key")
    be = ["Living", "Bus_stops", "Education", "Mutiple_lane", "Traffic_signals",
          "Entertainment", "Medical", "Office", "Food"]
    keys = [k for k in pars.index if k in full.index and k.startswith(("ame|", "mame|"))
            and any(b in k for b in be)]
    st = pd.DataFrame({"full": full.loc[keys, "est"], "full_w": full.loc[keys, "hi"] - full.loc[keys, "lo"],
                       "pars": pars.loc[keys, "est"], "pars_w": pars.loc[keys, "hi"] - pars.loc[keys, "lo"]})
    st["width_ratio"] = st.pars_w / st.full_w
    st["same_sign"] = np.sign(st.full) == np.sign(st.pars)
    st.to_csv(os.path.join(OUT, "model_comparison_stability.csv"))
    print("BE quantities:", len(st), "median CI-width ratio %.3f" % st.width_ratio.median(),
          "same sign %d" % st.same_sign.sum())


if __name__ == "__main__":
    main()
