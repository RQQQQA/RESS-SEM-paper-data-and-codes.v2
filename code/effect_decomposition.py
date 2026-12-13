# -*- coding: utf-8 -*-
"""Natural direct, indirect and total associations (Tables 7, A.3 and A.4).

One estimator and one inference standard for every direct, indirect and total
association reported in the paper:

  * probabilities standardized over the sample and over all joint states of
    the mediators (zebra-crossing context Z, VRU involvement V, slowing or
    stopping S); for the exposure VRU involvement the mediator is S only;
  * p(a, b) = outcome equation evaluated with the exposure at level a, mediators
    integrated over their model distribution with the exposure at level b;
      TE  = p(1,1) - p(0,0)
      NDE = p(1,0) - p(0,0)   (pure natural direct)      NIE = p(1,1) - p(1,0)
      TDE = p(1,1) - p(0,1)   (total natural direct)     PIE = p(0,1) - p(0,0)
    so that TE = NDE + NIE = TDE + PIE exactly (VanderWeele 2013); the two
    orderings differ when the exposure modifies the mediator-outcome relation
    on the probability scale;
  * path-specific parts of NIE: through Z only, through V (and serially S)
    only, and the remainder from the joint change;
  * coherent exposure contrasts: binary exposures 0 vs 1; living-facility
    presence and nearest distance are evaluated jointly among the crashes with
    a living facility within 500 m (presence: observed facility versus no
    facility, i.e. presence 0 and distance 500 m; distance: observed versus
    observed + 1 SD, truncated at 500 m) so that no impossible combination of
    presence and distance is generated;
  * the same 2,000 bootstrap resamples as the main model (same seeds) and the
    582 jackknife fits, BCa intervals;
  * mediational E-values for NIE (risk-ratio scale p(1,1)/p(1,0));
  * Benjamini-Hochberg FDR over the explicit family: 80 damage-equation AMEs,
    13 mediator-equation AMEs and 36 NIE (9 exposures x 4 categories), 129 tests.
"""
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import N_WORK, CATS, OUT, SEED, GSEM, load, BE_MED
from gsem_bootstrap import bca, bca_p

B_BOOT = int(os.environ.get("N_BOOT", 2000))
# every built-environment variable that enters a mediator equation, plus VRU
EXPOSURES = list(BE_MED) + ["VRU"]
LIV_P, LIV_D = "Living_facilities_count", "Living_facilities_nearest_distance"
DMAX = 5.0          # 500 m in units of 100 m


def states(df, x):
    """Return (sub, s0, s1): the standardization sample and the two exposure
    states as dicts column -> value/array."""
    if x in (LIV_P, LIV_D):
        sub = df[df[LIV_P] == 1].reset_index(drop=True)
        d = sub[LIV_D].to_numpy()
        if x == LIV_P:
            return sub, {LIV_P: 0.0, LIV_D: np.full(len(sub), DMAX)}, {LIV_P: 1.0, LIV_D: d}
        sd = float(sub[LIV_D].std())
        return sub, {LIV_D: d}, {LIV_D: np.minimum(d + sd, DMAX)}
    if set(np.unique(df[x])) <= {0, 1}:
        return df, {x: 0.0}, {x: 1.0}
    if "nearest_distance" in x:
        cap = np.log(500.0) if x.startswith("Food") else DMAX
        sub = df[df[x] < cap - 1e-9].reset_index(drop=True)
        d = sub[x].to_numpy()
        return sub, {x: d}, {x: np.minimum(d + float(sub[x].std()), cap)}
    d = df[x].to_numpy()
    return df, {x: d}, {x: d + float(df[x].std())}


def decompose(g, df, x):
    sub, s0, s1 = states(df, x)
    st = {0: s0, 1: s1}
    sl1 = float(g.p_med("Slowing_Stopping", sub.iloc[:1], VRU=1.0)[0])
    sl0 = float(g.p_med("Slowing_Stopping", sub.iloc[:1], VRU=0.0)[0])

    def pm(m, b):
        regs = g.med_eqs[m]
        kw = {k: v for k, v in st[b].items() if k in regs}
        return g.p_med(m, sub, **kw)

    def pbar(a, bz, bv):
        """outcome at exposure state a; Z at state bz; V (and S) at state bv."""
        ya = st[a]
        tot = 0.0
        if x == "VRU":
            ps = sl1 if bv == 1 else sl0
            for s in (0, 1):
                w = ps if s else 1 - ps
                tot = tot + g.p_out(sub, **ya, Slowing_Stopping=float(s)) * w
            return tot.mean(0)
        qz, qv = pm("regular_crossing", bz), pm("VRU", bv)
        for z in (0, 1):
            for v in (0, 1):
                ps = sl1 if v else sl0
                for s in (0, 1):
                    w = (qz if z else 1 - qz) * (qv if v else 1 - qv) * (ps if s else 1 - ps)
                    tot = tot + g.p_out(sub, **ya, regular_crossing=float(z), VRU=float(v),
                                        Slowing_Stopping=float(s)) * w[:, None]
        return tot.mean(0)
    p00, p11 = pbar(0, 0, 0), pbar(1, 1, 1)
    p10, p01 = pbar(1, 0, 0), pbar(0, 1, 1)
    q = {}
    if x == "VRU":
        nz, nv = np.zeros(4), p11 - p10
    else:
        nz, nv = pbar(1, 1, 0) - p10, pbar(1, 0, 1) - p10
    for k, c in enumerate(g.cats):
        q["TE|%s|%s" % (x, c)] = p11[k] - p00[k]
        q["NDE|%s|%s" % (x, c)] = p10[k] - p00[k]
        q["NIE|%s|%s" % (x, c)] = p11[k] - p10[k]
        q["TDE|%s|%s" % (x, c)] = p11[k] - p01[k]
        q["PIE|%s|%s" % (x, c)] = p01[k] - p00[k]
        q["NIEz|%s|%s" % (x, c)] = nz[k]
        q["NIEv|%s|%s" % (x, c)] = nv[k]
        q["NIErem|%s|%s" % (x, c)] = (p11[k] - p10[k]) - nz[k] - nv[k]
        q["rrNIE|%s|%s" % (x, c)] = p11[k] / p10[k]
        q["p10|%s|%s" % (x, c)] = p10[k]
    q["check|%s|TE-NDE-NIE" % x] = float(np.max(np.abs((p11 - p00) - (p10 - p00) - (p11 - p10))))
    q["check|%s|TE-TDE-PIE" % x] = float(np.max(np.abs((p11 - p00) - (p11 - p01) - (p01 - p00))))
    q["check|%s|sumTE" % x] = float(abs((p11 - p00).sum()))
    q["check|%s|n" % x] = float(len(sub))
    return q


def coherent_rr(g, df):
    """Risk ratio of the retained distance pathway (living distance -> zebra
    crossing) under the coherent contrast, for the E-value."""
    sub, s0, s1 = states(df, LIV_D)
    r1 = g.p_med("regular_crossing", sub, **s1).mean()
    r0 = g.p_med("regular_crossing", sub, **s0).mean()
    return {"mrr|regular_crossing|%s" % LIV_D: r1 / r0}


def allq(g, df):
    q = {}
    for x in EXPOSURES:
        q.update(decompose(g, df, x))
    q.update(coherent_rr(g, df))
    return q


_S = {}


def _init():
    import torch
    torch.set_num_threads(1)
    _S["df"] = load()
    _S["ref"] = GSEM().fit(_S["df"])


def _boot(seed):
    rng = np.random.default_rng(seed)
    df = _S["df"]
    d = df.iloc[rng.integers(0, len(df), len(df))].reset_index(drop=True)
    try:
        return allq(GSEM().fit(d, warm=_S["ref"]), d)
    except Exception:
        return {}


def _jack(i):
    d = _S["df"].drop(index=i).reset_index(drop=True)
    try:
        return allq(GSEM().fit(d, warm=_S["ref"]), d)
    except Exception:
        return {}


def ev(rr):
    rr = 1 / rr if rr < 1 else rr
    return rr + np.sqrt(rr * (rr - 1))


def main():
    df = load()
    g = GSEM().fit(df)
    est = allq(g, df)
    seeds = [int(s) for s in np.random.SeedSequence(SEED).generate_state(B_BOOT)]
    t = time.time()
    with Pool(N_WORK, initializer=_init) as pool:
        bs = pool.map(_boot, seeds, chunksize=4)
        print("bootstrap %d in %.0f s, failed %d" % (len(bs), time.time() - t,
                                                      sum(1 for b in bs if not b)), flush=True)
        js = pool.map(_jack, list(range(len(df))), chunksize=4)
        print("jackknife done in %.0f s" % (time.time() - t), flush=True)
    rows = []
    for k, th in est.items():
        if k.startswith(("check", "p10")):
            b = np.array([x.get(k, np.nan) for x in bs], float)
            rows.append(dict(key=k, est=th, boot_max=np.nanmax(np.abs(b))))
            continue
        b = np.array([x.get(k, np.nan) for x in bs], float)
        j = np.array([x.get(k, np.nan) for x in js], float)
        j = j[np.isfinite(j)]
        ratio = k.startswith(("rrNIE", "mrr"))
        th_, b_, j_ = (np.log(th), np.log(b), np.log(j)) if ratio else (th, b, j)
        lo, hi, a = bca(th_, b_, j_)
        p = bca_p(th_, b_, j_, 0.0)
        if ratio:
            lo, hi = np.exp(lo), np.exp(hi)
        rows.append(dict(key=k, est=th, lo=lo, hi=hi, p=p, se_boot=np.nanstd(b),
                         n_boot=int(np.isfinite(b).sum())))
    out = pd.DataFrame(rows)
    # mediational E-values for NIE
    ev_rows = []
    for x in EXPOSURES:
        for c in CATS:
            r = out.set_index("key").loc["rrNIE|%s|%s" % (x, c)]
            n = out.set_index("key").loc["NIE|%s|%s" % (x, c)]
            sig = n.lo > 0 or n.hi < 0
            lim = r.lo if r.est > 1 else r.hi
            ev_rows.append(dict(exposure=x, cat=c, nie=n.est, nie_lo=n.lo, nie_hi=n.hi,
                                rr_nie=r.est, evalue=ev(r.est),
                                evalue_ci=ev(lim) if sig else 1.0, significant=sig))
    pd.DataFrame(ev_rows).to_csv(os.path.join(OUT, "mediational_evalues.csv"), index=False)
    out.to_csv(os.path.join(OUT, "effect_decomposition.csv"), index=False)
    # FDR over the explicit family
    from statsmodels.stats.multitest import multipletests
    res = pd.read_csv(os.path.join(OUT, "gsem_results.csv"))
    fam = res[res.key.str.startswith(("ame|", "mame|"))][["key", "est", "lo", "hi", "p"]].copy()
    nie = out[out.key.str.startswith("NIE|")][["key", "est", "lo", "hi", "p"]]
    fam = pd.concat([fam, nie], ignore_index=True).dropna(subset=["p"])
    fam["q"] = multipletests(fam.p.clip(1 / B_BOOT, 1), method="fdr_bh")[1]

    def family(k):
        kind, x = k.split("|")[0], k.split("|")[-1]
        if kind == "NIE":
            x = k.split("|")[1]
            return "H4 built environment -> damage, indirect" if x != "VRU" else \
                "H2 crash context -> damage"
        if kind == "mame":
            return "H1 built environment -> crash context" if x in BE_MED or x == "VRU" \
                else "C  controls -> crash context"
        if x in BE_MED:
            return "H3 built environment -> damage, direct"
        if x in ("regular_crossing", "VRU", "Slowing_Stopping"):
            return "H2 crash context -> damage"
        return "C  controls -> damage"
    fam["family"] = fam.key.map(family)
    fam["q_family"] = np.nan
    for f, d in fam.groupby("family"):
        fam.loc[d.index, "q_family"] = multipletests(d.p.clip(1 / B_BOOT, 1), method="fdr_bh")[1]
    print(fam.groupby("family").agg(n=("q", "size"), q10=("q", lambda s: (s < .10).sum()),
                                    qf10=("q_family", lambda s: (s < .10).sum())))
    fam.to_csv(os.path.join(OUT, "fdr_family.csv"), index=False)
    print("family size", len(fam), "(ame %d, mame %d, NIE %d)" % (
        fam.key.str.startswith("ame|").sum(), fam.key.str.startswith("mame|").sum(),
        fam.key.str.startswith("NIE|").sum()))
    show = out[out.key.str.startswith(("TE|", "NDE|", "NIE|", "PIE|", "check"))]
    print(show.round(4).to_string())


if __name__ == "__main__":
    main()
