# -*- coding: utf-8 -*-
"""Spatially blocked prediction and the pathway-aligned spatiotemporal additive
model (ST-GAM; Section 5.6, Table A.12).

predict   Incremental predictive value of the built environment for damage
          severity and VRU involvement, for the GSEM equation (Firth logit /
          multinomial logit) and the penalized additive spline model. Feature
          sets:
            F1 crash attributes and controls; F2 = F1 + built environment;
            F3 = F1 + space-time terms;       F4 = F2 + space-time terms.
          Log-loss and Brier score (and average precision and AUC for VRU) in
          spatially blocked five-fold cross-validation, 10 repetitions, with
          the penalty tuned in inner spatial folds.
pathways  Every GSEM equation is replaced by an additive spline model with the
          same regressors plus space-time terms, and the same decomposition
          (TE = NDE + NIE, effect_decomposition.py) is computed from its
          predicted probabilities, with percentile bootstrap intervals.
regions   Association of traffic signals with crossing context in San
          Francisco and elsewhere, with a likelihood-ratio test of the
          interaction.
"""
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import SplineTransformer, StandardScaler

from common import (N_WORK, set_excl, BE_MED, CATS, GSEM, MED_EQS, OUT, OUT_REGS, SEED, firth_logit,
                       firth_mnl, mnl_prob, _design, load)
import effect_decomposition as decomposition

warnings.filterwarnings("ignore")
EPS = 1e-12
B = int(os.environ.get("N_BOOT_STGAM", 400))
REPS = int(os.environ.get("N_CV_REPEATS", 10))
SPACE = ["Latitude", "Longitude", "rot45a", "rot45b", "t_date"]   # space-time features


def prep(df, meta=None):
    df = df.copy()
    lat = df.Latitude.fillna(df.Latitude.median())
    lon = df.Longitude.fillna(df.Longitude.median())
    z1, z2 = (lat - lat.mean()) / lat.std(), (lon - lon.mean()) / lon.std()
    df["Latitude"], df["Longitude"] = z1, z2
    df["rot45a"], df["rot45b"] = (z1 + z2) / np.sqrt(2), (z1 - z2) / np.sqrt(2)
    if meta is not None:
        dt = pd.to_datetime(meta["Date"], errors="coerce")
        yr = (dt.dt.year + (dt.dt.dayofyear - 1) / 365.25).to_numpy(float)
        yr = np.where(np.isnan(yr), np.nanmedian(yr), yr)
        df["t_date"] = (yr - yr.mean()) / yr.std()
        df["SF"] = (meta["City"] == "San Francisco").astype(float).to_numpy()
    return df


# ------------------------------------------------------------- feature sets
BE_ALL = sorted(set(BE_MED) | {"Entertainment_facilities_count", "Office_areas_count",
                               "Medical_facilities_count"})
CTRL_DMG = [c for c in OUT_REGS if c not in BE_MED]          # crash attributes + context
CTRL_VRU = [c for c in MED_EQS["VRU"] if c not in BE_MED] + [
    "Morning", "Afternoon", "Evening", "Is_holiday"]
CTRL_X = ["Quarter4", "Weather", "Driving_mode", "Morning", "Afternoon", "Evening", "Is_holiday"]
FSETS = {
    "regular_crossing": {"F1": CTRL_X, "F2": CTRL_X + BE_ALL, "F3": CTRL_X + SPACE,
                         "F4": CTRL_X + BE_ALL + SPACE},
    "damage": {"F1": CTRL_DMG, "F2": CTRL_DMG + BE_ALL, "F3": CTRL_DMG + SPACE,
               "F4": CTRL_DMG + BE_ALL + SPACE},
    "VRU": {"F1": CTRL_VRU, "F2": CTRL_VRU + BE_ALL, "F3": CTRL_VRU + SPACE,
            "F4": CTRL_VRU + BE_ALL + SPACE},
}


def spatial_folds(df, rep, k=5, ncl=25):
    cl = KMeans(ncl, n_init=4, random_state=SEED + rep).fit_predict(df[["Latitude", "Longitude"]])
    perm = np.random.default_rng(SEED + rep).permutation(ncl)
    return perm[cl] % k, cl


# ------------------------------------------------------------- learners
class Spline:
    """Penalized additive spline model (GAM type): cubic B-splines for the
    continuous columns (and for the coordinates), linear terms for binary
    columns, ridge penalty chosen in inner folds."""

    def __init__(self, C=1.0):
        self.C = C

    def _basis(self, X, fit=False):
        Xc = X[:, self.cont] if len(self.cont) else np.zeros((len(X), 0))
        Xb = X[:, self.bin]
        if fit:
            self.st = SplineTransformer(n_knots=4, degree=3, include_bias=False).fit(Xc) \
                if len(self.cont) else None
        parts = [Xb]
        if self.st is not None:
            parts.append(self.st.transform(Xc))
        Z = np.hstack(parts)
        if fit:
            self.sc = StandardScaler().fit(Z)
        return self.sc.transform(Z)

    def fit(self, X, y):
        X = np.asarray(X, float)
        nun = np.array([len(np.unique(X[:, j])) for j in range(X.shape[1])])
        self.cont, self.bin = np.where(nun > 2)[0], np.where(nun <= 2)[0]
        self.m = LogisticRegression(C=self.C, max_iter=3000).fit(self._basis(X, True), y)
        self.classes_ = self.m.classes_
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(self._basis(np.asarray(X, float)))


def make(kind, hp, ncls):
    if kind == "spline":
        return Spline(C=hp)
    if kind == "ridge":          # linear terms only, same penalty (ablation)
        return Linear(C=hp)
    raise ValueError(kind)


class Linear(Spline):
    """Ridge-penalized linear logit: the Spline learner without spline bases."""

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.cont, self.bin = np.array([], int), np.arange(X.shape[1])
        self.m = LogisticRegression(C=self.C, max_iter=3000).fit(self._basis(X, True), y)
        self.classes_ = self.m.classes_
        return self


GRID = {"spline": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0],
        "ridge": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]}


def proba_full(m, X, ncls):
    P = np.asarray(m.predict_proba(X), float)
    if P.shape[1] == ncls:
        return P
    Q = np.zeros((len(X), ncls))
    Q[:, np.asarray(m.classes_, int)] = P
    return Q


def logloss(P, y):
    P = np.clip(P, EPS, 1)
    P = P / P.sum(1, keepdims=True)
    return -np.mean(np.log(P[np.arange(len(y)), y]))


def brier(P, y):
    Y = np.zeros_like(P)
    Y[np.arange(len(y)), y] = 1
    return np.mean(((P - Y) ** 2).sum(1))


def tune(kind, X, y, groups, ncls):
    """inner spatial 3-fold CV over cluster groups"""
    ug = np.unique(groups)
    rng = np.random.default_rng(SEED)
    gf = dict(zip(ug, rng.permutation(len(ug)) % 3))
    f = np.array([gf[g] for g in groups])
    best, bs = None, np.inf
    for hp in GRID[kind]:
        s = []
        for k in range(3):
            tr, te = f != k, f == k
            if len(np.unique(y[tr])) < 2 or te.sum() == 0:
                continue
            m = make(kind, hp, ncls).fit(X[tr], y[tr])
            s.append(logloss(proba_full(m, X[te], ncls), y[te]) * te.sum())
        sc = np.sum(s)
        if sc < bs:
            best, bs = hp, sc
    return best


def gsem_eq(target, train, test, cols):
    if target == "damage":
        X, Xt = _design(train, cols), _design(test, cols)
        fit = firth_mnl(X, train["y"].to_numpy(), CATS.index("MINOR"), 4)
        return mnl_prob(Xt, fit["B"])
    X, Xt = _design(train, cols), _design(test, cols)
    b = firth_logit(X, train[target].to_numpy(float))["b"]
    p = 1 / (1 + np.exp(-(Xt @ b)))
    return np.c_[1 - p, p]


def prediction_job(args):
    df, rep, k, target, fs, kind = args
    import torch
    torch.set_num_threads(1)
    fold, cl = spatial_folds(df, rep)
    tr, te = fold != k, fold == k
    cols = FSETS[target][fs]
    ycol = "y" if target == "damage" else target
    ncls = 4 if target == "damage" else 2
    y = df[ycol].to_numpy(int)
    a, b = df[tr].reset_index(drop=True), df[te].reset_index(drop=True)
    if kind == "gsem":
        if fs in ("F3", "F4"):
            return None
        gcols = cols if fs == "F1" else (OUT_REGS if target == "damage" else MED_EQS[target])
        P = gsem_eq(target, a, b, gcols)
        hp = None
    else:
        X = df[cols].to_numpy(float)
        hp = tune(kind, X[tr], y[tr], cl[tr], ncls)
        m = make(kind, hp, ncls).fit(X[tr], y[tr])
        P = proba_full(m, X[te], ncls)
    yt = y[te]
    r = dict(rep=rep, fold=k, target=target, fset=fs, model=kind, n=int(te.sum()),
             logloss=logloss(P, yt), brier=brier(P, yt), hp=str(hp))
    if target != "damage" and 0 < yt.sum() < len(yt):
        r["prauc"] = average_precision_score(yt, P[:, 1])
        r["auc"] = roc_auc_score(yt, P[:, 1])
        r["prev"] = float(yt.mean())
    return r


# ------------------------------------------------- pathway-aligned model
class AdditivePath:
    """Same interface as GSEM (med_eqs, cats, p_med, p_out) with flexible
    learners; every equation gets the GSEM regressors plus the coordinates
    (except slowing/stopping, which depends on VRU only, as in the GSEM)."""

    def __init__(self, kind, hps, spatial=True):
        self.kind, self.hps, self.spatial = kind, hps, spatial
        self.med_eqs = {m: list(v) for m, v in MED_EQS.items()}
        self.out_regs = list(OUT_REGS)
        self.cats = list(CATS)

    def cols(self, m):
        base = self.out_regs if m == "damage" else self.med_eqs[m]
        return base + (SPACE if self.spatial and m != "Slowing_Stopping" else [])

    def fit(self, df):
        self.m = {}
        for m in list(self.med_eqs) + ["damage"]:
            X = df[self.cols(m)].to_numpy(float)
            if m == "Slowing_Stopping":
                y = df[m].to_numpy(int)
                self.sl = {v: (y[df.VRU.to_numpy() == v].sum() + 0.5) /
                           ((df.VRU.to_numpy() == v).sum() + 1.0) for v in (0, 1)}
                continue
            y = df["y" if m == "damage" else m].to_numpy(int)
            self.m[m] = make(self.kind, self.hps[m], 4 if m == "damage" else 2).fit(X, y)
        return self

    def _set(self, df, set_):
        return set_excl(df, set_)

    def p_med(self, m, df, **set_):
        d = self._set(df, set_)
        if m == "Slowing_Stopping":
            return np.array([self.sl[int(v)] for v in d.VRU.to_numpy()])
        return proba_full(self.m[m], d[self.cols(m)].to_numpy(float), 2)[:, 1]

    def p_out(self, df, **set_):
        d = self._set(df, set_)
        return proba_full(self.m["damage"], d[self.cols("damage")].to_numpy(float), 4)


def decomp_all(g, df):
    q = {}
    for x in decomposition.EXPOSURES:
        q.update(decomposition.decompose(g, df, x))
    return {k: v for k, v in q.items() if k.split("|")[0] in ("TE", "NDE", "NIE")}


_S = {}


def _init(kind, hps):
    import torch
    torch.set_num_threads(1)
    _S["df"] = prep(*load(raw_meta=True))
    _S["kind"], _S["hps"] = kind, hps


def _boot(seed):
    rng = np.random.default_rng(seed)
    df = _S["df"]
    d = df.iloc[rng.integers(0, len(df), len(df))].reset_index(drop=True)
    try:
        return decomp_all(AdditivePath(_S["kind"], _S["hps"]).fit(d), d)
    except Exception:
        return {}


def tune_paths(df, kind):
    _, cl = spatial_folds(df, 0)
    g = AdditivePath(kind, {})
    hps = {}
    for m in ["regular_crossing", "VRU", "damage"]:
        X = df[g.cols(m)].to_numpy(float)
        y = df["y" if m == "damage" else m].to_numpy(int)
        hps[m] = tune(kind, X, y, cl, 4 if m == "damage" else 2)
    return hps


# ------------------------------------------------- regional differences
def region_ames(df):
    """Signal -> zebra-crossing association in San Francisco and elsewhere, and
    likelihood-ratio test of the interaction in the crossing equation."""
    g = GSEM().fit(df)
    rows = []
    for reg, s in (("San Francisco", df.SF == 1), ("Elsewhere", df.SF == 0)):
        d = df[s].reset_index(drop=True)
        a = (g.p_med("regular_crossing", d, Traffic_signals=1.0).mean()
             - g.p_med("regular_crossing", d, Traffic_signals=0.0).mean())
        rows.append(dict(model="GSEM", region=reg, x="Traffic_signals", ame=a, n=len(d)))
    d = df.copy()
    d["sig_x_SF"] = d.Traffic_signals * d.SF
    base = MED_EQS["regular_crossing"] + ["SF"]
    y = d.regular_crossing.to_numpy(float)
    f0 = firth_logit(_design(d, base), y, firth=False)
    f1 = firth_logit(_design(d, base + ["sig_x_SF"]), y, firth=False)
    lr = 2 * (f1["ll"] - f0["ll"])
    rows.append(dict(model="LR test", region="interaction", x="Traffic_signals x SF",
                     lr=lr, p=float(chi2.sf(lr, 1))))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "regional_signal_ame.csv"), index=False)
    print(out.round(4).to_string())


def region_boot(seed):
    import torch
    torch.set_num_threads(1)
    df = prep(*load(raw_meta=True))
    rng = np.random.default_rng(seed)
    out = {}
    for reg, s in (("San Francisco", df.SF == 1), ("Elsewhere", df.SF == 0)):
        idx = np.where(s)[0]
        b = rng.choice(idx, len(idx))
        out[reg] = b
    d = df.iloc[np.r_[out["San Francisco"], out["Elsewhere"]]].reset_index(drop=True)
    r = {}
    try:
        g = GSEM().fit(d)
        for reg, s in (("San Francisco", d.SF == 1), ("Elsewhere", d.SF == 0)):
            dd = d[s].reset_index(drop=True)
            r["GSEM|" + reg] = g.p_med("regular_crossing", dd, Traffic_signals=1.0).mean() - \
                g.p_med("regular_crossing", dd, Traffic_signals=0.0).mean()
    except Exception:
        pass
    return r


# ------------------------------------------------------------------- main
def main(stage="all"):
    df, meta = load(raw_meta=True)
    df = prep(df, meta)
    t = time.time()
    if stage in ("all", "predict"):
        jobs = [(df, rep, k, tg, fs, kind)
                for rep in range(REPS) for k in range(5)
                for tg in ("damage", "VRU") for fs in ("F1", "F2", "F3", "F4")
                for kind in ("gsem", "spline")]
        with Pool(N_WORK) as pool:
            res = [r for r in pool.map(prediction_job, jobs, chunksize=2) if r]
        cv = pd.DataFrame(res)
        cv.to_csv(os.path.join(OUT, "prediction_damage_vru_folds.csv"), index=False)
        agg = []
        for (tg, fs, md, rep), d in cv.groupby(["target", "fset", "model", "rep"]):
            row = dict(target=tg, fset=fs, model=md, rep=rep,
                       logloss=np.average(d.logloss, weights=d.n),
                       brier=np.average(d.brier, weights=d.n))
            if "prauc" in d and d.prauc.notna().any():
                dd = d.dropna(subset=["prauc"])
                row["prauc"] = np.average(dd.prauc, weights=dd.n)
            agg.append(row)
        agg = pd.DataFrame(agg)
        summ = agg.groupby(["target", "fset", "model"]).agg(
            ll=("logloss", "mean"), ll_sd=("logloss", "std"), brier=("brier", "mean"),
            prauc=("prauc", "mean") if "prauc" in agg else ("brier", "size")).reset_index()
        # paired gains of the built environment: F2 - F1 and F4 - F3 per repetition
        gains = []
        for (tg, md), d in agg.groupby(["target", "model"]):
            p = d.pivot_table(index="rep", columns="fset", values="logloss")
            for a, b_ in (("F2", "F1"), ("F4", "F3")):
                if a in p and b_ in p:
                    dlt = (p[a] - p[b_]).dropna()
                    gains.append(dict(target=tg, model=md, contrast="%s-%s" % (a, b_),
                                      mean=dlt.mean(), sd=dlt.std(), share_better=(dlt < 0).mean()))
        pd.DataFrame(gains).to_csv(os.path.join(OUT, "prediction_damage_vru_gains.csv"), index=False)
        summ.to_csv(os.path.join(OUT, "prediction_damage_vru.csv"), index=False)
        print(summ.round(4).to_string())
        print(pd.DataFrame(gains).round(4).to_string())
        print("prediction %.0f s" % (time.time() - t), flush=True)
    if stage in ("all", "pathways"):
        allrows = []
        for kind in ("spline",):
            hps = tune_paths(df, kind)
            print(kind, hps, flush=True)
            est = decomp_all(AdditivePath(kind, hps).fit(df), df)
            seeds = [int(s) for s in np.random.SeedSequence(SEED + 28).generate_state(B)]
            with Pool(N_WORK, initializer=_init, initargs=(kind, hps)) as pool:
                bs = pool.map(_boot, seeds, chunksize=4)
            bs = [b for b in bs if b]
            for k, th in est.items():
                b = np.array([x.get(k, np.nan) for x in bs], float)
                b = b[np.isfinite(b)]
                lo, hi = np.percentile(b, [2.5, 97.5])
                p = 2 * min((b <= 0).mean(), (b >= 0).mean())
                allrows.append(dict(model=kind, key=k, est=th, lo=lo, hi=hi,
                                    p=max(p, 1 / len(b)), n_boot=len(b), hp=str(hps)))
            print("pathways %s %.0f s (%d boot)" % (kind, time.time() - t, len(bs)), flush=True)
        e2 = pd.DataFrame(allrows)
        gs = pd.read_csv(os.path.join(OUT, "effect_decomposition.csv")).set_index("key")
        e2["gsem_est"] = e2.key.map(gs.est)
        e2["gsem_lo"] = e2.key.map(gs.lo)
        e2["gsem_hi"] = e2.key.map(gs.hi)
        e2["gsem_p"] = e2.key.map(gs.p)
        e2.to_csv(os.path.join(OUT, "stgam_decomposition.csv"), index=False)
        for kind, d in e2.groupby("model"):
            d = d[d.key.str.startswith("NIE|")]
            sig = d[(d.gsem_lo > 0) | (d.gsem_hi < 0)]
            print(kind, "NIE n=%d corr=%.3f; GSEM-significant %d: same sign %d, CI excl 0 %d" % (
                len(d), np.corrcoef(d.est, d.gsem_est)[0, 1], len(sig),
                (np.sign(sig.est) == np.sign(sig.gsem_est)).sum(),
                ((sig.lo > 0) | (sig.hi < 0)).sum()))
            print(sig[["key", "est", "lo", "hi", "gsem_est", "gsem_lo", "gsem_hi"]].round(4).to_string())
    if stage in ("all", "regions"):
        region_ames(df)
        seeds = [int(s) for s in np.random.SeedSequence(SEED + 283).generate_state(B)]
        with Pool(N_WORK) as pool:
            rb = pool.map(region_boot, seeds, chunksize=4)
        rb = pd.DataFrame([r for r in rb if r])
        ci = rb.quantile([0.025, 0.975]).T
        ci.to_csv(os.path.join(OUT, "regional_signal_ame_ci.csv"))
        print(ci.round(4).to_string())
    print("done %.0f s" % (time.time() - t))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
