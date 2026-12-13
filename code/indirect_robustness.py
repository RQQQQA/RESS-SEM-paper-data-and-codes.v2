# -*- coding: utf-8 -*-
"""Robustness of the natural indirect associations and spatial prediction of
the crash context (Sections 5.5 and 5.6, Table A.12, Figs. 7 and 9).

nie_spatial  natural direct/indirect/total associations of the built
             environment under a spatial cluster bootstrap (1 km grid cells,
             all equations refitted in every resample, percentile intervals);
nie_checks   the same decomposition re-estimated under the robustness checks
             (point estimates);
ablation     natural indirect associations with the components of the ST-GAM
             added one at a time: ridge-penalized linear logit, penalized
             splines, and each with space-time terms;
crossing     spatially blocked prediction of crossing context and VRU
             involvement (AUC, average precision, log-loss, Brier score);
folds        composition of the spatial test folds.
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import N_WORK, GSEM, OUT, SEED, load
import effect_decomposition as decomposition

B = int(os.environ.get("N_BOOT_SPATIAL", 1000))


def grid(df, km):
    lat = df.Latitude.fillna(df.Latitude.median())
    lon = df.Longitude.fillna(df.Longitude.median())
    d = 0.009 * km
    gy = np.floor(lat / d).astype(int)
    gx = np.floor(lon / (d / np.cos(np.radians(37.5)))).astype(int)
    return pd.factorize(pd.Series(["%d_%d" % (a, b) for a, b in zip(gx, gy)]))[0]


def dec(g, df):
    q = {}
    for x in decomposition.EXPOSURES:
        try:
            q.update(decomposition.decompose(g, df, x))
        except (IndexError, ValueError, KeyError):
            pass            # exposure not contrastable in this scenario (e.g. recoded distances)
    return {k: v for k, v in q.items() if k.split("|")[0] in ("TE", "NDE", "NIE")}


# ------------------------------------------------------------ spatial bootstrap
_S = {}


def _init_sp(km):
    import torch
    torch.set_num_threads(1)
    df = load()
    _S.update(df=df, cl=grid(df, km), ref=GSEM().fit(df))


def _boot_sp(seed):
    rng = np.random.default_rng(seed)
    df, cl = _S["df"], _S["cl"]
    ids = np.unique(cl)
    groups = {c: np.where(cl == c)[0] for c in ids}
    idx = np.concatenate([groups[c] for c in rng.choice(ids, len(ids), replace=True)])
    d = df.iloc[idx].reset_index(drop=True)
    try:
        return dec(GSEM().fit(d, warm=_S["ref"]), d)
    except Exception:
        return {}


def nie_spatial(km=1.0):
    df = load()
    est = dec(GSEM().fit(df), df)
    seeds = [int(s) for s in np.random.SeedSequence(SEED + 32).generate_state(B)]
    with Pool(N_WORK, initializer=_init_sp, initargs=(km,)) as pool:
        bs = [b for b in pool.map(_boot_sp, seeds, chunksize=4) if b]
    rows = []
    for k, th in est.items():
        b = np.array([x.get(k, np.nan) for x in bs], float)
        b = b[np.isfinite(b)]
        lo, hi = np.percentile(b, [2.5, 97.5])
        rows.append(dict(key=k, est=th, lo=lo, hi=hi, n_boot=len(b),
                         n_clusters=len(np.unique(grid(df, km))), km=km))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "nie_spatial_bootstrap_%gkm.csv" % km), index=False)
    print("nie_spatial", km, len(bs), flush=True)


# ------------------------------------------------------------ NIE under checks
def nie_checks():
    import specification_checks as spec
    import robustness_checks as robust
    import bias_models as bias
    rows = []

    def add(name, g, d):
        for k, v in dec(g, d).items():
            rows.append(dict(check=name, key=k, est=v))

    df = load()
    add("main", GSEM().fit(df), df)
    for name in ["full", "autonomous", "splus_k5", "splus_k19", "splus_bw2", "hurdle"]:
        d, model, _ = spec.scenario(name)
        add(name, model().fit(d), d)
    for name in ["ipw", "region_fe", "maker_fe", "recent", "geo", "intersection"]:
        d, kw, w, _ = robust.scenario(name)
        add(name, GSEM(**kw).fit(d, w=w), d)
    d, kw, _, _ = bias.spatial_plus(load(), k_filter=10)
    add("splus_k10", GSEM(**kw).fit(d), d)
    for pi in (0.05, 0.10):
        d = load()
        add("misclass_%.2f" % pi, bias.GSEMMis(pi).fit(d), d)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "nie_robustness_checks.csv"), index=False)
    print("nie_checks", out.check.nunique(), flush=True)


# ------------------------------------------------------------ ST-GAM ablation
def ablation():
    import spatial_validation as sv
    df = sv.prep(*load(raw_meta=True))
    g0 = GSEM().fit(df)
    rows = [dict(model="gsem", key=k, est=v) for k, v in dec(g0, df).items()]
    _, cl = sv.spatial_folds(df, 0)
    for kind, sp in (("ridge", False), ("spline", False), ("ridge", True), ("spline", True)):
        g = sv.AdditivePath(kind, {}, spatial=sp)
        hps = {}
        for m in ["regular_crossing", "VRU", "damage"]:
            X = df[g.cols(m)].to_numpy(float)
            y = df["y" if m == "damage" else m].to_numpy(int)
            hps[m] = sv.tune(kind, X, y, cl, 4 if m == "damage" else 2)
        g = sv.AdditivePath(kind, hps, spatial=sp).fit(df)
        lab = "%s%s" % (kind, "+st" if sp else "")
        rows += [dict(model=lab, key=k, est=v, hp=str(hps)) for k, v in sv.decomp_all(g, df).items()]
        print(lab, hps, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "stgam_ablation.csv"), index=False)


# ------------------------------------------------------------ prediction
def crossing():
    import spatial_validation as sv
    df = sv.prep(*load(raw_meta=True))
    jobs = [(df, rep, k, tg, fs, kind)
            for rep in range(sv.REPS) for k in range(5)
            for tg in ("regular_crossing", "VRU") for fs in ("F1", "F2", "F3", "F4")
            for kind in ("gsem", "spline")]
    with Pool(N_WORK) as pool:
        res = [r for r in pool.map(sv.prediction_job, jobs, chunksize=2) if r]
    cv = pd.DataFrame(res)
    cv.to_csv(os.path.join(OUT, "prediction_crossing_vru_folds.csv"), index=False)
    print("crossing", len(cv), flush=True)


def folds():
    import spatial_validation as sv
    df = sv.prep(*load(raw_meta=True))
    rows = []
    for rep in range(sv.REPS):
        f, cl = sv.spatial_folds(df, rep)
        for k in range(5):
            m = f == k
            rows.append(dict(rep=rep, fold=k, n=int(m.sum()), clusters=len(np.unique(cl[m])),
                             vru=int(df.VRU[m].sum()), major=int((df.y[m] == 3).sum()),
                             moderate=int((df.y[m] == 2).sum()), none=int((df.y[m] == 0).sum()),
                             crossing=int(df.regular_crossing[m].sum())))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "spatial_folds.csv"), index=False)


if __name__ == "__main__":
    t = time.time()
    for part in sys.argv[1:] or ["folds", "ablation", "nie_checks", "crossing", "nie_spatial"]:
        {"folds": folds, "ablation": ablation, "nie_checks": nie_checks,
         "crossing": crossing, "nie_spatial": nie_spatial}[part]()
        print(part, "done %.0f s" % (time.time() - t), flush=True)
