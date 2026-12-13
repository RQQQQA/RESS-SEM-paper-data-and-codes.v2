# -*- coding: utf-8 -*-
"""Specification checks, each with a 400-replicate percentile bootstrap of the
whole system:

  full           full specification of the GSEM (135 parameters);
  hurdle         presence-plus-distance coding: for each nearest-distance
                 variable, an indicator that a facility lies within 500 m and
                 the distance given presence (0 when absent);
  lane_count     number of lanes in place of the four-or-more-lanes indicator;
  autonomous     crashes in autonomous mode only;
  spatial_0.5 / spatial_2 / spatial_5   cluster bootstrap with 0.5, 2, 5 km cells;
  splus_k5 / splus_k19 / splus_bw2      spatial+ with 5 or 19 Moran filters, or a
                 2 km kernel bandwidth;
  misclass_pi20  damage misclassification rate of 20%.
"""
import os
import sys
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import (N_WORK, MED_EQS, OUT, OUT_REGS, SEED, GSEM, load, MED_EQS_FULL,
                    OUT_REGS_FULL)
from gsem_bootstrap import quantities

B = int(os.environ.get("N_BOOT_CHECKS", 400))
DIST = ["Entertainment_nearest_distance", "Medical_facilities_nearest_distance",
        "Education_services_nearest_distance", "Living_facilities_nearest_distance",
        "Office_areas_nearest_distance", "Food_shopping_nearest_distance"]


def grid(df, km):
    lat = df.Latitude.fillna(df.Latitude.median())
    lon = df.Longitude.fillna(df.Longitude.median())
    d = 0.009 * km
    gy = np.floor(lat / d).astype(int)
    gx = np.floor(lon / (d / np.cos(np.radians(37.5)))).astype(int)
    return pd.factorize(pd.Series(["%d_%d" % (a, b) for a, b in zip(gx, gy)]))[0]


def scenario(name):
    df = load()
    kw, cl, model = {}, None, None
    if name == "full":
        kw = dict(med_eqs=MED_EQS_FULL, out_regs=OUT_REGS_FULL)
    elif name == "hurdle":
        med = {m: list(r) for m, r in MED_EQS.items()}
        out = list(OUT_REGS)
        for d in DIST:
            cut = np.log(500.0) - 1e-9 if d.startswith("Food") else 5.0 - 1e-9
            pres = (df[d] < cut).astype(float)
            pn = "P_" + d
            df[d] = df[d] * pres
            # the living-facility "count" is already the presence indicator:
            # adding P_ again would duplicate a column (rank-deficient design)
            if d.startswith("Living"):
                continue
            df[pn] = pres
            for m in med:
                if d in med[m]:
                    med[m].append(pn)
            out.append(pn)
        kw = dict(med_eqs=med, out_regs=out)
    elif name == "lane_count":
        df["Mutiple_lane_numbers"] = np.rint(np.exp(df["lanes"])).astype(float)
    elif name == "autonomous":
        df = df[df.Driving_mode == 1].reset_index(drop=True)
        med = {m: [r for r in regs if r != "Driving_mode"] for m, regs in MED_EQS.items()}
        kw = dict(med_eqs=med, out_regs=[r for r in OUT_REGS if r != "Driving_mode"])
    elif name.startswith("spatial_"):
        cl = grid(df, float(name.split("_")[1]))
    elif name.startswith("splus_"):
        import bias_models as bias
        if name == "splus_bw2":
            E, mi = bias.mems(df, bw_km=2.0)
            orig = bias.mems
            bias.mems = lambda d, **k: (E, mi)
            df, kw, _, _ = bias.spatial_plus(df, k_filter=10)
            bias.mems = orig
        else:
            df, kw, _, _ = bias.spatial_plus(df, k_filter=int(name.split("_k")[1]))
    elif name == "misclass_pi20":
        from bias_models import GSEMMis
        model = lambda: GSEMMis(0.20)
    if model is None:
        model = (lambda kw=kw: GSEM(**kw))
    return df, model, cl


_S = {}


def _init(name):
    import torch
    torch.set_num_threads(1)
    df, model, cl = scenario(name)
    _S.update(df=df, model=model, cl=cl, ref=model().fit(df))


def _boot(seed):
    rng = np.random.default_rng(seed)
    df, cl = _S["df"], _S["cl"]
    if cl is None:
        idx = rng.integers(0, len(df), len(df))
    else:
        ids = np.unique(cl)
        pick = rng.choice(ids, len(ids), replace=True)
        groups = {c: np.where(cl == c)[0] for c in ids}
        idx = np.concatenate([groups[c] for c in pick])
    d = df.iloc[idx].reset_index(drop=True)
    try:
        return quantities(_S["model"]().fit(d, warm=_S["ref"]), d, light=True)
    except Exception:
        return {}


def run(name):
    df, model, cl = scenario(name)
    g = model().fit(df)
    est = quantities(g, df, light=True)
    seeds = [int(s) for s in np.random.SeedSequence(SEED + zlib.crc32(name.encode()) % 997)
             .generate_state(B)]
    with Pool(N_WORK, initializer=_init, initargs=(name,)) as pool:
        bs = pool.map(_boot, seeds, chunksize=4)
    rows = []
    nfail = sum(1 for b in bs if not b)
    for k, th in est.items():
        if k.startswith("check"):
            continue
        b = np.array([x.get(k, np.nan) for x in bs], float)
        b = b[np.isfinite(b)]
        if len(b) < 50:
            continue
        lo, hi = np.quantile(b, [0.025, 0.975])
        p = max(2 * min(np.mean(b <= 0), np.mean(b >= 0)), 1 / len(b))
        rows.append(dict(scenario=name, key=k, est=th, lo=lo, hi=hi, p=p, n=len(df),
                         n_clusters=len(np.unique(cl)) if cl is not None else np.nan,
                         failed=nfail, n_params=g.n_params()))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "specification_%s.csv" % name), index=False)
    print(name, "n =", len(df), "params =", g.n_params(), "failed =", nfail, flush=True)


if __name__ == "__main__":
    names = sys.argv[1:] or ["full", "hurdle", "lane_count", "autonomous",
                             "spatial_0.5", "spatial_2", "spatial_5",
                             "splus_k5", "splus_k19", "splus_bw2", "misclass_pi20"]
    for nm in names:
        run(nm)
