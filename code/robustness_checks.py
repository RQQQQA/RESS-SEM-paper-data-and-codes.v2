# -*- coding: utf-8 -*-
"""Conventional robustness checks of the GSEM (Tables A.10 and A.11).

Each scenario re-estimates the whole system and bootstraps it (B = 500,
percentile intervals):

  ipw          stabilized inverse-probability-of-selection weights
  spatial      spatial cluster bootstrap: 1 km grid cells are resampled
               instead of crashes, which preserves within-cell dependence
  region_fe    region fixed effects (San Francisco / other Bay Area / southern
               California) in the outcome and mediator equations
  maker_fe     manufacturer fixed effects in the damage equation: absorbs
               differences in how manufacturers grade damage
  recent       crashes from 2022 onward, closest to the 2024 POI extraction
  intersection intersection indicator in place of the zebra-crossing indicator
  interact     interactions of the key POI pathways with an indicator of
               crashes from 2022 onward

The scenario "geo" (exclusion of crashes with municipality disagreement in the
geocoding check) is used by indirect_robustness.py.
"""
import os
import sys
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import (N_WORK, CATS, MED_EQS, OUT, OUT_REGS, SEED, GSEM, _design,
                       firth_logit, load)
from gsem_bootstrap import quantities

B = int(os.environ.get("N_BOOT_ROBUSTNESS", 500))


def regions(meta, df):
    city = meta["City"].astype(str).str.strip().str.lower()
    sf = (city == "san francisco").astype(float)
    socal = (df["Latitude"] < 35.5).astype(float)
    return sf, socal


def maker(meta):
    m = meta["Manufacturer Name"].astype(str).str.lower()
    out = pd.DataFrame(index=meta.index)
    out["Maker_Cruise"] = m.str.contains("cruise").astype(float)
    out["Maker_Zoox"] = m.str.contains("zoox").astype(float)
    out["Maker_Other"] = (~m.str.contains("cruise|zoox|waymo")).astype(float)
    return out


def scenario(name):
    df, meta = load(raw_meta=True)
    kw, w, clusters = {}, None, None
    if name == "ipw":
        wt = pd.read_csv(os.path.join(OUT, "selection_weights.csv"))
        w = wt["ipw"].to_numpy()
        assert len(w) == len(df)
    elif name == "spatial":
        lat = df.Latitude.fillna(df.Latitude.median())
        lon = df.Longitude.fillna(df.Longitude.median())
        gy = np.floor(lat / 0.009).astype(int)
        gx = np.floor(lon / (0.009 / np.cos(np.radians(37.5)))).astype(int)
        clusters = pd.factorize(pd.Series(["%d_%d" % (a, b) for a, b in zip(gx, gy)]))[0]
    elif name == "region_fe":
        sf, so = regions(meta, df)
        df["Region_SF"], df["Region_SoCal"] = sf, so
        fe = ["Region_SF", "Region_SoCal"]
        med = {m: (r + fe if m != "Slowing_Stopping" else r) for m, r in MED_EQS.items()}
        kw = dict(med_eqs=med, out_regs=OUT_REGS + fe)
    elif name == "maker_fe":
        mk = maker(meta)
        for c in mk:
            df[c] = mk[c].to_numpy()
        kw = dict(out_regs=OUT_REGS + list(mk.columns))
    elif name == "recent":
        keep = (df["year"] >= 2022).to_numpy()
        df = df[keep].reset_index(drop=True)
    elif name == "geo":
        g = pd.read_csv(os.path.join(OUT, "geocode_check.csv"))
        ok = set(g.loc[g.city_match == 1, "i"])
        keep = np.array([i in ok for i in range(len(df))])
        df = df[keep].reset_index(drop=True)
    elif name == "intersection":
        df["regular_crossing"] = df["Intersection"].astype(float)
    return df, kw, w, clusters


_S = {}


def _init(name):
    import torch
    torch.set_num_threads(1)
    df, kw, w, cl = scenario(name)
    _S.update(df=df, kw=kw, w=w, cl=cl, ref=GSEM(**kw).fit(df, w=w))


def _boot(seed):
    rng = np.random.default_rng(seed)
    df, kw, w, cl = _S["df"], _S["kw"], _S["w"], _S["cl"]
    if cl is None:
        idx = rng.integers(0, len(df), len(df))
    else:
        ids = np.unique(cl)
        pick = rng.choice(ids, len(ids), replace=True)
        groups = {c: np.where(cl == c)[0] for c in ids}
        idx = np.concatenate([groups[c] for c in pick])
    d = df.iloc[idx].reset_index(drop=True)
    ww = None if w is None else w[idx]
    try:
        g = GSEM(**kw).fit(d, w=ww, warm=_S["ref"])
        return quantities(g, d, light=True)
    except Exception:
        return {}


def run_scenario(name):
    df, kw, w, cl = scenario(name)
    g = GSEM(**kw).fit(df, w=w)
    est = quantities(g, df, light=True)
    seeds = [int(s) for s in np.random.SeedSequence(SEED + zlib.crc32(name.encode()) % 1000)
             .generate_state(B)]
    with Pool(N_WORK, initializer=_init, initargs=(name,)) as pool:
        boots = pool.map(_boot, seeds, chunksize=4)
    rows = []
    for k, th in est.items():
        if k.startswith("check"):
            continue
        b = np.array([d.get(k, np.nan) for d in boots], float)
        b = b[np.isfinite(b)]
        lo, hi = np.quantile(b, [0.025, 0.975]) if len(b) > 50 else (np.nan, np.nan)
        p = 2 * min(np.mean(b <= 0), np.mean(b >= 0)) if len(b) > 50 else np.nan
        rows.append(dict(scenario=name, key=k, est=th, lo=lo, hi=hi,
                         p=max(p, 1 / len(b)) if len(b) else np.nan, n=len(df),
                         n_clusters=len(np.unique(cl)) if cl is not None else np.nan))
    return pd.DataFrame(rows)


# ----------------------------------------------------- POI x period
INTERACT = [("out", "Bus_stops_count"), ("out", "Living_facilities_count"),
            ("VRU", "Living_facilities_count"), ("VRU", "Bus_stops_count"),
            ("VRU", "Mutiple_lane_numbers"), ("VRU", "Education_services_facilities_count"),
            ("regular_crossing", "Traffic_signals"),
            ("regular_crossing", "Living_facilities_nearest_distance")]


def _interact_fit(df):
    df = df.copy()
    df["Post2022"] = (df["year"] >= 2022).astype(float)
    res = {}
    for eq, x in INTERACT:
        c = "%s_x_post" % x
        df[c] = df[x] * df["Post2022"]
        if eq == "out":
            g = GSEM(med_eqs={"Slowing_Stopping": ["VRU"]},
                     out_regs=OUT_REGS + ["Post2022", c]).fit(df)
            j = g.out_regs.index(c) + 1
            for k, cat in enumerate(CATS):
                if cat != "MINOR":
                    res["int|out|%s|%s" % (cat, x)] = g.out["B"][k, j]
        else:
            regs = MED_EQS[eq] + ["Post2022", c]
            fit = firth_logit(_design(df, regs), df[eq].to_numpy(float))
            res["int|%s|%s" % (eq, x)] = fit["b"][regs.index(c) + 1]
    return res


def _interact_boot(seed):
    import torch
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    df = load()
    d = df.iloc[rng.integers(0, len(df), len(df))].reset_index(drop=True)
    try:
        return _interact_fit(d)
    except Exception:
        return {}


def main():
    which = sys.argv[1:] or ["ipw", "spatial", "region_fe", "maker_fe", "recent",
                             "intersection", "interact"]
    for name in which:
        if name == "interact":
            est = _interact_fit(load())
            seeds = [int(s) for s in np.random.SeedSequence(SEED + 7).generate_state(B)]
            with Pool(N_WORK) as pool:
                boots = pool.map(_interact_boot, seeds, chunksize=4)
            rows = []
            for k, th in est.items():
                b = np.array([d.get(k, np.nan) for d in boots], float)
                b = b[np.isfinite(b)]
                lo, hi = np.quantile(b, [0.025, 0.975])
                p = max(2 * min(np.mean(b <= 0), np.mean(b >= 0)), 1 / len(b))
                rows.append(dict(key=k, est=th, lo=lo, hi=hi, p=p))
            pd.DataFrame(rows).to_csv(os.path.join(OUT, "period_interactions.csv"),
                                      index=False)
            print(pd.DataFrame(rows).round(3).to_string(), flush=True)
            continue
        res = run_scenario(name)
        res.to_csv(os.path.join(OUT, "robustness_%s.csv" % name), index=False)
        print(name, "done", len(res), flush=True)


if __name__ == "__main__":
    main()
