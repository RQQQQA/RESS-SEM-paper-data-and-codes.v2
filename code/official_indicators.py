# -*- coding: utf-8 -*-
"""Validation of the map-derived crossing and signal indicators against the
official SFMTA inventories, with installation dates (DataSF).

  * Continental (zebra) crosswalks, g9zy-srvv, with installation year;
  * Traffic signals, ybh5-27n2, with start year.
For the San Francisco crashes, the official indicators are computed on the
crash date (installed in or before the crash year) within 30, 50 and 100 m
and compared with the map-derived indicators used in the model (agreement,
Cohen's kappa). The GSEM is then re-estimated for San Francisco with the
official, time-aligned indicators in place of the map-derived ones. The
official inventories are read again only with the option --collect.
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from common import N_WORK, OUT, SEED, GSEM, load
from sf_official_records import bulk, xy
from gsem_bootstrap import quantities

B = 400


def kappa(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    po = np.mean(a == b)
    pe = np.mean(a) * np.mean(b) + (1 - np.mean(a)) * (1 - np.mean(b))
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def official():
    df, meta = load(raw_meta=True)
    city = meta["City"].astype(str).str.strip().str.lower()
    sf = df.index[(city == "san francisco") & df.Latitude.notna()]
    yr = pd.to_datetime(meta["Date"], errors="coerce").dt.year.fillna(2024)
    cw = pd.DataFrame(bulk("g9zy-srvv", "shape,yr_install,continental", "", "crosswalks"))
    cw = cw[cw["shape"].notna()].copy()
    cw["lon"] = cw["shape"].apply(lambda g: g["coordinates"][0])
    cw["lat"] = cw["shape"].apply(lambda g: g["coordinates"][1])
    cw["yr"] = pd.to_numeric(cw.yr_install, errors="coerce")
    sg = pd.DataFrame(bulk("ybh5-27n2", "shape,startyear,type", "", "signals"))
    sg = sg[sg["shape"].notna()].copy()
    sg["lon"] = sg["shape"].apply(lambda g: g["coordinates"][0])
    sg["lat"] = sg["shape"].apply(lambda g: g["coordinates"][1])
    sg["yr"] = pd.to_numeric(sg.startyear, errors="coerce")
    sg = sg[~sg.type.astype(str).str.contains("PENDING|REMOVED", case=False)]
    cx, cy = xy(cw.lat.values, cw.lon.values)
    gx, gy = xy(sg.lat.values, sg.lon.values)
    rows = []
    for i in sf:
        x0, y0 = xy(df.Latitude[i], df.Longitude[i])
        dc = np.hypot(cx - x0, cy - y0)
        dg = np.hypot(gx - x0, gy - y0)
        rec = dict(i=i)
        for r in (30, 50, 100):
            rec["cw%d_crash" % r] = int(((dc <= r) & ((cw.yr.isna()) | (cw.yr <= yr[i])).values).any())
            rec["cw%d_now" % r] = int((dc <= r).any())
            rec["sig%d_crash" % r] = int(((dg <= r) & ((sg.yr.isna()) | (sg.yr <= yr[i])).values).any())
        rows.append(rec)
    t = pd.DataFrame(rows).set_index("i")
    t.to_csv(os.path.join(OUT, "official_indicators.csv"))
    agree = []
    for r in (30, 50, 100):
        for name, off, mod in (("Zebra crossing vs official continental crosswalk", "cw%d_crash" % r, "regular_crossing"),
                               ("Traffic signal vs official signal", "sig%d_crash" % r, "Traffic_signals")):
            a = df.loc[t.index, mod].to_numpy()
            b = t[off].to_numpy()
            agree.append(dict(comparison=name, radius=r, agreement=np.mean(a == b), kappa=kappa(a, b),
                              sensitivity=np.mean(a[b == 1] == 1), specificity=np.mean(a[b == 0] == 0),
                              share_official=b.mean(), share_model=a.mean()))
    ag = pd.DataFrame(agree)
    ag.to_csv(os.path.join(OUT, "official_agreement.csv"), index=False)
    print(ag.round(3).to_string())
    return t, ag


_S = {}


def frame():
    df = load()
    t = pd.read_csv(os.path.join(OUT, "official_indicators.csv")).set_index("i")
    ag = pd.read_csv(os.path.join(OUT, "official_agreement.csv"))
    rz = int(ag[ag.comparison.str.startswith("Zebra")].sort_values("kappa").radius.iloc[-1])
    rs = int(ag[ag.comparison.str.startswith("Traffic")].sort_values("kappa").radius.iloc[-1])
    d = df.loc[t.index].copy()
    d["regular_crossing"] = t["cw%d_crash" % rz].to_numpy().astype(float)
    d["Traffic_signals"] = t["sig%d_crash" % rs].to_numpy().astype(float)
    return d.reset_index(drop=True), rz, rs


def _init():
    torch.set_num_threads(1)
    d, _, _ = frame()
    _S.update(df=d, ref=GSEM().fit(d))


def _boot(seed):
    rng = np.random.default_rng(seed)
    d = _S["df"].iloc[rng.integers(0, len(_S["df"]), len(_S["df"]))].reset_index(drop=True)
    try:
        return quantities(GSEM().fit(d, warm=_S["ref"]), d, light=True)
    except Exception:
        return {}


def model():
    d, rz, rs = frame()
    est = quantities(GSEM().fit(d), d, light=True)
    seeds = [int(s) for s in np.random.SeedSequence(SEED + 15).generate_state(B)]
    with Pool(N_WORK, initializer=_init) as pool:
        bs = pool.map(_boot, seeds, chunksize=4)
    rows = []
    for k, th in est.items():
        if k.startswith("check"):
            continue
        b = np.array([x.get(k, np.nan) for x in bs], float)
        b = b[np.isfinite(b)]
        if len(b) < 50:
            continue
        lo, hi = np.quantile(b, [0.025, 0.975])
        p = max(2 * min(np.mean(b <= 0), np.mean(b >= 0)), 1 / len(b))
        rows.append(dict(scenario="sf_official", key=k, est=th, lo=lo, hi=hi, p=p, n=len(d),
                         radius_crosswalk=rz, radius_signal=rs))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "sf_official_indicator_model.csv"), index=False)
    print("official-indicator model done", len(d), rz, rs)


if __name__ == "__main__":
    saved = os.path.join(OUT, "official_indicators.csv")
    if "--collect" in sys.argv or not os.path.exists(saved):
        official()
    model()
