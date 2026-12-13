# -*- coding: utf-8 -*-
"""Temporal drift, coverage reliability and a time-aligned, speed-adjusted
re-estimation for the San Francisco crashes.

1. Temporal drift of the built environment, measured with official
   time-stamped records: businesses operating within 500 m on the crash date
   versus on the POI extraction date (DataSF business registrations), and
   drift of the OSM layer itself (snapshots of bus stops and traffic signals).
2. Reliability ratios for SIMEX: coverage (OSM vs official bus stops) and
   time (crash date vs extraction date), on the log scale.
3. Time-aligned, speed-adjusted GSEM for San Francisco: the crash-date
   business density and the posted speed limit (DataSF) are added to the
   damage and VRU equations, and the retained pathways are re-estimated
   with 400 bootstrap resamples.
"""
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from scipy import stats

from common import N_WORK, MED_EQS, OUT, OUT_REGS, SEED, GSEM, load
from gsem_bootstrap import quantities

B = 400


def drift():
    t = pd.read_csv(os.path.join(OUT, "sf_official_records.csv"))
    rows = []
    for name, a, b in (("Businesses (all)", "biz_crash_total", "biz_2024_total"),
                       ("Food services", "biz_crash_food", "biz_2024_food"),
                       ("Retail", "biz_crash_retail", "biz_2024_retail"),
                       ("Health care", "biz_crash_health", "biz_2024_health"),
                       ("Offices", "biz_crash_office", "biz_2024_office")):
        x0, x1 = np.log1p(t[a]), np.log1p(t[b])
        rel = 1 - np.var(x1 - x0) / np.var(x1)
        pct = np.median(np.abs(t[b] - t[a]) / np.maximum(t[a], 1)) * 100
        rows.append(dict(measure=name, mean_crash=t[a].mean(), mean_2024=t[b].mean(),
                         pearson_log=stats.pearsonr(x0, x1)[0],
                         spearman=stats.spearmanr(t[a], t[b])[0],
                         median_abs_pct_change=pct, reliability=rel))
    osm = os.path.join(OUT, "osm_snapshots_sf.csv")
    if os.path.exists(osm):
        o = pd.read_csv(osm)
        df, meta = load(raw_meta=True)
        yr = pd.to_datetime(meta["Date"], errors="coerce").dt.year
        for layer in o.layer.unique():
            w = o[o.layer == layer].pivot(index="i", columns="date", values="count500")
            last = w["2024-04-12"]
            snap = {2018: "2018-07-01", 2019: "2018-07-01", 2020: "2020-07-01", 2021: "2020-07-01",
                    2022: "2022-07-01", 2023: "2022-07-01", 2024: "2024-04-12"}
            cd = np.array([w.loc[i, snap.get(int(yr[i]) if pd.notna(yr[i]) else 2024, "2024-04-12")]
                           for i in w.index])
            rows.append(dict(measure="OSM %s (crash-year snapshot)" % layer.replace("_", " "),
                             mean_crash=cd.mean(), mean_2024=last.mean(),
                             pearson_log=stats.pearsonr(np.log1p(cd), np.log1p(last))[0],
                             spearman=stats.spearmanr(cd, last)[0],
                             median_abs_pct_change=np.median(np.abs(last - cd) / np.maximum(cd, 1)) * 100,
                             reliability=np.nan))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "temporal_drift.csv"), index=False)
    print(res.round(3).to_string())
    return t, res


def reliability(res):
    cov = pd.read_csv(os.path.join(OUT, "bus_stop_coverage.csv"))
    x1, x0 = np.log1p(cov.osm), np.log1p(cov.muni)
    r_cov = 1 - np.var(x1 - x0) / np.var(x1)
    r_time = float(res.loc[res.measure == "Businesses (all)", "reliability"].iloc[0])
    out = pd.DataFrame([dict(source="coverage", R=r_cov),
                        dict(source="time", R=r_time),
                        dict(source="coverage_x_time", R=r_cov * r_time)])
    out.to_csv(os.path.join(OUT, "map_reliability.csv"), index=False)
    print(out.round(3).to_string())


_S = {}


def sf_frame():
    df, meta = load(raw_meta=True)
    t = pd.read_csv(os.path.join(OUT, "sf_official_records.csv")).set_index("i")
    d = df.loc[t.index].copy()
    d["Business_density_crash"] = np.log1p(t["biz_crash_total"]).to_numpy()
    sp = t["speed_max"].fillna(25).to_numpy()
    d["Speed_limit_30plus"] = (sp >= 30).astype(float)
    extra = ["Business_density_crash", "Speed_limit_30plus"]
    med = {m: (r + extra if m == "VRU" else r) for m, r in MED_EQS.items()}
    kw = dict(med_eqs=med, out_regs=OUT_REGS + extra)
    return d.reset_index(drop=True), kw


def _init(tag):
    torch.set_num_threads(1)
    d, kw = sf_frame()
    if tag == "sf_base":
        kw = {}
    _S.update(df=d, kw=kw, ref=GSEM(**kw).fit(d))


def _boot(seed):
    rng = np.random.default_rng(seed)
    d = _S["df"].iloc[rng.integers(0, len(_S["df"]), len(_S["df"]))].reset_index(drop=True)
    try:
        g = GSEM(**_S["kw"]).fit(d, warm=_S["ref"])
        return quantities(g, d, light=True)
    except Exception:
        return {}


def sf_model():
    out = []
    for tag in ("sf_base", "sf_aligned"):
        d, kw = sf_frame()
        if tag == "sf_base":
            kw = {}
        g = GSEM(**kw).fit(d)
        est = quantities(g, d, light=True)
        seeds = [int(s) for s in np.random.SeedSequence(SEED + len(tag) * 7).generate_state(B)]
        with Pool(N_WORK, initializer=_init, initargs=(tag,)) as pool:
            bs = pool.map(_boot, seeds, chunksize=4)
        for k, th in est.items():
            if k.startswith("check"):
                continue
            b = np.array([x.get(k, np.nan) for x in bs], float)
            b = b[np.isfinite(b)]
            if len(b) < 50:
                continue
            lo, hi = np.quantile(b, [0.025, 0.975])
            p = max(2 * min(np.mean(b <= 0), np.mean(b >= 0)), 1 / len(b))
            out.append(dict(scenario=tag, key=k, est=th, lo=lo, hi=hi, p=p, n=len(d)))
        print(tag, "done", len(d), flush=True)
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(OUT, "sf_time_aligned_model.csv"), index=False)


if __name__ == "__main__":
    t, res = drift()
    reliability(res)
    sf_model()
