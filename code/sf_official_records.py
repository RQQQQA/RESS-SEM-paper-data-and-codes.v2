# -*- coding: utf-8 -*-
"""Collect time-stamped official data for the San Francisco crashes (DataSF).

1. Registered Business Locations (g8m3-pdis): every business location has a
   start and an end date, so the number of businesses operating within 500 m
   is measured on the crash date and on the POI extraction date
   (12 April 2024). This measures the temporal drift of the built environment
   directly and gives a time-aligned exposure.
2. Speed limits (3t7b-gebn): posted speed limit of the street segments within
   30 m of the crash site (25 mph, the de facto limit, when no posted segment
   is within 30 m), a measured proxy for impact energy and road hierarchy that
   the crash form does not record.
The full layers are downloaded once (bulk, paged) and processed locally.
"""
import json
import os
import time
import urllib.request

import numpy as np
import pandas as pd
from shapely.geometry import MultiLineString, Point
from shapely.strtree import STRtree

from common import OUT, load

UA = {"User-Agent": "academic-crash-research-script/1.0"}
BASE = "https://data.sfgov.org/resource/"
EXTRACT = pd.Timestamp("2024-04-12")
CACHE = os.path.join(OUT, "datasf_bulk")
os.makedirs(CACHE, exist_ok=True)


def bulk(ds, select, where, name, page=50000):
    path = os.path.join(CACHE, name + ".json")
    if os.path.exists(path):
        return json.load(open(path, encoding="utf-8"))
    rows, off = [], 0
    while True:
        u = (BASE + ds + ".json?$select=" + select + ("&$where=" + where if where else "")
             + "&$limit=%d&$offset=%d&$order=:id" % (page, off))
        u = u.replace(" ", "%20")
        r = None
        for a in range(6):
            try:
                r = json.loads(urllib.request.urlopen(urllib.request.Request(u, headers=UA),
                                                      timeout=300).read())
                break
            except Exception as e:
                print("  retry", e, flush=True)
                time.sleep(5 * (a + 1))
        rows += r
        print(name, len(rows), flush=True)
        if len(r) < page:
            break
        off += page
    json.dump(rows, open(path, "w", encoding="utf-8"))
    return rows


def xy(lat, lon):
    lat0 = np.radians(37.76)
    return np.asarray(lon, float) * 111320 * np.cos(lat0), np.asarray(lat, float) * 110574


NAICS = {"food": ("722",), "retail": ("44", "45"), "health": ("62",),
         "office": ("51", "52", "53", "54", "55", "56")}


def main():
    df, meta = load(raw_meta=True)
    city = meta["City"].astype(str).str.strip().str.lower()
    sf = df.index[(city == "san francisco") & df.Latitude.notna()]
    cdate = pd.to_datetime(meta["Date"], errors="coerce")

    biz = pd.DataFrame(bulk("g8m3-pdis",
                            "location,location_start_date,location_end_date,self_reported_naics_code",
                            "within_box(location,37.84,-122.53,37.69,-122.34)", "business"))
    biz = biz[biz.location.notna()].copy()
    biz["lon"] = biz.location.apply(lambda g: g["coordinates"][0])
    biz["lat"] = biz.location.apply(lambda g: g["coordinates"][1])
    biz["start"] = pd.to_datetime(biz.location_start_date, errors="coerce")
    biz["end"] = pd.to_datetime(biz.location_end_date, errors="coerce")
    biz["naics"] = biz.self_reported_naics_code.fillna("").astype(str)
    bx, by = xy(biz.lat.values, biz.lon.values)
    bstart = biz.start.values
    bend = biz.end.values
    bend_na = biz.end.isna().values

    spd = bulk("3t7b-gebn", "speedlimit,shape", "", "speed")
    geoms, lim = [], []
    for r in spd:
        sh = r.get("shape")
        if not sh:
            continue
        lines = []
        for part in sh["coordinates"]:
            X, Y = xy([c[1] for c in part], [c[0] for c in part])
            lines.append(list(zip(X, Y)))
        geoms.append(MultiLineString(lines))
        s = int(float(r.get("speedlimit", 0) or 0))
        lim.append(25 if s == 0 else s)
    tree = STRtree(geoms)
    lim = np.array(lim)

    rows = []
    for i in sf:
        x0, y0 = xy(df.Latitude[i], df.Longitude[i])
        d = np.hypot(bx - x0, by - y0) <= 500
        t = cdate[i] if pd.notna(cdate[i]) else EXTRACT
        rec = dict(i=i, date=str(t.date()))
        for tag, when in (("crash", t), ("2024", EXTRACT)):
            w = np.datetime64(when)
            act = d & (bstart <= w) & (bend_na | (bend > w))
            sub = biz.naics.values[act]
            rec["biz_%s_total" % tag] = int(act.sum())
            for k, pre in NAICS.items():
                rec["biz_%s_%s" % (tag, k)] = int(sum(s.startswith(pre) for s in sub))
        p = Point(float(x0), float(y0))
        idx = tree.query(p.buffer(30))
        near = [j for j in idx if geoms[j].distance(p) <= 30]
        rec["speed_max"] = float(lim[near].max()) if near else 25.0
        rec["speed_posted_found"] = int(bool(near))
        rows.append(rec)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "sf_official_records.csv"), index=False)
    print(res.describe().T.round(2).to_string())


if __name__ == "__main__":
    main()
