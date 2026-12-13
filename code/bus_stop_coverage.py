# -*- coding: utf-8 -*-
"""Independent coverage check of the OSM bus-stop layer.

The archived bus-stop count (OSM, 500 m radius) is compared, for crashes in
the City of San Francisco, with the number of stops in the official SFMTA
stop inventory (DataSF dataset i28k-bkz6, exported from the agency's Trapeze
scheduling system) within the same 500 m radius. Muni operates almost every
bus stop in the city, so the official inventory is an independent reference
for the completeness of the OSM layer.
"""
import json
import os
import urllib.request

import numpy as np
import pandas as pd
from scipy import stats

from common import OUT, load

UA = {"User-Agent": "academic-crash-research-script/1.0"}
cache = os.path.join(OUT, "muni_stops.json")
if not os.path.exists(cache):
    url = ("https://data.sfgov.org/resource/i28k-bkz6.json?$limit=20000"
           "&$select=stopid,latitude,longitude,data_as_of")
    js = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA),
                                           timeout=120).read())
    with open(cache, "w", encoding="utf-8") as fh:
        json.dump(js, fh)
js = json.load(open(cache, encoding="utf-8"))
S = np.array([[float(r["latitude"]), float(r["longitude"])] for r in js
              if r.get("latitude") and r.get("longitude")])
S = np.unique(np.round(S, 6), axis=0)

df, meta = load(raw_meta=True)
city = meta["City"].astype(str).str.strip().str.lower()
sf = (city == "san francisco") & df.Latitude.notna()
R = 6371000.0


def count(lat, lon, P, r=500):
    la1, lo1 = np.radians(lat), np.radians(lon)
    la2, lo2 = np.radians(P[:, 0]), np.radians(P[:, 1])
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    d = 2 * R * np.arcsin(np.sqrt(a))
    return int((d <= r).sum()), float(d.min())


rows = []
for i in df.index[sf]:
    c, dmin = count(df.Latitude[i], df.Longitude[i], S)
    rows.append(dict(i=i, osm=df.Bus_stops_count[i] * 10, muni=c, muni_nearest=dmin))
r = pd.DataFrame(rows)
r.to_csv(os.path.join(OUT, "bus_stop_coverage.csv"), index=False)
pear = stats.pearsonr(r.osm, r.muni)[0]
spear = stats.spearmanr(r.osm, r.muni)[0]
ratio = r.osm.sum() / r.muni.sum()
med_ratio = np.median(r.osm[r.muni > 0] / r.muni[r.muni > 0])
with open(os.path.join(OUT, "bus_stop_coverage.txt"), "w", encoding="utf-8") as fh:
    fh.write("official Muni stops in inventory: %d\n" % len(S))
    fh.write("San Francisco crashes compared: %d\n" % len(r))
    fh.write("mean OSM count %.2f, mean official count %.2f\n" % (r.osm.mean(), r.muni.mean()))
    fh.write("aggregate OSM/official ratio %.3f; median site ratio %.3f\n" % (ratio, med_ratio))
    fh.write("Pearson r %.3f, Spearman rho %.3f\n" % (pear, spear))
    fh.write("sites with official stops but no OSM stop: %d\n"
             % int(((r.muni > 0) & (r.osm == 0)).sum()))
    fh.write("median absolute difference %.1f stops\n" % np.median(np.abs(r.osm - r.muni)))
print(open(os.path.join(OUT, "bus_stop_coverage.txt"), encoding="utf-8").read())
