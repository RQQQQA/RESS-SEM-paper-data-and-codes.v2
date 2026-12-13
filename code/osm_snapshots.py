# -*- coding: utf-8 -*-
"""Historical OpenStreetMap snapshots for the San Francisco crashes.

Overpass "attic" queries return the OSM database as it stood on a given date.
One query per layer and date over the city bounding box is used to measure how
the bus-stop and traffic-signal layers around the crash sites changed between
the crash dates and the 2024 extraction. Raw responses are cached in
outputs/osm_cache/.
"""
import json
import os
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from common import OUT, load

CACHE = os.path.join(OUT, "osm_cache")
os.makedirs(CACHE, exist_ok=True)
SERVERS = ["https://overpass-api.de/api/interpreter",
           "https://overpass.private.coffee/api/interpreter",
           "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]
UA = {"User-Agent": "academic-crash-research-script/1.0"}
DATES = ["2018-07-01", "2020-07-01", "2022-07-01", "2024-04-12"]
BOX = (37.70, -122.52, 37.83, -122.35)
LAYERS = {
    "bus_stop": 'node["highway"="bus_stop"]',
    "traffic_signals": 'node["highway"="traffic_signals"]',
}


def fetch(layer, date, bbox):
    key = "%s_%s_%s.json" % (layer, date, "_".join(str(v) for v in bbox))
    path = os.path.join(CACHE, key)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    q = ('[out:json][timeout:180][date:"%sT00:00:00Z"];(%s(%s,%s,%s,%s););out center;'
         % ((date, LAYERS[layer]) + bbox))
    wait = 10
    for attempt in range(12):
        url = SERVERS[attempt % len(SERVERS)]
        try:
            req = urllib.request.Request(
                url, data=urllib.parse.urlencode({"data": q}).encode(), headers=UA)
            js = json.loads(urllib.request.urlopen(req, timeout=240).read())
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(js, fh)
            time.sleep(2)
            return js
        except Exception as e:
            print("   retry", layer, date, bbox, type(e).__name__, str(e)[:60], flush=True)
            time.sleep(wait)
            wait = min(wait * 2, 120)
    raise RuntimeError("Overpass unavailable")


def coords(js):
    pts = []
    for e in js.get("elements", []):
        if "lat" in e:
            pts.append((e["lat"], e["lon"]))
        elif "center" in e:
            pts.append((e["center"]["lat"], e["center"]["lon"]))
    return np.array(pts) if pts else np.zeros((0, 2))


def hav(lat, lon, P):
    if len(P) == 0:
        return np.array([])
    R = 6371000.0
    la1, lo1 = np.radians(lat), np.radians(lon)
    la2, lo2 = np.radians(P[:, 0]), np.radians(P[:, 1])
    a = (np.sin((la2 - la1) / 2) ** 2
         + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2)
    return 2 * R * np.arcsin(np.sqrt(a))


def main():
    df, meta = load(raw_meta=True)
    city = meta["City"].astype(str).str.strip().str.lower()
    sf = df[(city == "san francisco") & df.Latitude.notna()]
    rows = []
    for layer in LAYERS:
        for date in DATES:
            P = coords(fetch(layer, date, BOX))
            print(layer, date, len(P), flush=True)
            for i, r in sf.iterrows():
                d = hav(r.Latitude, r.Longitude, P)
                rows.append(dict(i=i, layer=layer, date=date, count500=int((d <= 500).sum())))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "osm_snapshots_sf.csv"), index=False)


if __name__ == "__main__":
    main()
