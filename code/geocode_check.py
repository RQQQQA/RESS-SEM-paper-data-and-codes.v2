# -*- coding: utf-8 -*-
"""Independent check of the geocoded crash coordinates.

The coordinates were produced from the report addresses with the Google
Geocoding API. Here each coordinate is reverse-geocoded with an independent
geocoder (OpenStreetMap Nominatim) and two agreement measures are computed:
  * city agreement: the municipality returned for the coordinate equals the
    city written on the OL 316 report;
  * street agreement: a street named in the report address is among the
    streets that Nominatim returns at, or within about 70 m of, the coordinate.
Responses are cached; requests are throttled to one per second as required
by the Nominatim usage policy.
"""
import json
import os
import re
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from common import OUT, load

CACHE = os.path.join(OUT, "geocode_cache")
os.makedirs(CACHE, exist_ok=True)
UA = {"User-Agent": "academic-crash-research-script/1.0"}
STOP = {"st", "street", "ave", "avenue", "blvd", "boulevard", "rd", "road", "dr",
        "drive", "way", "ln", "lane", "pl", "place", "ct", "court", "expy",
        "expressway", "hwy", "highway", "pkwy", "parkway", "the", "and", "at",
        "of", "near", "between", "north", "south", "east", "west", "n", "s", "e",
        "w", "nb", "sb", "eb", "wb", "us", "ca", "freeway", "fwy", "san",
        "intersection", "x", "on", "in", "block", "terrace", "ter", "alley"}


def get(url):
    key = re.sub(r"[^A-Za-z0-9]+", "_", url)[-180:] + ".json"
    path = os.path.join(CACHE, key)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    for attempt in range(6):
        try:
            js = json.loads(urllib.request.urlopen(
                urllib.request.Request(url, headers=UA), timeout=60).read())
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(js, fh)
            time.sleep(1.1)
            return js
        except Exception as e:
            print("  retry", type(e).__name__, flush=True)
            time.sleep(5 * (attempt + 1))
    return {}


def tokens(s):
    s = str(s).lower()
    s = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", s)
    toks = re.findall(r"[a-z]+|\d+", s)
    return {t for t in toks if t not in STOP and (len(t) > 2 or t.isdigit())}


def main():
    df, meta = load(raw_meta=True)
    rows = []
    for i in range(len(df)):
        lat, lon = df.Latitude[i], df.Longitude[i]
        if not np.isfinite(lat):
            continue
        rev = get("https://nominatim.openstreetmap.org/reverse?format=jsonv2&"
                  "zoom=17&addressdetails=1&lat=%.6f&lon=%.6f" % (lat, lon))
        addr = rev.get("address", {})
        city = (addr.get("city") or addr.get("town") or addr.get("village")
                or addr.get("hamlet") or addr.get("suburb") or "")
        streets = {addr.get("road", "")}
        # streets within about 70 m: reverse-geocode four offset points, only
        # when the street at the coordinate itself is not named in the report
        offsets = ((0.0006, 0), (-0.0006, 0), (0, 0.00075), (0, -0.00075))
        if tokens(meta["Address"][i]) & tokens(addr.get("road", "")):
            offsets = ()
        for dla, dlo in offsets:
            r2 = get("https://nominatim.openstreetmap.org/reverse?format=jsonv2&"
                     "zoom=17&addressdetails=1&lat=%.6f&lon=%.6f"
                     % (lat + dla, lon + dlo))
            nm = r2.get("address", {}).get("road", "")
            if nm:
                streets.add(nm)
        rep_city = str(meta["City"][i]).strip().lower()
        rep_tok = tokens(meta["Address"][i])
        st_tok = set().union(*[tokens(s) for s in streets if s])
        rows.append(dict(
            i=i, address=meta["Address"][i], city_report=meta["City"][i],
            city_osm=city, road_osm=addr.get("road", ""),
            n_streets=len(streets),
            city_match=int(rep_city != "" and rep_city in city.lower()
                           or city.lower() in rep_city and city != ""),
            street_match=int(len(rep_tok & st_tok) > 0),
            has_street_tokens=int(len(rep_tok) > 0)))
        if i % 50 == 0:
            print(i, flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "geocode_check.csv"), index=False)
    s = res[res.has_street_tokens == 1]
    print("records checked", len(res))
    print("city agreement %.1f%%" % (100 * res.city_match.mean()))
    print("street agreement %.1f%% (of %d with a named street)"
          % (100 * s.street_match.mean(), len(s)))


if __name__ == "__main__":
    main()
