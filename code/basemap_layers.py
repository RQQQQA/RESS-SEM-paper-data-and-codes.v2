# -*- coding: utf-8 -*-
"""Base-map layers for Fig. 3 (OpenStreetMap via Overpass, cached):
coastline and motorways of the San Francisco Bay Area and of the Los Angeles
coast, and the street network and parks of San Francisco."""
import json
import os
import time
import urllib.parse
import urllib.request

from common import OUT

CACHE = os.path.join(OUT, "osm_cache")
SERVERS = ["https://overpass-api.de/api/interpreter",
           "https://overpass.private.coffee/api/interpreter",
           "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]
UA = {"User-Agent": "academic-crash-research-script/1.0"}
BAY = (37.15, -122.62, 38.10, -121.70)
SF = (37.700, -122.525, 37.835, -122.350)
LA = (33.88, -118.62, 34.20, -118.15)

Q = {
    "map_bay_coast": '[out:json][timeout:300];way["natural"="coastline"](%s,%s,%s,%s);out geom;' % BAY,
    "map_bay_roads": '[out:json][timeout:300];way["highway"~"^(motorway|trunk)$"](%s,%s,%s,%s);out geom;' % BAY,
    "map_la_coast": '[out:json][timeout:300];way["natural"="coastline"](%s,%s,%s,%s);out geom;' % LA,
    "map_la_roads": '[out:json][timeout:300];way["highway"~"^(motorway|trunk)$"](%s,%s,%s,%s);out geom;' % LA,
    "map_sf_roads": '[out:json][timeout:600];way["highway"~"^(motorway|trunk|primary|secondary|tertiary|'
                    'residential|unclassified|living_street)$"](%s,%s,%s,%s);out geom;' % SF,
    "map_sf_parks": '[out:json][timeout:300];(way["leisure"="park"](%s,%s,%s,%s);'
                    'way["landuse"~"^(forest|grass|recreation_ground)$"](%s,%s,%s,%s););out geom;' % (SF + SF),
}


def fetch(name, q):
    fn = os.path.join(CACHE, name + ".json")
    if os.path.exists(fn):
        return json.load(open(fn, encoding="utf-8"))
    for attempt in range(6):
        url = SERVERS[attempt % len(SERVERS)]
        try:
            req = urllib.request.Request(url, data=urllib.parse.urlencode({"data": q}).encode(),
                                         headers=UA)
            js = json.loads(urllib.request.urlopen(req, timeout=600).read())
            json.dump(js, open(fn, "w", encoding="utf-8"))
            return js
        except Exception as e:
            print(name, url, e, flush=True)
            time.sleep(15)
    raise RuntimeError(name)


if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True)
    for k in ["map_sf_parks", "map_sf_roads", "map_la_coast", "map_la_roads"] + list(Q):
        try:
            js = fetch(k, Q[k])
            print(k, len(js["elements"]), flush=True)
        except RuntimeError:
            print("skipped", k, flush=True)
