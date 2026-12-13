# -*- coding: utf-8 -*-
"""Fig. 3: maps of the AV crash locations.

(a) San Francisco Bay Area: land and water from the OpenStreetMap coastline,
    motorways and trunk roads, crash locations; inset: southern California.
(b) San Francisco: street hierarchy and parks, crashes by damage category,
    VRU crashes circled.
(c) San Francisco: the 25 spatial clusters of the spatially blocked
    cross-validation (repetition 1), colored by fold, with convex hulls.
Projected to UTM zone 10N (EPSG:32610) so that the scale bars are in metres.
Base layers: basemap_layers.py (OpenStreetMap via Overpass, cached)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon as MPoly, Rectangle
from matplotlib_scalebar.scalebar import ScaleBar
from pyproj import Transformer
from scipy.spatial import ConvexHull
from shapely.geometry import LineString, Point, box
from shapely.ops import linemerge, polygonize, unary_union

from plot_style import ACC, GREY, INK, MM, W2, save
from common import CATS, OUT, load
from spatial_validation import prep, spatial_folds

CACHE = os.path.join(OUT, "osm_cache")
BAY = (37.15, -122.62, 38.10, -121.70)
SF = (37.700, -122.525, 37.835, -122.350)
TR = Transformer.from_crs("EPSG:4326", "EPSG:32610", always_xy=True)
LAND, WATER, PARK = "#F3F0EA", "#DCE3EE", "#DCE9CF"
DCOL = {"NoneVar": "#8E9CC8", "MINOR": "#F4B183", "MOD": "#ED7D31", "MAJOR": "#B03A2E"}
DLAB = {"NoneVar": "None", "MINOR": "Minor", "MOD": "Moderate", "MAJOR": "Major"}
FOLDC = ["#8E9CC8", "#ED7D31", "#8064A2", "#70AD47", "#C0504D"]


def osm(name):
    fn = os.path.join(CACHE, name + ".json")
    if not os.path.exists(fn):
        return []
    return json.load(open(fn, encoding="utf-8"))["elements"]


def xy(lon, lat):
    return TR.transform(np.asarray(lon, float), np.asarray(lat, float))


def way_xy(w):
    g = w.get("geometry") or []
    if len(g) < 2:
        return None
    x, y = xy([p["lon"] for p in g], [p["lat"] for p in g])
    return np.column_stack([x, y])


def land_polygons(ways, bb):
    """Polygonize the coastline with the bounding box; OSM coastlines have the
    land on their left, which decides whether a face is land or water."""
    x0, y0 = xy(bb[1], bb[0])
    x1, y1 = xy(bb[3], bb[2])
    frame = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    lines = [LineString(a) for a in (way_xy(w) for w in ways) if a is not None]
    merged = linemerge(lines)
    segs = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
    clipped = unary_union([s.intersection(frame) for s in segs] + [frame.exterior])
    faces = list(polygonize(clipped))
    votes = np.zeros(len(faces))
    eps = 3.0
    for s in segs:
        c = np.asarray(s.coords)
        for i in range(0, len(c) - 1, 3):
            (ax_, ay), (bx, by) = c[i], c[i + 1]
            dx, dy = bx - ax_, by - ay
            n = np.hypot(dx, dy)
            if n < 1e-6:
                continue
            mx, my = (ax_ + bx) / 2, (ay + by) / 2
            L = Point(mx - dy / n * eps, my + dx / n * eps)
            Rr = Point(mx + dy / n * eps, my - dx / n * eps)
            if not frame.contains(L):
                continue
            for k, f in enumerate(faces):
                if f.contains(L):
                    votes[k] += 1
                if f.contains(Rr):
                    votes[k] -= 1
    land = [f for f, v in zip(faces, votes) if v > 0]
    return land, frame


def draw_polys(ax, polys, fc, z=0, ec="none", lw=0):
    patches = []
    for p in polys:
        for g in (p.geoms if hasattr(p, "geoms") else [p]):
            patches.append(MPoly(np.asarray(g.exterior.coords), closed=True))
    ax.add_collection(PatchCollection(patches, facecolor=fc, edgecolor=ec, lw=lw, zorder=z))


def draw_roads(ax, ways, styles, z=1):
    for cls, (col, lw) in styles.items():
        segs = [a for a in (way_xy(w) for w in ways if w.get("tags", {}).get("highway") == cls)
                if a is not None]
        if segs:
            ax.add_collection(LineCollection(segs, colors=col, linewidths=lw, zorder=z,
                                             capstyle="round"))


def frame_axes(ax, bb):
    x0, y0 = xy(bb[1], bb[0])
    x1, y1 = xy(bb[3], bb[2])
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.6)
        s.set_color("#555555")


def north(ax, x=0.92, y=0.90):
    ax.annotate("", xy=(x, y + 0.06), xytext=(x, y - 0.005), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, mutation_scale=7))
    ax.text(x, y + 0.07, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=6.0,
            fontweight="bold")


def scalebar(ax, loc="lower right"):
    ax.add_artist(ScaleBar(1, "m", length_fraction=0.28, location=loc, frameon=True,
                           box_alpha=0.75, border_pad=0.4, sep=1.5, width_fraction=0.012,
                           font_properties={"family": "Times New Roman", "size": 6.2}))


def main():
    df, meta = load(raw_meta=True)
    ok = meta.Latitude.notna().to_numpy()
    lat, lon = meta.Latitude.to_numpy(float), meta.Longitude.to_numpy(float)
    X, Y = xy(np.where(ok, lon, -122.4), np.where(ok, lat, 37.77))
    dmg = np.array([CATS[k] for k in df.y])
    vru = df.VRU.to_numpy() == 1
    pdf_ = prep(df, meta)
    fold, cl = spatial_folds(pdf_, 0)
    south = ok & (lat < 35)
    nb = int((ok & ~south).sum())

    PT = []
    fig = plt.figure(figsize=(W2, 80 * MM))
    axa = fig.add_axes([0.005, 0.06, 0.31, 0.84])
    axb = fig.add_axes([0.335, 0.06, 0.325, 0.84])
    axc = fig.add_axes([0.672, 0.06, 0.325, 0.84])

    # ---------------- (a) Bay Area
    land, frm = land_polygons(osm("map_bay_coast"), BAY)
    draw_polys(axa, [frm], WATER, z=0)
    draw_polys(axa, land, LAND, z=0.5, ec="#B9B4AA", lw=0.25)
    draw_roads(axa, osm("map_bay_roads"), {"trunk": ("#CFC6BA", 0.35), "motorway": ("#B8AB9B", 0.55)})
    m = ok & ~south
    axa.scatter(X[m], Y[m], s=2.2, c=ACC, lw=0, alpha=0.75, zorder=3)
    sx0, sy0 = xy(SF[1], SF[0])
    sx1, sy1 = xy(SF[3], SF[2])
    axa.add_patch(Rectangle((sx0, sy0), sx1 - sx0, sy1 - sy0, fill=False, ec=INK, lw=0.7, zorder=4))
    for name, lo, la_, ha in (("San Francisco", -122.36, 37.845, "left"), ("Oakland", -122.20, 37.80, "left"),
                              ("Palo Alto", -122.17, 37.50, "right"), ("Mountain View", -122.08, 37.50, "left"),
                              ("San Jose", -121.89, 37.31, "left"), 
                              ("San Francisco Bay", -122.27, 37.62, "left")):
        tx, ty = xy(lo, la_)
        it = name in ("Pacific Ocean", "San Francisco Bay")
        axa.text(tx, ty, name, fontsize=5.6, ha=ha, va="center", zorder=5,
                 color="#5A6F8E" if it else INK, style="italic" if it else "normal")
    tx, ty = xy(-122.585, 37.80)
    axa.text(tx, ty, "Pacific Ocean", fontsize=5.4, rotation=90, ha="center", va="center", zorder=5,
             color="#5A6F8E", style="italic")
    frame_axes(axa, BAY)
    north(axa, 0.90, 0.88)
    scalebar(axa, "lower right")
    axa.text(0.03, 0.97, "San Francisco Bay Area", transform=axa.transAxes, fontsize=5.8,
             va="top", ha="left", zorder=6,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.8))
    # inset: southern California
    ins = axa.inset_axes([0.03, 0.03, 0.36, 0.25])
    ins.set_zorder(8)
    sx, sy = X[south], Y[south]
    lac = osm("map_la_coast")
    ins.set_facecolor("white")
    for nm, lo, la_ in (("Los Angeles", -118.20, 33.93), ("Irvine", -117.76, 33.66), ("San Diego", -117.12, 32.76)):
        tx, ty = xy(lo, la_)
        right = nm == "San Diego"
        ins.text(tx + (-5000 if right else 14000), ty, nm, fontsize=4.6, ha="right" if right else "left",
                 va="center", color="#444444")
    for w in lac:
        a = way_xy(w)
        if a is not None:
            ins.plot(a[:, 0], a[:, 1], color="#8796B0", lw=0.4)
    ins.scatter(sx, sy, s=3.0, c=ACC, lw=0, zorder=3)
    pad = 12000
    ins.set_xlim(sx.min() - pad, sx.max() + 6 * pad)
    ins.set_ylim(sy.min() - pad, sy.max() + pad)
    ins.set_xticks([])
    ins.set_yticks([])
    for s_ in ins.spines.values():
        s_.set_visible(True)
        s_.set_linewidth(0.5)
        s_.set_color("#555555")
    ins.text(0.95, 0.38, "Southern\nCalifornia\n%d crashes" % int(south.sum()), transform=ins.transAxes,
             fontsize=4.9, va="center", ha="right", linespacing=1.05, fontweight="bold")
    PT.append((axa, "a", "San Francisco Bay Area"))

    # ---------------- (b) San Francisco: damage
    for ax in (axb, axc):
        sland, sfrm = land_polygons(osm("map_bay_coast"), SF)
        draw_polys(ax, [sfrm], WATER, z=0)
        draw_polys(ax, sland, LAND, z=0.5)
        parks = []
        for w in osm("map_sf_parks"):
            a = way_xy(w)
            if a is not None and len(a) >= 4:
                parks.append(MPoly(a, closed=True))
        ax.add_collection(PatchCollection(parks, facecolor=PARK, edgecolor="none", zorder=0.8))
        draw_roads(ax, osm("map_sf_roads"), {
            "residential": ("#E2DDD5", 0.22), "living_street": ("#E2DDD5", 0.22), "unclassified": ("#E2DDD5", 0.22),
            "tertiary": ("#D3CCC1", 0.35), "secondary": ("#C6BDB0", 0.5), "primary": ("#B5A999", 0.65),
            "trunk": ("#A39582", 0.8), "motorway": ("#958670", 0.95)}, z=1)
        frame_axes(ax, SF)
        north(ax, 0.93, 0.86)
        scalebar(ax, "lower right")
    order = np.argsort([CATS.index(c) if c != "NoneVar" else -1 for c in dmg])
    for c in ["NoneVar", "MINOR", "MOD", "MAJOR"]:
        mm = ok & (dmg == c)
        axb.scatter(X[mm], Y[mm], s=7.0 if c != "NoneVar" else 5.5, c=DCOL[c], lw=0.25, ec="white",
                    zorder=3 + CATS.index(c) * 0.1, label="%s (%d)" % (DLAB[c], int((dmg == c).sum())))
    axb.scatter(X[ok & vru], Y[ok & vru], s=22, facecolor="none", ec=INK, lw=0.6, zorder=4,
                label="VRU involved (%d)" % int(vru.sum()))
    axb.legend(loc="upper left", bbox_to_anchor=(0.0, -0.01), ncol=2, fontsize=5.2, title=None,
               handletextpad=0.1, borderpad=0.2, labelspacing=0.25, columnspacing=0.5, frameon=False,
               markerscale=1.3)
    PT.append((axb, "b", "San Francisco: damage to the AV"))

    # ---------------- (c) spatial clusters of the cross-validation
    for k in range(25):
        mm = ok & (cl == k)
        pts = np.column_stack([X[mm], Y[mm]])
        c = FOLDC[fold[mm][0]] if mm.any() else GREY
        if len(pts) >= 3:
            try:
                h = ConvexHull(pts)
                axc.add_patch(MPoly(pts[h.vertices], closed=True, fc=c, alpha=0.16, ec=c, lw=0.6,
                                    zorder=2))
            except Exception:
                pass
        axc.scatter(pts[:, 0], pts[:, 1], s=5.5, c=c, lw=0.25, ec="white", zorder=3)
    h = [Line2D([], [], marker="o", ls="", mfc=c, mec="white", ms=4, label="Fold %d" % (i + 1))
         for i, c in enumerate(FOLDC)]
    insf = sorted(set(int(v) for v in fold[ok & (lat > SF[0]) & (lat < SF[2]) & (lon > SF[1]) & (lon < SF[3])]))
    h = [h[i] for i in insf]
    print("folds in SF view", insf)
    axc.text(0.02, -0.12, "Fold 5 contains crashes outside this view.", transform=axc.transAxes, fontsize=5.2,
             ha="left", va="top")
    axc.legend(handles=h, loc="upper left", bbox_to_anchor=(0.0, -0.01), ncol=4, fontsize=5.2, title=None,
               handletextpad=0.1, borderpad=0.2, labelspacing=0.25, columnspacing=0.5, frameon=False)
    PT.append((axc, "c", "Spatially blocked cross-validation"))
    for ax in (axa, axb, axc):
        ax.set_anchor("N")
    fig.canvas.draw()
    for ax, L, T in PT:
        x0, ytop = ax.get_position().x0, ax.get_position().y1
        fig.text(x0, ytop + 0.015, L, fontsize=8.5, fontweight="bold", ha="left", va="bottom")
        fig.text(x0 + 0.018, ytop + 0.015, T, fontsize=7.5, fontweight="bold", ha="left", va="bottom")
    fig.text(0.995, 0.015, "Base map: © OpenStreetMap contributors", ha="right", va="bottom",
             fontsize=5.0, color="#666666")
    save(fig, "Fig3_map")
    print("crashes Bay", nb, "south", int(south.sum()), "missing coords", int((~ok).sum()))


if __name__ == "__main__":
    main()
