# -*- coding: utf-8 -*-
"""Validation of the map-based variables against official San Francisco records
(Fig. 2).

(a) bus stops within 500 m: OpenStreetMap vs the SFMTA stop inventory;
(b) business locations within 500 m: on the crash date vs on the extraction date;
(c) OpenStreetMap layers around the crash sites in snapshots 2018-2024;
(d) agreement of the indicators and of the geocoding with independent data."""
import os

import numpy as np
import pandas as pd
from scipy import stats

from plot_style import ACC, ACC2, GREY, W2 as W, MM, plabel, save, plt
from common import OUT
C_NS = GREY

C1, C2 = ACC2, ACC


def main():
    bs = pd.read_csv(os.path.join(OUT, "bus_stop_coverage.csv"))
    biz = pd.read_csv(os.path.join(OUT, "sf_official_records.csv"))
    snap = pd.read_csv(os.path.join(OUT, "osm_snapshots_sf.csv"))
    ag = pd.read_csv(os.path.join(OUT, "official_agreement.csv"))
    geo = pd.read_csv(os.path.join(OUT, "geocode_check.csv"))

    fig, axs = plt.subplots(2, 2, figsize=(W, 150 * MM))
    plt.subplots_adjust(left=0.10, right=0.96, top=0.94, bottom=0.08, wspace=0.62, hspace=0.45)

    # (a) bus stops
    ax = axs[0, 0]
    m = max(bs.osm.max(), bs.muni.max()) * 1.05
    ax.plot([0, m], [0, m], color="#9A9A9A", lw=0.8, ls="--", zorder=1)
    ax.scatter(bs.muni, bs.osm, s=6, facecolors="none", edgecolors=C1, linewidths=0.4, alpha=0.8, zorder=2)
    r = np.corrcoef(bs.osm, bs.muni)[0, 1]
    rho = stats.spearmanr(bs.osm, bs.muni)[0]
    ax.text(0.04, 0.96, "n = %d crash sites\nPearson r = %.3f\nSpearman ρ = %.3f\nratio of means = %.3f"
            % (len(bs), r, rho, bs.osm.mean() / bs.muni.mean()), transform=ax.transAxes,
            va="top", fontsize=6.6)
    ax.set_xlim(0, m)
    ax.set_ylim(0, m)
    ax.set_xlabel("Official SFMTA stops within 500 m")
    ax.set_ylabel("OSM stops within 500 m")
    plabel(ax, "a", "Map coverage: bus stops", x=-0.20)

    # (b) businesses on crash date vs extraction date
    ax = axs[0, 1]
    x, y = biz.biz_crash_total + 1, biz.biz_2024_total + 1
    lo, hi = min(x.min(), y.min()) * 0.8, max(x.max(), y.max()) * 1.25
    ax.plot([lo, hi], [lo, hi], color="#9A9A9A", lw=0.8, ls="--", zorder=1)
    ax.scatter(x, y, s=6, facecolors="none", edgecolors=C2, linewidths=0.4, alpha=0.8, zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    rl = np.corrcoef(np.log(x), np.log(y))[0, 1]
    ch = np.median(np.abs(biz.biz_2024_total - biz.biz_crash_total) / biz.biz_crash_total.clip(lower=1)) * 100
    ax.text(0.04, 0.96, "n = %d crash sites\nr (log scale) = %.3f\nmedian change = %.1f%%"
            % (len(biz), rl, ch), transform=ax.transAxes, va="top", fontsize=6.6)
    ax.set_xlabel("Businesses within 500 m, crash date")
    ax.set_ylabel("Businesses within 500 m, 2024")
    plabel(ax, "b", "Temporal drift: business locations", x=-0.20)

    # (c) OSM snapshots
    ax = axs[1, 0]
    g = snap.groupby(["layer", "date"])["count500"].mean().reset_index()
    g["year"] = pd.to_datetime(g.date).dt.year + (pd.to_datetime(g.date).dt.dayofyear - 1) / 365
    for lay, col, nm in (("bus_stop", C1, "OSM bus stops"), ("traffic_signals", C2, "OSM traffic signals")):
        s = g[g.layer == lay]
        ax.plot(s.year, s.count500, "-o", color=col, ms=3, lw=1.0, label=nm)
    ax.axhline(bs.muni.mean(), color=C1, lw=0.8, ls=":")
    ax.text(2018.1, bs.muni.mean() + 0.8, "official stop inventory", fontsize=6.8, color=C1)
    ax.set_ylim(0, 40)
    ax.set_xlim(2017.8, 2024.6)
    ax.set_xticks([2018, 2020, 2022, 2024])
    ax.set_xlabel("OpenStreetMap snapshot")
    ax.set_ylabel("Mean count within 500 m")
    ax.legend(frameon=False, fontsize=7, loc="lower center")
    plabel(ax, "c", "Completeness of the map layers over time", x=-0.20)

    # (d) agreement with independent data
    ax = axs[1, 1]
    a50 = ag[ag.radius == 50].set_index("comparison")
    sig = a50.loc["Traffic signal vs official signal"]
    zeb = a50.loc["Zebra crossing vs official continental crosswalk"]
    gs = geo[geo.has_street_tokens == 1]
    rows = [("Geocode: municipality", geo.city_match.mean(), None),
            ("Geocode: street", gs.street_match.mean(), None),
            ("Signal: agreement", sig.agreement, "κ = %.2f" % sig.kappa),
            ("Signal: sensitivity", sig.sensitivity, None),
            ("Crossing: agreement", zeb.agreement, "κ = %.2f" % zeb.kappa),
            ("Crossing: sensitivity", zeb.sensitivity, None)]
    yy = np.arange(len(rows))[::-1]
    for yv, (nm, v, note) in zip(yy, rows):
        col = GREY if nm.startswith("Geo") else (C1 if nm.startswith("Signal") else C2)
        ax.barh(yv, v, height=0.55, color=col)
        ax.text(v + 0.01, yv, "%.1f%%" % (100 * v) + ("   " + note if note else ""),
                va="center", fontsize=7)
    ax.set_yticks(yy)
    ax.set_yticklabels([r_[0] for r_ in rows], fontsize=6.6)
    ax.set_xlim(0, 1.55)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "25", "50", "75", "100"])
    ax.set_xlabel("Agreement with independent data (%)")
    plabel(ax, "d", "Geocoding and crossing indicators", x=-0.20)
    save(fig, "Fig2_data_validation")
    print("r=%.3f rho=%.3f rlog=%.3f change=%.1f city=%.3f street=%.3f" % (
        r, rho, rl, ch, geo.city_match.mean(), gs.street_match.mean()))


if __name__ == "__main__":
    main()
