# -*- coding: utf-8 -*-
"""Figs. 5-8: damage equation, crash-context equations, robustness of the
natural indirect associations and decomposition by damage category.

Every estimate is drawn as a filled marker with its 95% interval; color encodes
the category of the variable (crash context, collision characteristics,
temporal and operational, road infrastructure, POI). Figures are written as
PNG (600 dpi), PDF and SVG.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtr
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from plot_style import INK, MM, W2, mfmt, save, tickfmt
from common import BE_MED, CATS, MED_EQS, OUT

OUTL = {"NoneVar": "None", "MINOR": "Minor", "MOD": "Moderate", "MAJOR": "Major"}
# muted category palette
COL = {"context": "#4F6D8F",      # crash context (mediators)
       "collision": "#9C7456",    # collision characteristics
       "temporal": "#6B8E6B",     # temporal and operational characteristics
       "infra": "#7D6A9A",        # road infrastructure
       "poi": "#B58A3C"}          # POI characteristics
CATNAME = {"context": "Crash context", "collision": "Collision characteristics",
           "temporal": "Temporal and operational characteristics", "infra": "Road infrastructure",
           "poi": "POI characteristics"}
ZERO = "#8A8A8A"
CAT_OF = {"regular_crossing": "context", "VRU": "context", "Slowing_Stopping": "context",
          "Headon": "collision", "Broadside": "collision", "RearEnd": "collision", "Hitobject": "collision",
          "Stopped": "collision", "Morning": "temporal", "Afternoon": "temporal", "Evening": "temporal",
          "Driving_mode": "temporal", "Weather": "temporal", "Quarter4": "temporal",
          "Traffic_signals": "infra", "Mutiple_lane_numbers": "infra",
          "Bus_stops_count": "poi", "Education_services_facilities_count": "poi",
          "Food_shopping_nearest_distance": "poi", "Living_facilities_count": "poi",
          "Living_facilities_nearest_distance": "poi", "Office_areas_nearest_distance": "poi"}
VLAB = {"regular_crossing": "Zebra-crossing context", "VRU": "VRU involvement",
        "Slowing_Stopping": "Slowing or stopping", "Headon": "Head-on", "Broadside": "Broadside",
        "RearEnd": "Rear-end", "Hitobject": "Hit object", "Stopped": "Stopped vehicle struck",
        "Morning": "Morning (06:00–11:59)", "Afternoon": "Afternoon (12:00–17:59)",
        "Evening": "Evening (18:00–23:59)", "Driving_mode": "Autonomous mode", "Weather": "Clear weather",
        "Quarter4": "Fourth quarter", "Traffic_signals": "Traffic signal",
        "Mutiple_lane_numbers": "Four or more lanes",
        "Living_facilities_count": "Living facility within 500 m",
        "Living_facilities_nearest_distance": "Living-facility distance (per 100 m)",
        "Bus_stops_count": "Bus stops within 500 m (per 10)",
        "Education_services_facilities_count": "Educational facilities within 500 m",
        "Food_shopping_nearest_distance": "Food/shopping distance (log m)",
        "Office_areas_nearest_distance": "Office-area distance (per 100 m)"}
INFRA = ["Traffic_signals", "Mutiple_lane_numbers"]
POI = [x for x in BE_MED if x not in INFRA]

res = pd.read_csv(os.path.join(OUT, "gsem_results.csv")).set_index("key")
dec = pd.read_csv(os.path.join(OUT, "effect_decomposition.csv")).set_index("key")


def layout(groups, gap=0.55):
    y, ys, hdr = 0.0, [], []
    for t, cat, ks in groups:
        hdr.append((t, cat, y))
        y += 0.9
        for _ in ks:
            ys.append(y)
            y += 1
        y += gap
    return ys, hdr, y


def forest(ax, items, ys, cats, ms=3.2):
    ax.axvline(0, color=ZERO, lw=0.45, ls=(0, (3, 2)), zorder=1)
    for (e, lo, hi), y, c in zip(items, ys, cats):
        col = COL[c]
        ax.plot([lo, hi], [y, y], color=col, lw=0.9, alpha=0.55, solid_capstyle="round", zorder=2)
        ax.plot(e, y, marker="o", ms=ms, mfc=col, mec=col, mew=0.5, zorder=3, lw=0)


def style_panel(ax):
    ax.tick_params(axis="y", length=0)
    for s in ("left", "top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#555555")


def headers(fig, ax, hdr):
    tr = mtr.blended_transform_factory(fig.transFigure, ax.transData)
    for t, cat, y0 in hdr:
        tx = ax.text(0.008, y0 + 0.2, t, transform=tr, fontsize=6.9, fontweight="bold", color=INK,
                     ha="left", va="center", zorder=10)
        # the header must end before the first panel (no overlap with the zero line)
        fig.canvas.draw()
        bb = tx.get_window_extent().transformed(fig.transFigure.inverted())
        left = ax.get_position().x0
        assert bb.x1 < left - 0.005, (t, bb.x1, left)


# ======================================================= Fig. 5 damage equation
def fig5():
    groups = [("Crash context (mediators)", "context", ["regular_crossing", "VRU", "Slowing_Stopping"]),
              ("Collision type (ref.: sideswipe, other)", "collision",
               ["Headon", "Broadside", "RearEnd", "Hitobject", "Stopped"]),
              ("Time of day (ref.: 00:00–05:59), mode", "temporal",
               ["Morning", "Afternoon", "Evening", "Driving_mode"]),
              ("Road infrastructure (direct, H3)", "infra", INFRA),
              ("POI characteristics (direct, H3)", "poi", POI)]
    keys = [k for _, _, ks in groups for k in ks]
    cats = [CAT_OF[k] for k in keys]
    ys, hdr, ymax = layout(groups)
    fig, axes = plt.subplots(1, 4, figsize=(W2, 150 * MM), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.35, right=0.985, top=0.95, bottom=0.085, wspace=0.12)
    for ax, c in zip(axes, CATS):
        items = [tuple(res.loc["ame|%s|%s" % (c, x), ["est", "lo", "hi"]]) for x in keys]
        forest(ax, items, ys, cats)
        ax.set_title(OUTL[c], fontsize=7.3, loc="center", fontweight="bold")
        style_panel(ax)
    axes[0].set_xlim(-0.35, 0.45)
    axes[0].xaxis.set_major_locator(matplotlib.ticker.FixedLocator([-0.2, 0, 0.2, 0.4]))
    axes[0].xaxis.set_major_formatter(tickfmt(1))
    axes[0].set_ylim(ymax - 0.3, -0.3)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([VLAB[k] for k in keys], fontsize=6.6)
    headers(fig, axes[0], hdr)
    fig.text(0.667, 0.015, "Average marginal effect on the probability of the damage category (95% BCa interval)",
             ha="center", fontsize=6.6)
    save(fig, "Fig5_damage_equation", svg=True)


# ==================================================== Fig. 6 crash-context eqs
def fig6():
    eqs = [("regular_crossing", "Zebra-crossing context (H1)"), ("VRU", "VRU involvement (H1)"),
           ("Slowing_Stopping", "Slowing or stopping")]
    keys, ylab, cats, items = [], [], [], []
    groups = []
    for m, t in eqs:
        xs = sorted(MED_EQS[m], key=lambda x: ["infra", "poi", "context", "temporal", "collision"].index(CAT_OF[x]))
        groups.append((t, "context", xs))
        for x in xs:
            r = res.loc["mame|%s|%s" % (m, x)]
            items.append((r.est, r.lo, r.hi))
            ylab.append(VLAB[x])
            cats.append(CAT_OF[x])
    ys, hdr, ymax = layout(groups)
    fig = plt.figure(figsize=(W2, 112 * MM))
    ax = fig.add_axes([0.33, 0.13, 0.40, 0.84])
    forest(ax, items, ys, cats, ms=3.4)
    style_panel(ax)
    ax.set_xlim(-0.15, 0.35)
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([-0.1, 0, 0.1, 0.2, 0.3]))
    ax.xaxis.set_major_formatter(tickfmt(1))
    ax.set_ylim(ymax - 0.3, -0.3)
    ax.set_yticks(ys)
    ax.set_yticklabels(ylab, fontsize=6.6)
    ax.set_xlabel("Average marginal effect on the probability of the crash context (95% BCa interval)",
                  fontsize=7, fontweight="normal")
    tr = mtr.blended_transform_factory(fig.transFigure, ax.transData)
    for t, _, y0 in hdr:
        tx = ax.text(0.008, y0 + 0.2, t, transform=tr, fontsize=6.9, fontweight="bold", color=INK, va="center")
        fig.canvas.draw()
        bb = tx.get_window_extent().transformed(fig.transFigure.inverted())
        assert bb.x1 < ax.get_position().x0 - 0.005, (t, bb.x1)
    tr2 = mtr.blended_transform_factory(ax.transAxes, ax.transData)
    for (e, lo, hi), y in zip(items, ys):
        ax.text(1.03, y, "%s  [%s, %s]" % (mfmt(e), mfmt(lo), mfmt(hi)), transform=tr2, fontsize=6.4,
                va="center", color=INK)
    ax.text(1.03, -0.3, "AME  [95% BCa]", transform=tr2, fontsize=6.6, fontweight="bold", va="bottom")
    h = [Line2D([], [], color=COL[c], marker="o", ms=3.4, lw=0.9, label=CATNAME[c])
         for c in ("infra", "poi", "temporal", "context")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.53, 0.0), ncol=4, fontsize=6.2,
               handlelength=1.4, columnspacing=1.0)
    fig.subplots_adjust(bottom=0.2)
    ax.set_position([0.35, 0.17, 0.38, 0.80])
    save(fig, "Fig6_crash_context", svg=True)


# ================================================== Fig. 8 indirect associations
def fig8():
    ex = INFRA + POI
    cats = [CAT_OF[x] for x in ex]
    fig, axes = plt.subplots(1, 4, figsize=(W2, 92 * MM), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.35, right=0.985, top=0.83, bottom=0.17, wspace=0.12)
    ys = list(range(len(ex)))
    for ax, c in zip(axes, CATS):
        items = [tuple(dec.loc["NIE|%s|%s" % (x, c), ["est", "lo", "hi"]]) for x in ex]
        forest(ax, items, ys, cats, ms=3.4)
        ax.set_title(OUTL[c], fontsize=7.3, loc="center", fontweight="bold")
        style_panel(ax)
    axes[0].set_xlim(-0.062, 0.062)
    axes[0].xaxis.set_major_locator(matplotlib.ticker.FixedLocator([-0.04, 0, 0.04]))
    axes[0].xaxis.set_major_formatter(tickfmt(2))
    axes[0].set_ylim(len(ex) - 0.5, -0.5)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([VLAB[x] for x in ex], fontsize=6.5)
    fig.text(0.667, 0.03, "Natural indirect association on the probability of the damage category (95% BCa interval)",
             ha="center", fontsize=6.6)
    h = [Line2D([], [], color=COL[c], marker="o", ms=3.4, lw=0.9, label=CATNAME[c]) for c in ("infra", "poi")]
    fig.legend(handles=h, loc="upper right", bbox_to_anchor=(0.99, 1.0), ncol=2, fontsize=6.4, handlelength=1.4)
    save(fig, "Fig8_decomposition", svg=True)


# ============================================ Fig. 7 robustness of the indirect paths
XN = {"Living_facilities_count": "Living-facility presence",
      "Living_facilities_nearest_distance": "Living-facility distance",
      "Mutiple_lane_numbers": "Four or more lanes", "Traffic_signals": "Traffic signal",
      "Education_services_facilities_count": "Educational facilities",
      "Bus_stops_count": "Bus stops", "Food_shopping_nearest_distance": "Food/shopping distance",
      "Office_areas_nearest_distance": "Office-area distance"}
CN = {"NoneVar": "none", "MINOR": "minor", "MOD": "moderate", "MAJOR": "major"}


def rd(n, **k):
    return pd.read_csv(os.path.join(OUT, n), **k)


def indirect_data():
    """Indirect associations whose BCa interval excludes zero, with the spatial
    cluster bootstrap, the robustness checks and the ST-GAM estimates."""
    dec = rd("effect_decomposition.csv", index_col=0)
    fdr = rd("fdr_family.csv", index_col=0)
    sp = rd("nie_spatial_bootstrap_1km.csv", index_col=0)
    ch = rd("nie_robustness_checks.csv")
    e2 = rd("stgam_decomposition.csv")
    e2 = e2[e2.model == "spline"].set_index("key")
    rows = []
    for k, r in dec.iterrows():
        p = k.split("|")
        if len(p) != 3 or p[0] != "NIE" or p[1] == "VRU" or not ((r.lo > 0) or (r.hi < 0)):
            continue
        c = ch[(ch.key == k) & (ch.check != "main")]
        rows.append(dict(key=k, x=p[1], c=p[2], est=r.est, lo=r.lo, hi=r.hi,
                         q=fdr.loc[k, "q"] if k in fdr.index else np.nan,
                         slo=sp.loc[k, "lo"], shi=sp.loc[k, "hi"],
                         chk=c.est.to_numpy(), same=int((np.sign(c.est) == np.sign(r.est)).sum()),
                         nchk=len(c), st=e2.loc[k, "est"] if k in e2.index else np.nan,
                         stlo=e2.loc[k, "lo"] if k in e2.index else np.nan,
                         sthi=e2.loc[k, "hi"] if k in e2.index else np.nan))
    D = pd.DataFrame(rows)
    return D.sort_values(["x", "c"]).reset_index(drop=True)


def fig7():
    D = indirect_data()
    n = len(D)
    C_MAIN, C_SP, C_ST, C_CHK = "#4F6D8F", "#6B8E6B", "#B58A3C", "#7A7A7A"
    fig = plt.figure(figsize=(W2, (40 + 10 * n) * MM))
    ax = fig.add_axes([0.37, 0.24, 0.44, 0.70])
    ys = np.arange(n)[::-1].astype(float)
    rng = np.random.default_rng(7)
    ax.axvline(0, color=ZERO, lw=0.45, ls=(0, (3, 2)), zorder=1)
    for y, (_, r) in zip(ys, D.iterrows()):
        s = 100.0
        ax.plot([r.lo * s, r.hi * s], [y + 0.18] * 2, color=C_MAIN, lw=1.2, alpha=0.6, solid_capstyle="round", zorder=3)
        ax.plot([r.slo * s, r.shi * s], [y - 0.01] * 2, color=C_SP, lw=1.0, alpha=0.6, solid_capstyle="round", zorder=3)
        if np.isfinite(r.st):
            ax.plot([r.stlo * s, r.sthi * s], [y - 0.20] * 2, color=C_ST, lw=0.9, alpha=0.6, zorder=2)
            ax.plot([r.st * s], [y - 0.20], "o", ms=3.0, color=C_ST, zorder=4)
        ax.scatter(r.chk * s, y + 0.18 + rng.uniform(-0.06, 0.06, len(r.chk)), s=4, color=C_CHK, alpha=0.45,
                   lw=0, zorder=4)
        ax.plot([r.est * s], [y + 0.18], "o", ms=3.8, color=C_MAIN, zorder=5)
        ax.text(1.02, y, "%d/%d" % (r.same, r.nchk), transform=ax.get_yaxis_transform(), va="center",
                ha="left", fontsize=6.2)
        ax.text(1.17, y, "%.3f" % r.q, transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=6.2)
    ax.text(1.02, n - 0.25, "Same\nsign", transform=ax.get_yaxis_transform(), va="center", ha="left",
            fontsize=6.2, fontweight="bold")
    ax.text(1.17, n - 0.25, "q", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=6.2,
            fontweight="bold", style="italic")
    ax.set_yticks(ys)
    ax.set_yticklabels(["%s → %s damage" % (XN[r.x], CN[r.c]) for _, r in D.iterrows()], fontsize=6.4)
    style_panel(ax)
    ax.set_ylim(-0.7, n + 0.2)
    ax.set_xlabel("Natural indirect association (percentage points)", fontweight="normal")
    h = [Line2D([], [], color=C_MAIN, lw=1.2, marker="o", ms=3.8, label="Main estimate, 95% BCa interval"),
         Line2D([], [], color=C_SP, lw=1.0, label="Spatial cluster bootstrap (1 km cells)"),
         Line2D([], [], color=C_CHK, alpha=0.6, lw=0, marker="o", ms=2.5, label="Robustness checks (points)"),
         Line2D([], [], color=C_ST, lw=0.9, marker="o", ms=3.0, label="Spatiotemporal additive model")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.3, -0.16), ncol=2, fontsize=6.0,
              handletextpad=0.4, columnspacing=1.2)
    save(fig, "Fig7_nie_robustness", svg=True)


if __name__ == "__main__":
    fig5()
    fig6()
    fig7()
    fig8()
