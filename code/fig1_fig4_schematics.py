# -*- coding: utf-8 -*-
"""Schematic figures.

Fig. 1  data construction and validation;
Fig. 4  conceptual model and hypotheses H1-H4 of the generalized SEM.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from plot_style import (GREEN, GREENF, GREY, INK, LAV, MAUVE, MAUVEF, MM, ORANGE, PEACH, PINK,
                    PINKF, PURPLE, ROSE, ROSEF, W2, CREAM, sarrow, selbow, save)

GOLD, GOLDF = "#BF9000", "#FFF2CC"


def rbox(ax, x, y, w, h, text="", fc="white", ec=INK, lw=0.8, fs=7, bold=False, ha="center",
         ls="-", z=3, pad=0.6, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=%s" % pad,
                                facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z))
    if text:
        tx = x + w / 2 if ha == "center" else x + 1.0
        ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=tc, zorder=z + 1,
                fontweight="bold" if bold else "normal", linespacing=1.2)


def frame(ax, x, y, w, h, ec, fc):
    rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=0.7, ls=(0, (4, 2)), z=1, pad=0.8)


def stage(ax, y0, y1, title, ec, fc):
    """Step label: colored band with a bracket."""
    ym = (y0 + y1) / 2
    ax.add_patch(plt.Rectangle((0.0, ym - 4.2), 11.6, 8.4, facecolor=fc, edgecolor="none", zorder=2))
    ax.text(5.8, ym, title, ha="center", va="center", fontsize=7.2, fontweight="bold",
            linespacing=1.15, zorder=3, color=INK)
    ax.plot([12.6, 12.0, 12.0, 12.6], [y1 - 0.4, y1 - 0.4, y0 + 0.4, y0 + 0.4], color=ec, lw=0.9,
            solid_capstyle="butt", zorder=2)
    ax.plot([11.6, 12.0], [ym, ym], color=ec, lw=0.9, zorder=2)


def fig1():
    fig = plt.figure(figsize=(W2, 206 * MM))
    ax = fig.add_axes([0.005, 0.005, 0.99, 0.99])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 132)
    ax.axis("off")
    X0 = 14
    # ------------------------------------------------------------- 1 extraction
    stage(ax, 99.5, 131, "Step 1:\nReport\nextraction", MAUVE, MAUVEF)
    frame(ax, 13.2, 99.8, 86.6, 30.8, MAUVE, "#F8F3F5")
    kw = dict(fc=MAUVEF, ec=MAUVE, lw=0.9, fs=6.6)
    rbox(ax, X0, 116, 24, 12, "CA DMV autonomous-vehicle\ncollision reports\n(OL 316), 2018–2024", **kw)
    rbox(ax, 43, 121, 23, 7, "Handwritten scans\n(61 reports)", **kw)
    rbox(ax, 43, 111, 23, 7, "Digital PDF reports\n(573 reports)", **kw)
    rbox(ax, 71, 121, 25.5, 7, "Manual transcription", **kw)
    rbox(ax, 71, 111, 25.5, 7, "Automated extraction\n(region detection and OCR)", **kw)
    rbox(ax, X0, 101.5, 24, 10, "Structured crash records:\ncollision type, movement,\n"
         "damage, time, conditions", fc="white", ec=MAUVE, lw=1.2, fs=6.6)
    sarrow(ax, (38, 124.5), (43, 124.5))
    sarrow(ax, (38, 118.5), (43, 114.5))
    sarrow(ax, (66, 124.5), (71, 124.5))
    sarrow(ax, (66, 114.5), (71, 114.5))
    ax.plot([96.5, 98.2, 98.2], [124.5, 124.5, 106.5], color=INK, lw=0.6)
    ax.plot([96.5, 98.2], [114.5, 114.5], color=INK, lw=0.6)
    sarrow(ax, (98.2, 106.5), (38, 106.5))
    ax.text(68.5, 103.2, "Random check of 10% of reports (58): all compared fields agree with the source",
            ha="center", va="center", fontsize=6.2, style="italic", color="#555555")
    # ---------------------------------------------------------- 2 augmentation
    stage(ax, 66, 97.5, "Step 2:\nPOI\naugmentation", PINK, PINKF)
    frame(ax, 13.2, 66.3, 86.6, 31.0, PINK, "#FCF1F7")
    kw = dict(fc=PINKF, ec=PINK, lw=0.9, fs=6.6)
    rbox(ax, X0, 88, 17, 6.5, "Crash address", **kw)
    rbox(ax, 37, 88, 17, 6.5, "Google Geocoder API", fc="#F4B183", ec="#C55A11", lw=0.9, fs=6.6)
    rbox(ax, 60, 88, 17, 6.5, "Latitude, longitude", **kw)
    rbox(ax, 82, 88, 16, 6.5, "Overpass Turbo API\n(OpenStreetMap)", fc="#F4B183", ec="#C55A11",
         lw=0.9, fs=6.3)
    for a, b in ((31, 37), (54, 60), (77, 82)):
        sarrow(ax, (a, 91.25), (b, 91.25))
    selbow(ax, [(26, 101.5), (26, 97.5), (22.5, 97.5), (22.5, 94.5)])
    grp = [("Crossing context", "traffic signal · zebra crossing\nintersection"),
           ("Road attributes", "number of lanes · bike path\npassing facilities · road type"),
           ("Facilities within 500 m", "counts and nearest distances:\nliving, educational, medical,\n"
                                         "recreational, food and shopping,\noffice areas, bus stops")]
    gx = [X0, 42.75, 71.5]
    for (t, it), x in zip(grp, gx):
        rbox(ax, x, 68, 26, 15, fc=PINKF, ec=PINK, lw=0.9)
        ax.text(x + 13, 80.9, t, fontsize=6.9, fontweight="bold", va="center", ha="center", zorder=5)
        ax.text(x + 13, 77.8, it, fontsize=6.3, va="top", ha="center", linespacing=1.25, zorder=5)
    ax.plot([27, 84.5], [85.5, 85.5], color=INK, lw=0.6)
    ax.plot([90, 90, 84.5], [88, 85.5, 85.5], color=INK, lw=0.6)
    for x in (27, 55.75, 84.5):
        sarrow(ax, (x, 85.5), (x, 83))
    # ------------------------------------------------------------ 3 validation
    stage(ax, 33.5, 64, "Step 3:\nAudit and\nvalidation", GOLD, GOLDF)
    frame(ax, 13.2, 33.8, 86.6, 30.0, GOLD, "#FFFBEF")
    ax.text(X0, 61, "Independent and official reference data", fontsize=6.9, fontweight="bold",
            va="center", zorder=5)
    ref = ["Reverse geocoding\n(Nominatim): city and\nstreet agreement",
           "SFMTA stop inventory:\nbus-stop coverage",
           "SFMTA signals and\ncontinental crosswalks\nwith installation years",
           "Business registrations\nand OSM snapshots\n2018–2024: drift"]
    for i, t in enumerate(ref):
        rbox(ax, X0 + i * 21.2, 47.5, 19.8, 10.5, t, fc=CREAM, ec=GOLD, lw=0.9, fs=6.3)
    rbox(ax, X0, 35.5, 41, 9.5, "Analysis-file audit: duplicate reports removed\n(584 → 582); absent facilities coded at 500 m;\n"
         "mislabelled distance column and one\nVRU record corrected",
         fc=CREAM, ec=GOLD, lw=0.9, fs=6.3, ha="left")
    rbox(ax, 59, 35.5, 39, 9.5, "Validation results carried into the analysis:\nmeasured reliability "
         "(SIMEX), official time-aligned\nindicators, spatial checks (Section 5.5)",
         fc=CREAM, ec=GOLD, lw=0.9, fs=6.3, ha="left")
    sarrow(ax, (55, 40.25), (59, 40.25))
    sarrow(ax, (55.75, 68), (55.75, 63.4))
    # --------------------------------------------------------------- 4 variables
    stage(ax, 1, 31.5, "Step 4:\nVariable\nconversion", GREEN, GREENF)
    frame(ax, 13.2, 1.3, 86.6, 29.9, GREEN, "#F4F9F0")
    cols = [("Built environment\n(exposures)", "traffic signal, four or\nmore lanes, facility\n"
             "presence, counts and\ndistances", PEACH, ORANGE),
            ("Crash context\n(mediators)", "zebra-crossing context\nVRU involvement\nslowing or stopping",
             ROSEF, ROSE),
            ("Vehicle damage\n(outcome)", "none · minor\nmoderate · major", LAV, PURPLE),
            ("Controls", "collision type, time of\nday, driving mode,\nweather", GREENF, GREEN)]
    xs = [X0, 35.5, 57, 78.5]
    for (t, it, fc, ec), x in zip(cols, xs):
        rbox(ax, x, 5, 18, 19, fc=fc, ec=ec, lw=1.1)
        ax.text(x + 9, 20.4, t, fontsize=6.9, fontweight="bold", ha="center", va="center",
                linespacing=1.15, zorder=5)
        ax.text(x + 9, 16.6, it, fontsize=6.3, ha="center", va="top", linespacing=1.25, zorder=5)
    sarrow(ax, (32, 14.5), (35.5, 14.5))
    sarrow(ax, (53.5, 14.5), (57, 14.5))
    sarrow(ax, (78.5, 14.5), (75, 14.5), color=GREY)
    sarrow(ax, (78.5, 35.5), (78.5, 31.4))
    save(fig, "Fig1_data_construction", svg=True)


def fig4():
    """Conceptual model with hypotheses."""
    fig = plt.figure(figsize=(W2, 96 * MM))
    ax = fig.add_axes([0.005, 0.01, 0.99, 0.98])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 57)
    ax.axis("off")
    rbox(ax, 1, 20, 24, 26, fc=PEACH, ec=ORANGE, lw=1.2)
    ax.text(13, 42.6, "Built environment", fontsize=7.5, fontweight="bold", ha="center", zorder=5)
    for k_, t_ in enumerate(["traffic signal", "four or more lanes", "living-facility presence", "living-facility distance",
                             "educational-facility count", "bus-stop count", "food and office distances"]):
        ax.text(13, 38.8 - 2.55 * k_, t_, fontsize=6.5, ha="center", va="center", zorder=5)
    MX, MW = 40, 23
    med = [(40, "Zebra-crossing context"), (26, "VRU involvement"), (12, "Slowing or stopping")]
    for y, t in med:
        rbox(ax, MX, y, MW, 7, t, fc=ROSEF, ec=ROSE, lw=1.2, fs=7)
    ax.text(MX + MW / 2, 49.2, "Crash context (logit equations)", fontsize=7, ha="center",
            color=ROSE, fontweight="bold")
    rbox(ax, 77, 21, 22, 15, fc=LAV, ec=PURPLE, lw=1.2)
    ax.text(88, 31.8, "Vehicle damage", fontsize=7.5, fontweight="bold", ha="center", zorder=5)
    ax.text(88, 26, "none · minor\nmoderate · major\n(multinomial logit)", fontsize=6.5,
            ha="center", va="center", linespacing=1.25, zorder=5)
    rbox(ax, 1, 2, 24, 12, fc=GREENF, ec=GREEN, lw=1.0)
    ax.text(13, 10.6, "Controls", fontsize=7.0, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(13, 6.4, "collision type, time of day,\ndriving mode, weather", fontsize=6.5, ha="center",
            va="center", linespacing=1.3, zorder=5)
    A = "#7F7F7F"
    sarrow(ax, (25, 41), (MX, 43.5), color=A, lw=1.0)
    sarrow(ax, (25, 31), (MX, 30), color=A, lw=1.0)
    sarrow(ax, (MX + MW / 2, 26), (MX + MW / 2, 19), color=A, lw=1.0)
    sarrow(ax, (MX + MW, 43.5), (77, 33), color=A, lw=1.0)
    sarrow(ax, (MX + MW, 29.5), (77, 28.5), color=A, lw=1.0)
    sarrow(ax, (MX + MW, 15.5), (77, 24), color=A, lw=1.0)
    selbow(ax, [(13, 46), (13, 55), (88, 55), (88, 36)], color=ORANGE, lw=0.9, ls=(0, (3, 2)))
    selbow(ax, [(25, 8), (88, 8), (88, 21)], color=GREEN, lw=0.7)
    selbow(ax, [(31, 8), (31, 27), (MX, 27)], color=GREEN, lw=0.7)
    lab = dict(fontsize=7.2, fontweight="bold", ha="center", va="center",
               bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    ax.text(32.5, 42.4, "H1", color=ROSE, **lab)
    ax.text(32.5, 30.5, "H1", color=ROSE, **lab)
    ax.text(70, 38.6, "H2", color=PURPLE, **lab)
    ax.text(70, 28.9, "H2", color=PURPLE, **lab)
    ax.text(70, 19.9, "H2", color=PURPLE, **lab)
    ax.text(50, 55, "H3  direct association", color=ORANGE, **lab)
    ax.text(60, 8, "controls enter the equations in which they are retained (Section 4)", fontsize=6.3, color="#4F7F33",
            ha="center", va="center", style="italic",
            bbox=dict(boxstyle="square,pad=0.18", fc="white", ec="none"))
    ax.text(63.2, 2.6, "H4  indirect association through the crash context (natural indirect association, "
            "Eq. 7, probability scale)", fontsize=6.1, color=ROSE, fontweight="bold", ha="center", va="center")
    save(fig, "Fig4_framework", svg=True)


if __name__ == "__main__":
    fig1()
    fig4()
    print("ok")
