# -*- coding: utf-8 -*-
"""Common style of the figures: Times New Roman, color palette, font and line
sizes, and helper functions for panel labels, tick labels and saving. Font
sizes and line widths are scaled by FSCALE and LSCALE.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

from common import FIG

FSCALE = 1.32          # all text
LSCALE = 1.6           # all lines and patch edges
MSCALE = 1.25          # markers
import matplotlib.text as _mt
import matplotlib.lines as _ml
import matplotlib.patches as _mp
import matplotlib.legend as _mlg

if not getattr(_mt.Text, "_scaled", False):
    _sf, _lw, _pw, _ms, _lg = (_mt.Text.set_fontsize, _ml.Line2D.set_linewidth,
                               _mp.Patch.set_linewidth, _ml.Line2D.set_markersize,
                               _mlg.Legend.__init__)
    _mt.Text.set_fontsize = lambda self, s: _sf(self, s * FSCALE if isinstance(s, (int, float)) else s)
    _ml.Line2D.set_linewidth = lambda self, w: _lw(self, w * LSCALE if isinstance(w, (int, float)) else w)
    _mp.Patch.set_linewidth = lambda self, w: _pw(self, w * LSCALE if isinstance(w, (int, float)) else w)
    _ml.Line2D.set_markersize = lambda self, m: _ms(self, m * MSCALE if isinstance(m, (int, float)) else m)

    def _legend_init(self, *a, **kw):
        fs = kw.get("fontsize", plt.rcParams["legend.fontsize"])
        if isinstance(fs, (int, float)):
            kw["fontsize"] = fs * FSCALE
        _lg(self, *a, **kw)
    _mlg.Legend.__init__ = _legend_init
    _mt.Text._scaled = True

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman", "mathtext.it": "Times New Roman:italic",
    "font.size": 7.5 * FSCALE, "axes.labelweight": "bold", "axes.titleweight": "bold", "axes.titlesize": 7.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 1.0, "ytick.major.width": 1.0,
    "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.direction": "out",
    "ytick.direction": "out", "axes.edgecolor": "#222222", "axes.labelcolor": "#222222",
    "xtick.color": "#222222", "ytick.color": "#222222", "text.color": "#222222",
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 600,
    "pdf.fonttype": 42, "svg.fonttype": "none", 
    "legend.frameon": False, "axes.titlelocation": "left", "axes.titlepad": 4,
})

MM = 1 / 25.4
W2 = 174 * MM            # double column
W1 = 90 * MM             # single column
INK = "#222222"
GREY = "#A0A0A0"         # non-significant / reference
LIGHT = "#E4DFEC"        # lavender
FAINT = "#F6F3F8"
ACC = "#C0604D"          # terracotta
ACC2 = "#6E6A86"         # slate purple
ACC2L = "#C9CDE6"
PERI = "#8E9CC8"         # periwinkle
ORANGE, PEACH = "#ED7D31", "#FCE4D6"     # exposures
PURPLE, LAV = "#8064A2", "#E4DFEC"       # outcome
ROSE, ROSEF = "#C0504D", "#F8CBCB"       # mediators
GREEN, GREENF = "#70AD47", "#E2EFDA"     # step 3
MAUVE, MAUVEF = "#8E6F7E", "#E3D3DA"     # step 1
PINK, PINKF = "#C0508F", "#F6D3E7"       # step 2
CREAM = "#FFF6D5"
MINUS = "−"


def mfmt(v, nd=3):
    s = ("%." + str(nd) + "f") % v
    return MINUS + s[1:] if s.startswith("-") else s


def tickfmt(nd=2):
    return matplotlib.ticker.FuncFormatter(
        lambda v, _: "0" if abs(v) < 1e-12 else mfmt(v, nd).rstrip("0").rstrip("."))


def plabel(ax, letter, title="", x=-0.02, y=1.02, **kw):
    """Panel label: bold letter followed by a plain title, left aligned."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8.5, fontweight="bold",
            ha="right" if x < 0 else "left", va="bottom", **kw)
    if title:
        ax.text(x + (0.03 if x < 0 else 0.05), y, title, transform=ax.transAxes, fontsize=7.5, fontweight="bold",
                ha="left", va="bottom", **kw)


def save(fig, name, svg=False):
    for ext in ("png", "pdf") + (("svg",) if svg else ()):
        fig.savefig(os.path.join(FIG, name + "." + ext), facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------- schematic helpers
def sbox(ax, x, y, w, h, text="", fc="white", ec=INK, lw=0.6, fs=7, bold=False, z=3,
         ha="center", tc=INK, ls="-"):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
                           linestyle=ls))
    if text:
        tx = x + w / 2 if ha == "center" else x + 1.0
        ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=tc, zorder=z + 1,
                fontweight="bold" if bold else "normal", linespacing=1.25)


def sarrow(ax, p, q, color=INK, lw=0.6, ls="-", ms=6, rad=0.0, z=2):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, linewidth=lw,
                                 color=color, linestyle=ls, shrinkA=0, shrinkB=0, zorder=z,
                                 connectionstyle="arc3,rad=%s" % rad))


def selbow(ax, pts, color=INK, lw=0.6, ls="-"):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, zorder=2, solid_capstyle="butt")
    sarrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls)
