# -*- coding: utf-8 -*-
"""Fig. 9: spatial generalization and cross-model robustness.

(a) Change in spatially held-out log-loss when the built-environment variables
    are added: GSEM equation, ST-GAM without and with the space-time terms;
    one dot per repetition, diamond = mean, right: repetitions with a gain.
(b) Natural indirect associations of the built-environment exposures with the
    damage categories: GSEM against the pathway-aligned ST-GAM.
"""
import os

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from plot_style import ACC, GREY, INK, MM, PERI, W2, plt, save, tickfmt
from common import OUT

DCOL = {"NoneVar": "#8E9CC8", "MINOR": "#F4B183", "MOD": "#ED7D31", "MAJOR": "#B03A2E"}
DLAB = {"NoneVar": "None", "MINOR": "Minor", "MOD": "Moderate", "MAJOR": "Major"}


def gains():
    ag = pd.read_csv(os.path.join(OUT, "prediction_damage_vru_folds.csv"))
    ag = ag[ag.target == "damage"]
    ag = pd.concat([ag, pd.read_csv(os.path.join(OUT, "prediction_crossing_vru_folds.csv"))], ignore_index=True)
    agg = (ag.assign(w=ag.logloss * ag.n).groupby(["target", "fset", "model", "rep"])
           .apply(lambda d: d.w.sum() / d.n.sum()).rename("ll").reset_index())
    piv = agg.pivot_table(index=["target", "model", "rep"], columns="fset", values="ll").reset_index()
    piv["g21"] = piv.F2 - piv.F1
    piv["g43"] = piv.F4 - piv.F3
    return piv


def main():
    piv = gains()
    e2 = pd.read_csv(os.path.join(OUT, "stgam_decomposition.csv"))
    e2 = e2[(e2.model == "spline") & e2.key.str.startswith("NIE|") & ~e2.key.str.contains(r"\|VRU\|")].copy()
    e2["c"] = e2.key.str.split("|").str[2]

    fig = plt.figure(figsize=(W2, 92 * MM))
    PT = []
    # ------------------------------------------------------------ (a)
    ax = fig.add_axes([0.235, 0.17, 0.285, 0.72])
    rows = []
    for tg, col in (("regular_crossing", "#ED7D31"), ("VRU", ACC), ("damage", PERI)):
        rows.append((tg, "gsem", "g21", "SEM equation", col))
        rows.append((tg, "spline", "g21", "ST-GAM, no space–time", col))
        rows.append((tg, "spline", "g43", "ST-GAM with space–time", col))
    ys = [11.4, 10.4, 9.4, 7.0, 6.0, 5.0, 2.6, 1.6, 0.6]
    rng = np.random.default_rng(3)
    for (tg, m, g, lab, col), y in zip(rows, ys):
        d = piv[(piv.target == tg) & (piv.model == m)][g].dropna().to_numpy()
        jit = rng.uniform(-0.16, 0.16, len(d))
        ax.scatter(d, y + jit, s=7, color=col, alpha=0.45, lw=0, zorder=2)
        ax.scatter([d.mean()], [y], s=34, marker="D", color=col, ec=INK, lw=0.5, zorder=3)
        ax.text(1.03, y, "%d/10" % int((d < 0).sum()), transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=6.0)
    ax.text(1.03, 12.15, "Gain", transform=ax.get_yaxis_transform(), va="center", ha="left",
            fontsize=6.0, fontweight="bold")
    ax.axvline(0, color=INK, lw=0.7, zorder=1)
    ax.axhline(3.8, color="#DDDDDD", lw=0.6)
    ax.axhline(8.2, color="#DDDDDD", lw=0.6)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[3] for r in rows], fontsize=6.2)
    ax.tick_params(axis="y", length=0)
    for y0, t in ((12.15, "Crossing context"), (7.75, "VRU involvement"), (3.35, "Damage severity")):
        ax.text(-0.02, y0, t, ha="right", va="center", fontsize=6.4, fontweight="bold",
                transform=ax.get_yaxis_transform())
    ax.set_ylim(0.0, 12.5)
    allv = piv[["g21", "g43"]].stack()
    ax.set_xlim(min(-0.035, allv.min() - 0.005), max(0.065, allv.max() + 0.005))
    ax.xaxis.set_major_formatter(tickfmt(2))
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel("Change in held-out log-loss (negative = better)")
    for s_ in ("left", "right", "top"):
        ax.spines[s_].set_visible(False)
    PT.append((ax, "a", "Value of the built environment in unseen areas", -0.62))

    # ------------------------------------------------------------ (b)
    bx = fig.add_axes([0.70, 0.17, 0.28, 0.72])
    lim, ylim = 0.032, 0.0085
    XL = (-0.054, 0.032)
    bx.axhline(0, color="#DDDDDD", lw=0.5, zorder=0)
    bx.axvline(0, color="#DDDDDD", lw=0.5, zorder=0)
    sig = ((e2.gsem_lo > 0) | (e2.gsem_hi < 0)).to_numpy()
    slope = float((e2.est * e2.gsem_est).sum() / (e2.gsem_est ** 2).sum())
    r = float(np.corrcoef(e2.est, e2.gsem_est)[0, 1])
    xs = np.array(XL)
    bx.plot(xs, slope * xs, color=GREY, lw=0.8, ls=(0, (4, 2)), zorder=1)
    bx.plot(xs, xs, color=INK, lw=0.5, ls=":", zorder=1)
    for c in DCOL:
        d = e2[(e2.c == c) & sig]
        bx.errorbar(d.gsem_est, d.est, xerr=[d.gsem_est - d.gsem_lo, d.gsem_hi - d.gsem_est],
                    yerr=[d.est - d.lo, d.hi - d.est], fmt="none", ecolor=DCOL[c], elinewidth=0.6,
                    capsize=0, zorder=2, alpha=0.8)
        bx.scatter(d.gsem_est, d.est, s=22, color=DCOL[c], ec=INK, lw=0.4, zorder=3)
        d0 = e2[(e2.c == c) & ~sig]
        bx.scatter(d0.gsem_est, d0.est, s=9, facecolor="white", ec=DCOL[c], lw=0.6, zorder=2)
    same = int((np.sign(e2.est[sig]) == np.sign(e2.gsem_est[sig])).sum())
    excl = int((((e2.lo > 0) | (e2.hi < 0)) & sig & (np.sign(e2.est) == np.sign(e2.gsem_est))).sum())
    bx.text(0.04, 0.96, "r = %.2f, slope = %.2f\n%d of %d same sign, %d with\nintervals excluding zero"
            % (r, slope, same, int(sig.sum()), excl), transform=bx.transAxes, fontsize=5.6,
            va="top", ha="left", linespacing=1.15)
    h = [Line2D([], [], marker="o", ls="", mfc=DCOL[c], mec=INK, mew=0.4, ms=4, label=DLAB[c]) for c in DCOL]
    h += [Line2D([], [], color=GREY, lw=0.8, ls=(0, (4, 2)), label="Slope"), Line2D([], [], color=INK, lw=0.5, ls=":", label="1:1")]
    bx.legend(handles=h, loc="lower right", fontsize=5.4, title=None, title_fontsize=5.6,
              handletextpad=0.1, borderpad=0.3, labelspacing=0.2, framealpha=0.9, edgecolor="none")
    bx.set_xlim(*XL)
    bx.set_ylim(-0.0092, 0.0085)
    bx.xaxis.set_major_formatter(tickfmt(2))
    bx.yaxis.set_major_formatter(tickfmt(3))
    bx.set_xticks([-0.04, -0.02, 0, 0.02])
    bx.set_yticks([-0.005, 0, 0.005])
    bx.set_xlabel("Indirect association, GSEM")
    bx.set_ylabel("Indirect association, ST-GAM")
    PT.append((bx, "b", "Indirect associations in two models", -0.30))
    for a_, L, T, x in PT:
        a_.text(x, 1.06, L, transform=a_.transAxes, fontsize=8.5, fontweight="bold", ha="left", va="bottom")
        a_.text(x + (0.085 if a_ is ax else 0.075), 1.06, T, transform=a_.transAxes, fontsize=7.5,
                fontweight="bold", ha="left", va="bottom")
    save(fig, "Fig9_spatial_generalization")
    print("r %.3f slope %.3f same %d/%d excl %d" % (r, slope, same, int(sig.sum()), excl))


if __name__ == "__main__":
    main()
