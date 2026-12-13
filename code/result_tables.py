# -*- coding: utf-8 -*-
"""Tables 5, 6, A.5 and A.6 from the bootstrap of the GSEM (gsem_bootstrap.py).
A pathway is retained when its 95% BCa interval excludes zero. The natural
direct and indirect associations (Table 7) are computed in
effect_decomposition.py.
"""
import os

import pandas as pd

from common import CATS, MED_EQS, OUT, OUT_REGS, lab

res = pd.read_csv(os.path.join(OUT, "gsem_results.csv")).set_index("key")
OUTL = {"NoneVar": "None", "MINOR": "Minor", "MOD": "Moderate", "MAJOR": "Major"}


def get(k):
    r = res.loc[k]
    return float(r.est), float(r.lo), float(r.hi), float(r.p)


def sig(lo, hi):
    return (lo > 0) or (hi < 0)


# ---------------------------------------------------------- Table 5
rows5, retained = [], []
for x in OUT_REGS:
    for c in CATS:
        est, lo, hi, p = get("ame|%s|%s" % (c, x))
        if sig(lo, hi):
            rows5.append(dict(x=x, cat=c, label="%s → %s" % (lab(x), OUTL[c]),
                              est=est, lo=lo, hi=hi, p=p))
            retained.append(dict(kind="direct", x=x, target=c,
                                 label="%s → %s damage" % (lab(x), OUTL[c].lower()),
                                 est=est, lo=lo, hi=hi, p=p))
t5 = pd.DataFrame(rows5)
t5.to_csv(os.path.join(OUT, "table5_direct_pathways.csv"), index=False)

# ---------------------------------------------------------- Table 6
rows6 = []
for m, regs in MED_EQS.items():
    for x in regs:
        b, blo, bhi, bp = get("mcoef|%s|%s" % (m, x))
        a, alo, ahi, ap = get("mame|%s|%s" % (m, x))
        keep = sig(alo, ahi)
        rows6.append(dict(m=m, x=x, coef=b, coef_lo=blo, coef_hi=bhi, coef_p=bp,
                          ame=a, ame_lo=alo, ame_hi=ahi, ame_p=ap, retained=keep))
        if keep:
            retained.append(dict(kind="mediator", x=x, target=m,
                                 label="%s → %s" % (lab(x), lab(m)),
                                 est=a, lo=alo, hi=ahi, p=ap))
t6 = pd.DataFrame(rows6)
t6.to_csv(os.path.join(OUT, "table6_mediator_equations.csv"), index=False)

pd.DataFrame(retained).to_csv(os.path.join(OUT, "retained_pathways.csv"), index=False)

# ---------------------------------------------------- Table A.5
rowsC = []
for x in OUT_REGS:
    rec = dict(x=x)
    for c in CATS:
        est, lo, hi, p = get("ame|%s|%s" % (c, x))
        rec.update({c: est, c + "_lo": lo, c + "_hi": hi, c + "_p": p})
    rowsC.append(rec)
pd.DataFrame(rowsC).to_csv(os.path.join(OUT, "tableA5_damage_equation_ames.csv"), index=False)

pd.set_option("display.width", 220)
print(t5.round(3).to_string())
print(t6[t6.coef_p < 0.10].round(3).to_string())
print(pd.DataFrame(retained).round(4).to_string())
