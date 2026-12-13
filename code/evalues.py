# -*- coding: utf-8 -*-
"""E-values for the retained pathways.

No conversion from a linear-probability coefficient is needed: the GSEM gives,
for every pathway, a model-based marginal risk ratio
    RR = mean_i P(outcome | x_i = x1) / mean_i P(outcome | x_i = x0),
with x0 -> x1 = 0 -> 1 for binary variables and observed value -> observed
value + 1 SD for continuous POI variables (the exposure contrast recommended
by VanderWeele and Ding 2017 for continuous exposures). The E-value of a risk
ratio RR >= 1 is RR + sqrt(RR (RR - 1)); for RR < 1 it is computed on 1/RR.
The confidence-limit E-value applies the same formula to the BCa limit closest
to the null, and equals 1 when the interval includes the null.
"""
import os

import numpy as np
import pandas as pd

from common import OUT

res = pd.read_csv(os.path.join(OUT, "gsem_results.csv")).set_index("key")
paths = pd.read_csv(os.path.join(OUT, "retained_pathways.csv"))


def ev(rr):
    if not np.isfinite(rr):
        return np.nan
    rr = 1 / rr if rr < 1 else rr
    return rr + np.sqrt(rr * (rr - 1))


rows = []
for _, r in paths.iterrows():
    if r.kind == "direct":
        k = "rr|%s|%s" % (r.target, r.x)
    elif r.kind == "mediator":
        k = "mrr|%s|%s" % (r.target, r.x)
    else:
        continue
    if k not in res.index:
        continue
    rr, lo, hi = res.loc[k, ["est", "lo", "hi"]]
    if lo <= 1 <= hi:
        ev_ci = 1.0
    else:
        ev_ci = ev(lo if rr > 1 else hi)
    rows.append(dict(pathway=r.label, kind=r.kind, rr=rr, rr_lo=lo, rr_hi=hi,
                     evalue=ev(rr), evalue_ci=ev_ci))
out = pd.DataFrame(rows)
# benchmark: the strongest measured covariate (largest |log RR| among all
# direct-effect risk ratios of the damage equation)
allrr = res[res.index.str.startswith("rr|")]["est"]
bench = allrr.apply(lambda v: ev(v))
out.to_csv(os.path.join(OUT, "evalues.csv"), index=False)
with open(os.path.join(OUT, "evalues_summary.txt"), "w", encoding="utf-8") as fh:
    fh.write("pathways %d\nmedian E-value %.2f\nmax %.2f\nmedian CI E-value %.2f\n"
             % (len(out), out.evalue.median(), out.evalue.max(), out.evalue_ci.median()))
    fh.write("measured covariates: median E-value-equivalent %.2f, max %.2f\n"
             % (bench.median(), bench.max()))
print(out.round(2).to_string())
print(open(os.path.join(OUT, "evalues_summary.txt"), encoding="utf-8").read())
