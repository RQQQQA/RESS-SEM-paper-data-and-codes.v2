# -*- coding: utf-8 -*-
"""Evidence grades of the retained pathways over 22 checks (Table 8).

Outputs
  evidence_grades.csv     one row per retained pathway: main estimate, BH
                          q-value, number of checks with the same sign /
                          significant, evidence grade
  evidence_checks.csv     pathway x check matrix (sign, significance)
  evalues_retained.csv    E-values, with the coherent contrast for the
                          distance pathway (observed vs +1 SD, truncated at
                          500 m, among crashes with a facility)

Rules for the grades:
  strong       BH q < 0.10 in the main model, same sign in every applicable check
               and significant (5%) in at least two thirds of the checks with a test;
  moderate     not strong, at most one sign change, significant in at least one third;
  exploratory  otherwise.
Damage misclassification and manufacturer fixed effects only change the damage
equation, so they are not applicable to the mediator pathways.
"""
import os

import numpy as np
import pandas as pd

from common import OUT


def rd(name, **kw):
    p = os.path.join(OUT, name)
    return pd.read_csv(p, **kw) if os.path.exists(p) else None


def relabel(s):
    return (s.replace("Multiple lanes", "Four or more lanes")
             .replace("Living facility nearest distance", "Living facility distance"))


# ---------------------------------------------------------------- inputs
res = pd.read_csv(os.path.join(OUT, "gsem_results.csv")).set_index("key")
ret = pd.read_csv(os.path.join(OUT, "retained_pathways.csv"))
ret["label"] = ret["label"].map(relabel)
dec = pd.read_csv(os.path.join(OUT, "effect_decomposition.csv")).set_index("key")
fdr = pd.read_csv(os.path.join(OUT, "fdr_family.csv")).set_index("key")


def key(r):
    return ("ame|%s|%s" % (r.target, r.x)) if r.kind == "direct" else ("mame|%s|%s" % (r.target, r.x))


def spec_check(nm):
    t = rd("specification_%s.csv" % nm)
    return None if t is None else t.set_index("key")


def robust_check(nm):
    t = rd("robustness_%s.csv" % nm)
    return None if t is None else t.set_index("key")


sfm = rd("sf_time_aligned_model.csv")
sfa = sfm[sfm.scenario == "sf_aligned"].set_index("key")
sfo = rd("sf_official_indicator_model.csv").set_index("key")
sx = rd("simex_estimates.csv")
sx = sx[np.isclose(sx.R_other, 0.7)].set_index("key")
sx = pd.DataFrame({"est": sx["simex"], "p": np.nan})
CHECKS = [
    ("Spatial", "Cluster 0.5 km", spec_check("spatial_0.5")),
    ("Spatial", "Cluster 1 km", robust_check("spatial")),
    ("Spatial", "Cluster 2 km", spec_check("spatial_2")),
    ("Spatial", "Cluster 5 km", spec_check("spatial_5")),
    ("Spatial", "Spatial+ 5 filters", spec_check("splus_k5")),
    ("Spatial", "Spatial+ 10 filters", rd("spatial_plus.csv").set_index("key")),
    ("Spatial", "Spatial+ 19 filters", spec_check("splus_k19")),
    ("Spatial", "Spatial+ 2 km bandwidth", spec_check("splus_bw2")),
    ("Measurement", "SIMEX (R = 0.7)", sx),
    ("Measurement", "SF time-aligned", sfa),
    ("Measurement", "SF official indicators", sfo),
    ("Grading", "π = 0.05", rd("misclass_pi05.csv").set_index("key")),
    ("Grading", "π = 0.10", rd("misclass_pi10.csv").set_index("key")),
    ("Grading", "π = 0.20", spec_check("misclass_pi20")),
    ("Grading", "Manufacturer FE", robust_check("maker_fe")),
    ("Specification", "Full GSEM", spec_check("full")),
    ("Specification", "Presence + distance", spec_check("hurdle")),
    ("Specification", "Lane count", spec_check("lane_count")),
    ("Specification", "Autonomous only", spec_check("autonomous")),
    ("Specification", "Selection weights", robust_check("ipw")),
    ("Specification", "Region FE", robust_check("region_fe")),
    ("Specification", "From 2022", robust_check("recent")),
]
DAMAGE_ONLY = {"Grading"}


def grade_all():
    rows, long = [], []
    paths = ret[ret.kind != "indirect"].reset_index(drop=True)
    for _, r in paths.iterrows():
        k = key(r)
        est, p = res.loc[k, "est"], res.loc[k, "p"]
        q = fdr.loc[k, "q"]
        same = sig = ntest = napp = rev = 0
        for grp, nm, tab in CHECKS:
            if r.kind == "mediator" and grp in DAMAGE_ONLY:
                long.append(dict(path=r.label, check=nm, group=grp, state="na"))
                continue
            if tab is None or k not in tab.index:
                long.append(dict(path=r.label, check=nm, group=grp, state="ne"))
                continue
            e, pp = tab.loc[k, "est"], tab.loc[k, "p"]
            napp += 1
            s_same = np.sign(e) == np.sign(est)
            same += s_same
            rev += not s_same
            if np.isfinite(pp):
                ntest += 1
                sig += bool(s_same and pp < 0.05)
                st = "sig" if (s_same and pp < 0.05) else ("same" if s_same else "rev")
            else:
                st = "same" if s_same else "rev"
            long.append(dict(path=r.label, check=nm, group=grp, state=st, est=e, p=pp))
        share = sig / ntest if ntest else 0
        if q < 0.10 and rev == 0 and share >= 2 / 3:
            g = "Strong"
        elif rev <= 1 and share >= 1 / 3:
            g = "Moderate"
        else:
            g = "Exploratory"
        rows.append(dict(kind=r.kind, x=r.x, target=r.target, path=r.label, est=est,
                         lo=res.loc[k, "lo"], hi=res.loc[k, "hi"], p=p, q=q,
                         n_checks=napp, same_sign=same, reversed=rev, n_tests=ntest,
                         significant=sig, share_sig=share, grade=g))
    ev = pd.DataFrame(rows)
    ev.to_csv(os.path.join(OUT, "evidence_grades.csv"), index=False)
    pd.DataFrame(long).to_csv(os.path.join(OUT, "evidence_checks.csv"), index=False)
    return ev, pd.DataFrame(long)


def evalues():
    e = pd.read_csv(os.path.join(OUT, "evalues.csv"))
    k = "mrr|regular_crossing|Living_facilities_nearest_distance"
    rr, lo, hi = dec.loc[k, "est"], dec.loc[k, "lo"], dec.loc[k, "hi"]

    def evf(x):
        x = 1 / x if x < 1 else x
        return x + np.sqrt(x * (x - 1))
    i = e.index[e.pathway.str.startswith("Living facility nearest distance")]
    for j in i:
        e.loc[j, ["rr", "rr_lo", "rr_hi"]] = rr, lo, hi
        e.loc[j, "evalue"] = evf(rr)
        lim = hi if rr < 1 else lo
        e.loc[j, "evalue_ci"] = 1.0 if lo <= 1 <= hi else evf(lim)
    e["pathway"] = e["pathway"].map(relabel)
    e.to_csv(os.path.join(OUT, "evalues_retained.csv"), index=False)
    return e


if __name__ == "__main__":
    ev, _ = grade_all()
    evalues()
    print(ev[["path", "est", "q", "same_sign", "n_checks", "significant", "n_tests", "grade"]]
          .to_string())
