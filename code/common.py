# -*- coding: utf-8 -*-
"""Data loading, coding corrections, model specification and estimators.

The model is a recursive generalized structural equation model (GSEM) in
observed variables.
  * Zebra-crossing context, VRU involvement and slowing/stopping are binary
    mediators with logit links.
  * Damage severity (none / minor / moderate / major) is one categorical
    outcome with a multinomial-logit link (minor = reference), so the four
    predicted probabilities sum to one for every crash.
Because the system is recursive and the disturbances of different equations
do not covary, the joint log-likelihood is the sum of the equation
log-likelihoods and the equations can be maximized one by one. Every equation
is estimated with Firth's penalty (Jeffreys prior), which gives finite
estimates under separation.
"""
import io
import os
import sys

import numpy as np
import pandas as pd
import torch

if hasattr(sys.stdout, "buffer") and not isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

torch.set_default_dtype(torch.float64)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs")
FIG = os.path.join(ROOT, "figures")
for _d in (OUT, FIG):
    os.makedirs(_d, exist_ok=True)
SEED = 20261119
N_WORK = int(os.environ.get("N_WORK", 8))      # parallel processes

# rows (0-based, in the 584-record file) that duplicate another record of the
# same crash: 127 is the second page of report 126, 511 repeats report 510
DUPLICATE_ROWS = (127, 511)

UNITS = {
    "Entertainment_nearest_distance": 100.0,
    "Medical_facilities_nearest_distance": 100.0,
    "Education_services_nearest_distance": 100.0,
    "Living_facilities_nearest_distance": 100.0,
    "Office_areas_nearest_distance": 100.0,
    "Bus_stops_count": 10.0,
}

# ------------------------------------------------------------ specification
POI = ["Entertainment_facilities_count", "Medical_facilities_count",
       "Education_services_facilities_count", "Living_facilities_count",
       "Office_areas_count", "Bus_stops_count",
       "Entertainment_nearest_distance", "Medical_facilities_nearest_distance",
       "Education_services_nearest_distance", "Living_facilities_nearest_distance",
       "Food_shopping_nearest_distance", "Office_areas_nearest_distance"]
TIME = ["Is_holiday", "Morning", "Afternoon", "Evening", "Quarter2", "Quarter4"]
ENV = ["Weather", "Roadway_surface", "Roadway_condition", "Driving_mode"]

MED_EQS = {
    "regular_crossing": ["Traffic_signals", "Living_facilities_nearest_distance",
                         "Food_shopping_nearest_distance",
                         "Office_areas_nearest_distance", "Quarter4"],
    "VRU": ["Entertainment_facilities_count", "Medical_facilities_count",
            "Education_services_facilities_count", "Living_facilities_count",
            "Office_areas_count", "Bus_stops_count", "Mutiple_lane_numbers",
            "Entertainment_nearest_distance", "Medical_facilities_nearest_distance",
            "Education_services_nearest_distance", "Living_facilities_nearest_distance",
            "Food_shopping_nearest_distance", "Office_areas_nearest_distance",
            "Traffic_signals"] + TIME + ENV,
    "Slowing_Stopping": ["VRU"],
}
MEDIATORS = ["regular_crossing", "VRU", "Slowing_Stopping"]

# damage-severity block: one regressor set shared by the three contrasts, so
# that every built-environment variable that enters a mediator equation also
# has its own direct path (no mediation share is produced by exclusion)
OUT_REGS = (["regular_crossing", "VRU", "Slowing_Stopping",
             "Headon", "Broadside", "RearEnd", "Hitobject", "Stopped",
             "Darkwithoutstreetlights", "Traffic_signals", "Mutiple_lane_numbers"]
            + POI + TIME + ENV)
# The theory-guided parsimonious specification (79 parameters) is the main model;
# the full specification (135 parameters) is kept as a robustness check. The two
# are compared in model_comparison.py.
MED_EQS_FULL, OUT_REGS_FULL = MED_EQS, OUT_REGS
MED_EQS = {
    "regular_crossing": list(MED_EQS_FULL["regular_crossing"]),
    "VRU": ["Living_facilities_count", "Bus_stops_count",
            "Education_services_facilities_count", "Mutiple_lane_numbers",
            "Traffic_signals", "Weather", "Driving_mode"],
    "Slowing_Stopping": ["VRU"],
}
BE_MED = sorted(set(MED_EQS["regular_crossing"] + MED_EQS["VRU"])
                - {"Quarter4", "Weather", "Driving_mode"})
OUT_REGS = (["regular_crossing", "VRU", "Slowing_Stopping", "Headon", "Broadside",
             "RearEnd", "Hitobject", "Stopped", "Morning", "Afternoon", "Evening",
             "Driving_mode"] + BE_MED)
CATS = ["NoneVar", "MINOR", "MOD", "MAJOR"]          # outcome order
CAT_LAB = {"NoneVar": "None", "MINOR": "Minor", "MOD": "Moderate", "MAJOR": "Major"}
REF = "MINOR"

LABELS = {
    "Intersection": "Intersection", "Slowing_Stopping": "Slowing/stopping",
    "VRU": "VRU involvement", "regular_crossing": "Zebra crossing",
    "MINOR": "Minor damage", "MOD": "Moderate damage", "MAJOR": "Major damage",
    "NoneVar": "None damage", "Urban": "Urban road", "Rural": "Rural road",
    "Freeway": "Freeway", "Mutiple_lane_numbers": "Four or more lanes",
    "Quarter2": "Quarter 2", "Quarter4": "Quarter 4", "Is_holiday": "Weekend/holiday",
    "Morning": "Morning", "Afternoon": "Afternoon", "Evening": "Evening",
    "Weather": "Clear weather", "Roadway_surface": "Dry roadway surface",
    "Roadway_condition": "No unusual roadway condition", "Driving_mode": "Autonomous mode",
    "Traffic_signals": "Traffic signal", "Stopped": "Stopped", "Headon": "Head on",
    "RearEnd": "Rear end", "Broadside": "Broadside", "SideSwipe": "Side swipe",
    "Hitobject": "Hit object", "Darkwithstreetlights": "Dark with streetlights",
    "Darkwithoutstreetlights": "Dark without streetlights",
    "Entertainment_facilities_count": "Recreational facility count",
    "Medical_facilities_count": "Medical facility count",
    "Education_services_facilities_count": "Educational facility count",
    "Living_facilities_count": "Living facility presence",
    "Office_areas_count": "Office area count",
    "Bus_stops_count": "Bus stop count",
    "Office_areas_nearest_distance": "Office area nearest distance",
    "Entertainment_nearest_distance": "Recreational facility nearest distance",
    "Medical_facilities_nearest_distance": "Medical facility nearest distance",
    "Education_services_nearest_distance": "Educational facility nearest distance",
    "Living_facilities_nearest_distance": "Living facility nearest distance",
    "Food_shopping_nearest_distance": "Food and shopping nearest distance",
}


def lab(v):
    return LABELS.get(v, v.replace("_", " "))


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and x != x):
        return "–"
    s = f"{x:.{nd}f}"
    if s.startswith("-"):
        s = "−" + s[1:]
        if float(x) == 0 or s == "−" + "0." + "0" * nd:
            s = s[1:]
    return s


def fmt_p(p):
    if p != p:
        return "–"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def stars(p):
    if p != p:
        return ""
    return "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.10 else ""))


# ------------------------------------------------------------------- data
def load(n582=True, raw_meta=False):
    """Analysis file in model units. n582 removes the two duplicated reports."""
    df = pd.read_excel(os.path.join(DATA, "probit_transformed.xlsx"))
    meta = pd.read_excel(os.path.join(DATA, "DMV_AV_Crash_Data_Perfect_Version.xlsx"))
    assert len(df) == len(meta) == 584
    if n582:
        keep = [i for i in range(len(df)) if i not in DUPLICATE_ROWS]
        df, meta = df.iloc[keep], meta.iloc[keep]
    df = df.reset_index(drop=True).copy()
    meta = meta.reset_index(drop=True).copy()
    df = apply_corrections(df, meta)
    for c, k in UNITS.items():
        df[c] = df[c].astype(float) / k
    df["year"] = pd.to_datetime(meta["Date"], errors="coerce").dt.year
    y = np.full(len(df), -1)
    for k, c in enumerate(CATS):
        y[df[c].to_numpy() == 1] = k
    assert (y >= 0).all()
    df["y"] = y
    return (df, meta) if raw_meta else df


# ----------------------------------------------------- data corrections
VRU_MISCODED = "Alma Street"      # curb strike, no VRU named in the narrative


def apply_corrections(df, meta):
    """Coding corrections (see data/data_corrections.md).

    1. The archived column 'Bus_stops_nearest_distance' is the office-area
       nearest distance: it is zero exactly when the office-area count is zero
       (102 of 102 records), and it is positive at four sites with no bus stop
       within 500 m. It is relabelled; it was the column duplicated as
       'Office_areas_nearest_distance' in the archived file.
    2. Nearest distances were coded 0 when no facility of the category lies
       within the 500 m search radius, which conflates absence with adjacency.
       They are set to the search radius (500 m; log(500) for the food and
       shopping distance, which is stored on the log scale), the convention
       already used for living facilities (recoded from 501 to 500).
    3. One record coded as VRU-involved describes a curb strike with no
       pedestrian, cyclist or other VRU and no VRU type on the report; it is
       recoded to no VRU involvement.
    4. The fourth-quarter indicator takes the value 4 for one crash that
       occurred in the fourth quarter; it is recoded to 1.
    """
    df = df.copy()
    df["Office_areas_nearest_distance"] = df["Bus_stops_nearest_distance"].astype(float)
    df = df.drop(columns=["Bus_stops_nearest_distance"])
    pairs = {"Entertainment_nearest_distance": "Entertainment_facilities_count",
             "Medical_facilities_nearest_distance": "Medical_facilities_count",
             "Education_services_nearest_distance": "Education_services_facilities_count",
             "Office_areas_nearest_distance": "Office_areas_count"}
    for d, c in pairs.items():
        absent = (df[c] == 0) & (df[d] == 0)
        df.loc[absent, d] = 500.0
    lv = df["Living_facilities_nearest_distance"] >= 500
    df.loc[lv, "Living_facilities_nearest_distance"] = 500.0
    fz = df["Food_shopping_nearest_distance"] == 0
    df.loc[fz, "Food_shopping_nearest_distance"] = float(np.log(500.0))
    bad = ((df["VRU"] == 1) & meta["vunlerable user"].isna().to_numpy()
           & meta["Description"].astype(str).str.contains(VRU_MISCODED).to_numpy())
    assert bad.sum() == 1
    df.loc[bad, "VRU"] = 0
    df.loc[df["Quarter4"] > 1, "Quarter4"] = 1
    return df


# ------------------------------------------------------------- estimators
def _design(df, regs):
    X = df[regs].to_numpy(dtype=float)
    return np.column_stack([np.ones(len(df)), X])


def firth_logit(X, y, w=None, firth=True, maxit=100, tol=1e-10):
    """Firth-penalized logit by modified-score Newton iterations."""
    n, p = X.shape
    w = np.ones(n) if w is None else np.asarray(w, float)
    b = np.zeros(p)
    for _ in range(maxit):
        eta = X @ b
        pi = 1 / (1 + np.exp(-eta))
        W = w * pi * (1 - pi)
        XtWX = X.T @ (W[:, None] * X)
        inv = np.linalg.inv(XtWX)
        if firth:
            h = np.einsum("ij,jk,ik->i", X * np.sqrt(W)[:, None], inv,
                          X * np.sqrt(W)[:, None])
            score = X.T @ (w * (y - pi) + h * (0.5 - pi))
        else:
            score = X.T @ (w * (y - pi))
        step = inv @ score
        mx = np.max(np.abs(step))
        if mx > 5:
            step *= 5 / mx
        b = b + step
        if mx < tol:
            break
    eta = X @ b
    pi = 1 / (1 + np.exp(-eta))
    W = w * pi * (1 - pi)
    XtWX = X.T @ (W[:, None] * X)
    ll = np.sum(w * (y * np.log(pi + 1e-300) + (1 - y) * np.log(1 - pi + 1e-300)))
    pll = ll + 0.5 * np.linalg.slogdet(XtWX)[1] if firth else ll
    return dict(b=b, cov=np.linalg.inv(XtWX), ll=ll, pll=pll, pi=pi)


def _mnl_info(X, P):
    """Fisher information of an MNL with free contrasts for categories 1..K-1
    of P (columns already ordered so that column 0 is the reference)."""
    Pn = P[:, 1:]
    W = torch.diag_embed(Pn) - Pn[:, :, None] * Pn[:, None, :]
    I = torch.einsum("iab,ij,ik->ajbk", W, X, X)
    m = Pn.shape[1] * X.shape[1]
    return I.reshape(m, m)


def firth_mnl(X, y, ref, K, w=None, firth=True, b0=None, iters=200):
    """Firth-penalized multinomial logit. y in 0..K-1; ref = reference index.
    Returns coefficients B[K, p] with B[ref] = 0."""
    Xt = torch.as_tensor(X)
    n, p = X.shape
    order = [ref] + [k for k in range(K) if k != ref]
    yy = np.array([order.index(v) for v in y])
    Y = torch.zeros(n, K)
    Y[torch.arange(n), torch.as_tensor(yy)] = 1.0
    wt = torch.ones(n) if w is None else torch.as_tensor(np.asarray(w, float))
    theta = torch.zeros((K - 1) * p) if b0 is None else torch.as_tensor(b0).clone()
    theta.requires_grad_(True)

    def obj():
        B = theta.view(K - 1, p)
        eta = torch.cat([torch.zeros(n, 1), Xt @ B.T], dim=1)
        logP = torch.log_softmax(eta, dim=1)
        ll = (wt[:, None] * Y * logP).sum()
        if firth:
            P = torch.exp(logP)
            I = _mnl_info(Xt * torch.sqrt(wt)[:, None], P)
            ll = ll + 0.5 * torch.linalg.slogdet(I)[1]
        return -ll

    opt = torch.optim.LBFGS([theta], lr=1, max_iter=iters, tolerance_grad=1e-9,
                            tolerance_change=1e-12, history_size=50,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        f = obj()
        f.backward()
        return f
    for _ in range(4):
        opt.step(closure)
    with torch.no_grad():
        B = theta.view(K - 1, p)
        eta = torch.cat([torch.zeros(n, 1), Xt @ B.T], dim=1)
        logP = torch.log_softmax(eta, dim=1)
        ll = float((wt[:, None] * Y * logP).sum())
        P = torch.exp(logP)
        I = _mnl_info(Xt * torch.sqrt(wt)[:, None], P)
        pll = -float(obj())
        cov = torch.linalg.inv(I).numpy()
    Bfull = np.zeros((K, p))
    Bn = theta.detach().view(K - 1, p).numpy()
    for j, k in enumerate(order[1:]):
        Bfull[k] = Bn[j]
    return dict(B=Bfull, theta=theta.detach().numpy(), cov=cov, ll=ll, pll=pll,
                order=order)


def mnl_prob(X, B):
    eta = X @ B.T
    eta -= eta.max(axis=1, keepdims=True)
    e = np.exp(eta)
    return e / e.sum(axis=1, keepdims=True)


# ------------------------------------------------------------ the system
# Mutually exclusive indicators of one categorical variable (collision type,
# time of day, movement preceding the collision).  Whenever a member is set to 1
# in a counterfactual evaluation, the other members are set to 0 for that crash.
EXCL = [["Headon", "Broadside", "RearEnd", "Hitobject"],
        ["Morning", "Afternoon", "Evening"],
        ["Slowing_Stopping", "Stopped"]]


def excl_group(x):
    for g in EXCL:
        if x in g:
            return g
    return None


def set_excl(df, set_):
    """Copy of df with the assignments in set_, keeping exclusive sets coherent."""
    d = df.copy()
    for k, v in set_.items():
        d[k] = v
    for k, v in set_.items():
        g = excl_group(k)
        if g is None:
            continue
        on = np.broadcast_to(np.asarray(v, float), (len(d),)) == 1
        if not on.any():
            continue
        for o in g:
            if o != k and o not in set_ and o in d.columns:
                col = d[o].to_numpy(float).copy()
                col[on] = 0.0
                d[o] = col
    return d


class GSEM:
    """Fit the recursive GSEM on a data frame (optionally weighted)."""

    def __init__(self, med_eqs=MED_EQS, out_regs=OUT_REGS, firth=True,
                 cats=None, ref=None, ycol="y"):
        self.med_eqs, self.out_regs, self.firth = med_eqs, out_regs, firth
        self.cats = list(CATS if cats is None else cats)
        self.ref = REF if ref is None else ref
        self.ycol = ycol

    def fit(self, df, w=None, warm=None):
        self.med = {}
        for m, regs in self.med_eqs.items():
            X = _design(df, regs)
            self.med[m] = firth_logit(X, df[m].to_numpy(float), w=w, firth=self.firth)
        X = _design(df, self.out_regs)
        b0 = None
        if warm is not None and len(warm.out["theta"]) == (len(self.cats) - 1) * X.shape[1]:
            b0 = warm.out["theta"]
        self.out = firth_mnl(X, df[self.ycol].to_numpy(), self.cats.index(self.ref),
                             len(self.cats), w=w, firth=self.firth, b0=b0)
        self.df = df
        return self

    # -------------------------------------------------- probability helpers
    def p_out(self, df, **set_):
        return mnl_prob(_design(set_excl(df, set_), self.out_regs), self.out["B"])

    def p_med(self, m, df, **set_):
        d = df.copy()
        for k, v in set_.items():
            d[k] = v
        b = self.med[m]["b"]
        return 1 / (1 + np.exp(-(_design(d, self.med_eqs[m]) @ b)))

    def ame_out(self, x, df=None, h=1e-4):
        """Average marginal effect of x on the four outcome probabilities,
        holding the mediators at their observed values (direct effect).
        For a member of a set of mutually exclusive indicators (EXCL), the
        contrast is the category versus the reference category, with the other
        members of the set at 0, so that no impossible combination arises."""
        df = self.df if df is None else df
        grp = excl_group(x)
        if grp is not None:
            z = {o: 0.0 for o in grp if o in df.columns}
            return (self.p_out(df, **{**z, x: 1.0}) - self.p_out(df, **z)).mean(0)
        if set(np.unique(df[x])) <= {0, 1}:
            return (self.p_out(df, **{x: 1.0}) - self.p_out(df, **{x: 0.0})).mean(0)
        return ((self.p_out(df, **{x: df[x] + h}) - self.p_out(df, **{x: df[x] - h}))
                / (2 * h)).mean(0)

    def ame_med(self, m, x, df=None, h=1e-4):
        df = self.df if df is None else df
        if set(np.unique(df[x])) <= {0, 1}:
            return float((self.p_med(m, df, **{x: 1.0}) - self.p_med(m, df, **{x: 0.0})).mean())
        return float(((self.p_med(m, df, **{x: df[x] + h})
                       - self.p_med(m, df, **{x: df[x] - h})) / (2 * h)).mean())

    def indirect(self, x, df=None, h=1e-4):
        """Path-specific indirect effects of x on the four outcome
        probabilities (mediation formula, probability scale):
          via zebra crossing; via VRU directly (VRU -> damage);
          serially via VRU -> slowing/stopping -> damage."""
        df = self.df if df is None else df
        binary = set(np.unique(df[x])) <= {0, 1}

        def dpi(m):
            if x not in self.med_eqs[m]:
                return np.zeros(len(df))
            if binary:
                return self.p_med(m, df, **{x: 1.0}) - self.p_med(m, df, **{x: 0.0})
            return (self.p_med(m, df, **{x: df[x] + h})
                    - self.p_med(m, df, **{x: df[x] - h})) / (2 * h)
        base = df.copy()
        if binary:
            base[x] = 0.0
        res = {}
        d_z = dpi("regular_crossing")
        dz = self.p_out(base, regular_crossing=1.0) - self.p_out(base, regular_crossing=0.0)
        res["regular_crossing"] = (d_z[:, None] * dz).mean(0)
        d_v = dpi("VRU")
        # slowing/stopping distribution given VRU (logit with VRU only)
        s1 = float(self.p_med("Slowing_Stopping", df.iloc[:1], VRU=1.0)[0])
        s0 = float(self.p_med("Slowing_Stopping", df.iloc[:1], VRU=0.0)[0])
        P = {(v, s): self.p_out(base, VRU=float(v), Slowing_Stopping=float(s))
             for v in (0, 1) for s in (0, 1)}
        direct_v = ((P[1, 1] - P[0, 1]) * s0 + (P[1, 0] - P[0, 0]) * (1 - s0))
        serial = (P[1, 1] - P[1, 0]) * (s1 - s0)
        res["VRU"] = (d_v[:, None] * direct_v).mean(0)
        res["VRU_serial"] = (d_v[:, None] * serial).mean(0)
        return res

    def total_ll(self, penalized=True):
        k = "pll" if penalized else "ll"
        return sum(v[k] for v in self.med.values()) + self.out[k]

    def n_params(self):
        return (sum(len(r) + 1 for r in self.med_eqs.values())
                + (len(self.cats) - 1) * (len(self.out_regs) + 1))
