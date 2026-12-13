# -*- coding: utf-8 -*-
"""Variable-specific measurement-error calibration (SIMEX / MC-SIMEX).

Error models are matched to the measurement type and to the evidence available
for each variable:

  empirical (validated against official San Francisco inventories)
    Bus stop count        classical additive error, reliability R = 0.649
                          (coverage vs the SFMTA inventory x temporal drift
                          from business registrations), scaled by each crash's
                          lag to the 2024 extraction;
    Traffic signal        MC-SIMEX (Kuechenhoff et al. 2006) with the
                          misclassification matrix estimated against the SFMTA
                          signal inventory (sensitivity 0.932, specificity
                          0.951 at 50 m), Pi^lambda by eigen-decomposition;
  assumed scenarios (no independent validation data)
    other counts and distances   classical error with R in {0.9, 0.7, 0.5};
    living facility presence     symmetric misclassification (1 - R) / 2.

Distances are truncated to [0, 500 m] after the error is added (the search
radius), counts are kept non-negative. Extrapolation to lambda = -1 is
quadratic (lambda = 0, 0.5, 1, 1.5, 2; 40 replicates each).
"""
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from common import N_WORK, OUT, POI, SEED, GSEM, load
from gsem_bootstrap import quantities

LAMS = [0.5, 1.0, 1.5, 2.0]
NREP = 40
DIST100 = ["Entertainment_nearest_distance", "Medical_facilities_nearest_distance",
           "Education_services_nearest_distance", "Living_facilities_nearest_distance",
           "Office_areas_nearest_distance"]


def pi_power(sens, spec, lam):
    P = np.array([[spec, 1 - spec], [1 - sens, sens]])
    w, V = np.linalg.eig(P)
    return np.real(V @ np.diag(w ** lam) @ np.linalg.inv(V))


def flip(rng, v, P):
    v = v.astype(int)
    u = rng.random(len(v))
    p1 = np.where(v == 1, P[1, 1], P[0, 1])       # prob. of observing 1
    return (u < p1).astype(float)


def simex_fit(args):
    lam, seed, R_other, sig_bus, lagw, sens, spec = args
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    d = load()
    base = d.copy()
    # empirical: bus stops
    d["Bus_stops_count"] = np.clip(base["Bus_stops_count"]
                                   + rng.normal(0, 1, len(d)) * np.sqrt(lam * sig_bus * lagw), 0, None)
    # empirical: traffic signal (MC-SIMEX)
    d["Traffic_signals"] = flip(rng, base["Traffic_signals"].to_numpy(), pi_power(sens, spec, lam))
    # assumed: other POI
    for x in POI:
        if x in ("Bus_stops_count", "Living_facilities_count"):
            continue
        s2 = (1 - R_other) * base[x].var()
        v = base[x] + rng.normal(0, 1, len(d)) * np.sqrt(lam * s2)
        if x in DIST100:
            v = np.clip(v, 0, 5.0)
        elif x.startswith("Food"):
            v = np.clip(v, None, np.log(500.0))
        else:
            v = np.clip(v, 0, None)
        d[x] = v
    f = (1 - R_other) / 2
    d["Living_facilities_count"] = flip(rng, base["Living_facilities_count"].to_numpy(),
                                        pi_power(1 - f, 1 - f, lam))
    return quantities(GSEM().fit(d), d, light=True)


def main():
    df = load()
    rel = pd.read_csv(os.path.join(OUT, "map_reliability.csv")).set_index("source")
    R_bus = rel.loc["coverage_x_time", "R"]
    ag = pd.read_csv(os.path.join(OUT, "official_agreement.csv"))
    s = ag[(ag.comparison.str.startswith("Traffic")) & (ag.radius == 50)].iloc[0]
    sens, spec = float(s.sensitivity), float(s.specificity)
    sig_bus = (1 - R_bus) * df["Bus_stops_count"].var()
    lag = 2024.3 - df["year"].fillna(2021).to_numpy()
    lagw = lag / lag.mean()
    base = quantities(GSEM().fit(df), df, light=True)
    allrows = []
    for R in (0.9, 0.7, 0.5):
        args = [(l, int(sd), R, sig_bus, lagw, sens, spec) for l in LAMS
                for sd in np.random.SeedSequence(SEED + int(R * 100) + int(l * 10))
                .generate_state(NREP)]
        with Pool(N_WORK) as pool:
            reps = pool.map(simex_fit, args, chunksize=2)
        for k, v0 in base.items():
            if k.startswith("check"):
                continue
            means = [v0] + [np.nanmean([r.get(k, np.nan) for r, a in zip(reps, args)
                                        if a[0] == l]) for l in LAMS]
            c = np.polyfit(np.array([0.0] + LAMS), means, 2)
            allrows.append(dict(R_other=R, key=k, naive=v0, simex=np.polyval(c, -1.0)))
        print("SIMEX scenario R_other =", R, "done", flush=True)
    out = pd.DataFrame(allrows)
    out.to_csv(os.path.join(OUT, "simex_estimates.csv"), index=False)
    pd.DataFrame([dict(R_bus=R_bus, sens_signal=sens, spec_signal=spec)]).to_csv(
        os.path.join(OUT, "simex_error_model.csv"), index=False)


if __name__ == "__main__":
    main()
