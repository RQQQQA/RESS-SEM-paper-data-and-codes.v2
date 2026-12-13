# -*- coding: utf-8 -*-
"""Cross-validated log-likelihood of the misclassification-corrected damage
equation over the adjacent-grade misclassification rate pi (five folds, three
repetitions; Table A.2).
"""
import os
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import RepeatedStratifiedKFold

from common import N_WORK, OUT, OUT_REGS, _design, load, mnl_prob
from bias_models import mnl_misclass, psi_matrix

RATES = (0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2)
N_REPEATS = 3


def fold_loglik(args):
    torch.set_num_threads(1)
    pi, tr, te = args
    df = load()
    X, y = _design(df, OUT_REGS), df.y.to_numpy()
    m = mnl_misclass(X[tr], y[tr], 4, 1, pi)
    P = mnl_prob(X[te], m["B"]) @ psi_matrix(pi)
    return pi, float(np.log(P[np.arange(len(te)), y[te]]).sum())


def main():
    y = load().y.to_numpy()
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=N_REPEATS, random_state=1)
    jobs = [(pi, tr, te) for tr, te in cv.split(np.zeros(len(y)), y) for pi in RATES]
    with Pool(N_WORK) as pool:
        res = pool.map(fold_loglik, jobs)
    total = defaultdict(float)
    for pi, v in res:
        total[pi] += v / N_REPEATS
    out = pd.DataFrame([dict(pi=pi, cv_loglik=v) for pi, v in sorted(total.items())])
    out.to_csv(os.path.join(OUT, "misclassification_cv.csv"), index=False)
    print(out.round(2).to_string())


if __name__ == "__main__":
    main()
