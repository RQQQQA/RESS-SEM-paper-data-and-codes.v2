# -*- coding: utf-8 -*-
"""Tables 1-3, computed from the archived files for the analysis sample of 582
records (two duplicated reports removed).

Table 1: deleted (n = 50) versus retained (n = 582) records. Cramer's V is
         reported uncorrected, V = sqrt(chi2 / (N * min(r-1, c-1))), with the
         Bergsma (2013) bias-corrected value alongside.
Selection weights: stabilized inverse-probability-of-selection weights from
         the deletion model, with their distribution and Kish's effective
         sample size.
Table 2: categorical variables. Table 3: continuous and count variables as
         they enter the model.
"""
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from common import DATA, DUPLICATE_ROWS, OUT, SEED, load

rng = np.random.default_rng(SEED)
raw = pd.read_excel(os.path.join(DATA, "ALL_DMV_Data_634.xlsx"))
# rows 0-583 are the 584 retained records in the order of the analysis file,
# rows 584-633 the 50 records deleted for a missing collision type
raw["retained"] = 1
raw.loc[584:, "retained"] = 0
raw = raw.drop(index=list(DUPLICATE_ROWS)).reset_index(drop=True)
assert raw.retained.sum() == 582 and (raw.retained == 0).sum() == 50
N = len(raw)

PRETTY = {
    "Vehicle 1 Damage": "Damage severity",
    "Vehicle 1 Collision": "Crash type",
    "Vehicles Involved (Section 2)": "Numbers of vehicles involved",
    "vunlerable user": "Vulnerable road user (VRU) type",
    "Vehicle 1 Movement": "Movement preceding collision",
    "Vehicle 1 Lighting": "Lighting conditions",
    "Vehicle 1 Status": "Vehicle status",
    "Vehicle 1 Roadway Surface": "Roadway surface",
    "Vehicle 1 Weather": "Weather condition",
    "Mode": "Driving mode",
    "Vehicle 1 Roadway Condition": "Roadway condition",
}


def v_plain(chi2, n, r, c):
    return float(np.sqrt(chi2 / (n * min(r - 1, c - 1))))


def v_corrected(chi2, n, r, c):
    phi2c = max(0.0, chi2 / n - (c - 1) * (r - 1) / (n - 1))
    rc = r - (r - 1) ** 2 / (n - 1)
    kc = c - (c - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2c / min(kc - 1, rc - 1)))


rows = []
for col, name in PRETTY.items():
    obs = raw.dropna(subset=[col])
    nd, nr = int((obs.retained == 0).sum()), int((obs.retained == 1).sum())
    rec = dict(variable=name, n_deleted=nd, n_retained=nr)
    if nd == 0:
        rec.update(chi2=np.nan, df=np.nan, p=np.nan, V=np.nan, V_bc=np.nan, N=np.nan,
                   mc=False)
        rows.append(rec)
        continue
    tab = pd.crosstab(obs.retained, obs[col].astype(str))
    chi2, p, dof, exp = stats.chi2_contingency(tab.values, correction=False)
    mc = bool((exp < 5).mean() > 0.20)
    if mc:
        B, cnt = 20000, 0
        rs = tab.values.sum(axis=1)
        cp = tab.values.sum(axis=0) / tab.values.sum()
        for _ in range(B):
            sim = np.vstack([rng.multinomial(int(r), cp) for r in rs])
            k = sim.sum(axis=0) > 0
            if k.sum() >= 2:
                cnt += stats.chi2_contingency(sim[:, k], correction=False)[0] >= chi2 - 1e-9
        p = (cnt + 1) / (B + 1)
    n = int(tab.values.sum())
    r, c = tab.shape
    rec.update(chi2=chi2, df=dof, p=p, V=v_plain(chi2, n, r, c),
               V_bc=v_corrected(chi2, n, r, c), N=n, mc=mc)
    rows.append(rec)
t1 = pd.DataFrame(rows)
t1.to_csv(os.path.join(OUT, "table1_deleted_vs_retained.csv"), index=False)
print(t1.round(3).to_string())

# ---------------------------------------------------- deletion model, weights
mv = ["Vehicle 1 Damage", "Vehicles Involved (Section 2)", "Vehicle 1 Movement",
      "Vehicle 1 Lighting", "Vehicle 1 Status", "Vehicle 1 Roadway Surface",
      "Vehicle 1 Weather", "Mode"]
D = raw[mv + ["retained"]].dropna()
X = pd.get_dummies(D[mv].astype(str), drop_first=True).astype(float)
X = sm.add_constant(X.loc[:, X.std() > 0], has_constant="add")
fit = sm.Logit(1 - D.retained.values, X).fit(disp=False, method="bfgs", maxiter=1000)
p_keep = 1 - fit.predict(X)
km = D.retained.values == 1
w = km.mean() / p_keep[km]
w = np.asarray(w / w.mean(), float)
ess = w.sum() ** 2 / (w ** 2).sum()
qs = np.quantile(w, [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1])
with open(os.path.join(OUT, "selection_weights_summary.txt"), "w", encoding="utf-8") as fh:
    fh.write("deletion model: LR chi2 = %.3f, df = %d, p = %.4f, n = %d\n"
             % (fit.llr, fit.df_model, fit.llr_pvalue, len(D)))
    fh.write("retained records with weights: %d\n" % km.sum())
    fh.write("weights mean %.3f sd %.3f cv %.3f\n" % (w.mean(), w.std(), w.std() / w.mean()))
    fh.write("quantiles (min,1,5,25,50,75,95,99,max): %s\n"
             % ", ".join("%.3f" % v for v in qs))
    fh.write("Kish effective sample size: %.1f (%.1f%% of %d)\n"
             % (ess, 100 * ess / km.sum(), km.sum()))
print(open(os.path.join(OUT, "selection_weights_summary.txt"), encoding="utf-8").read())
pd.DataFrame({"row_in_632": D.index[km], "ipw": w}).to_csv(
    os.path.join(OUT, "selection_weights.csv"), index=False)

# ------------------------------------------------------------- Table 2
df, meta = load(raw_meta=True)
n = len(df)


def cnt(mask):
    k = int(np.sum(mask))
    return k, 100 * k / n


mov = meta["Vehicle 1 Movement"].astype(str)
light = meta["Vehicle 1 Lighting"].astype(str)
col = meta["Vehicle 1 Collision"].astype(str)
veh = meta["Vehicles Involved (Section 2)"]
T2 = [
    ("Dependent variables", "Damage severity", "Major", cnt(df.MAJOR == 1)),
    ("", "", "Moderate", cnt(df.MOD == 1)),
    ("", "", "Minor", cnt(df.MINOR == 1)),
    ("", "", "None", cnt(df.NoneVar == 1)),
    ("Crash characteristics", "Crash type", "Head on", cnt(df.Headon == 1)),
    ("", "", "Side swipe", cnt(df.SideSwipe == 1)),
    ("", "", "Rear end", cnt(df.RearEnd == 1)),
    ("", "", "Broadside", cnt(df.Broadside == 1)),
    ("", "", "Hit object", cnt(df.Hitobject == 1)),
    ("", "", "Other collision categories", cnt(df.Othercollisioncategoriesabove == 1)),
    ("", "Numbers of vehicles involved", "Single", cnt(veh == 1)),
    ("", "", "Two", cnt(veh == 2)),
    ("", "", "Multiple", cnt(veh >= 3)),
    ("", "Vulnerable road user (VRU)", "VRU involved", cnt(df.VRU == 1)),
    ("", "", "No VRU involved", cnt(df.VRU == 0)),
    ("", "Movement preceding collision", "Stopped", cnt(df.Stopped == 1)),
    ("", "", "Proceeding straight", cnt(mov == "B")),
    ("", "", "Making turns", cnt(df.Making_turns == 1)),
    ("", "", "Backing", cnt(df.Backing == 1)),
    ("", "", "Slowing/stopping", cnt(df.Slowing_Stopping == 1)),
    ("", "", "Parked/parking", cnt(df.Parked_Parking == 1)),
    ("", "", "Other movements", None),
    ("", "Driving mode", "Autonomous mode", cnt(df.Driving_mode == 1)),
    ("", "", "Conventional mode", cnt(df.Driving_mode == 0)),
    ("Environment characteristics", "Lighting conditions", "Daylight", cnt(light == "A")),
    ("", "", "Dark with streetlights", cnt(df.Darkwithstreetlights == 1)),
    ("", "", "Dark without streetlights", cnt(df.Darkwithoutstreetlights == 1)),
    ("", "Intersection", "At intersection", cnt(df.Intersection == 1)),
    ("", "", "Not at intersection", cnt(df.Intersection == 0)),
    ("", "Zebra crossing", "With zebra crossing", cnt(df.regular_crossing == 1)),
    ("", "", "No zebra crossing", cnt(df.regular_crossing == 0)),
    ("", "Traffic signal", "With traffic signal", cnt(df.Traffic_signals == 1)),
    ("", "", "No traffic signal", cnt(df.Traffic_signals == 0)),
    ("", "Bike path", "With bike path", cnt(df.Bike_path == 1)),
    ("", "", "No bike path", cnt(df.Bike_path == 0)),
    ("", "Pass facility", "With pass facility", cnt(df.Pass_facilities == 1)),
    ("", "", "No pass facility", cnt(df.Pass_facilities == 0)),
    ("", "Roadway type", "Urban", cnt(df.Urban == 1)),
    ("", "", "Freeway", cnt(df.Freeway == 1)),
    ("", "", "Rural", cnt(df.Rural == 1)),
    ("", "", "Other road types", cnt((df.Urban + df.Freeway + df.Rural) == 0)),
    ("", "Number of lanes", "Multiple lanes", cnt(df.Mutiple_lane_numbers == 1)),
    ("", "", "Single lane", cnt(df.Mutiple_lane_numbers == 0)),
]
listed_mov = (df.Stopped + (mov == "B") + df.Making_turns + df.Backing
              + df.Slowing_Stopping + df.Parked_Parking)
T2[21] = ("", "", "Other movements", cnt(listed_mov == 0))
t2 = pd.DataFrame([(a, b, c, v[0], v[1]) for a, b, c, v in T2],
                  columns=["category", "variable", "level", "freq", "pct"])
t2.to_csv(os.path.join(OUT, "table2_categorical.csv"), index=False)
print(t2.round(3).to_string())
print("intersection x zebra crosstab:\n", pd.crosstab(df.Intersection, df.regular_crossing))
print("corr intersection-zebra %.3f" % np.corrcoef(df.Intersection, df.regular_crossing)[0, 1])

# ------------------------------------------------------------- Table 3
raw_units = load(n582=True)
for c in ["Entertainment_nearest_distance", "Medical_facilities_nearest_distance",
          "Education_services_nearest_distance", "Living_facilities_nearest_distance",
          "Office_areas_nearest_distance"]:
    raw_units[c] = raw_units[c] * 100
raw_units["Bus_stops_count"] = raw_units["Bus_stops_count"] * 10
T3 = [
    ("Facility nearest distance", "Recreational facility nearest distance (m)",
     "Entertainment_nearest_distance", "Metres; 500 when none within 500 m"),
    ("", "Medical facility nearest distance (m)", "Medical_facilities_nearest_distance",
     "Metres; 500 when none within 500 m"),
    ("", "Educational facility nearest distance (m)", "Education_services_nearest_distance",
     "Metres; 500 when none within 500 m"),
    ("", "Living facility nearest distance (m)", "Living_facilities_nearest_distance",
     "Metres; 500 when none within 500 m"),
    ("", "Food and shopping nearest distance (log m)", "Food_shopping_nearest_distance",
     "Log metres; log(500) when none within 500 m"),
    ("", "Office area nearest distance (m)", "Office_areas_nearest_distance",
     "Metres; 500 when none within 500 m"),
    ("Facility count", "Recreational facility count", "Entertainment_facilities_count",
     "Ordinal: 0, 1, 2 or more"),
    ("", "Medical facility count", "Medical_facilities_count", "Count within 500 m"),
    ("", "Educational facility count", "Education_services_facilities_count",
     "Count within 500 m"),
    ("", "Living facility presence", "Living_facilities_count",
     "1 if at least one facility within 500 m"),
    ("", "Office area count", "Office_areas_count", "Ordinal: 0, 1, 2 or more"),
    ("", "Bus stop count", "Bus_stops_count", "Count within 500 m"),
]
rows3 = []
for cat, name, c, coding in T3:
    x = raw_units[c].astype(float)
    rows3.append(dict(category=cat, variable=name, col=c, coding=coding,
                      mean=x.mean(), sd=x.std(), min=x.min(), max=x.max(),
                      skew=stats.skew(x), exkurt=stats.kurtosis(x), nuniq=x.nunique()))
t3 = pd.DataFrame(rows3)
t3.to_csv(os.path.join(OUT, "table3_continuous.csv"), index=False)
print(t3.round(3).to_string())
