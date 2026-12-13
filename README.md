# RESS-SEM-paper-data-and-codes

Data and code for the paper

> Ren Q, Liang F, Xu M, Chung S-H, Graham DJ. *Unveiling autonomous vehicle crash patterns with supplementary points of interest information: Insights from structural equation modeling.* Reliability Engineering & System Safety (under review).

## Contents

| Folder / file | Content |
| --- | --- |
| `data/analysis_dataset_582.csv` | Analysis sample of the paper: 582 crashes, coding corrections applied, model units |
| `data/codebook.csv`, `data/model_specification.txt` | Variables, roles, units and model equations |
| `data/data_corrections.md` | Corrections applied to the original file |
| `data/probit_transformed.xlsx` | Original analysis file (584 records, unaltered) |
| `data/ALL_DMV_Data_634.xlsx` | The 634 records before listwise deletion (rows 0–583 retained, rows 584–633 deleted) |
| `data/DMV_AV_Crash_Data_Perfect_Version.xlsx` | Record-level information (manufacturer, date, time, address, narrative) |
| `code/` | Python scripts |
| `outputs/` | Result tables written by the scripts |
| `figures/` | Figs. 1–9 of the paper |

## Model

Recursive generalized structural equation model with logit equations for zebra-crossing context, VRU involvement and slowing/stopping, and one multinomial logit equation for damage severity (none / minor / moderate / major; minor = reference). All equations are Firth-penalized (79 parameters). The main results use 2,000 bootstrap resamples of the whole system with BCa intervals.

## Scripts

| Script | Result in the paper |
| --- | --- |
| `common.py`, `plot_style.py` | Data loading, corrections, specification and estimators; figure style |
| `descriptive_tables.py` | Tables 1–3, selection weights |
| `gsem_bootstrap.py`, `result_tables.py` | Main model and bootstrap; Tables 5, 6, A.5 and A.6 |
| `effect_decomposition.py` | Natural direct, indirect and total associations, mediational E-values, false-discovery-rate control; Tables 7, A.3 and A.4 |
| `model_fit.py`, `penalized_lr_tests.py` | Tables 4 and A.7 |
| `model_comparison.py` | Full versus parsimonious specification; Table A.8 |
| `estimator_verification.py` | Table A.2 |
| `bias_models.py`, `misclassification_cv.py`, `simex.py` | Spatial+, damage misclassification, negative controls and SIMEX; Tables A.2 and A.9 |
| `time_aligned_model.py`, `official_indicators.py` | Temporal drift, time-aligned model and official indicators for San Francisco; Tables A.1 and A.9 |
| `robustness_checks.py`, `specification_checks.py` | Conventional robustness and specification checks; Tables A.10 and A.11 |
| `evalues.py`, `evidence_grading.py` | E-values and evidence grades; Table 8 |
| `spatial_validation.py`, `indirect_robustness.py` | Spatially blocked prediction, spatiotemporal additive model and robustness of the indirect associations; Section 5.6 and Table A.12 |
| `geocode_check.py`, `bus_stop_coverage.py`, `osm_snapshots.py`, `sf_official_records.py`, `basemap_layers.py` | Download and comparison of independent records; Table A.1 |
| `fig1_fig4_schematics.py`, `fig2_validation.py`, `fig3_maps.py`, `fig5_to_fig8_results.py`, `fig9_spatial_generalization.py` | Figures |

## Usage

Python 3.12 was used.

```bash
pip install -r requirements.txt
cd code
python run_all.py
```

`python run_all.py --collect` also downloads the OpenStreetMap, Nominatim and DataSF records again and redraws Fig. 3. These services are updated continuously, so new downloads can differ slightly from the stored records. The number of parallel processes is set with the environment variable `N_WORK` (default 8). The random seed is fixed in `common.py`.

## Data sources and licenses

- Crash reports: California DMV, Autonomous Vehicle Collision Reports (public).
- POI and map data: © OpenStreetMap contributors, Open Database License (ODbL).
- Business locations, speed limits, transit stops, traffic signals and crosswalks: DataSF, City and County of San Francisco.
- Code: MIT License (see `LICENSE`).
