# -*- coding: utf-8 -*-
"""Run the analyses of the paper in order.

    python run_all.py              estimation, checks, tables and figures
    python run_all.py --collect    also download the official and OpenStreetMap
                                   records again and redraw the maps (Fig. 3)

The downloaded records used in the paper are stored in outputs/, so the first
form runs without internet access.
"""
import subprocess
import sys

COLLECT = ["geocode_check.py", "bus_stop_coverage.py", "osm_snapshots.py",
           "sf_official_records.py", "basemap_layers.py"]
STEPS = ["descriptive_tables.py", "gsem_bootstrap.py", "result_tables.py",
         "effect_decomposition.py", "model_fit.py", "penalized_lr_tests.py",
         "estimator_verification.py", "evalues.py", "time_aligned_model.py",
         "official_indicators.py", "bias_models.py", "misclassification_cv.py", "simex.py",
         "robustness_checks.py", "specification_checks.py", "model_comparison.py",
         "evidence_grading.py", "spatial_validation.py", "indirect_robustness.py",
         "fig1_fig4_schematics.py", "fig2_validation.py", "fig5_to_fig8_results.py",
         "fig9_spatial_generalization.py"]

if __name__ == "__main__":
    collect = "--collect" in sys.argv[1:]
    steps = (COLLECT if collect else []) + STEPS + (["fig3_maps.py"] if collect else [])
    for step in steps:
        print("==", step, flush=True)
        args = ["--collect"] if collect and step == "official_indicators.py" else []
        subprocess.run([sys.executable, step] + args, check=True)
