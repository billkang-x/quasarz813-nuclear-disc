# Nuclear-disc stellar-feeding models for EUCL J150452.291+625224.39

This repository contains the Python implementation and compact machine-readable grids used for nuclear-disc calculations in the accompanying study. The models test how stars formed in a self-gravitating gas disc change inflow when gas transport competes with star formation and wind loss. Two transport closures are provided: local stress-driven transport and a dimensionless global-torque prescription.

These are research models and sensitivity tests, not radiation-hydrodynamic simulations. The torque prescription is not calibrated as a universal transport law.

## Contents

- model_baseline.py implements the cosmological-age and black-hole mass-budget baseline.
- model_feedback.py evolves a finite-volume nuclear disc with local transport, star formation, and wind loss.
- model_global_torque.py implements the independent global-torque closure.
- chen_constraint.py, blr_transfer.py, and blr_visibility.py evaluate host, broad-line photon-budget, and visibility constraints.
- test_stellar_gravity.py rebuilds the stellar-geometry grid and evaluates threshold sensitivities.
- run_global_torque_grid.py rebuilds the global-torque sensitivity grid.
- run_blr_cloudy.py runs the optional Cloudy photoionization grid. analyze_cloudy_balmer.py analyzes completed Cloudy runs.
- make_figures.py rebuilds the study figures and geometry/profile CSV summaries.
- Included CSV files contain compact input constraints and archived grid or derived results.

The TeX manuscript and compiled manuscript PDF are not included.

## Requirements

Python 3.10 or later is recommended. Install dependencies with:

    python -m pip install -r requirements.txt

## Reproduce calculations

From the repository root:

    python make_figures.py
    python run_global_torque_grid.py
    python test_stellar_gravity.py --thresholds-only
    python -m pytest -q

Running test_stellar_gravity.py without --thresholds-only recomputes the full stellar-geometry grid and overwrites stellar_gravity_grid.csv. The shorter threshold-only mode reads the archived grid and updates stellar_gravity_thresholds.csv. The plotting script writes figures under figures/ and updates geometry_series.csv and radial_profiles.csv.

The global-torque and stellar-gravity scripts write their corresponding grid CSVs and diagnostic plots or summaries in the repository root.

## Optional Cloudy calculations

The archived Balmer-line CSVs are processed outputs from Cloudy C17.03. Cloudy and its data files are external software and are not included. To rerun photoionization calculations, install Cloudy C17.03 and set:

- CLOUDY_RELEASE_DIR to the unpacked Cloudy release directory containing its data/ folder.
- CLOUDY_EXE to the Cloudy executable.

On Windows the executable may be named cloudy_c17.exe. Default paths are photoionization/c17.03 and photoionization/build/cloudy_c17.exe below the repository root. Run python run_blr_cloudy.py --help to list grid options. Analyze completed runs with python analyze_cloudy_balmer.py.

## Data provenance

observational_constraints.csv lists numerical constraints and literature sources. stellar_gravity_grid.csv and global_torque_grid.csv archive model sensitivity grids. The balmer_cloudy_*.csv files archive processed Cloudy slab outputs. Raw Cloudy input decks and output logs are not included. Figures can be regenerated from the archived grids and included solvers.

The study uses the recently discovered broad-line quasar EUCL J150452.291+625224.39 at redshift 8.129 as an observational benchmark. The paper describes model assumptions, caveats, and interpretation.

## Citation

Please cite the accompanying study when using these scripts or archived results. The manuscript is in preparation and is not included in this repository.
