# Nuclear-disc stellar-feeding models for EUCL J150452.291+625224.39

This repository contains the Python implementation and compact machine-readable grids used for nuclear-disc calculations in the accompanying study. The models test how stars formed in a self-gravitating gas disc change inflow when gas transport competes with star formation and wind loss. Two transport closures are provided: local stress-driven transport and a dimensionless global-torque prescription.

These are research models and sensitivity tests, not radiation-hydrodynamic simulations. The torque prescription is not calibrated as a universal transport law.

## Reproduce the revised Letter

Install the dependencies and run the following commands in the repository root:

    python -m pip install -r requirements.txt
    python run_stability_tests.py
    python make_figures.py

The driver evaluates 48 paired-geometry cases with the local ring model in model_feedback.py. In stability_tests.csv each row is a single integration. A stellar scale of zero denotes birth rings. A scale of 10 pc denotes a Plummer profile. The columns record final black hole mass in solar masses, luminosity relative to the observed value, Eddington ratio, gas and stellar budgets, and the fraction of stars formed above Q=2. The reference comparisons use 30 rings and a step of 0.025 Myr. Runs with a rising supply preserve the total delivered mass. The refinement experiment keeps the continuum transport coefficient and physical supply annulus fixed.

stability_profiles.csv contains occupied terminal rings. stability_history.csv gives 5 Myr samples and final values for the six constant-supply reference runs. The figure script reads all three tables and writes the radial, endpoint and history panels to figures/.

The earlier geometry and torque surveys remain available through test_stellar_gravity.py and run_global_torque_grid.py. The torque comparison uses different inner-boundary physics and is an exploratory calculation. Historical figure scripts can be retrieved from commit 0963c4a. Run python -m pytest -q for the torque regression suite.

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
