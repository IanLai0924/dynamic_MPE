# Replication code

For anonymous review, download [anonymous-code.zip](anonymous-code.zip).
It contains the complete cleaned code and saved data, including the large
results CSV that an anonymous mirror may be unable to display directly.

Code and saved results for the dynamic infinitesimal policy effect experiments.
The two designs are a hidden-state benchmark and a dynamic pricing simulator.
Both outcome and score learners receive the same full observed history and
current action. All data are simulated; no external dataset is needed.

Before installing, check a freshly extracted submission with the standard-library-only command:

```sh
python3 scripts/check_submission.py --manifest reproducibility/files.json
```

## Setup

Use Python 3.10 or later. From the extracted code directory:

```sh
python3 -m venv ../replication-env
source ../replication-env/bin/activate
python -m pip install -e .
```

On Windows, activate `..\replication-env\Scripts\activate` instead. The numerical-library
versions used for the saved results are in `requirements-validated.txt`.
For the notebooks, also install `jupyterlab`.

## Check the saved results and reproduce the figures

```sh
python scripts/verify_results.py
python scripts/render_manuscript_figures.py
python -m unittest discover -s tests -v
```

The figure command writes `rmse.pdf`, `horizon_feasible.pdf`,
`4estimators_boxplot.pdf`, and `4estimators_hist.pdf` to `results/`.
It reads the saved tables and does not train models or alter those tables.
The RMSE figure uses linear axes with a separate vertical range for each panel.

`tables/replication_estimates.csv` contains all 109,200 estimator records from
27,300 replications, including seeds, estimates, standard errors, and intervals.
`tables/simulation_summary.csv` contains the corresponding 156 summary rows.
The full training checkpoints are not included in this compact distribution.

## Rerun the experiments

Inspect the exact settings without running simulations:

```sh
python scripts/run_experiments.py --study all --plan
```

First check the installation with the small smoke configuration:

```sh
python scripts/run_experiments.py --study smoke --output runs --workers 1
```

Full manuscript runs:

```sh
python scripts/run_experiments.py --study benchmark --output runs --workers 4
python scripts/run_experiments.py --study pricing --output runs --workers 4
python scripts/run_experiments.py --study horizon --output runs --workers 4
```

- Benchmark: 24 configurations; 1,000 replications each; horizons 2, 3, 5, 10;
  sample sizes 1,000, 2,000, 5,000; covariate dimensions 5, 10; discount 0.99.
- Pricing: 500 replications; horizon 8; sample size 5,000; discount 0.99.
- Horizon study: 14 configurations; 200 replications each; horizons
  2, 3, 5, 10, 15, 20, 30; sample size 1,000; dimension 5; discounts 1 and 0.99.

Full runs are computationally intensive. Repeating the same command resumes
completed checkpoints without changing seeds. Use a new output directory if
you change settings or computational source. To run only an existing benchmark
horizon, add, for example, `--horizon 2`; its configuration IDs and seeds are
unchanged. The notebooks provide entry points to the same implementation.

For a live progress page, run this in a separate terminal during a study:

```sh
python -m dynamic_mpe serve --run-dir runs/benchmark --port 8765
```

Open `http://127.0.0.1:8765`. The page only reads progress files.
After all three full studies complete, export their results to a new directory
and regenerate the manuscript figures:

```sh
python scripts/export_results.py --runs runs --output reproduced-tables
python scripts/verify_results.py --tables reproduced-tables
python scripts/render_manuscript_figures.py --tables reproduced-tables --output reproduced-results
```

The exporter checks completeness, configurations, seeds, and source hashes, and
reads one checkpoint at a time. It refuses to overwrite bundled tables or a
nonempty destination. `python -m dynamic_mpe report --run-dir runs/benchmark`
also generates that study's diagnostic figures and numerical reports.

## Numerical implementation

The reference is a positive forward difference with step 0.0125, using
5,000,000 simulated trajectories for each benchmark reference distribution and
15,000,000 for pricing. Baseline and perturbed trajectories use the same random
draws. Step comparisons and independent exact-score checks are recorded in
`tables/reference_step_checks.csv` and `tables/reference_values.json`.
Monte Carlo standard errors do not bound the remaining finite-step error.

All four estimators share datasets and cross-fitting folds. Direct and both
ASRW versions use the same fitted outcome regressions; SRW and feasible ASRW use
the same learned scores. ASRW (oracle score) replaces only the learned score.
For pricing, the interior indicator is used in both the direct term and the
score-learning objective; endpoint observations remain in the squared penalty.
Standard errors use complete trajectory contributions.

The statistical implementation in `src/dynamic_mpe/` and the three manuscript
configuration files are unchanged from the completed runs.
`reproducibility/source_manifest.json` records their hashes;
`reproducibility/experiments.json` supplies the resolved settings and counts.
The notebook front ends and portable reporting scripts share this implementation.
