# Dynamic infinitesimal policy effects

Replication code for [Estimating Dynamic Infinitesimal Policy Effects under Sequential Unconfoundedness](https://arxiv.org/abs/2604.05639), by I-han Lai and Stefan Wager.

The experiments cover a hidden-state benchmark and a dynamic pricing simulator with unobserved customer heterogeneity and reference-price effects.

## Notebooks

- [T = 2](T%3D2%20.ipynb): hidden-state benchmark with two periods.
- [T = 3](T%3D3.ipynb): hidden-state benchmark with three periods.
- [T = 5](T%3D5.ipynb): hidden-state benchmark with five periods.
- [T = 10](T%3D10.ipynb): hidden-state benchmark with ten periods.
- [Horizon experiment](horizon.ipynb): the same benchmark design over horizons 2 through 30.
- [Dynamic pricing](simulator.ipynb): a bounded-price experiment with eight periods.

The notebooks contain imports, configuration, run cells, and results. They share the Python implementation below. Keep the repository together and open the notebooks from its root folder. The filename `T=2 .ipynb` includes a space before `.ipynb`.

## Code organization

- `dynamic_mpe/dgp/benchmark.py` and `pricing.py`: data-generating processes.
- `dynamic_mpe/networks.py`: neural-network architectures.
- `dynamic_mpe/training.py`: outcome-regression and score training.
- `dynamic_mpe/features.py`: observed-history covariates and operator masks.
- `dynamic_mpe/estimators.py`: cross-fitting and the four estimators.
- `dynamic_mpe/reference.py`: numerical reference values and step comparisons.
- `dynamic_mpe/runner.py`: replication jobs, progress, and checkpoints.
- `configs/`: the recorded experiment settings and seeds.
- `experiments.py`: notebook loading, execution, and result display.
- `scripts/render_manuscript_figures.py`: manuscript plotting functions.

## Setup

Use Python 3.11 or later:

```bash
git clone https://github.com/IanLai0924/dynamic_MPE.git
cd dynamic_MPE
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy scipy torch matplotlib jupyterlab
jupyter lab
```

On Windows, activate the environment with `.venv\Scripts\activate` instead. The numerical-library versions used for the completed experiments are recorded in `requirements-validated.txt`.

## Running the experiments

Run the import and configuration cells first, then the experiment cells you need, followed by the results cell. Run cells use the full paper settings and can take substantial time. `workers=1` runs one replication at a time; increase it for parallel CPU runs.

**Hidden-state benchmark.** Each fixed-horizon notebook contains six run cells for `n = 1000, 2000, 5000` and `p = 5, 10`. Each configuration uses 1,000 replications and five cross-fitting folds.

**Dynamic pricing.** Use `simulator.ipynb`: `T = 8`, `n = 5000`, 500 replications, and five folds. The results section also generates the pricing boxplot and histograms.

**Horizon experiment.** Use `horizon.ipynb`: `T = 2, 3, 5, 10, 15, 20, 30`, `n = 1000`, `p = 5`, discounts `1` and `0.99`, and 200 replications per configuration. This uses the same benchmark DGP.

The JSON files in `configs/` contain the complete settings. The notebooks load these files without changing configuration IDs or seeds. Models, training, data generation, and reference calculations are unchanged from the completed experiments.

For a quick installation check, run this reduced example from the repository folder:

```python
from copy import deepcopy
from dynamic_mpe.config import fingerprint
from experiments import load_study, run_experiment, show_results

suite, configurations = load_study("benchmark", horizon=2)
check = deepcopy(configurations[0])
check["sample_size"] = 40
check["replications"] = 2
check["folds"] = 2
check["training"].update(epochs_q=1, epochs_h=1, patience=1, batch_size=40)
check["reference"].update(n_mc=200, batch_size=100, steps=[0.0125])
check["config_id"] = "installation-check-" + fingerprint(
    {key: value for key, value in check.items() if key != "config_id"}
)
output_dir = "installation-check/" + check["config_id"]
status = run_experiment(suite, [check], output_dir, workers=1)
show_results(output_dir)
```

This check does not reproduce the paper's results. For changed settings, use a new output directory.

## Results

Each run saves estimates, tables, figures, and progress records in a separate directory under `results/`. Repeating a run with the same settings resumes completed replications. The horizon study writes to `results/horizon-study/`; pricing writes to `results/pricing/`.

The four estimators are Direct, SRW, ASRW, and ASRW with oracle score. Both nuisance learners use the same full observed history and current action. ASRW with oracle score retains the fitted outcome regression and replaces only the learned score.

The reference uses a right-sided finite difference with step `0.0125`, based on 5,000,000 simulated trajectories for each benchmark reference and 15,000,000 for pricing. Baseline and perturbed trajectories use the same random draws. The code also computes step comparisons and an independent exact-score check. For pricing, the shift is applied to the latent Gaussian price before clipping. Standard errors use complete trajectory contributions.

## Citation

```bibtex
@misc{lai2026dynamicmpe,
  title         = {Estimating Dynamic Infinitesimal Policy Effects under Sequential Unconfoundedness},
  author        = {Lai, I-han and Wager, Stefan},
  year          = {2026},
  eprint        = {2604.05639},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2604.05639}
}
```
