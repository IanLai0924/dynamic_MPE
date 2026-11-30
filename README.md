# Dynamic infinitesimal policy effects

Replication code for [Estimating Dynamic Infinitesimal Policy Effects under Sequential Unconfoundedness](https://arxiv.org/abs/2604.05639), by I-han Lai and Stefan Wager.

The notebooks study how small changes to a dynamic policy affect long-term welfare. They cover a hidden-state benchmark and a dynamic pricing experiment with unobserved customer heterogeneity and reference-price effects.

## Notebooks

- [T = 2](T%3D2%20.ipynb): hidden-state benchmark with two periods.
- [T = 3](T%3D3.ipynb): hidden-state benchmark with three periods.
- [T = 5](T%3D5.ipynb): hidden-state benchmark with five periods.
- [T = 10 and horizon experiment](T%3D10.ipynb): fixed-horizon benchmark with ten periods, followed by the horizon experiment with T up to 30.
- [Dynamic pricing](simulator.ipynb): a bounded-price experiment with eight periods.

Each notebook is self-contained and generates its own simulated data. Run its first code cell to load the implementation and experiment settings; this cell does not start simulations. The remaining code cells run the selected experiments. The filename `T=2 .ipynb` includes a space before `.ipynb`.

## Setup

Use Python 3.11 or later:

```bash
git clone https://github.com/IanLai0924/dynamic_MPE.git
cd dynamic_MPE
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy scipy torch matplotlib jupyterlab
jupyter lab "T=2 .ipynb"
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

## Running the experiments

**Hidden-state benchmark.** Each horizon notebook has six run cells, covering sample sizes `n = 1000, 2000, 5000` and covariate dimensions `p = 5, 10`. Each configuration uses 1,000 replications and five cross-fitting folds. Run only the cells you need, for example:

```python
out = run_configuration(n=1000, p=5, workers=1)
```

**Dynamic pricing.** Open `simulator.ipynb` and run the implementation cell, followed by the experiment cell. The supplied configuration uses `T = 8`, `n = 5000`, 500 replications, and five folds:

```python
out = run_pricing(workers=1)
```

**Horizon experiment.** Open [T=10.ipynb](T%3D10.ipynb), run the first implementation cell, then go to the **Horizon experiment** section at the end and run its code cell. The six fixed-horizon benchmark run cells in between can be skipped. The horizon cell calls:

```python
out = run_horizon_study(workers=1)
```

This uses the same benchmark design, with `T = 2, 3, 5, 10, 15, 20, 30`, `n = 1000`, `p = 5`, discounts `1` and `0.99`, and 200 replications per configuration.

Horizon summaries and figures are saved under `results/horizon-study/`. The first implementation cell of each other benchmark notebook also defines `run_horizon_study`.

The run cells use the full paper settings and can take substantial time. For a quick installation check, load the first cell and run this separate, reduced configuration:

```python
from copy import deepcopy
from dynamic_mpe.config import fingerprint

check = deepcopy(CONFIGURATIONS[0])
check["sample_size"] = 40
check["replications"] = 2
check["folds"] = 2
check["training"].update(epochs_q=1, epochs_h=1, patience=1, batch_size=40)
check["reference"].update(n_mc=200, batch_size=100, steps=[0.0125])
check["config_id"] = "installation-check-" + fingerprint(
    {key: value for key, value in check.items() if key != "config_id"}
)

out = run_suite(SUITE, [check], "installation-check/" + check["config_id"], workers=1)
```

This check does not reproduce the paper's results. To change the full-run settings, edit the corresponding entry in `CONFIGURATIONS` and use a new output directory. The default runs use CPU; `workers` controls the number of independent replication processes.

Results, tables, progress records, and figures are saved under `results/` by default. Each run has a separate directory. Repeating a command with the same settings resumes its completed replications. Pass `output_dir` to choose another location.

## Estimators and implementation

The experiments compare Direct, SRW, ASRW, and ASRW with oracle score. The last comparator uses the same fitted outcome regressions as feasible ASRW and replaces only the learned score.

Both nuisance learners use the same full observed history and current action. The benchmark uses two-hidden-layer networks of widths 128 for the outcome regression and 96 for the score. Pricing pools stages and uses widths 128, with two hidden layers for the outcome regression and three for the score. The embedded settings also specify the training parameters and seeds.

The reference uses a right-sided finite difference with step `0.0125`, based on 5,000,000 simulated trajectories for each benchmark reference and 15,000,000 for pricing. Baseline and perturbed trajectories use the same random draws. The code also computes step comparisons and an independent exact-score check. For pricing, the shift is applied to the latent Gaussian price before clipping; the estimator uses the corresponding interior derivative and endpoint scores. Standard errors are computed from complete trajectory contributions.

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
