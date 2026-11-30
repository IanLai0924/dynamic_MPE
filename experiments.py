"""Notebook entry points for the recorded benchmark, pricing, and horizon experiments."""
from __future__ import annotations

import json
from pathlib import Path

from dynamic_mpe.config import expand_suite
from dynamic_mpe.reporting import METHOD_LABELS
from dynamic_mpe.runner import load_records, run_suite


ROOT = Path(__file__).resolve().parent
STUDIES = {
    "benchmark": "shared_history_benchmark.json",
    "pricing": "shared_history_pricing.json",
    "horizon": "shared_history_horizon.json",
}


def load_study(study, horizon=None):
    """Expand the recorded suite before selecting a horizon, retaining its IDs and seeds."""
    if study not in STUDIES:
        raise ValueError("Choose benchmark, pricing, or horizon.")
    suite, configurations = expand_suite(ROOT / "configs" / STUDIES[study])
    if horizon is not None:
        configurations = [configuration for configuration in configurations
                          if configuration["dgp"]["horizon"] == horizon]
    if not configurations:
        raise ValueError("No recorded configuration has that horizon.")
    return suite, configurations


def show_settings(configurations):
    """Show the experiment grid and its principal learning and reference settings."""
    print(" T      n   p  gamma     R  configuration")
    for configuration in configurations:
        dgp = configuration["dgp"]
        print(f"{dgp['horizon']:2} {configuration['sample_size']:6} "
              f"{dgp.get('dimension', 6):3} {dgp['gamma']:6g} "
              f"{configuration['replications']:5}  {configuration['config_id']}")
    first = configurations[0]
    training_keys = ("epochs_q", "epochs_h", "batch_size", "learning_rate_q",
                     "learning_rate_h", "patience")
    settings = {
        "q_model": first["q_model"], "h_model": first["h_model"],
        "training": {key: first["training"][key] for key in training_keys},
        "features": first["features"], "folds": first["folds"],
        "seed": first["seed"], "reference": first["reference"],
    }
    for name, value in settings.items():
        print(f"{name}: {json.dumps(value, sort_keys=True)}")
    print("All resolved settings remain available in configurations.")


def run_experiment(suite, configurations, output_dir, workers=1):
    """Run or resume the selected recorded configurations without changing their settings."""
    status = run_suite(suite, configurations, Path(output_dir), workers=workers)
    print(f"Saved outputs: {Path(output_dir).resolve()}")
    if status["failed"]:
        raise RuntimeError(f"{status['failed']} replications failed; inspect progress.json and checkpoints.")
    return status


def show_results(output_dir):
    """Display the saved summary; no fitting or numerical recalculation."""
    rows = json.loads((Path(output_dir) / "summary.json").read_text())
    previous = None
    for row in rows:
        identity = (row["T"], row["n"], row["p"], row["gamma"])
        if identity != previous:
            print(f"\nT={identity[0]}, n={identity[1]}, p={identity[2]}, gamma={identity[3]}")
            print("Estimator                  Bias       RMSE    Emp. SD   Mean SE  Coverage")
            previous = identity
        values = [row.get(key) for key in
                  ("bias", "rmse", "empirical_sd", "mean_se", "coverage")]
        formatted = [f"{value:9.4f}" if value is not None else "      n/a" for value in values]
        label = METHOD_LABELS.get(row["method"], row["method"])
        print(f"{label:<24}" + " ".join(formatted))
    return rows


def pricing_plots(output_dir, configuration):
    """Create the pricing boxplot and histograms from completed saved estimates."""
    import numpy as np
    from scripts.render_manuscript_figures import METHODS, pricing_figures

    output_dir = Path(output_dir)
    records = load_records(output_dir, configuration, compact=True)
    if len(records) != configuration["replications"] or any(
            record.get("state") != "completed" for record in records):
        raise ValueError("Pricing plots require all planned replications to be completed.")
    values = {method: np.asarray([record["methods"][method]["estimate"] for record in records])
              for method in METHODS}
    reference_path = output_dir / "configurations" / configuration["config_id"] / "reference.json"
    reference = json.loads(reference_path.read_text())["estimate"]
    destination = output_dir / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    result = pricing_figures(values, reference, destination)
    print(f"Pricing figures: {destination.resolve()}")
    return result
