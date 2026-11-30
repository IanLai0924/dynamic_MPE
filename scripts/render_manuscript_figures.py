"""Recreate the four manuscript figures from the saved simulation tables.

This command reads completed results only. It does not generate trajectories,
train nuisance functions, or modify numerical results.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


METHODS = ("direct", "srw", "asrw", "asrw_oracle_score")
LABELS = ("Direct", "SRW", "ASRW", "ASRW (oracle score)")
COLORS = dict(zip(METHODS, ("#0072B2", "#E69F00", "#009E73", "#CC79A7")))
MARKERS = dict(zip(METHODS, ("o", "s", "^", "D")))
BENCHMARK_HORIZONS = (2, 3, 5, 10)
EXTENDED_HORIZONS = (2, 3, 5, 10, 15, 20, 30)

BENCHMARK_STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10.5,
    "mathtext.fontset": "dejavusans", "axes.labelsize": 11,
    "axes.titlesize": 11, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "axes.grid": True,
    "grid.color": "#B6BEC7", "grid.alpha": 0.32, "grid.linewidth": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": False,
}
OTHER_STYLE = {
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "axes.grid": True, "grid.alpha": 0.18,
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def finite_number(row: dict[str, str], key: str) -> float:
    value = float(row[key])
    require(math.isfinite(value), f"Nonfinite value in column {key}.")
    return value


def save_figure(fig, output: Path, name: str, *, dpi: int = 220) -> list[str]:
    filenames = []
    for suffix in ("pdf", "png"):
        filename = f"{name}.{suffix}"
        options = {"dpi": dpi}
        if suffix == "pdf":
            options["metadata"] = {
                "CreationDate": None, "ModDate": None, "Author": None,
                "Creator": "Reproducibility figure renderer",
            }
        fig.savefig(output / filename, bbox_inches="tight", **options)
        filenames.append(filename)
    plt.close(fig)
    return filenames


def check_rmse_mcse(row: dict[str, str]) -> None:
    total = finite_number(row, "rmse_mcse")
    conditional = finite_number(row, "rmse_conditional_mcse")
    reference = finite_number(row, "rmse_reference_mcse")
    require(min(total, conditional, reference) >= 0, "Negative Monte Carlo error.")
    require(math.isclose(total, math.hypot(conditional, reference),
                         rel_tol=1e-12, abs_tol=1e-15),
            "RMSE Monte Carlo error does not match its saved components.")


def benchmark_figure(rows: list[dict[str, str]], output: Path) -> dict:
    selected = [r for r in rows if r["study"] == "paper"
                and r["design"] == "benchmark" and r["method"] in METHODS]
    expected = {(p, n, t, m) for p in (5, 10) for n in (1000, 2000, 5000)
                for t in BENCHMARK_HORIZONS for m in METHODS}
    actual = [(int(r["p"]), int(r["n"]), int(r["T"]), r["method"])
              for r in selected]
    require(len(actual) == len(set(actual)) == 96 and set(actual) == expected,
            "The benchmark figure requires all 24 configurations and four methods.")
    require(all(float(r["gamma"]) == 0.99 and int(r["n_replications"]) == 1000
                and int(r["n_valid"]) == 1000 and int(r["n_failed"]) == 0
                for r in selected), "Unexpected benchmark replication counts or discount.")
    for row in selected:
        check_rmse_mcse(row)

    limits = {}
    with plt.rc_context(BENCHMARK_STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(8.0, 5.4), sharex=True, sharey=False)
        fig.subplots_adjust(left=0.085, right=0.985, bottom=0.135, top=0.865,
                            hspace=0.3, wspace=0.30)
        for i, p in enumerate((5, 10)):
            for j, n in enumerate((1000, 2000, 5000)):
                ax = axes[i, j]
                panel = [r for r in selected if int(r["p"]) == p and int(r["n"]) == n]
                upper = 1.12 * max(finite_number(r, "rmse")
                                   + 1.96 * finite_number(r, "rmse_mcse") for r in panel)
                require(all(0 <= float(r["rmse"]) - 1.96 * float(r["rmse_mcse"])
                            <= float(r["rmse"]) + 1.96 * float(r["rmse_mcse"]) < upper
                            for r in panel), "A benchmark error bar would be clipped.")
                limits[f"p={p},n={n}"] = [0.0, upper]
                for method, label in zip(METHODS, LABELS):
                    points = sorted((r for r in panel if r["method"] == method),
                                    key=lambda r: int(r["T"]))
                    ax.errorbar(
                        [int(r["T"]) for r in points], [float(r["rmse"]) for r in points],
                        yerr=[1.96 * float(r["rmse_mcse"]) for r in points],
                        label=label, color=COLORS[method], marker=MARKERS[method],
                        markersize=5.5 if method == "asrw_oracle_score" else 4.5,
                        markerfacecolor="none" if method == "asrw_oracle_score" else COLORS[method],
                        linestyle="--" if method == "asrw_oracle_score" else "-",
                        linewidth=1.4, elinewidth=0.9, capsize=2.3, capthick=0.85,
                        zorder=4 if method == "asrw_oracle_score" else 3)
                ax.set_title(rf"$p={p},\ n={n:,}$".replace(",000", "{,}000"), pad=7)
                ax.set_yscale("linear")
                ax.set_ylim(0, upper)
                ax.set_xlim(1.55, 10.45)
                ax.set_xticks(BENCHMARK_HORIZONS)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3,
                                                       steps=[1, 2, 2.5, 5, 10]))
                ax.tick_params(which="minor", length=0)
                ax.grid(False, which="minor")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.54, 0.985),
                   ncol=4, columnspacing=1.4, handlelength=2.5, fontsize=10.5)
        fig.supxlabel("Horizon $T$", x=0.54, y=0.028, fontsize=11)
        fig.supylabel("RMSE", x=0.010, y=0.49, fontsize=11)
        # This figure uses the final manuscript's panel-specific linear scales.
        filenames = []
        for suffix in ("pdf", "png"):
            filename = f"rmse.{suffix}"
            kwargs = {"dpi": 300} if suffix == "png" else {
                "metadata": {"CreationDate": None, "ModDate": None, "Author": None,
                             "Creator": "Reproducibility figure renderer"}}
            fig.savefig(output / filename, bbox_inches="tight", pad_inches=0.055, **kwargs)
            filenames.append(filename)
        plt.close(fig)
    return {"files": filenames, "configurations": 24, "points": 96,
            "vertical_scales": "linear, panel-specific, starting at zero",
            "panel_limits": limits, "all_error_bars_visible": True}


def horizon_figure(rows: list[dict[str, str]], output: Path) -> dict:
    selected = [r for r in rows if r["study"] == "horizon"
                and r["design"] == "benchmark" and r["method"] in METHODS]
    expected = {(g, t, m) for g in (1.0, 0.99) for t in EXTENDED_HORIZONS for m in METHODS}
    actual = [(float(r["gamma"]), int(r["T"]), r["method"]) for r in selected]
    require(len(actual) == len(set(actual)) == 56 and set(actual) == expected,
            "The horizon figure requires all 14 configurations and four methods.")
    require(all(int(r["n"]) == 1000 and int(r["p"]) == 5
                and int(r["n_replications"]) == int(r["n_valid"]) == 200
                and int(r["n_failed"]) == 0 for r in selected),
            "Unexpected horizon sample sizes or replication counts.")
    limits = {}
    for row in selected:
        check_rmse_mcse(row)
    with plt.rc_context(OTHER_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(9, 6.1), sharex="col")
        for column, gamma in enumerate((1.0, 0.99)):
            panel = [r for r in selected if float(r["gamma"]) == gamma]
            for method, label in zip(METHODS, LABELS):
                points = sorted((r for r in panel if r["method"] == method),
                                key=lambda r: int(r["T"]))
                for ax, metric, error in (
                        (axes[0, column], "rmse", "rmse_mcse"),
                        (axes[1, column], "empirical_sd", "empirical_sd_mcse")):
                    errors = [1.96 * finite_number(r, error) for r in points]
                    require(all(e >= 0 for e in errors), "Negative horizon Monte Carlo error.")
                    ax.errorbar([int(r["T"]) for r in points],
                                [finite_number(r, metric) for r in points], yerr=errors,
                                marker=MARKERS[method], markersize=4, linewidth=1.1,
                                color=COLORS[method], label=label, capsize=2)
            for ax, metric, error in (
                    (axes[0, column], "rmse", "rmse_mcse"),
                    (axes[1, column], "empirical_sd", "empirical_sd_mcse")):
                lower = [float(r[metric]) - 1.96 * float(r[error]) for r in panel]
                upper_values = [float(r[metric]) + 1.96 * float(r[error]) for r in panel]
                upper = 1.06 * max(upper_values)
                require(min(lower) >= 0 and max(upper_values) <= upper,
                        "A horizon error bar would be clipped.")
                ax.set_ylim(0, upper)
                limits[f"gamma={gamma:g},{metric}"] = [0.0, upper]
            axes[0, column].set_title(rf"$\gamma={gamma:g}$")
            axes[0, column].set_ylabel("RMSE")
            axes[1, column].set_ylabel("Empirical standard deviation")
            axes[1, column].set_xlabel("Horizon $T$")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=4,
                   bbox_to_anchor=(0.5, 1.03), frameon=False)
        fig.tight_layout()
        filenames = save_figure(fig, output, "horizon_feasible")
    return {"files": filenames, "configurations": 14, "points_per_metric": 56,
            "axis_limits": limits, "all_error_bars_visible": True}


def pricing_values(rows: list[dict[str, str]]) -> tuple[dict[str, np.ndarray], float]:
    selected = [r for r in rows if r["design"] == "pricing" and r["method"] in METHODS]
    require(len(selected) == 2000, "The pricing plots require 500 replications of four methods.")
    require(all(int(r["T"]) == 8 and int(r["n"]) == 5000
                and float(r["gamma"]) == 0.99 for r in selected),
            "Unexpected pricing horizon, sample size, or discount.")
    references = {finite_number(r, "reference_estimate") for r in selected}
    require(len(references) == 1, "Pricing replications have inconsistent reference values.")
    values = {}
    for method in METHODS:
        points = sorted((r for r in selected if r["method"] == method),
                        key=lambda r: int(r["replication"]))
        require(len(points) == 500 and [int(r["replication"]) for r in points] == list(range(500)),
                f"Pricing replications are incomplete or duplicated for {method}.")
        values[method] = np.asarray([finite_number(r, "estimate") for r in points])
    return values, references.pop()


def pricing_figures(values: dict[str, np.ndarray], reference: float, output: Path) -> dict:
    with plt.rc_context(OTHER_STYLE):
        fig, ax = plt.subplots(figsize=(8, 3.8))
        boxes = ax.boxplot([values[m] - reference for m in METHODS], showfliers=True,
                           patch_artist=True, flierprops={"markersize": 2.5, "alpha": 0.45})
        ax.set_xticks(range(1, len(METHODS) + 1), LABELS)
        for box, method in zip(boxes["boxes"], METHODS):
            box.set_facecolor(COLORS[method])
            box.set_alpha(0.45)
        ax.axhline(0, color="0.3", linestyle="--", linewidth=1)
        ax.set_ylabel("Estimate minus reference IPE")
        fig.tight_layout()
        box_files = save_figure(fig, output, "4estimators_boxplot")

        all_values = np.concatenate([*(values[m] for m in METHODS), [reference]])
        margin = max(0.05 * float(np.ptp(all_values)), 0.01)
        bins = np.linspace(float(all_values.min()) - margin,
                           float(all_values.max()) + margin, 41)
        fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.2), sharex=True, sharey=True)
        for ax, method, label in zip(axes.flat, METHODS, LABELS):
            ax.hist(values[method], bins=bins, density=True, color=COLORS[method],
                    alpha=0.65, edgecolor="white", linewidth=0.35)
            ax.axvline(reference, color="#D55E00", linestyle="--", linewidth=1.4)
            ax.axvline(float(values[method].mean()), color="black", linewidth=1.2)
            ax.set_title(label)
            ax.set_xlim(bins[0], bins[-1])
        for ax in axes[:, 0]:
            ax.set_ylabel("Density")
        for ax in axes[-1]:
            ax.set_xlabel("Estimated infinitesimal policy effect")
        fig.legend(handles=[
            Line2D([], [], color="#D55E00", linestyle="--", label="Numerical reference"),
            Line2D([], [], color="black", label="Replication mean")],
            loc="upper center", ncol=2, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        histogram_files = save_figure(fig, output, "4estimators_hist")
    return {"files": box_files + histogram_files, "replications_per_method": 500,
            "methods": list(METHODS), "reference_estimate": reference,
            "histogram_bins": 40,
            "replication_means": {m: float(values[m].mean()) for m in METHODS}}


def main() -> None:
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=repository / "tables",
                        help="Directory containing the saved summary and replication CSVs")
    parser.add_argument("--output", type=Path, default=repository / "results",
                        help="Destination for the four PDF/PNG figures and validation audit")
    args = parser.parse_args()
    inputs = [args.tables / "simulation_summary.csv", args.tables / "replication_estimates.csv"]
    for path in inputs:
        if not path.is_file():
            parser.error(f"Missing input table: {path.name}")
    before = {p.name: sha256(p) for p in inputs}
    summary, replications = [read_csv(p) for p in inputs]
    # Validate all replication values before creating any published figures.
    values, reference = pricing_values(replications)
    args.output.mkdir(parents=True, exist_ok=True)
    figures = {
        "benchmark": benchmark_figure(summary, args.output),
        "horizon": horizon_figure(summary, args.output),
        "pricing": pricing_figures(values, reference, args.output),
    }
    after = {p.name: sha256(p) for p in inputs}
    require(before == after, "A numerical input changed while rendering figures.")
    audit = {"inputs": before, "inputs_unchanged": True,
             "error_bars": "plus/minus 1.96 saved Monte Carlo standard errors",
             "figures": figures}
    # Basenames and numerical checks only: no local account paths enter this file.
    (args.output / "render_audit.json").write_text(json.dumps(audit, indent=2) + "\n",
                                                    encoding="utf-8")
    print(json.dumps({"figures": [f for item in figures.values() for f in item["files"]],
                      "inputs_unchanged": True}))


if __name__ == "__main__":
    main()
