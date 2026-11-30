"""Publication figures from saved summaries; no refitting or selective filtering.

Every observed configuration is retained. Error bars display 1.96 Monte
Carlo SEs, not within-replication estimator standard errors. Numerical
reference sampling error is included where available; finite-difference
step sensitivity is assessed separately in the reference diagnostics.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .reporting import METHODS, METHOD_LABELS

COLORS = {"direct": "#0072B2", "srw": "#E69F00", "asrw": "#009E73",
          "asrw_oracle_score": "#CC79A7"}
MARKERS = {"direct": "o", "srw": "s", "asrw": "^", "asrw_oracle_score": "D"}


def _pyplot():
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    return plt


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _horizon(row: Mapping[str, Any]) -> float:
    return _number(row.get("T", row.get("horizon")))


def _panel_key(row: Mapping[str, Any], panel_keys: Sequence[str]) -> tuple[Any, ...]:
    return tuple(row.get(key) for key in panel_keys)


def _title(key: tuple[Any, ...], names: Sequence[str]) -> str:
    labels = {"gamma": r"$\gamma$", "n": "$n$", "p": "$p$"}
    return ", ".join(str(value) if name == "design" else f"{labels.get(name, name)}={value}"
                     for name, value in zip(names, key) if value is not None)


def _save(fig, output: Path, name: str) -> list[Path]:
    paths = [output / f"{name}.png", output / f"{name}.pdf"]
    fig.savefig(paths[0], dpi=220, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    return paths


def plot_performance(summary_rows: Sequence[Mapping[str, Any]], output_dir: str | Path, *,
                     comparison_rows: Sequence[Mapping[str, Any]] | None = None,
                     panel_keys: Sequence[str] = ("design", "n", "p", "gamma")) -> dict[str, list[Path]]:
    """Plot bias, RMSE, empirical SD, mean SE, coverage, and paired relative RMSE.

    Rows must summarize separate configurations rather than pooled simulation
    replications. Each panel fixes design, n, p, and gamma by default, so changes
    in sample size are not mistaken for changes in horizon. Missing estimates
    remain gaps, and failures are counted beneath the relevant panel.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if not summary_rows:
        return {}
    keys = sorted({_panel_key(row, panel_keys) for row in summary_rows}, key=str)
    ncols = min(3, len(keys))
    nrows = int(np.ceil(len(keys) / ncols))
    plt = _pyplot()
    results: dict[str, list[Path]] = {}
    metrics = [
        ("bias", "bias_mcse", "Bias", None),
        ("rmse", "rmse_mcse", "RMSE", 0),
        ("empirical_sd", "empirical_sd_mcse", "Empirical standard deviation", 0),
        ("mean_se", "mean_se_mcse", "Mean estimated standard error", 0),
        ("coverage", "coverage_mcse", "Empirical coverage", 0),
    ]
    for metric, error, label in (("mean_elapsed_seconds", "mean_elapsed_seconds_mcse", "Mean replication time (seconds)"),
                                  ("score_heldout_rmse", "score_heldout_rmse_mcse", "Held-out policy-score RMSE")):
        if any(row.get(metric) is not None for row in summary_rows):
            metrics.append((metric, error, label, 0))
    style = {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
             "axes.grid": True, "grid.alpha": .2, "pdf.fonttype": 42,
             "ps.fonttype": 42, "legend.frameon": False}
    with plt.rc_context(style):
        for metric, error, label, ymin in metrics:
            fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.4 * nrows),
                                     squeeze=False)
            all_handles, all_labels = [], []
            for ax, key in zip(axes.flat, keys):
                panel = [row for row in summary_rows if _panel_key(row, panel_keys) == key]
                horizon_values = sorted({_horizon(row) for row in panel if np.isfinite(_horizon(row))})
                failure_count = 0
                for method in METHODS:
                    rows = sorted((row for row in panel if row.get("method") == method), key=_horizon)
                    if not rows:
                        continue
                    x = np.asarray([_horizon(row) for row in rows])
                    y = np.asarray([_number(row.get(metric)) for row in rows])
                    e = np.asarray([_number(row.get(error)) for row in rows])
                    # Undefined MCSEs are drawn as points without invented error bars.
                    valid = np.isfinite(x) & np.isfinite(y)
                    handle, = ax.plot(x, y, color=COLORS[method], marker=MARKERS[method],
                                      linewidth=1.4, markersize=4, label=METHOD_LABELS[method])
                    valid_error = valid & np.isfinite(e)
                    if metric == "coverage":
                        mc_low = np.asarray([_number(row.get("coverage_mc_lower")) for row in rows])
                        mc_high = np.asarray([_number(row.get("coverage_mc_upper")) for row in rows])
                        valid_error = valid & np.isfinite(mc_low) & np.isfinite(mc_high)
                        if np.any(valid_error):
                            ax.errorbar(x[valid_error], y[valid_error],
                                        yerr=np.maximum(0., np.stack((y[valid_error] - mc_low[valid_error],
                                                                    mc_high[valid_error] - y[valid_error]))),
                                        fmt="none", ecolor=COLORS[method], capsize=2, linewidth=.9)
                    elif np.any(valid_error):
                        ax.errorbar(x[valid_error], y[valid_error], yerr=1.96 * e[valid_error],
                                    fmt="none", ecolor=COLORS[method], capsize=2, linewidth=.9)
                    if metric == "coverage":
                        low = np.asarray([_number(row.get("coverage_reference_sensitivity_min")) for row in rows])
                        high = np.asarray([_number(row.get("coverage_reference_sensitivity_max")) for row in rows])
                        if np.any(np.isfinite(low) & np.isfinite(high) & (high > low)):
                            ax.fill_between(x, low, high, color=COLORS[method], alpha=.08)
                    if METHOD_LABELS[method] not in all_labels:
                        all_handles.append(handle)
                        all_labels.append(METHOD_LABELS[method])
                    failed = np.asarray([int(row.get("n_failed_intervals" if metric in ("coverage", "mean_se")
                                                               else "n_failed", 0) or 0) for row in rows])
                    failure_count += int(np.sum(failed))
                    for horizon in x[failed > 0]:
                        ax.plot(horizon, .02, marker="x", color=COLORS[method],
                                transform=ax.get_xaxis_transform(), clip_on=False)
                if metric == "coverage":
                    ax.axhline(.95, color=".35", linestyle="--", linewidth=.9)
                    ax.set_ylim(0, 1.03)
                elif metric == "bias":
                    ax.axhline(0, color=".35", linestyle="--", linewidth=.9)
                elif ymin is not None:
                    ax.set_ylim(bottom=ymin)
                if horizon_values and len(horizon_values) <= 12:
                    ax.set_xticks(horizon_values)
                ax.set_xlabel("Horizon $T$")
                ax.set_ylabel(label)
                ax.set_title(_title(key, panel_keys), fontsize=10)
                replication_counts = sorted({int(row.get("n_replications", 0) or 0) for row in panel})
                replication_label = str(replication_counts[0]) if len(replication_counts) == 1 else f"{replication_counts[0]}--{replication_counts[-1]}"
                planned = sorted({int(row.get("planned_replications", 0) or 0) for row in panel})
                planned_label = f" / {planned[0]} planned" if len(planned) == 1 and planned[0] else ""
                ax.text(.98, .02, f"R={replication_label}{planned_label}",
                        ha="right", transform=ax.transAxes, fontsize=7, color=".3")
                if failure_count:
                    ax.text(.02, .98, f"Failed method-replications: {failure_count}",
                            transform=ax.transAxes, va="top", fontsize=8, color=".3")
            for ax in list(axes.flat)[len(keys):]:
                ax.set_visible(False)
            fig.legend(all_handles, all_labels, loc="upper center", ncol=min(4, len(all_labels)),
                       bbox_to_anchor=(.5, 1.025))
            caption = "Error bars: 1.96 Monte Carlo SEs. Crosses mark configurations with failed replications."
            if metric == "coverage":
                caption = "Error bars: 95% Wilson Monte Carlo intervals. Shading: reference MC sensitivity. Crosses mark failed replications."
            elif metric in ("bias", "rmse"):
                caption += " Reference MC uncertainty included; discretization error excluded."
            fig.text(.5, -.012, caption, ha="center", fontsize=8)
            fig.tight_layout(rect=(0, 0, 1, .96))
            results[metric] = _save(fig, output, f"{metric}_by_horizon")
            plt.close(fig)
        if comparison_rows:
            results["relative_rmse"] = _plot_relative_rmse(comparison_rows, output, panel_keys, plt)
    return results


def _plot_relative_rmse(rows: Sequence[Mapping[str, Any]], output: Path,
                        panel_keys: Sequence[str], plt) -> list[Path]:
    keys = sorted({_panel_key(row, panel_keys) for row in rows}, key=str)
    ncols, nrows = min(3, len(keys)), int(np.ceil(len(keys) / min(3, len(keys))))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.4 * nrows), squeeze=False)
    handles, labels = [], []
    for ax, key in zip(axes.flat, keys):
        panel = [row for row in rows if _panel_key(row, panel_keys) == key]
        for comparator in ("direct", "srw"):
            selected = sorted((row for row in panel if row.get("comparator") == comparator), key=_horizon)
            if not selected:
                continue
            x = np.asarray([_horizon(row) for row in selected])
            y = np.asarray([_number(row.get("relative_rmse")) for row in selected])
            e = np.asarray([_number(row.get("relative_rmse_mcse")) for row in selected])
            label = f"ASRW / {METHOD_LABELS[comparator]}"
            handle, = ax.plot(x, y, color=COLORS[comparator], marker=MARKERS[comparator], label=label)
            valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(e)
            ax.errorbar(x[valid], y[valid], yerr=1.96 * e[valid], fmt="none",
                        ecolor=COLORS[comparator], capsize=2)
            if label not in labels:
                handles.append(handle)
                labels.append(label)
            unpaired = sum(int(row.get("n_unpaired", 0) or 0) for row in selected)
            if unpaired:
                ax.text(.02, .98 - .06 * (comparator == "srw"), f"{label}: {unpaired} unavailable pairs",
                        transform=ax.transAxes, va="top", fontsize=8)
        ax.axhline(1, color=".35", linestyle="--", linewidth=.9)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Horizon $T$")
        ax.set_ylabel("Paired relative RMSE")
        ax.set_title(_title(key, panel_keys), fontsize=10)
    for ax in list(axes.flat)[len(keys):]:
        ax.set_visible(False)
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.025))
    fig.text(.5, -.012, "Values below 1 favor ASRW. Error bars: 1.96 paired Monte Carlo SEs, including reference MC uncertainty.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, .96))
    paths = _save(fig, output, "relative_rmse_by_horizon")
    plt.close(fig)
    return paths


def plot_oracle_horizon(rows: Sequence[Mapping[str, Any]], output_dir: str | Path) -> list[Path]:
    """Compare exact-nuisance oracle variance with the proposition's upper bound."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if not rows:
        return []
    plt = _pyplot()
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .2, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
        for j, gamma in enumerate(sorted({float(row["gamma"]) for row in rows}, reverse=True)):
            selected = sorted((row for row in rows if float(row["gamma"]) == gamma), key=_horizon)
            x = np.asarray([_horizon(row) for row in selected])
            y = np.asarray([_number(row.get("oracle_variance")) for row in selected])
            e = np.asarray([_number(row.get("oracle_variance_mcse")) for row in selected])
            bound = np.asarray([_number(row.get("variance_bound")) for row in selected])
            discount_sum = np.asarray([_number(row.get("discount_sum")) for row in selected])
            color = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")[j % 4]
            label = rf"$\gamma={gamma:g}$"
            axes[0].plot(x, y, marker="o", color=color, label=label + ": oracle variance")
            axes[0].fill_between(x, np.maximum(y - 1.96 * e, np.finfo(float).tiny),
                                 y + 1.96 * e, color=color, alpha=.15)
            axes[0].plot(x, bound, color=color, linestyle="--", label=label + ": upper bound")
            axes[1].plot(x, y / discount_sum ** 3, marker="o", color=color, label=label)
            axes[1].fill_between(x, np.maximum(y - 1.96 * e, 0) / discount_sum ** 3,
                                 (y + 1.96 * e) / discount_sum ** 3, color=color, alpha=.15)
            axes[1].plot(x, bound / discount_sum ** 3, color=color, linestyle="--")
        axes[0].set_xscale("log")
        axes[0].set_yscale("log")
        axes[0].set_ylabel(r"$\operatorname{Var}(\psi_T^\star)$")
        axes[0].set_title("Oracle trajectory-score variance")
        axes[1].set_ylabel(r"$\operatorname{Var}(\psi_T^\star)/(\sum_{j=0}^{T-1}\gamma^j)^3$")
        axes[1].set_title("Variance relative to the horizon factor")
        for ax in axes:
            ax.set_xlabel("Horizon $T$")
            ax.legend(fontsize=8)
        fig.text(.5, -.015, "Exact nuisance functions and target. Shading: 1.96 Monte Carlo SEs. Dashed curves are upper bounds, not fitted growth rates.",
                 ha="center", fontsize=8)
        fig.tight_layout()
        paths = _save(fig, output, "oracle_variance_by_horizon")
        plt.close(fig)
    return paths
