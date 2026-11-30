"""Batched reference derivatives with common random numbers and MC uncertainty.

A positive finite step approximates the right derivative, rather than defining
an exact ground truth. Step sensitivity and Monte Carlo errors are retained.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Callable, Iterable

import numpy as np

from .dgp import DGPConfig, simulate

ProgressCallback = Callable[[dict], None]


def _check_sampling(n_mc: int, batch_size: int) -> None:
    if isinstance(n_mc, bool) or not isinstance(n_mc, int) or n_mc < 2:
        raise ValueError("n_mc must be an integer of at least two.")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")


def compute_reference(
    config: DGPConfig,
    n_mc: int,
    seed: int,
    step: float = 0.0125,
    batch_size: int = 25000,
    steps: Iterable[float] | None = None,
    progress: ProgressCallback | None = None,
) -> dict:
    """Approximate ``J'(0+)`` by paired positive forward differences.

    A trajectory is simulated once per step and once at baseline, with the same
    exogenous random draws. The returned covariance is the covariance of the
    *mean* finite-difference estimates. It accounts for the dependence between
    the reported step-sensitivity comparisons.
    """
    _check_sampling(n_mc, batch_size)
    if not np.isfinite(step) or step <= 0:
        raise ValueError("step must be finite and positive.")
    step_array = np.asarray(sorted({float(step), *(float(x) for x in (() if steps is None else steps))}, reverse=True))
    if not np.all(np.isfinite(step_array)) or np.min(step_array) <= 0:
        raise ValueError("All reference steps must be finite and positive.")
    count = 0
    mean = np.zeros(len(step_array), dtype=float)
    second_moment = np.zeros((len(step_array), len(step_array)), dtype=float)
    batch_index = 0
    while count < n_mc:
        size = min(batch_size, n_mc - count)
        batch_seed = int(seed) + 2 * batch_index
        baseline = simulate(config, size, batch_seed, histories=False).returns[:, 0].astype(float)
        values = np.column_stack([
            (simulate(config, size, batch_seed, shift=float(epsilon), histories=False).returns[:, 0].astype(float) - baseline) / epsilon
            for epsilon in step_array
        ])
        within_mean = values.mean(axis=0)
        centered = values - within_mean
        delta = within_mean - mean
        second_moment += centered.T @ centered + np.outer(delta, delta) * (count * size / (count + size))
        mean += delta * size / (count + size)
        count += size
        batch_index += 1
        if progress is not None:
            progress({"phase": "reference", "completed": count, "total": n_mc, "fraction": count / n_mc})
    covariance = second_moment / (count - 1) / count
    selected = int(np.flatnonzero(step_array == float(step))[0])
    smallest = len(step_array) - 1
    rows = []
    for index, epsilon in enumerate(step_array):
        difference_variance = covariance[index, index] + covariance[smallest, smallest] - 2 * covariance[index, smallest]
        rows.append({
            "step": float(epsilon), "estimate": float(mean[index]),
            "mc_se": float(np.sqrt(max(covariance[index, index], 0.0))),
            "difference_to_smallest_step": float(mean[index] - mean[smallest]),
            "difference_mc_se": float(np.sqrt(max(difference_variance, 0.0))),
        })
    return {
        "estimate": float(mean[selected]), "mc_se": float(np.sqrt(max(covariance[selected, selected], 0.0))),
        "step": float(step), "n_mc": count, "seed": int(seed), "batch_size": batch_size,
        "method": "paired positive forward difference", "common_random_numbers": True,
        "dgp": asdict(config), "step_grid": rows, "covariance_of_means": covariance.tolist(),
        "note": "Monte Carlo uncertainty is reported separately from finite-step approximation error.",
    }


def baseline_score_reference(
    config: DGPConfig,
    n_mc: int,
    seed: int,
    batch_size: int = 25000,
    progress: ProgressCallback | None = None,
) -> dict:
    """Independent derivative check using exact policy scores, without fitted q.

    Its Monte Carlo standard error can exceed the paired finite-difference
    error. This calculation has no finite-step approximation, but is not a
    full-oracle ASRW estimator because it does not use action-value functions.
    """
    _check_sampling(n_mc, batch_size)
    count, mean, second_moment, batch_index = 0, 0.0, 0.0, 0
    weights = config.gamma ** np.arange(config.horizon)
    while count < n_mc:
        size = min(batch_size, n_mc - count)
        panel = simulate(config, size, int(seed) + 2 * batch_index, histories=False)
        values = np.sum(panel.oracle_scores * panel.returns * weights, axis=1)
        within_mean = float(values.mean())
        centered = values - within_mean
        delta = within_mean - mean
        second_moment += float(centered @ centered) + delta**2 * count * size / (count + size)
        mean += delta * size / (count + size)
        count += size
        batch_index += 1
        if progress is not None:
            progress({"phase": "score_reference", "completed": count, "total": n_mc, "fraction": count / n_mc})
    variance = second_moment / (count - 1)
    return {"estimate": mean, "mc_se": float(np.sqrt(variance / count)), "n_mc": count,
            "seed": int(seed), "batch_size": batch_size, "method": "baseline exact-score derivative",
            "contribution_variance": variance, "dgp": asdict(config)}


estimate_reference = compute_reference
