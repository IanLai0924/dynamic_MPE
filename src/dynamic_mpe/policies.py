"""Location-shift policies and their exact infinitesimal action operators.

The clipped Gaussian law has a Lebesgue density in the interior and point
masses at the two bounds. Endpoint scores differentiate those masses.
"""
from __future__ import annotations

import numpy as np
from scipy.special import log_ndtr


def _positive_scale(sigma: float) -> float:
    sigma = float(sigma)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("The policy standard deviation must be finite and positive.")
    return sigma


def gaussian_score(actions: np.ndarray, means: np.ndarray, sigma: float) -> np.ndarray:
    """Score for an additive change in the Gaussian policy mean."""
    sigma = _positive_scale(sigma)
    return (np.asarray(actions, dtype=float) - np.asarray(means, dtype=float)) / sigma**2


def clipped_gaussian_score(
    actions: np.ndarray,
    means: np.ndarray,
    sigma: float,
    lower: float,
    upper: float,
) -> np.ndarray:
    """Mean-shift score for ``clip(N(means,sigma**2),lower,upper)``.

    Boundary membership uses equality, rather than a numerical neighborhood:
    interior observations close to an endpoint remain interior observations.
    Log CDFs avoid underflow for low-probability endpoint masses.
    """
    sigma = _positive_scale(sigma)
    if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
        raise ValueError("Clipped Gaussian bounds must be finite and strictly ordered.")
    actions, means = np.broadcast_arrays(
        np.asarray(actions, dtype=float), np.asarray(means, dtype=float)
    )
    if np.any((actions < lower) | (actions > upper)):
        raise ValueError("An action lies outside the clipped policy's feasible space.")
    score = np.array((actions - means) / sigma**2, copy=True)
    low, high = actions == lower, actions == upper
    if np.any(low):
        z = (lower - means[low]) / sigma
        log_phi = -0.5 * z**2 - 0.5 * np.log(2 * np.pi)
        score[low] = -np.exp(log_phi - log_ndtr(z)) / sigma
    if np.any(high):
        z = (upper - means[high]) / sigma
        log_phi = -0.5 * z**2 - 0.5 * np.log(2 * np.pi)
        score[high] = np.exp(log_phi - log_ndtr(-z)) / sigma
    return score


def operator_mask(
    actions: np.ndarray, lower: float | np.ndarray = -np.inf, upper: float | np.ndarray = np.inf
) -> np.ndarray:
    """Multiplier of the action derivative in the backward operator.

    Gaussian shifts have multiplier one. For a latent Gaussian mean shift
    followed by clipping it is one in the strict interior and zero at atoms.
    """
    actions = np.asarray(actions)
    return ((actions > lower) & (actions < upper)).astype(np.float32)


# Explicit aliases for discoverability in research code.
oracle_score_gaussian = gaussian_score
oracle_score_clipped_gaussian = clipped_gaussian_score
