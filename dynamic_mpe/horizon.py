"""An analytically specified oracle-variance study, separate from learning.

Actions are independent, take values in {-1, 1}, and have mean m=2p-1.
The rate-one jump kernel flips the current action. After perturbation time
 epsilon, the action mean is m exp(-2 epsilon), and the baseline score is

    H(a) = pi(-a)/pi(a) - 1 = -2 m a/(1+m a).

The bounded outcome at stage u is Y_u=prod_{j<=u} A_j. It depends on all
previous actions, but has a one-dimensional sufficient parity summary. This
is an exactly solvable calibration design, not evidence that arbitrary
full-history nuisance functions can be learned without structure.

For q_t(s,a)=E[Gamma_t | s,a], where Gamma_t=sum_{u=t}^T gamma^(u-t)Y_u,

    q_t = (prod_{j<=t} A_j) sum_{k=0}^{T-t} (gamma*m)^k,
    L_t q_t = -2 q_t,
    Theta_T = -2 sum_{u=1}^T u gamma^(u-1) m^u.

The oracle ASRW trajectory score is evaluated with these exact q,H,Lq.
Consequently this study measures the variance in the horizon proposition,
without neural-network error or a numerical policy-derivative reference.
Here Ymax=1, CL=2, and CH=2|m|/sqrt(1-m^2), independently of T. The bound is

    Var(psi*_T) <= (CL+2 CH)^2 (sum_{j=0}^{T-1} gamma^j)^3.

It is an upper bound, not a prediction of an exact cubic growth rate.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any, Sequence

import numpy as np


def _validate(p: float, gamma: float) -> None:
    if not 0 < p < 1:
        raise ValueError("p must lie strictly between 0 and 1.")
    if not 0 < gamma <= 1:
        raise ValueError("gamma must lie in (0, 1].")


def oracle_target(T: int, gamma: float = 1.0, p: float = 0.65) -> float:
    """Exact right policy derivative under simultaneous rate-one flips."""
    _validate(p, gamma)
    if T < 1:
        raise ValueError("T must be positive.")
    u = np.arange(1, T + 1, dtype=np.float64)
    return float(-2 * np.sum(u * gamma ** (u - 1) * (2 * p - 1) ** u))


def oracle_scores(actions: np.ndarray, gamma: float = 1.0,
                  p: float = 0.65) -> dict[str, np.ndarray]:
    """Evaluate exact oracle scores for a batch with shape (trajectories, T).

    ``direct`` and ``srw`` are included to check their expectations, while
    ``asrw`` is the score whose variance is bounded in the proposition.
    All arrays returned here use true nuisance functions, with no fitting.
    """
    _validate(p, gamma)
    actions = np.asarray(actions, dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] < 1:
        raise ValueError("actions must have shape (n, T) with T >= 1.")
    if not np.all((actions == -1) | (actions == 1)):
        raise ValueError("Every action must be -1 or 1.")
    n, T = actions.shape
    mean_action = 2 * p - 1
    outcomes = np.cumprod(actions, axis=1)
    returns = np.empty((n, T), dtype=np.float64)
    returns[:, -1] = outcomes[:, -1]
    continuation = np.empty(T, dtype=np.float64)
    continuation[-1] = 1
    for t in range(T - 2, -1, -1):
        returns[:, t] = outcomes[:, t] + gamma * returns[:, t + 1]
        continuation[t] = 1 + gamma * mean_action * continuation[t + 1]
    q = outcomes * continuation[None, :]
    policy_score = -2 * mean_action * actions / (1 + mean_action * actions)
    backward = -2 * q
    discount = gamma ** np.arange(T)
    return {
        "asrw": np.sum(discount * (backward + policy_score * (returns - q)), axis=1),
        "direct": np.sum(discount * backward, axis=1),
        "srw": np.sum(discount * policy_score * returns, axis=1),
    }


def variance_bound(T: int, gamma: float = 1.0, p: float = 0.65) -> float:
    _validate(p, gamma)
    if T < 1:
        raise ValueError("T must be positive.")
    mean_action = 2 * p - 1
    score_l2_bound = 2 * abs(mean_action) / np.sqrt(1 - mean_action ** 2)
    discount_sum = float(np.sum(gamma ** np.arange(T)))
    return float((2 + 2 * score_l2_bound) ** 2 * discount_sum ** 3)


def exact_oracle_moments(T: int, gamma: float = 1.0, p: float = 0.65) -> dict[str, Any]:
    """Enumerate small horizons to verify the target and variance formulas."""
    _validate(p, gamma)
    if not 1 <= T <= 18:
        raise ValueError("Exact enumeration is restricted to 1 <= T <= 18.")
    actions = np.asarray(list(product((-1.0, 1.0), repeat=T)))
    n_positive = np.sum(actions == 1, axis=1)
    probability = p ** n_positive * (1 - p) ** (T - n_positive)
    scores = oracle_scores(actions, gamma, p)
    target = oracle_target(T, gamma, p)
    output: dict[str, Any] = {"T": T, "gamma": gamma, "p": p,
                              "target": target, "variance_bound": variance_bound(T, gamma, p)}
    for method, score in scores.items():
        mean = float(np.dot(probability, score))
        variance = float(np.dot(probability, (score - mean) ** 2))
        output[f"{method}_mean"] = mean
        output[f"{method}_variance"] = variance
    return output


@dataclass
class _Moments:
    """Merge batch central moments without subtracting large raw moments."""
    n: int = 0
    mean: float = 0.0
    M2: float = 0.0
    M3: float = 0.0
    M4: float = 0.0

    def update(self, values: np.ndarray) -> None:
        nb = int(values.size)
        if nb == 0:
            return
        mean_b = float(np.mean(values))
        centered = values - mean_b
        m2b = float(np.sum(centered ** 2))
        m3b = float(np.sum(centered ** 3))
        m4b = float(np.sum(centered ** 4))
        if not self.n:
            self.n, self.mean, self.M2, self.M3, self.M4 = nb, mean_b, m2b, m3b, m4b
            return
        na, mean_a, m2a, m3a, m4a = self.n, self.mean, self.M2, self.M3, self.M4
        n = na + nb
        delta = mean_b - mean_a
        self.M4 = (m4a + m4b + delta ** 4 * na * nb * (na ** 2 - na * nb + nb ** 2) / n ** 3
                   + 6 * delta ** 2 * (na ** 2 * m2b + nb ** 2 * m2a) / n ** 2
                   + 4 * delta * (na * m3b - nb * m3a) / n)
        self.M3 = (m3a + m3b + delta ** 3 * na * nb * (na - nb) / n ** 2
                   + 3 * delta * (na * m2b - nb * m2a) / n)
        self.M2 = m2a + m2b + delta ** 2 * na * nb / n
        self.mean = mean_a + delta * nb / n
        self.n = n

    def result(self) -> dict[str, float]:
        variance = self.M2 / (self.n - 1)
        fourth = self.M4 / self.n
        variance_mc_variance = max(0, (fourth - ((self.n - 3) / (self.n - 1)) * variance ** 2) / self.n)
        return {"mean": self.mean, "mean_mcse": float(np.sqrt(variance / self.n)),
                "variance": float(variance), "variance_mcse": float(np.sqrt(variance_mc_variance))}


def run_oracle_horizon(horizons: Sequence[int], n_mc: int,
                       gammas: Sequence[float] = (1.0, 0.99), seed: int = 20261021,
                       batch_size: int = 10000, p: float = 0.65) -> list[dict[str, Any]]:
    """Estimate oracle variances using bounded-memory batched simulation.

    Horizons share action prefixes within each gamma, reducing unrelated
    Monte Carlo variation in the plotted horizon comparisons. The exact
    derivative is the reference, so these results have no reference OSE.
    Monte Carlo SEs for the oracle mean and variance are recorded explicitly.
    """
    horizons = sorted(set(int(T) for T in horizons))
    if not horizons or horizons[0] < 1 or n_mc < 2 or batch_size < 1:
        raise ValueError("Use nonempty positive horizons, n_mc >= 2, and batch_size >= 1.")
    for gamma in gammas:
        _validate(p, float(gamma))
    accumulator = {(float(gamma), T, method): _Moments()
                   for gamma in gammas for T in horizons for method in ("asrw", "direct", "srw")}
    rng = np.random.default_rng(seed)
    for start in range(0, n_mc, batch_size):
        count = min(batch_size, n_mc - start)
        actions = np.where(rng.random((count, max(horizons))) < p, 1.0, -1.0)
        for gamma in gammas:
            for T in horizons:
                scores = oracle_scores(actions[:, :T], float(gamma), p)
                for method, score in scores.items():
                    accumulator[(float(gamma), T, method)].update(score)
    mean_action = 2 * p - 1
    output = []
    for gamma in gammas:
        for T in horizons:
            discount_sum = float(np.sum(float(gamma) ** np.arange(T)))
            result = accumulator[(float(gamma), T, "asrw")].result()
            target = oracle_target(T, float(gamma), p)
            bound = variance_bound(T, float(gamma), p)
            row: dict[str, Any] = {
                "design": "binary_parity_oracle", "T": T, "gamma": float(gamma),
                "positive_action_probability": p,
                "n_mc": n_mc, "seed": seed, "exact_target": target,
                "oracle_mean": result["mean"], "oracle_mean_mcse": result["mean_mcse"],
                "oracle_variance": result["variance"], "oracle_variance_mcse": result["variance_mcse"],
                "variance_bound": bound, "variance_to_bound": result["variance"] / bound,
                "discount_sum": discount_sum,
                "variance_over_discount_sum_cubed": result["variance"] / discount_sum ** 3,
                "Y_max": 1.0, "C_L": 2.0,
                "C_H": float(2 * abs(mean_action) / np.sqrt(1 - mean_action ** 2)),
            }
            for method in ("direct", "srw"):
                alternative = accumulator[(float(gamma), T, method)].result()
                row[f"{method}_oracle_mean"] = alternative["mean"]
                row[f"{method}_oracle_variance"] = alternative["variance"]
            output.append(row)
    return output
