"""Hidden-regime Gaussian-action benchmark used in the manuscript.

All policy inputs are observed before the action. Hidden states affect
responses and transitions, but are never returned as training features.
Defaults preserve the original experimental law.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..policies import gaussian_score

if TYPE_CHECKING:
    from ..data import TrajectoryBatch


@dataclass(frozen=True)
class BenchmarkDGP:
    horizon: int = 3
    dimension: int = 5
    gamma: float = 0.99
    sigma_A: float = 1.0
    initial_hidden_loading: float = 0.75
    initial_observation_noise: float = 0.60
    initial_hidden_plus_probability: float = 0.50
    policy_intercept: float = 0.10
    policy_state: float = 0.35
    policy_previous_action: float = 0.15
    initial_previous_action: float = 0.0
    rho_X: float = 0.65
    beta_A_to_X: float = 0.20
    sigma_X: float = 1.00
    hidden_drift: float = 0.85
    hidden_intercept: float = 0.00
    hidden_persistence: float = 1.00
    hidden_x_effect: float = 0.80
    loading_decay: float = 0.50
    reward_intercept: float = 1.00
    reward_state: float = 1.00
    reward_action: float = 1.25
    reward_hidden: float = 0.75
    reward_action_hidden: float = 0.50
    sigma_R: float = 1.00
    reward_clip: float = 10.0

    def __post_init__(self) -> None:
        for name in ("horizon", "dimension"):
            if isinstance(getattr(self, name), bool) or not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if not 0 <= self.gamma <= 1:
            raise ValueError("gamma must lie in [0,1].")
        for name, value in self.__dict__.items():
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        if self.sigma_A <= 0 or self.reward_clip <= 0:
            raise ValueError("sigma_A and reward_clip must be positive.")
        if min(self.initial_observation_noise, self.sigma_X, self.sigma_R) < 0:
            raise ValueError("Noise scales must be nonnegative.")
        if not 0 <= self.initial_hidden_plus_probability <= 1:
            raise ValueError("initial_hidden_plus_probability must lie in [0,1].")


def simulate_benchmark(
    config: BenchmarkDGP, n: int, seed: int, shift: float = 0.0, histories: bool = True
) -> TrajectoryBatch:
    from ..data import TrajectoryBatch

    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer.")
    if not np.isfinite(shift) or shift < 0:
        raise ValueError("The policy path is defined for finite nonnegative shifts.")
    rng = np.random.default_rng(seed)
    horizon, dimension = config.horizon, config.dimension
    loadings = 1.0 / np.arange(1, dimension + 1, dtype=np.float32) ** config.loading_decay
    loadings = (loadings / np.linalg.norm(loadings)).reshape(1, -1)
    # Retain the original equal-probability generator and its random draw order.
    if config.initial_hidden_plus_probability == 0.5:
        hidden = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(n, 1))
    else:
        hidden = np.where(rng.uniform(size=(n, 1)) < config.initial_hidden_plus_probability, 1.0, -1.0).astype(np.float32)
    state = (
        config.initial_hidden_loading * hidden * loadings
        + config.initial_observation_noise * rng.normal(size=(n, dimension)).astype(np.float32)
    ).astype(np.float32)
    actions = np.empty((n, horizon), dtype=np.float32)
    rewards = np.empty_like(actions)
    means = np.empty_like(actions)
    history_buffer = np.empty((n, horizon * (dimension + 2) - 2), dtype=np.float32) if histories else None
    history_arrays, policy_arrays = [], []
    previous_action = np.full((n, 1), config.initial_previous_action, dtype=np.float32)
    for stage in range(horizon):
        xbar = state.mean(axis=1, keepdims=True)
        if histories:
            offset = stage * (dimension + 2)
            history_buffer[:, offset:offset + dimension] = state
            history_arrays.append(history_buffer[:, :offset + dimension])
            policy_arrays.append(np.hstack((xbar, previous_action)).astype(np.float32))
        mean = config.policy_intercept + config.policy_state * xbar + config.policy_previous_action * previous_action
        action = mean + shift + config.sigma_A * rng.normal(size=(n, 1)).astype(np.float32)
        signal = (config.reward_intercept + config.reward_state * xbar + config.reward_action * action
                  + config.reward_hidden * hidden + config.reward_action_hidden * action * hidden)
        reward = np.clip(signal + config.sigma_R * rng.normal(size=(n, 1)).astype(np.float32),
                         -config.reward_clip, config.reward_clip).astype(np.float32)
        actions[:, stage] = action[:, 0]
        rewards[:, stage] = reward[:, 0]
        means[:, stage] = (mean + shift)[:, 0]
        if stage + 1 < horizon:
            if histories:
                history_buffer[:, offset + dimension] = action[:, 0]
                history_buffer[:, offset + dimension + 1] = reward[:, 0]
            logits = config.hidden_intercept + config.hidden_persistence * hidden + config.hidden_x_effect * xbar
            probability = 1.0 / (1.0 + np.exp(-logits))
            next_hidden = np.where(rng.uniform(size=(n, 1)).astype(np.float32) < probability, 1.0, -1.0).astype(np.float32)
            state = (config.rho_X * state + config.beta_A_to_X * action + config.hidden_drift * hidden * loadings
                     + config.sigma_X * rng.normal(size=(n, dimension)).astype(np.float32)).astype(np.float32)
            hidden = next_hidden
        previous_action = action
    returns = np.empty_like(rewards)
    returns[:, -1] = rewards[:, -1]
    for stage in range(horizon - 2, -1, -1):
        returns[:, stage] = rewards[:, stage] + config.gamma * returns[:, stage + 1]
    remaining_discount = np.cumsum(config.gamma ** np.arange(horizon, dtype=float))[::-1]
    return TrajectoryBatch(
        design="benchmark", gamma=config.gamma, actions=actions, rewards=rewards, returns=returns,
        action_lower=-np.inf, action_upper=np.inf,
        histories=tuple(history_arrays), policy_features=tuple(policy_arrays), policy_means=means,
        oracle_scores=gaussian_score(actions, means, config.sigma_A),
        lower_bounds=-config.reward_clip * remaining_discount,
        upper_bounds=config.reward_clip * remaining_discount,
        diagnostics={"sigma_action": config.sigma_A,
                     "dimension": dimension, "history_dimensions": [a.shape[1] for a in history_arrays]},
    )
