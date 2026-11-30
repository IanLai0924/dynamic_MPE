"""Latent-reference dynamic pricing design, with an observed-history policy.

Latent willingness to pay, updating speeds, reference prices, and tastes affect
customer responses. They are deliberately absent from returned policy inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import expit

from ..policies import clipped_gaussian_score

if TYPE_CHECKING:
    from ..data import TrajectoryBatch


@dataclass(frozen=True)
class PricingDGP:
    horizon: int = 8
    gamma: float = 0.99
    p_min: float = 1.0
    p_max: float = 10.0
    sigma_price: float = 0.70
    sigma_wtp: float = 1.00
    alpha_min: float = 0.72
    alpha_max: float = 0.97
    alpha_scale: float = 1.10
    r0_mean: float = 5.20
    r0_std: float = 0.85
    hidden_ref_wtp_loading: float = 0.60
    hidden_ref_init_noise: float = 0.35
    hidden_ref_noise: float = 0.12
    initial_taste_wtp_loading: float = 0.35
    initial_taste_noise: float = 0.25
    mu_intercept: float = 2.90
    mu_last_price: float = 0.25
    mu_avg_price: float = 0.18
    mu_last_revenue: float = 0.28
    mu_avg_revenue: float = 0.18
    mu_gap: float = 0.15
    mu_gap_scale: float = 2.0
    mu_sin: float = 0.18
    mu_cos: float = -0.10
    mu_target_revenue: float = 2.70
    mu_revenue_scale: float = 2.20
    mu_margin_from_boundary: float = 0.55
    beta0: float = 2.00
    beta_price: float = -0.72
    beta_ref: float = 0.78
    beta_gap2: float = 0.18
    beta_season: float = 0.20
    beta_price_nonlin: float = 0.14
    price_sensitivity_wtp_loading: float = -0.22
    reference_sensitivity_heterogeneity: float = 1.60
    season_sin_loading: float = 0.90
    season_cos_loading: float = -0.50
    season_period: float | None = None
    latent_state_persistence: float = 0.88
    latent_state_noise: float = 0.22
    latent_state_loading: float = 0.40

    def __post_init__(self) -> None:
        if isinstance(self.horizon, bool) or not isinstance(self.horizon, int) or self.horizon < 1:
            raise ValueError("horizon must be a positive integer.")
        if not 0 <= self.gamma <= 1:
            raise ValueError("gamma must lie in [0,1].")
        for name, value in self.__dict__.items():
            if value is not None and not np.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        if not 0 <= self.p_min < self.p_max:
            raise ValueError("Pricing requires 0 <= p_min < p_max.")
        if self.sigma_price <= 0 or self.mu_revenue_scale <= 0 or self.mu_gap_scale <= 0:
            raise ValueError("Policy and normalization scales must be positive.")
        if not 0 <= self.alpha_min < self.alpha_max <= 1:
            raise ValueError("Reference updating speeds require 0 <= alpha_min < alpha_max <= 1.")
        if not 0 <= self.mu_margin_from_boundary <= (self.p_max - self.p_min) / 2:
            raise ValueError("mu_margin_from_boundary must fit within the price interval.")
        if self.season_period is not None and self.season_period <= 0:
            raise ValueError("season_period must be positive or None.")
        for name in ("sigma_wtp", "r0_std", "hidden_ref_init_noise", "hidden_ref_noise", "initial_taste_noise", "latent_state_noise"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative.")


def simulate_pricing(
    config: PricingDGP, n: int, seed: int, shift: float = 0.0, histories: bool = True
) -> TrajectoryBatch:
    from ..data import TrajectoryBatch

    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer.")
    if not np.isfinite(shift) or shift < 0:
        raise ValueError("The policy path is defined for finite nonnegative shifts.")
    rng = np.random.default_rng(seed)
    horizon = config.horizon
    willingness = config.sigma_wtp * rng.standard_normal(size=(n, 1))
    alpha = config.alpha_min + (config.alpha_max - config.alpha_min) * expit(config.alpha_scale * rng.standard_normal(size=(n, 1)))
    alpha_mid = 0.5 * (config.alpha_min + config.alpha_max)
    reference = np.clip(config.r0_mean + config.r0_std * rng.standard_normal(size=(n, 1))
                        + config.hidden_ref_wtp_loading * willingness
                        + config.hidden_ref_init_noise * rng.standard_normal(size=(n, 1)), config.p_min, config.p_max)
    taste = config.initial_taste_wtp_loading * willingness + config.initial_taste_noise * rng.standard_normal(size=(n, 1))
    previous_price = np.full((n, 1), config.r0_mean)
    average_price = previous_price.copy()
    previous_revenue = np.zeros((n, 1))
    average_revenue = np.zeros((n, 1))
    actions = np.empty((n, horizon), dtype=float)
    rewards = np.empty_like(actions)
    means = np.empty_like(actions)
    scores = np.empty_like(actions)
    history_buffer = np.empty((n, horizon * 8 - 2), dtype=np.float32) if histories else None
    history_arrays, policy_arrays = [], []
    period = config.season_period if config.season_period is not None else horizon
    price_sensitivity = config.beta_price * np.exp(config.price_sensitivity_wtp_loading * willingness)
    reference_sensitivity = config.beta_ref * (1.0 + config.reference_sensitivity_heterogeneity * (alpha - alpha_mid) / (config.alpha_max - config.alpha_min))
    for stage in range(horizon):
        t = stage + 1
        sin_t, cos_t = np.sin(2 * np.pi * t / period), np.cos(2 * np.pi * t / period)
        sin_array, cos_array = np.full((n, 1), sin_t), np.full((n, 1), cos_t)
        if histories:
            observed = np.hstack((previous_price, average_price, previous_revenue, average_revenue, sin_array, cos_array)).astype(np.float32)
            offset = stage * 8
            history_buffer[:, offset:offset + 6] = observed
            history_arrays.append(history_buffer[:, :offset + 6])
            policy_arrays.append(observed)
        normalized_previous_revenue = np.tanh((previous_revenue - config.mu_target_revenue) / config.mu_revenue_scale)
        normalized_average_revenue = np.tanh((average_revenue - config.mu_target_revenue) / config.mu_revenue_scale)
        gap = np.tanh((previous_price - average_price) / config.mu_gap_scale)
        mean = np.clip(config.mu_intercept + config.mu_last_price * previous_price + config.mu_avg_price * average_price
                       + config.mu_last_revenue * normalized_previous_revenue + config.mu_avg_revenue * normalized_average_revenue
                       + config.mu_gap * gap + config.mu_sin * sin_array + config.mu_cos * cos_array,
                       config.p_min + config.mu_margin_from_boundary, config.p_max - config.mu_margin_from_boundary)
        raw_action = mean + shift + config.sigma_price * rng.standard_normal(size=(n, 1))
        action = np.clip(raw_action, config.p_min, config.p_max)
        demand_logit = (config.beta0 + willingness + taste
                        + config.beta_season * (config.season_sin_loading * sin_array + config.season_cos_loading * cos_array)
                        + price_sensitivity * action + reference_sensitivity * (reference - action)
                        - config.beta_gap2 * (action - reference)**2 + config.beta_price_nonlin * np.sin(action - reference))
        purchase = (rng.random(size=(n, 1)) < expit(demand_logit)).astype(float)
        reward = action * purchase
        actions[:, stage] = action[:, 0]
        rewards[:, stage] = reward[:, 0]
        means[:, stage] = (mean + shift)[:, 0]
        scores[:, stage] = clipped_gaussian_score(action[:, 0], (mean + shift)[:, 0], config.sigma_price, config.p_min, config.p_max)
        if histories and stage + 1 < horizon:
            history_buffer[:, offset + 6] = action[:, 0]
            history_buffer[:, offset + 7] = reward[:, 0]
        # The final unused transition is retained to preserve the original RNG law.
        reference = np.clip(alpha * reference + (1 - alpha) * action + config.hidden_ref_noise * rng.standard_normal(size=(n, 1)), config.p_min, config.p_max)
        taste = config.latent_state_persistence * taste + config.latent_state_loading * purchase + config.latent_state_noise * rng.standard_normal(size=(n, 1))
        previous_price, previous_revenue = action, reward
        average_price = ((t - 1) * average_price + action) / t
        average_revenue = ((t - 1) * average_revenue + reward) / t
    returns = np.empty_like(rewards)
    returns[:, -1] = rewards[:, -1]
    for stage in range(horizon - 2, -1, -1):
        returns[:, stage] = rewards[:, stage] + config.gamma * returns[:, stage + 1]
    remaining_discount = np.cumsum(config.gamma ** np.arange(horizon, dtype=float))[::-1]
    return TrajectoryBatch(
        design="pricing", gamma=config.gamma, actions=actions, rewards=rewards, returns=returns,
        action_lower=config.p_min, action_upper=config.p_max,
        histories=tuple(history_arrays), policy_features=tuple(policy_arrays), policy_means=means, oracle_scores=scores,
        lower_bounds=np.zeros(horizon), upper_bounds=config.p_max * remaining_discount,
        diagnostics={"action_lower": config.p_min, "action_upper": config.p_max, "sigma_action": config.sigma_price,
                     "lower_endpoint_counts": np.sum(actions == config.p_min, axis=0).tolist(),
                     "upper_endpoint_counts": np.sum(actions == config.p_max, axis=0).tolist(),
                     "history_dimensions": [a.shape[1] for a in history_arrays], "season_period": float(period)},
    )
