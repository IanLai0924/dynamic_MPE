"""Training-only feature scaling and optional pooling across stages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .policies import operator_mask as action_operator_mask

if TYPE_CHECKING:
    from .data import TrajectoryBatch


@dataclass(frozen=True)
class FeatureScaler:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, features: np.ndarray) -> "FeatureScaler":
        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2 or not len(features):
            raise ValueError("Features must be a nonempty matrix")
        if not np.isfinite(features).all():
            raise ValueError("Features contain nonfinite values")
        return cls(
            mean=features.mean(axis=0, dtype=np.float64).astype(np.float32),
            scale=np.maximum(features.std(axis=0, dtype=np.float64), 1e-6).astype(np.float32),
        )

    @property
    def action_scale(self) -> float:
        return float(self.scale[0])

    def transform(self, features: np.ndarray) -> np.ndarray:
        return np.asarray((np.asarray(features, dtype=np.float32) - self.mean) / self.scale,
                          dtype=np.float32)


def history_features(batch: "TrajectoryBatch", stage: int, kind: str) -> np.ndarray:
    if kind == "full_history":
        values = batch.histories[stage]
    elif kind == "policy_summary":
        values = batch.policy_features[stage]
    else:
        raise ValueError("Feature kind must be 'full_history' or 'policy_summary'")
    values = np.asarray(values, dtype=np.float32)
    return values.reshape(batch.n, -1)


def stage_features(
    batch: "TrajectoryBatch", stage: int, kind: str, *, pooled: bool = False
) -> np.ndarray:
    """Place current action first, holding all other features fixed in L_t.

    Pooled histories are padded on the right. Their missing-coordinate mask
    and stage indicators distinguish structural padding from observed zeros.
    """
    state = history_features(batch, stage, kind)
    action = np.asarray(batch.actions[:, stage], dtype=np.float32).reshape(-1, 1)
    if not pooled:
        return np.concatenate((action, state), axis=1)
    width = max(history_features(batch, t, kind).shape[1] for t in range(batch.horizon))
    padded = np.zeros((batch.n, width), dtype=np.float32)
    observed = np.zeros_like(padded)
    padded[:, :state.shape[1]] = state
    observed[:, :state.shape[1]] = 1.0
    stage_indicator = np.zeros((batch.n, batch.horizon), dtype=np.float32)
    stage_indicator[:, stage] = 1.0
    return np.concatenate((action, padded, observed, stage_indicator), axis=1)


def operator_mask(batch: "TrajectoryBatch", stage: int) -> np.ndarray:
    """The clipped latent-location operator vanishes at both price bounds."""
    return action_operator_mask(batch.actions[:, stage], batch.action_lower, batch.action_upper)


def return_bounds(batch: "TrajectoryBatch", stage: int) -> tuple[float, float]:
    """Use DGP-known bounds, never the observed extrema of a sample."""
    return (float(batch.lower_bounds[stage]), float(batch.upper_bounds[stage]))
