"""Common data contracts; the simulation and estimation layers share no globals."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

@dataclass
class TrajectoryBatch:
    design: str
    gamma: float
    actions: np.ndarray
    rewards: np.ndarray
    returns: np.ndarray
    histories: tuple[np.ndarray, ...]
    policy_features: tuple[np.ndarray, ...]
    policy_means: np.ndarray
    oracle_scores: np.ndarray
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray
    action_lower: float
    action_upper: float
    diagnostics: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.actions.shape[0]

    @property
    def horizon(self) -> int:
        return self.actions.shape[1]

    def validate(self) -> None:
        shape = self.actions.shape
        if len(shape) != 2 or min(shape) < 1:
            raise ValueError("Actions must have positive shape (trajectories, stages).")
        for name in ("rewards", "returns", "policy_means", "oracle_scores"):
            a = getattr(self, name)
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"Invalid {name}: expected finite values with shape {shape}.")
        if not np.isfinite(self.actions).all():
            raise ValueError("Actions must be finite.")
        for name in ("histories", "policy_features"):
            arrays = getattr(self, name)
            if arrays and (len(arrays) != self.horizon or any(x.ndim != 2 or x.shape[0] != self.n or not np.isfinite(x).all() for x in arrays)):
                raise ValueError(f"Invalid stage features in {name}.")
        if self.lower_bounds.shape != (self.horizon,) or self.upper_bounds.shape != (self.horizon,):
            raise ValueError("Return bounds must have one entry per stage.")
        if np.any(self.returns < self.lower_bounds[None, :] - 1e-5) or np.any(self.returns > self.upper_bounds[None, :] + 1e-5):
            raise ValueError("Cumulative returns exceed the stated stagewise bounds.")

@dataclass
class FitResult:
    contributions: dict[str, np.ndarray]
    fold_ids: np.ndarray
    diagnostics: list[dict]
    elapsed_seconds: float
