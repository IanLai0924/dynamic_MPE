"""Data-generating processes and a common simulation interface."""
from __future__ import annotations

from typing import TYPE_CHECKING

from .benchmark import BenchmarkDGP, simulate_benchmark
from .pricing import PricingDGP, simulate_pricing

if TYPE_CHECKING:
    from ..data import TrajectoryBatch

DGPConfig = BenchmarkDGP | PricingDGP
DESIGNS = {"benchmark": BenchmarkDGP, "pricing": PricingDGP}


def build_dgp(design: str, parameters: dict | None = None) -> DGPConfig:
    """Construct a validated design; misspelled parameter names raise errors."""
    try:
        constructor = DESIGNS[design]
    except KeyError as exc:
        raise ValueError(f"Unknown design {design!r}; choose one of {tuple(DESIGNS)}.") from exc
    return constructor(**(parameters or {}))


def simulate(
    config: DGPConfig, n: int, seed: int, shift: float = 0.0, histories: bool = True
) -> TrajectoryBatch:
    """Simulate independent trajectories along a nonnegative mean-shift path.

    Reusing a seed at different shifts reuses every exogenous random draw.
    ``histories=False`` avoids allocating the growing observed-history matrices.
    Policy means and oracle scores refer to the simulated policy, including its
    shift. Nuisance estimation in the experiments uses baseline samples only.
    """
    if isinstance(config, BenchmarkDGP):
        return simulate_benchmark(config, n, seed, shift, histories)
    if isinstance(config, PricingDGP):
        return simulate_pricing(config, n, seed, shift, histories)
    raise TypeError(f"Unsupported DGP configuration: {type(config).__name__}")


__all__ = ["BenchmarkDGP", "PricingDGP", "DGPConfig", "DESIGNS", "build_dgp", "simulate"]
