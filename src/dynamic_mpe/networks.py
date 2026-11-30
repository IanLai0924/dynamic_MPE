"""Small neural networks shared by regression and Riesz estimation.

Importing this module does not select a device, change random seeds, or
configure logging. Those choices belong to the experiment configuration.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn


def activation(name: str) -> nn.Module:
    """Return a smooth activation when action derivatives are required."""
    choices = {
        "silu": nn.SiLU,
        "tanh": nn.Tanh,
        "gelu": nn.GELU,
        "softplus": nn.Softplus,
    }
    try:
        return choices[name.lower()]()
    except KeyError as exc:
        raise ValueError(f"Unsupported activation {name!r}; choose {tuple(choices)}") from exc


class ScalarMLP(nn.Module):
    """Scalar regression network with an optional linear component.

    A linear component lets the same network represent affine policy scores
    without requiring a nonlinear approximation. It uses only training data.
    """

    def __init__(
        self,
        input_dimension: int,
        hidden_width: int = 64,
        depth: int = 2,
        activation_name: str = "silu",
        dropout: float = 0.0,
        linear_skip: bool = True,
    ) -> None:
        super().__init__()
        if input_dimension < 1 or hidden_width < 1 or depth < 0:
            raise ValueError("Network dimensions must be positive, with depth >= 0")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must lie in [0, 1)")
        layers: list[nn.Module] = []
        current = input_dimension
        for _ in range(depth):
            layers.extend([nn.Linear(current, hidden_width), activation(activation_name)])
            if dropout:
                layers.append(nn.Dropout(dropout))
            current = hidden_width
        layers.append(nn.Linear(current, 1))
        self.nonlinear = nn.Sequential(*layers)
        self.linear = nn.Linear(input_dimension, 1, bias=False) if linear_skip and depth else None

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        result = self.nonlinear(features)
        if self.linear is not None:
            result = result + self.linear(features)
        return result.squeeze(-1)


def build_network(input_dimension: int, config: Mapping) -> ScalarMLP:
    return ScalarMLP(
        input_dimension=input_dimension,
        hidden_width=int(config.get("hidden_width", 64)),
        depth=int(config.get("depth", 2)),
        activation_name=str(config.get("activation", "silu")),
        dropout=float(config.get("dropout", 0.0)),
        linear_skip=bool(config.get("linear_skip", True)),
    )
