"""Regression and variational Riesz learning with exact action derivatives."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
import time

import numpy as np
import torch
from torch import nn

from .features import FeatureScaler
from .networks import build_network


Progress = Callable[[dict], None] | None


@dataclass
class FittedFunction:
    network: nn.Module
    scaler: FeatureScaler
    response_center: float = 0.0
    response_scale: float = 1.0
    device: str = "cpu"


def value_and_action_derivative(
    network: nn.Module,
    features: torch.Tensor,
    action_scale: float,
    *,
    response_center: float = 0.0,
    response_scale: float = 1.0,
    lower: torch.Tensor | float | None = None,
    upper: torch.Tensor | float | None = None,
    create_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiate in the original action coordinate, with history fixed.

    Output bounds are applied before differentiation. The derivative of a
    clipped prediction is therefore zero where that prediction is clipped.
    """
    action = features[:, :1].detach().clone().requires_grad_(True)
    prediction = response_center + response_scale * network(
        torch.cat((action, features[:, 1:]), dim=1)
    )
    if lower is not None:
        prediction = torch.maximum(prediction, torch.as_tensor(lower, device=features.device))
    if upper is not None:
        prediction = torch.minimum(prediction, torch.as_tensor(upper, device=features.device))
    derivative = torch.autograd.grad(
        prediction.sum(), action, create_graph=create_graph, retain_graph=create_graph,
        allow_unused=True,
    )[0]
    if derivative is None:
        derivative = torch.zeros_like(action)
    return prediction, derivative.squeeze(-1) / action_scale


def riesz_loss(
    network: nn.Module,
    features: torch.Tensor,
    mask: torch.Tensor,
    action_scale: float,
    *,
    create_graph: bool = True,
) -> torch.Tensor:
    """E[h² - 2 Lh]. Endpoint observations retain their h² penalty."""
    value, derivative = value_and_action_derivative(
        network, features, action_scale, create_graph=create_graph
    )
    return (value.square() - 2.0 * mask * derivative).mean()


def _split_groups(groups: np.ndarray, fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if not 0 <= fraction < 1:
        raise ValueError("val_fraction must lie in [0, 1)")
    unique = np.unique(groups)
    if len(unique) < 3 or fraction == 0:
        return np.arange(len(groups)), np.empty(0, dtype=int)
    rng = np.random.default_rng(seed)
    validation_count = min(len(unique) - 2, max(1, round(len(unique) * fraction)))
    validation_groups = rng.permutation(unique)[:validation_count]
    validation = np.isin(groups, validation_groups)
    return np.flatnonzero(~validation), np.flatnonzero(validation)


def _snapshot(network: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().clone() for name, value in network.state_dict().items()}


def fit_function(
    features: np.ndarray,
    *,
    kind: str,
    groups: np.ndarray,
    model_config: Mapping,
    training_config: Mapping,
    seed: int,
    targets: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
    progress: Progress = None,
    context: Mapping | None = None,
) -> tuple[FittedFunction, dict]:
    """Fit one stage model or a pooled model, splitting by trajectory.

    The scaler uses the outer training fold only. Response normalization
    uses the inner training rows. Early stopping uses prediction MSE for q
    and the actual variational objective for h. No oracle score is used.
    """
    if kind not in {"q", "h"}:
        raise ValueError("kind must be 'q' or 'h'")
    if kind == "q" and (targets is None or lower is None or upper is None):
        raise ValueError("q fitting requires targets and known return bounds")
    if kind == "h" and mask is None:
        raise ValueError("h fitting requires the action-operator mask")
    started = time.monotonic()
    device = str(training_config.get("device", "cpu"))
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    train_rows, validation_rows = _split_groups(
        np.asarray(groups), float(training_config.get("val_fraction", 0.15)), seed
    )
    scaler = FeatureScaler.fit(features)
    x = torch.as_tensor(scaler.transform(features), device=device)
    train_index = torch.as_tensor(train_rows, dtype=torch.long, device=device)
    validation_index = torch.as_tensor(validation_rows, dtype=torch.long, device=device)
    y = None if targets is None else torch.as_tensor(targets, dtype=torch.float32, device=device)
    masks = None if mask is None else torch.as_tensor(mask, dtype=torch.float32, device=device)
    lower_tensor = None if lower is None else torch.as_tensor(lower, dtype=torch.float32, device=device)
    upper_tensor = None if upper is None else torch.as_tensor(upper, dtype=torch.float32, device=device)
    center = float(np.mean(targets[train_rows])) if kind == "q" else 0.0
    scale = max(float(np.std(targets[train_rows])), 1e-3) if kind == "q" else 1.0
    cuda_devices = [torch.device(device).index or 0] if device.startswith("cuda") else []
    epochs = int(training_config.get(f"epochs_{kind}", 120))
    batch_size = int(training_config.get("batch_size", 512))
    prediction_batch_size = int(training_config.get("prediction_batch_size", 4096))
    patience = int(training_config.get("patience", 15))
    min_delta = float(training_config.get("min_delta", 1e-6))
    if epochs < 1 or batch_size < 1 or prediction_batch_size < 1 or patience < 1:
        raise ValueError("Epochs, batch sizes, and patience must be positive")

    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        network = build_network(features.shape[1], model_config).to(device)
        optimizer = torch.optim.AdamW(
            network.parameters(),
            lr=float(training_config.get(f"learning_rate_{kind}", 1e-3)),
            weight_decay=float(training_config.get(f"weight_decay_{kind}", 1e-4)),
        )

        def loss(rows: torch.Tensor, backward: bool) -> torch.Tensor:
            if kind == "h":
                return riesz_loss(network, x[rows], masks[rows], scaler.action_scale,
                                  create_graph=backward)
            prediction = center + scale * network(x[rows])
            prediction = torch.maximum(prediction, lower_tensor[rows])
            prediction = torch.minimum(prediction, upper_tensor[rows])
            return ((prediction - y[rows]) / scale).square().mean()

        def evaluate(rows: torch.Tensor) -> float:
            total = 0.0
            for offset in range(0, len(rows), prediction_batch_size):
                selected = rows[offset:offset + prediction_batch_size]
                # The validation Riesz objective still needs an action derivative.
                with torch.set_grad_enabled(kind == "h"):
                    total += float(loss(selected, False).detach()) * len(selected)
            return total / len(rows)

        best_loss = math.inf
        best_state = None
        best_epoch = 0
        stale = 0
        history: list[dict] = []
        event_context = dict(context or {})
        for epoch in range(1, epochs + 1):
            network.train()
            order = train_index[torch.randperm(len(train_index), device=device)]
            training_loss = 0.0
            for offset in range(0, len(order), batch_size):
                selected = order[offset:offset + batch_size]
                optimizer.zero_grad(set_to_none=True)
                objective = loss(selected, True)
                if not torch.isfinite(objective):
                    raise FloatingPointError(f"Nonfinite {kind} training objective at epoch {epoch}")
                objective.backward()
                clip = training_config.get("grad_clip", 5.0)
                if clip is not None:
                    nn.utils.clip_grad_norm_(network.parameters(), float(clip))
                optimizer.step()
                training_loss += float(objective.detach()) * len(selected)
            training_loss /= len(order)
            network.eval()
            validation_loss = evaluate(validation_index) if len(validation_index) else evaluate(train_index)
            record = {"epoch": epoch, "training_loss": training_loss,
                      "validation_loss": validation_loss}
            history.append(record)
            if not math.isfinite(validation_loss):
                raise FloatingPointError(f"Nonfinite {kind} validation objective at epoch {epoch}")
            if validation_loss < best_loss - min_delta:
                best_loss, best_epoch, stale = validation_loss, epoch, 0
                best_state = _snapshot(network)
            else:
                stale += 1
            if progress and (epoch == 1 or epoch % 10 == 0 or stale >= patience or epoch == epochs):
                progress({**event_context, "phase": "training", "nuisance": kind,
                          "epoch": epoch, "epochs": epochs, **record})
            if len(validation_index) and stale >= patience:
                break
        if best_state is not None:
            network.load_state_dict(best_state)
        network.eval()

    fitted = FittedFunction(network, scaler, center, scale, device)
    diagnostics = {
        **dict(context or {}), "nuisance": kind, "seed": seed,
        "training_rows": len(train_rows), "validation_rows": len(validation_rows),
        "training_trajectories": int(len(np.unique(groups[train_rows]))),
        "validation_trajectories": int(len(np.unique(groups[validation_rows]))),
        "input_dimension": int(features.shape[1]),
        "parameters": sum(parameter.numel() for parameter in network.parameters()),
        "epochs_run": len(history), "best_epoch": best_epoch,
        "best_validation_loss": best_loss, "history": history,
        "response_center": center, "response_scale": scale,
        "elapsed_seconds": time.monotonic() - started,
    }
    return fitted, diagnostics


def predict_function(
    fitted: FittedFunction,
    features: np.ndarray,
    *,
    batch_size: int = 4096,
    derivative: bool = False,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    values = np.empty(len(features), dtype=np.float64)
    derivatives = np.empty(len(features), dtype=np.float64) if derivative else None
    scaled = fitted.scaler.transform(features)
    fitted.network.eval()
    for offset in range(0, len(features), batch_size):
        stop = min(offset + batch_size, len(features))
        x = torch.as_tensor(scaled[offset:stop], device=fitted.device)
        lo = None if lower is None else torch.as_tensor(lower[offset:stop], device=fitted.device)
        hi = None if upper is None else torch.as_tensor(upper[offset:stop], device=fitted.device)
        with torch.set_grad_enabled(derivative):
            if derivative:
                value, gradient = value_and_action_derivative(
                    fitted.network, x, fitted.scaler.action_scale,
                    response_center=fitted.response_center, response_scale=fitted.response_scale,
                    lower=lo, upper=hi,
                )
                derivatives[offset:stop] = gradient.detach().cpu().numpy()
            else:
                value = fitted.response_center + fitted.response_scale * fitted.network(x)
                if lo is not None:
                    value = torch.maximum(value, lo)
                if hi is not None:
                    value = torch.minimum(value, hi)
        values[offset:stop] = value.detach().cpu().numpy()
    return values, derivatives
