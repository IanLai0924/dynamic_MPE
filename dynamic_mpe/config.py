"""Validated JSON suites and deterministic expansion of experiment grids."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import hashlib
import itertools
import json
from pathlib import Path

DEFAULTS = {
    "sample_size": 1000,
    "replications": 100,
    "folds": 5,
    "seed": 20261021,
    "q_model": {"hidden_width": 64, "depth": 2, "activation": "silu", "dropout": 0.0, "linear_skip": True},
    "h_model": {"hidden_width": 48, "depth": 2, "activation": "silu", "dropout": 0.0, "linear_skip": True},
    "training": {
        "epochs_q": 120, "epochs_h": 120, "batch_size": 512,
        "learning_rate_q": 0.001, "learning_rate_h": 0.001,
        "weight_decay_q": 0.0001, "weight_decay_h": 0.0001,
        "patience": 15, "val_fraction": 0.15, "grad_clip": 5.0,
        "prediction_batch_size": 4096, "device": "cpu", "torch_threads": 1, "min_delta": 1e-6,
    },
    "features": {"q": "full_history", "score": "full_history", "pool_stages": False},
    "reference": {
        "method": "forward", "step": 0.0125, "n_mc": 5000000,
        "seed": 1000999, "batch_size": 25000,
        "steps": [0.1, 0.05, 0.025, 0.0125], "oracle_check": True,
    },
    "save_contributions": True,
}


def merge(base: dict, update: dict) -> dict:
    result = deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def set_path(obj: dict, path: str, value) -> None:
    pieces = path.split(".")
    target = obj
    for piece in pieces[:-1]:
        target = target.setdefault(piece, {})
        if not isinstance(target, dict):
            raise ValueError(f"Cannot set nested configuration {path}.")
    target[pieces[-1]] = value


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(obj, length: int = 12) -> str:
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()[:length]


def seed_for(seed: int, *labels) -> int:
    payload = canonical_json([int(seed), *labels])
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:4], "big") % (2**31 - 1)


def validate(config: dict) -> None:
    allowed = set(DEFAULTS) | {"design", "dgp", "label", "config_id"}
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"Unknown experiment keys: {sorted(unknown)}")
    if config.get("design") not in {"benchmark", "pricing"}:
        raise ValueError("design must be benchmark or pricing.")
    for key in ("sample_size", "replications", "folds"):
        if isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    if not 2 <= config["folds"] <= config["sample_size"] // 2:
        raise ValueError("Use at least two folds and at least two trajectories per fold.")
    for group in ("q_model", "h_model", "training", "features", "reference"):
        unknown = set(config[group]) - set(DEFAULTS[group])
        if unknown:
            raise ValueError(f"Unknown {group} keys: {sorted(unknown)}")
    if config["reference"]["method"] not in {"forward", "baseline_score"}:
        raise ValueError("reference.method must be forward or baseline_score.")
    ref = config["reference"]
    if ref["step"] <= 0 or ref["n_mc"] < 2 or ref["batch_size"] < 1:
        raise ValueError("Invalid numerical reference settings.")
    if any(step <= 0 for step in ref["steps"]):
        raise ValueError("Reference policy steps must be strictly positive.")
    if config["features"]["q"] not in {"full_history", "policy_summary"}:
        raise ValueError("Unknown q feature class.")
    if config["features"]["score"] not in {"full_history", "policy_summary"}:
        raise ValueError("Unknown score feature class.")
    if config["features"]["q"] != config["features"]["score"]:
        raise ValueError("Outcome and score learners must use the same history covariates.")
    training = config["training"]
    for key in ("epochs_q", "epochs_h", "batch_size", "patience", "prediction_batch_size", "torch_threads"):
        if training[key] < 1:
            raise ValueError(f"training.{key} must be positive.")
    if not 0 < training["val_fraction"] < 0.5:
        raise ValueError("training.val_fraction must lie between 0 and 0.5.")
    if training["min_delta"] < 0:
        raise ValueError("training.min_delta must be nonnegative.")
    for model in ("q_model", "h_model"):
        if not isinstance(config[model]["linear_skip"], bool):
            raise ValueError(f"{model}.linear_skip must be boolean.")
        if config[model]["hidden_width"] < 1 or config[model]["depth"] < 1:
            raise ValueError(f"Invalid {model} architecture.")
        if not 0 <= config[model]["dropout"] < 1:
            raise ValueError(f"Invalid {model}.dropout.")


def expand_suite(path: str | Path, overrides=(), replications: int | None = None) -> tuple[dict, list[dict]]:
    raw = json.loads(Path(path).read_text())
    for override in overrides:
        if "=" not in override:
            raise ValueError("Overrides use dotted.path=JSON_VALUE.")
        key, value = override.split("=", 1)
        set_path(raw, key, json.loads(value))
    if set(raw) - {"name", "description", "defaults", "experiments"}:
        raise ValueError("Unknown top-level suite key.")
    if not raw.get("experiments"):
        raise ValueError("The suite has no experiments.")
    base = merge(DEFAULTS, raw.get("defaults", {}))
    expanded = []
    for experiment in raw["experiments"]:
        grid = experiment.get("grid", {})
        if any(not isinstance(values, list) or not values for values in grid.values()):
            raise ValueError("Every grid entry must be a nonempty list.")
        keys = sorted(grid)
        for values in itertools.product(*(grid[key] for key in keys)):
            config = merge(base, {key: value for key, value in experiment.items() if key != "grid"})
            for key, value in zip(keys, values):
                set_path(config, key, value)
            if replications is not None:
                config["replications"] = replications
            validate(config)
            from .dgp import build_dgp
            # Hash the complete validated law: explicit defaults and omitted
            # defaults then produce identical identities and reference caches.
            config["dgp"] = asdict(build_dgp(config["design"], config.get("dgp", {})))
            identity = {key: value for key, value in config.items() if key not in {"replications", "label"}}
            config["config_id"] = f"{config['design']}-{fingerprint(identity)}"
            expanded.append(config)
    identifiers = [config["config_id"] for config in expanded]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("The suite contains duplicate experiment configurations.")
    return raw, expanded
