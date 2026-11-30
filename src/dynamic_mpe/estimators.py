"""Cross-fitted Direct, SRW, ASRW, and oracle-score ASRW estimators."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import time

import numpy as np
import torch

from .data import FitResult, TrajectoryBatch
from .features import operator_mask, return_bounds, stage_features
from .training import fit_function, predict_function


METHODS = ("direct", "srw", "asrw", "asrw_oracle_score")


def trajectory_contributions(
    q: np.ndarray,
    lq: np.ndarray,
    score: np.ndarray,
    oracle_score: np.ndarray,
    returns: np.ndarray,
    gamma: float,
) -> dict[str, np.ndarray]:
    """Sum stages within each trajectory before variance estimation."""
    arrays = [np.asarray(value, dtype=np.float64) for value in (q, lq, score, oracle_score, returns)]
    if any(value.shape != arrays[0].shape for value in arrays) or arrays[0].ndim != 2:
        raise ValueError("All nuisance predictions and returns must have the same (n, T) shape")
    q, lq, score, oracle_score, returns = arrays
    discount = np.power(gamma, np.arange(q.shape[1]))
    residual = returns - q
    return {
        "direct": lq @ discount,
        "srw": (score * returns) @ discount,
        "asrw": (lq + score * residual) @ discount,
        "asrw_oracle_score": (lq + oracle_score * residual) @ discount,
    }


def _seed(root: int, fold: int, stage: int, nuisance: int) -> int:
    return int(np.random.SeedSequence([root, fold, stage + 1, nuisance]).generate_state(1)[0])


def cross_fit(
    batch: TrajectoryBatch,
    config: Mapping,
    seed: int,
    progress: Callable[[dict], None] | None = None,
) -> FitResult:
    """Fit nuisances using common folds and return out-of-fold contributions.

    Both nuisance learners use identical observed-history and action inputs.
    Both q-based methods use the same fitted regression. Both learned-score
    methods use the same fitted score. Oracle scores enter only the named
    partial-oracle comparator and held-out diagnostics.
    """
    started = time.monotonic()
    folds = int(config.get("folds", 5))
    if not 2 <= folds <= batch.n // 2:
        raise ValueError("Use at least two folds and at least two trajectories per fold")
    training = dict(config.get("training", {}))
    feature_config = dict(config.get("features", {}))
    pooled = bool(feature_config.get("pool_stages", False))
    q_kind = str(feature_config.get("q", "full_history"))
    h_kind = str(feature_config.get("score", "full_history"))
    if q_kind != h_kind:
        raise ValueError("Outcome and score learners must use the same history covariates.")
    batch_size = int(training.get("prediction_batch_size", 4096))
    feature_matrices = [stage_features(batch, stage, q_kind, pooled=pooled)
                        for stage in range(batch.horizon)]
    masks = [operator_mask(batch, stage) for stage in range(batch.horizon)]
    q_predictions = np.empty_like(batch.returns, dtype=np.float64)
    operator_predictions = np.empty_like(batch.returns, dtype=np.float64)
    h_predictions = np.empty_like(batch.returns, dtype=np.float64)
    fold_ids = np.empty(batch.n, dtype=np.int32)
    for fold, indices in enumerate(np.array_split(np.random.default_rng(seed).permutation(batch.n), folds)):
        fold_ids[indices] = fold
    diagnostics: list[dict] = []
    previous_threads = torch.get_num_threads()
    desired_threads = int(training.get("torch_threads", 1))
    if desired_threads < 1:
        raise ValueError("torch_threads must be positive")
    if previous_threads != desired_threads:
        torch.set_num_threads(desired_threads)
    try:
        for fold in range(folds):
            train = np.flatnonzero(fold_ids != fold)
            test = np.flatnonzero(fold_ids == fold)
            if progress:
                progress({"phase": "fold_started", "fold": fold + 1, "folds": folds,
                          "training_trajectories": len(train), "test_trajectories": len(test)})
            stage_groups = [list(range(batch.horizon))] if pooled else [[stage] for stage in range(batch.horizon)]
            for stages in stage_groups:
                stage_label = "pooled" if pooled else stages[0] + 1
                context = {"fold": fold + 1, "folds": folds, "stage": stage_label,
                           "horizon": batch.horizon}
                group_ids = np.tile(train, len(stages))
                features = np.concatenate([feature_matrices[stage][train] for stage in stages])
                responses = np.concatenate([batch.returns[train, stage] for stage in stages])
                lower = np.concatenate([np.full(len(train), return_bounds(batch, stage)[0], dtype=np.float32)
                                        for stage in stages])
                upper = np.concatenate([np.full(len(train), return_bounds(batch, stage)[1], dtype=np.float32)
                                        for stage in stages])
                mask = np.concatenate([masks[stage][train] for stage in stages])
                q_model, q_diagnostics = fit_function(
                    features, kind="q", groups=group_ids, targets=responses, lower=lower, upper=upper,
                    model_config=config.get("q_model", {}), training_config=training,
                    seed=_seed(seed, fold, stages[0], 1), progress=progress, context=context,
                )
                h_model, h_diagnostics = fit_function(
                    features, kind="h", groups=group_ids, mask=mask,
                    model_config=config.get("h_model", {}), training_config=training,
                    seed=_seed(seed, fold, stages[0], 2), progress=progress, context=context,
                )
                diagnostics.extend((q_diagnostics, h_diagnostics))
                for stage in stages:
                    lower_bound, upper_bound = return_bounds(batch, stage)
                    test_features = feature_matrices[stage][test]
                    q, dq = predict_function(
                        q_model, test_features, batch_size=batch_size,
                        derivative=True, lower=np.full(len(test), lower_bound, dtype=np.float32),
                        upper=np.full(len(test), upper_bound, dtype=np.float32),
                    )
                    h, _ = predict_function(h_model, test_features, batch_size=batch_size)
                    q_predictions[test, stage] = q
                    operator_predictions[test, stage] = dq * masks[stage][test]
                    h_predictions[test, stage] = h
                    record = {
                        "fold": fold + 1, "stage": stage + 1, "nuisance": "heldout_diagnostics",
                        "q_return_mse": float(np.mean((q - batch.returns[test, stage]) ** 2)),
                        "q_clipped_fraction": float(np.mean((q <= lower_bound) | (q >= upper_bound))),
                        "h_oracle_mse": float(np.mean((h - batch.oracle_scores[test, stage]) ** 2)),
                        "h_mean": float(np.mean(h)), "h_second_moment": float(np.mean(h ** 2)),
                        "operator_second_moment": float(np.mean(operator_predictions[test, stage] ** 2)),
                        "endpoint_fraction": float(np.mean(masks[stage][test] == 0)),
                        "test_trajectories": len(test),
                    }
                    diagnostics.append(record)
                    if progress:
                        progress({**record, "phase": "stage_evaluated", "horizon": batch.horizon})
            if progress:
                progress({"phase": "fold_completed", "fold": fold + 1, "folds": folds,
                          "elapsed_seconds": time.monotonic() - started})
    finally:
        if torch.get_num_threads() != previous_threads:
            torch.set_num_threads(previous_threads)
    contributions = trajectory_contributions(
        q_predictions, operator_predictions, h_predictions, batch.oracle_scores, batch.returns, batch.gamma
    )
    if not all(np.isfinite(value).all() for value in contributions.values()):
        raise FloatingPointError("Estimator contributions contain nonfinite values")
    return FitResult(
        contributions=contributions, fold_ids=fold_ids,
        diagnostics=diagnostics, elapsed_seconds=time.monotonic() - started,
    )
