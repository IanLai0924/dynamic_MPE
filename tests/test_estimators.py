"""Analytic operator checks and small real cross-fitting runs."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from dynamic_mpe.config import DEFAULTS, merge, validate
from dynamic_mpe.data import TrajectoryBatch
from dynamic_mpe.dgp import BenchmarkDGP, PricingDGP, simulate
from dynamic_mpe.estimators import cross_fit, trajectory_contributions
from dynamic_mpe.features import FeatureScaler, operator_mask, stage_features
from dynamic_mpe.training import _split_groups, riesz_loss, value_and_action_derivative


class Affine(nn.Module):
    def __init__(self, slope=1.0, intercept=0.0):
        super().__init__()
        self.slope = nn.Parameter(torch.tensor(float(slope)))
        self.intercept = nn.Parameter(torch.tensor(float(intercept)))

    def forward(self, features):
        return self.slope * features[:, 0] + self.intercept


def toy_batch(n=60, horizon=2, clipped=False):
    rng = np.random.default_rng(1203)
    actions = rng.normal(size=(n, horizon)).astype(np.float32)
    if clipped:
        actions = np.clip(actions, -0.5, 0.5)
    rewards = actions + rng.normal(scale=0.1, size=actions.shape)
    returns = rewards.copy()
    for stage in range(horizon - 2, -1, -1):
        returns[:, stage] += 0.9 * returns[:, stage + 1]
    histories = tuple(np.column_stack((np.ones(n), actions[:, :stage])).astype(np.float32)
                      for stage in range(horizon))
    return TrajectoryBatch(
        design="toy", gamma=0.9, actions=actions, rewards=rewards, returns=returns,
        histories=histories, policy_features=tuple(np.ones((n, 1), dtype=np.float32)
                                                 for _ in range(horizon)),
        policy_means=np.zeros_like(actions), oracle_scores=actions.copy(),
        lower_bounds=np.full(horizon, -100.0), upper_bounds=np.full(horizon, 100.0),
        action_lower=-0.5 if clipped else -np.inf, action_upper=0.5 if clipped else np.inf,
    )


class OperatorTests(unittest.TestCase):
    def test_chain_rule_original_action_and_response_units(self):
        features = torch.tensor([[-1.0], [0.0], [1.0]])
        value, derivative = value_and_action_derivative(
            Affine(2), features, action_scale=4.0,
            response_center=5.0, response_scale=3.0,
        )
        np.testing.assert_allclose(value.detach(), [-1, 5, 11])
        np.testing.assert_allclose(derivative.detach(), 1.5)

    def test_bounds_are_applied_inside_derivative(self):
        value, derivative = value_and_action_derivative(
            Affine(2), torch.tensor([[-2.0], [0.0], [2.0]]), action_scale=1.0,
            response_center=1, lower=0, upper=2,
        )
        np.testing.assert_allclose(value.detach(), [0, 1, 2])
        np.testing.assert_allclose(derivative.detach(), [0, 2, 0])

    def test_riesz_endpoint_penalties_and_mixed_parameter_gradient(self):
        network = Affine(1)
        features = torch.tensor([[-1.0], [0.0], [1.0]])
        mask = torch.tensor([0.0, 1.0, 0.0])
        loss = riesz_loss(network, features, mask, action_scale=2.0)
        self.assertAlmostEqual(float(loss.detach()), 1 / 3, places=6)
        loss.backward()
        self.assertAlmostEqual(float(network.slope.grad), 1.0, places=6)
        self.assertAlmostEqual(float(network.intercept.grad), 0.0, places=6)

    def test_clipped_operator_includes_no_endpoint_derivative(self):
        batch = toy_batch(clipped=True)
        mask = operator_mask(batch, 0)
        np.testing.assert_array_equal(mask, (np.abs(batch.actions[:, 0]) < 0.5))
        self.assertGreater(np.mean(mask == 0), 0)

    def test_contribution_algebra(self):
        q = np.array([[1, 2], [3, 4]])
        lq = np.array([[0.1, 0.2], [0.3, 0.4]])
        h = np.array([[2, 3], [4, 5]])
        oracle = h + 1
        returns = q + np.array([[0.2, 0.4], [0.6, 0.8]])
        result = trajectory_contributions(q, lq, h, oracle, returns, 0.8)
        for row in range(2):
            self.assertAlmostEqual(result["direct"][row], lq[row, 0] + 0.8 * lq[row, 1])
            self.assertAlmostEqual(result["srw"][row], h[row, 0] * returns[row, 0] + 0.8 * h[row, 1] * returns[row, 1])
            self.assertAlmostEqual(result["asrw"][row], result["direct"][row] +
                                   h[row, 0] * (returns[row, 0] - q[row, 0]) +
                                   0.8 * h[row, 1] * (returns[row, 1] - q[row, 1]))
            self.assertAlmostEqual(result["asrw_oracle_score"][row], result["direct"][row] +
                                   oracle[row, 0] * (returns[row, 0] - q[row, 0]) +
                                   0.8 * oracle[row, 1] * (returns[row, 1] - q[row, 1]))

    def test_pooled_features_and_validation_keep_trajectories_together(self):
        batch = toy_batch()
        x0 = stage_features(batch, 0, "full_history", pooled=True)
        x1 = stage_features(batch, 1, "full_history", pooled=True)
        self.assertEqual(x0.shape, x1.shape)
        np.testing.assert_array_equal(x0[:, -2:], np.tile([1, 0], (batch.n, 1)))
        scaler = FeatureScaler.fit(x0[:40])
        np.testing.assert_allclose(scaler.mean[0], np.mean(batch.actions[:40, 0]), rtol=1e-6)
        groups = np.tile(np.arange(batch.n), 2)
        training, validation = _split_groups(groups, 0.2, 10)
        self.assertFalse(set(groups[training]).intersection(groups[validation]))


class CrossFitTests(unittest.TestCase):
    def test_shared_history_defaults_and_config_validation(self):
        config = merge(DEFAULTS, {"design": "benchmark", "dgp": {}})
        self.assertEqual(config["features"]["q"], "full_history")
        self.assertEqual(config["features"]["score"], "full_history")
        validate(config)
        mismatch = deepcopy(config)
        mismatch["features"]["score"] = "policy_summary"
        with self.assertRaisesRegex(ValueError, "same history covariates"):
            validate(mismatch)

    def test_crossfit_rejects_mismatched_covariates_before_fitting(self):
        config = {"folds": 2, "features": {"q": "full_history", "score": "policy_summary"}}
        with patch("dynamic_mpe.estimators.fit_function") as fit:
            with self.assertRaisesRegex(ValueError, "same history covariates"):
                cross_fit(toy_batch(), config, 812)
        fit.assert_not_called()

    def test_stagewise_and_pooled_learners_receive_identical_full_history_inputs(self):
        for dgp, pooled in ((BenchmarkDGP(horizon=3, dimension=5), False),
                            (PricingDGP(horizon=3), True)):
            with self.subTest(design=type(dgp).__name__, pooled=pooled):
                batch = simulate(dgp, n=12, seed=143)
                config = {"folds": 2, "features": {"q": "full_history", "score": "full_history",
                                                  "pool_stages": pooled}}
                fit_calls, prediction_calls = [], []

                def fitted(features, **kwargs):
                    fit_calls.append((features, kwargs))
                    return {"kind": kwargs["kind"]}, {"nuisance": kwargs["kind"]}

                def predicted(model, features, **kwargs):
                    prediction_calls.append((model["kind"], features))
                    return np.zeros(len(features)), np.zeros(len(features)) if kwargs.get("derivative") else None

                with patch("dynamic_mpe.estimators.fit_function", side_effect=fitted), \
                     patch("dynamic_mpe.estimators.predict_function", side_effect=predicted):
                    result = cross_fit(batch, config, 812)
                expected = [stage_features(batch, stage, "full_history", pooled=pooled)
                            for stage in range(batch.horizon)]
                self.assertEqual(len(fit_calls), 4 if pooled else 4 * batch.horizon)
                for index in range(0, len(fit_calls), 2):
                    (q_inputs, q), (h_inputs, h) = fit_calls[index:index + 2]
                    self.assertEqual((q["kind"], h["kind"]), ("q", "h"))
                    self.assertIs(q_inputs, h_inputs)
                    np.testing.assert_array_equal(q["groups"], h["groups"])
                    fold = q["context"]["fold"] - 1
                    train = np.flatnonzero(result.fold_ids != fold)
                    stages = range(batch.horizon) if pooled else [q["context"]["stage"] - 1]
                    np.testing.assert_array_equal(q_inputs,
                                                  np.concatenate([expected[stage][train] for stage in stages]))
                self.assertEqual(len(prediction_calls), 4 * batch.horizon)
                for index in range(0, len(prediction_calls), 2):
                    q, h = prediction_calls[index:index + 2]
                    self.assertEqual((q[0], h[0]), ("q", "h"))
                    self.assertIs(q[1], h[1])

    def test_stage_and_pooled_crossfit_finite_and_reproducible(self):
        config = {
            "folds": 2,
            "q_model": {"hidden_width": 8, "depth": 1},
            "h_model": {"hidden_width": 8, "depth": 1},
            "training": {"epochs_q": 3, "epochs_h": 3, "batch_size": 64,
                         "patience": 2, "torch_threads": 1, "val_fraction": 0.2},
            "features": {"q": "full_history", "score": "full_history", "pool_stages": False},
        }
        batch = toy_batch()
        events = []
        result = cross_fit(batch, config, 812, progress=events.append)
        repeated = cross_fit(batch, config, 812)
        self.assertEqual(set(result.contributions), {"direct", "srw", "asrw", "asrw_oracle_score"})
        for key, value in result.contributions.items():
            self.assertEqual(value.shape, (batch.n,))
            self.assertTrue(np.isfinite(value).all())
            np.testing.assert_array_equal(value, repeated.contributions[key])
        self.assertEqual(np.unique(result.fold_ids).size, 2)
        self.assertTrue(any(event["phase"] == "training" for event in events))
        config["features"]["pool_stages"] = True
        pooled = cross_fit(toy_batch(clipped=True), config, 813)
        self.assertTrue(all(np.isfinite(value).all() for value in pooled.contributions.values()))
        pooled_fits = [row for row in pooled.diagnostics if row["nuisance"] in {"q", "h"}]
        self.assertEqual(len(pooled_fits), 4)
        self.assertTrue(all(row["stage"] == "pooled" for row in pooled_fits))


if __name__ == "__main__":
    unittest.main()
