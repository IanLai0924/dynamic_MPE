"""Regression and mathematical checks of the two simulation designs."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from dynamic_mpe.dgp import BenchmarkDGP, PricingDGP, build_dgp, simulate
from dynamic_mpe.policies import clipped_gaussian_score, gaussian_score, operator_mask
from dynamic_mpe.reference import baseline_score_reference, compute_reference


class DGPTests(unittest.TestCase):
    def test_original_seed_regression(self):
        # Frozen data generated once by the pre-refactor simulation functions.
        fixture = json.loads((Path(__file__).parent / "fixtures/legacy_dgp_seed827.json").read_text())
        for config in (BenchmarkDGP(horizon=3, dimension=2), PricingDGP(horizon=3)):
            data = simulate(config, 7, 827)
            expected = fixture[data.design]
            for name in ("actions", "rewards", "returns", "policy_means"):
                old = np.column_stack([np.asarray(stage).ravel() for stage in expected[name]])
                np.testing.assert_allclose(getattr(data, name), old, rtol=2e-6, atol=2e-6)
            for current, old in zip(data.histories, expected["histories"]):
                np.testing.assert_allclose(current, old, rtol=2e-6, atol=2e-6)
            data.validate()

    def test_full_histories_without_latent_features(self):
        for config, state_dimension in ((BenchmarkDGP(horizon=5, dimension=3), 3), (PricingDGP(horizon=5), 6)):
            data = simulate(config, 15, 82)
            for t in range(config.horizon):
                self.assertEqual(data.histories[t].shape, (15, state_dimension + t * (state_dimension + 2)))
                if t:
                    np.testing.assert_allclose(data.histories[t][:, state_dimension], data.actions[:, 0], atol=1e-6)
                    np.testing.assert_allclose(data.histories[t][:, state_dimension + 1], data.rewards[:, 0], atol=1e-6)
            compact = simulate(config, 15, 82, histories=False)
            self.assertEqual(compact.histories, ())
            self.assertEqual(compact.policy_features, ())
            np.testing.assert_array_equal(data.actions, compact.actions)
            np.testing.assert_array_equal(data.rewards, compact.rewards)
            self.assertEqual(data.policy_features[0].shape[1], 2 if data.design == "benchmark" else 6)

    def test_arbitrary_horizons_and_return_recursion(self):
        for horizon in (1, 4, 11):
            for config in (BenchmarkDGP(horizon=horizon, dimension=1), PricingDGP(horizon=horizon)):
                data = simulate(config, 8, 711)
                data.validate()
                np.testing.assert_allclose(data.returns[:, -1], data.rewards[:, -1])
                if horizon > 1:
                    np.testing.assert_allclose(data.returns[:, :-1], data.rewards[:, :-1] + config.gamma * data.returns[:, 1:], rtol=1e-6)

    def test_one_stage_analytic_policy_derivative(self):
        coefficient = 1.75
        config = BenchmarkDGP(horizon=1, dimension=1, reward_intercept=0.0, reward_state=0.0,
                              reward_action=coefficient, reward_hidden=0.0, reward_action_hidden=0.0,
                              sigma_R=0.0, reward_clip=1e6)
        result = compute_reference(config, 5000, 87, step=0.1, steps=[0.05], batch_size=1000)
        self.assertAlmostEqual(result["estimate"], coefficient, places=5)
        self.assertLess(result["mc_se"], 1e-5)
        check = baseline_score_reference(config, 100000, 101)
        self.assertLess(abs(check["estimate"] - coefficient), 5 * check["mc_se"])

    def test_reference_grid_covariance_and_determinism(self):
        config = BenchmarkDGP(horizon=2, dimension=2)
        result = compute_reference(config, 2500, 92, step=0.05, steps=[0.025, 0.1], batch_size=400)
        second = compute_reference(config, 2500, 92, step=0.05, steps=[0.025, 0.1], batch_size=400)
        self.assertEqual(result, second)
        covariance = np.asarray(result["covariance_of_means"])
        self.assertGreaterEqual(np.linalg.eigvalsh(covariance).min(), -1e-10)
        for i, row in enumerate(result["step_grid"]):
            self.assertAlmostEqual(row["mc_se"]**2, covariance[i, i])
            self.assertGreater(row["step"], 0)
        self.assertEqual(result["step_grid"][-1]["difference_mc_se"], 0)

    def test_clipped_score_centering_and_stein_identity(self):
        rng = np.random.default_rng(73)
        n, mean, sigma, lower, upper = 300000, 0.2, 0.7, 0.0, 1.0
        actions = np.clip(mean + sigma * rng.standard_normal(n), lower, upper)
        scores = clipped_gaussian_score(actions, np.full(n, mean), sigma, lower, upper)
        self.assertLess(abs(scores.mean()), 6 * scores.std(ddof=1) / np.sqrt(n))
        # h(a)=a^3+2a is continuous at the atoms. The operator is zero there.
        h = actions**3 + 2 * actions
        derivative = operator_mask(actions, lower, upper) * (3 * actions**2 + 2)
        difference = derivative - scores * h
        self.assertLess(abs(difference.mean()), 6 * difference.std(ddof=1) / np.sqrt(n))
        self.assertTrue(np.any(actions == lower) and np.any(actions == upper))
        near_boundary = np.array([lower, np.nextafter(lower, upper), np.nextafter(upper, lower), upper])
        np.testing.assert_array_equal(operator_mask(near_boundary, lower, upper), [0, 1, 1, 0])
        boundary_scores = clipped_gaussian_score(near_boundary, np.zeros(4), sigma, lower, upper)
        self.assertAlmostEqual(boundary_scores[1], near_boundary[1] / sigma**2)

    def test_extreme_boundary_scores_are_finite(self):
        result = clipped_gaussian_score(np.array([0., 1.]), np.array([100., -100.]), 0.5, 0., 1.)
        self.assertTrue(np.isfinite(result).all())
        self.assertLess(result[0], 0)
        self.assertGreater(result[1], 0)
        self.assertTrue(np.isfinite(clipped_gaussian_score(0., 0.2, 0.7, 0., 1.)))

    def test_nonnegative_path_and_invalid_configuration(self):
        for constructor, kwargs in [(BenchmarkDGP, {"horizon": 0}), (BenchmarkDGP, {"dimension": 0}),
                                    (BenchmarkDGP, {"sigma_A": 0}), (PricingDGP, {"p_min": 5, "p_max": 2}),
                                    (PricingDGP, {"alpha_min": 0.8, "alpha_max": 0.8})]:
            with self.assertRaises(ValueError):
                constructor(**kwargs)
        with self.assertRaises(ValueError):
            simulate(BenchmarkDGP(), 10, 1, shift=-0.001)
        with self.assertRaises(ValueError):
            compute_reference(BenchmarkDGP(), 20, 1, step=-0.1)
        with self.assertRaises(TypeError):
            build_dgp("benchmark", {"typo": 2})


if __name__ == "__main__":
    unittest.main()
