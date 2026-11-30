"""Statistical checks for reports and the independently calibrated horizon study."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dynamic_mpe.horizon import (
    _Moments, exact_oracle_moments, oracle_target, run_oracle_horizon,
)
from dynamic_mpe.reporting import paired_comparisons, summarize, write_table_bundle


class OracleHorizonTests(unittest.TestCase):
    def test_exact_representations_and_bound(self):
        # Enumeration verifies the actual dual/augmented score, not just a
        # numerical expectation from the same simulation implementation.
        for T in (1, 2, 3, 5, 7):
            for gamma in (1., .8):
                exact = exact_oracle_moments(T, gamma, .65)
                for method in ("asrw", "direct", "srw"):
                    self.assertAlmostEqual(exact[f"{method}_mean"], exact["target"], places=11)
                self.assertLessEqual(exact["asrw_variance"], exact["variance_bound"] + 1e-10)

    def test_target_is_policy_right_derivative(self):
        T, gamma, p, epsilon = 7, .97, .65, 1e-7
        m = 2 * p - 1
        u = np.arange(1, T + 1)
        baseline = np.sum(gamma ** (u - 1) * m ** u)
        perturbed = np.sum(gamma ** (u - 1) * (m * np.exp(-2 * epsilon)) ** u)
        self.assertAlmostEqual((perturbed - baseline) / epsilon,
                               oracle_target(T, gamma, p), places=5)

    def test_batched_moments(self):
        x = np.random.default_rng(123).normal(loc=8, scale=3, size=203)
        moments = _Moments()
        for chunk in np.array_split(x, 7):
            moments.update(chunk)
        self.assertAlmostEqual(moments.mean, np.mean(x), places=12)
        self.assertAlmostEqual(moments.M2, np.sum((x - np.mean(x)) ** 2), places=9)
        self.assertAlmostEqual(moments.M4, np.sum((x - np.mean(x)) ** 4), places=7)
        self.assertAlmostEqual(moments.result()["variance"], np.var(x, ddof=1), places=10)

    def test_batched_mc_and_reproducibility(self):
        first = run_oracle_horizon([2, 5], 5000, gammas=(1., .99), seed=123, batch_size=1000)
        second = run_oracle_horizon([2, 5], 5000, gammas=(1., .99), seed=123, batch_size=1000)
        self.assertEqual(first, second)
        for row in first:
            self.assertLess(abs(row["oracle_mean"] - row["exact_target"]),
                            5 * row["oracle_mean_mcse"])
            self.assertGreater(row["oracle_variance_mcse"], 0)
            self.assertLess(row["oracle_variance"], row["variance_bound"])


class ReportingTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            {"replication": i, "methods": {
                "asrw": {"estimate": x, "se": .2},
                "direct": {"estimate": y, "se": .3},
                "srw": {"estimate": z, "se": .4},
            }} for i, (x, y, z) in enumerate(zip([1., 1.2, .8, 1.1], [1.4, 1.3, 1., 1.5], [2., .5, 1.8, .6]))
        ]
        self.reference = {"estimate": 1., "mc_se": .03}

    def test_bias_rmse_and_independent_reference_mcse(self):
        row = summarize(self.records, self.reference)[2]
        x = np.asarray([1., 1.2, .8, 1.1])
        bias = np.mean(x - 1)
        rmse = np.sqrt(np.mean((x - 1) ** 2))
        self.assertAlmostEqual(row["bias"], bias)
        self.assertAlmostEqual(row["rmse"], rmse)
        self.assertAlmostEqual(row["bias_mcse"] ** 2, np.var(x, ddof=1) / 4 + .03 ** 2)
        self.assertAlmostEqual(row["rmse_reference_mcse"], abs(bias / rmse) * .03)
        self.assertEqual(row["n_valid"], 4)
        self.assertEqual(row["n_failed"], 0)

    def test_coverage_mc_interval_in_small_all_cover_pilot(self):
        row = summarize(self.records, self.reference)[2]
        self.assertEqual(row["coverage"], 1.)
        self.assertLess(row["coverage_mc_lower"], .95)
        self.assertEqual(row["coverage_mc_upper"], 1.)

    def test_paired_mcse_uses_covariance(self):
        row = paired_comparisons(self.records, self.reference)[0]
        x, y = np.asarray([1., 1.2, .8, 1.1]), np.asarray([1.4, 1.3, 1., 1.5])
        difference = (x - 1) ** 2 - (y - 1) ** 2
        reference_component = 2 * abs(np.mean(x - y)) * .03
        self.assertAlmostEqual(row["mse_difference"], np.mean(difference))
        self.assertAlmostEqual(row["mse_difference_mcse"] ** 2,
                               np.var(difference, ddof=1) / 4 + reference_component ** 2)
        self.assertLess(row["relative_rmse"], 1)

    def test_failures_not_hidden_and_strict_json(self):
        self.records.append({"replication": 4, "methods": {"asrw": {"estimate": float("nan"), "se": .2}}})
        rows = summarize(self.records, self.reference)
        asrw, absent = rows[2], rows[3]
        self.assertEqual(asrw["n_failed"], 1)
        self.assertEqual(absent["n_valid"], 0)
        self.assertEqual(absent["n_failed"], 5)
        self.assertIsNone(absent["rmse"])
        json.dumps(rows, allow_nan=False)

    def test_missing_se_does_not_remove_valid_estimate(self):
        self.records[0]["methods"]["asrw"]["se"] = None
        row = summarize(self.records, self.reference)[2]
        self.assertEqual(row["n_valid"], 4)
        self.assertEqual(row["n_valid_intervals"], 3)
        self.assertEqual(row["n_failed_intervals"], 1)

    def test_exports(self):
        metadata = {"design": "benchmark", "T": 2, "horizon": 2, "n": 1000, "p": 5}
        rows = summarize(self.records, self.reference, metadata=metadata)
        comparisons = paired_comparisons(self.records, self.reference, metadata=metadata)
        with tempfile.TemporaryDirectory() as directory:
            bundle = write_table_bundle(rows, comparisons, directory)
            self.assertEqual(len(bundle), 4)
            for path in bundle.values():
                self.assertTrue(Path(path).exists())
            latex = bundle["summary_tex"].read_text()
            self.assertIn("Emp. SD", latex)
            self.assertNotIn("horizon &", latex)
            self.assertIn("ASRW (oracle score)", latex)


if __name__ == "__main__":
    unittest.main()
