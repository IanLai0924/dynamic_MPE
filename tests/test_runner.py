"""Resume, reference caching, progress, and checkpoint failure behavior."""
from __future__ import annotations

from concurrent.futures import Future
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dynamic_mpe.config import expand_suite
from dynamic_mpe.dgp import BenchmarkDGP
from dynamic_mpe import runner, storage


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source = {"source_hash": "frozen-test-source"}
        self.raw = {"name": "runner-test", "defaults": {"sample_size": 8, "replications": 3, "folds": 2,
                    "reference": {"n_mc": 20, "batch_size": 5, "step": 0.1, "steps": [0.1], "oracle_check": False}},
                    "experiments": [{"design": "benchmark", "dgp": {"horizon": 1, "dimension": 1}}]}
        self.suite_path = self.root / "suite.json"
        self.suite_path.write_text(json.dumps(self.raw))
        self.suite, self.configurations = expand_suite(self.suite_path)

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def reference(config, n_mc, seed, step, batch_size, steps, progress):
        # Many reference batches must not trigger repeated checkpoint rescans.
        for completed in range(1, 101):
            progress({"phase": "reference", "completed": completed, "total": 100})
        return {"estimate": 1.0, "mc_se": 0.01, "step": step, "n_mc": n_mc, "seed": seed}

    @staticmethod
    def successful_job(config, replication, directory):
        record = {"state": "completed", "config_id": config["config_id"], "replication": replication,
                  "elapsed_seconds": float(replication + 1),
                  "methods": {method: {"estimate": 1 + 0.1 * replication, "se": 0.2} for method in runner.METHODS},
                  "diagnostics": [{"nuisance": "heldout_diagnostics", "h_oracle_mse": 4.0, "test_trajectories": 4},
                                  {"nuisance": "heldout_diagnostics", "h_oracle_mse": 1.0, "test_trajectories": 4}]}
        storage.write_json(Path(directory) / "result.json", record)
        return {key: record[key] for key in ("state", "config_id", "replication", "elapsed_seconds")}

    def test_resume_reads_existing_records_once_and_reuses_reference(self):
        directory = self.root / "run"
        original = deepcopy(self.configurations)
        with patch.object(runner, "source_manifest", return_value=self.source), \
             patch("dynamic_mpe.reference.compute_reference", side_effect=self.reference) as reference, \
             patch.object(runner, "_replication_job", side_effect=self.successful_job) as job, \
             patch.object(runner, "load_records", wraps=runner.load_records) as scans, \
             patch("dynamic_mpe.visualization.plot_performance") as plots:
            first = runner.run_suite(self.suite, self.configurations, directory)
            second = runner.run_suite(self.suite, self.configurations, directory)
        self.assertEqual(first["completed"], 3)
        self.assertEqual(second["completed"], 3)
        self.assertEqual(second["failed"], 0)
        self.assertEqual(job.call_count, 3)
        self.assertEqual(reference.call_count, 1)
        self.assertEqual(scans.call_count, 2)  # one scan per invocation, not per event
        self.assertEqual(self.configurations, original)
        summaries = json.loads((directory / "summary.json").read_text())
        row = summaries[0]
        self.assertEqual((row["T"], row["n"], row["p"]), (1, 8, 1))
        self.assertAlmostEqual(row["mean_elapsed_seconds"], 2.0)
        self.assertAlmostEqual(row["score_heldout_rmse"], 2.5**0.5)
        self.assertIn("comparison_rows", plots.call_args.kwargs)
        self.assertFalse((directory / ".coordinator.lock").exists())

    def test_failures_are_recorded_and_only_failed_jobs_are_retried(self):
        directory = self.root / "retry"
        attempts = []
        should_fail = [True]
        def job(config, replication, destination):
            attempts.append(replication)
            if replication == 1 and should_fail[0]:
                raise RuntimeError("injected worker failure")
            return self.successful_job(config, replication, destination)
        with patch.object(runner, "source_manifest", return_value=self.source), \
             patch("dynamic_mpe.reference.compute_reference", side_effect=self.reference), \
             patch.object(runner, "_replication_job", side_effect=job), \
             patch("dynamic_mpe.visualization.plot_performance"):
            first = runner.run_suite(self.suite, self.configurations, directory)
            self.assertEqual((first["completed"], first["failed"]), (2, 1))
            failure_path = runner.replication_directory(directory, self.configurations[0], 1) / "result.json"
            self.assertIn("injected worker failure", json.loads(failure_path.read_text())["error"])
            should_fail[0] = False
            second = runner.run_suite(self.suite, self.configurations, directory)
        self.assertEqual((second["completed"], second["failed"]), (3, 0))
        self.assertEqual(attempts, [0, 1, 2, 1])
        events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
        self.assertTrue(any(event.get("event") == "retry_scheduled" for event in events))

    def test_broken_futures_keep_job_identity_and_failed_only_tables(self):
        class FailedPool:
            def __init__(self, **kwargs):
                self.shutdown_called = False
            def submit(self, *args):
                future = Future()
                future.set_exception(RuntimeError("process exited"))
                return future
            def shutdown(self, **kwargs):
                self.shutdown_called = True
        directory = self.root / "failed-pool"
        with patch.object(runner, "source_manifest", return_value=self.source), \
             patch("dynamic_mpe.reference.compute_reference", side_effect=self.reference), \
             patch.object(runner, "ProcessPoolExecutor", FailedPool), \
             patch("dynamic_mpe.visualization.plot_performance"):
            status = runner.run_suite(self.suite, self.configurations, directory, workers=2)
        self.assertEqual((status["completed"], status["failed"]), (0, 3))
        records = runner.load_records(directory, self.configurations[0])
        self.assertEqual({record["replication"] for record in records}, {0, 1, 2})
        summaries = json.loads((directory / "summary.json").read_text())
        self.assertTrue(all(row["n_failed"] == 3 and row["rmse"] is None for row in summaries))

    def test_worker_heartbeat_and_checkpoint_share_the_owning_run(self):
        import os
        import numpy as np
        from dynamic_mpe.data import FitResult
        config = self.configurations[0]
        directory = self.root / "worker-run"
        destination = runner.replication_directory(directory, config, 0)
        def fit(batch, config, seed, progress):
            progress({"phase": "training", "nuisance": "q", "fold": 1, "stage": 1})
            progress({"phase": "training", "nuisance": "h", "fold": 1, "stage": 1})
            return FitResult(contributions={method: np.arange(batch.n, dtype=float) for method in runner.METHODS},
                             fold_ids=np.zeros(batch.n, dtype=int), diagnostics=[], elapsed_seconds=0.01)
        with patch("dynamic_mpe.estimators.cross_fit", side_effect=fit):
            result = runner._replication_job(config, 0, str(destination))
        self.assertEqual(result["state"], "completed")
        checkpoint = json.loads((destination / "result.json").read_text())
        heartbeat = json.loads((directory / "workers" / f"{os.getpid()}.json").read_text())
        self.assertEqual(heartbeat["state"], "completed")
        self.assertEqual(heartbeat["config_id"], config["config_id"])
        self.assertIsNotNone(checkpoint["started_at"])
        self.assertAlmostEqual(checkpoint["methods"]["asrw"]["se"], np.arange(8).std(ddof=1) / np.sqrt(8))
        events = [json.loads(row) for row in (destination / "events.jsonl").read_text().splitlines()]
        self.assertEqual([row.get("nuisance") for row in events if row["phase"] == "training"], ["q", "h"])
        self.assertTrue((destination / "contributions.npz").exists())

    def test_atomic_failed_replacement_preserves_previous_checkpoint(self):
        path = self.root / "atomic.json"
        storage.write_json(path, {"state": "completed", "estimate": 2})
        previous = path.read_bytes()
        with patch.object(storage.os, "replace", side_effect=OSError("disk fault")):
            with self.assertRaises(OSError):
                storage.write_json(path, {"state": "completed", "estimate": 3})
        self.assertEqual(path.read_bytes(), previous)
        self.assertEqual(list(self.root.glob(".atomic.json.*")), [])

    def test_materialized_defaults_have_identical_config_identity(self):
        _, implicit = expand_suite(self.suite_path)
        explicit = deepcopy(self.raw)
        explicit["experiments"][0]["dgp"] = asdict(BenchmarkDGP(horizon=1, dimension=1))
        explicit_path = self.root / "explicit.json"
        explicit_path.write_text(json.dumps(explicit))
        _, materialized = expand_suite(explicit_path)
        self.assertEqual(implicit[0]["config_id"], materialized[0]["config_id"])
        self.assertTrue(implicit[0]["q_model"]["linear_skip"])
        self.assertEqual(implicit[0]["training"]["min_delta"], 1e-6)

    def test_coordinator_compacts_cached_histories_without_changing_checkpoints(self):
        directory = self.root / "memory"
        def job(config, replication, destination):
            result = self.successful_job(config, replication, destination)
            path = Path(destination) / "result.json"
            full = json.loads(path.read_text())
            full["diagnostics"].append({"nuisance": "q", "history": [{"epoch": j, "loss": 1 / (j + 1)} for j in range(1000)]})
            storage.write_json(path, full)
            return result
        with patch.object(runner, "source_manifest", return_value=self.source),              patch("dynamic_mpe.reference.compute_reference", side_effect=self.reference),              patch.object(runner, "_replication_job", side_effect=job),              patch.object(runner, "export_reports") as export:
            runner.run_suite(self.suite, self.configurations, directory)
        cached = export.call_args.kwargs["records_by_config"][self.configurations[0]["config_id"]]
        self.assertEqual(len(cached), 3)
        self.assertTrue(all("diagnostics" not in record for record in cached))
        self.assertTrue(all(record["score_heldout_rmse"] == 2.5**0.5 for record in cached))
        full = runner.load_records(directory, self.configurations[0])
        self.assertEqual(len(full[0]["diagnostics"][-1]["history"]), 1000)
        compact = runner.load_records(directory, self.configurations[0], compact=True)
        self.assertEqual(compact, cached)
        self.assertLess(len(json.dumps(compact)), len(json.dumps(full)) / 10)

    def test_source_change_refuses_resume(self):
        directory = self.root / "changed"
        with patch.object(runner, "source_manifest", return_value=self.source), \
             patch("dynamic_mpe.reference.compute_reference", side_effect=self.reference), \
             patch.object(runner, "_replication_job", side_effect=self.successful_job), \
             patch("dynamic_mpe.visualization.plot_performance"):
            runner.run_suite(self.suite, self.configurations, directory)
        with patch.object(runner, "source_manifest", return_value={"source_hash": "changed"}):
            with self.assertRaisesRegex(ValueError, "Source changed"):
                runner.run_suite(self.suite, self.configurations, directory)
        self.assertFalse((directory / ".coordinator.lock").exists())


if __name__ == "__main__":
    unittest.main()
