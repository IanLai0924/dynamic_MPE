"""Resumable replication jobs, shared reference caches, and live progress."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from copy import deepcopy
import json
import multiprocessing
import os
from pathlib import Path
import time
import traceback

import numpy as np

from .config import fingerprint, seed_for
from .storage import (
    append_event, coordinator_lock, source_manifest, utc_now, write_json, write_npz,
)

METHODS = ("direct", "srw", "asrw", "asrw_oracle_score")


def _replication_job(config: dict, replication: int, directory: str) -> dict:
    """One process owns each replication directory, including its checkpoints."""
    from .dgp import build_dgp, simulate
    from .estimators import cross_fit

    destination = Path(directory)
    started = time.monotonic()
    started_at = utc_now()
    worker_path = destination.parents[3] / "workers" / f"{os.getpid()}.json"
    seed = seed_for(config["seed"], "trajectory", replication)
    fit_seed = seed_for(config["seed"], "nuisance", replication)
    last_write = [0.0, None]

    def progress(event: dict):
        phase = (event.get("phase"), event.get("fold"), event.get("stage"), event.get("nuisance"))
        now = time.monotonic()
        if phase != last_write[1] or now - last_write[0] >= 1.0:
            state = {"state": "running", "replication": replication,
                     "config_id": config["config_id"], "elapsed_seconds": now - started,
                     "updated_at": utc_now(), "worker_pid": os.getpid(), **event}
            write_json(destination / "heartbeat.json", state)
            write_json(worker_path, state)
            append_event(destination / "events.jsonl", event)
            last_write[:] = [now, phase]

    try:
        progress({"phase": "simulate"})
        dgp = build_dgp(config["design"], config["dgp"])
        batch = simulate(dgp, config["sample_size"], seed)
        batch.validate()
        simulated = time.monotonic()
        result = cross_fit(batch, config, fit_seed, progress=progress)
        methods = {}
        for method in METHODS:
            values = np.asarray(result.contributions[method], dtype=float)
            if values.shape != (batch.n,) or not np.isfinite(values).all():
                raise ValueError(f"Nonfinite or incorrectly shaped {method} contributions.")
            methods[method] = {"estimate": float(values.mean()),
                               "se": float(values.std(ddof=1) / np.sqrt(batch.n))}
        record = {
            "state": "completed", "replication": replication, "seed": seed,
            "fit_seed": fit_seed, "config_id": config["config_id"],
            "started_at": started_at, "finished_at": utc_now(),
            "worker_pid": os.getpid(),
            "elapsed_seconds": time.monotonic() - started,
            "simulation_seconds": simulated - started,
            "fit_seconds": result.elapsed_seconds, "methods": methods,
            "diagnostics": result.diagnostics, "dgp_diagnostics": batch.diagnostics,
        }
        if config["save_contributions"]:
            arrays = {method: np.asarray(result.contributions[method]) for method in METHODS}
            arrays["fold_ids"] = result.fold_ids
            write_npz(destination / "contributions.npz", arrays)
        write_json(destination / "result.json", record)
        final_state = {**record, "diagnostics": [], "dgp_diagnostics": {}, "updated_at": utc_now()}
        write_json(destination / "heartbeat.json", final_state)
        write_json(worker_path, final_state)
        return {"state": "completed", "config_id": config["config_id"],
                "replication": replication, "elapsed_seconds": record["elapsed_seconds"]}
    except Exception as error:
        record = {"state": "failed", "config_id": config["config_id"],
                  "replication": replication, "seed": seed, "fit_seed": fit_seed,
                  "elapsed_seconds": time.monotonic() - started, "finished_at": utc_now(),
                  "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc(),
                  "worker_pid": os.getpid(), "updated_at": utc_now()}
        write_json(destination / "result.json", record)
        write_json(destination / "heartbeat.json", record)
        write_json(worker_path, record)
        return {key: record[key] for key in ("state", "config_id", "replication", "elapsed_seconds", "error")}


def replication_directory(run_dir: Path, config: dict, replication: int) -> Path:
    return run_dir / "configurations" / config["config_id"] / "replications" / f"{replication:06d}"


def _heldout_score_rmse(record: dict) -> float | None:
    cached = record.get("score_heldout_rmse")
    if cached is not None and np.isfinite(cached):
        return float(cached)
    diagnostics = [row for row in record.get("diagnostics", [])
                   if row.get("h_oracle_mse") is not None and np.isfinite(row["h_oracle_mse"])
                   and row.get("test_trajectories", 0) > 0]
    if not diagnostics:
        return None
    weights = np.asarray([row["test_trajectories"] for row in diagnostics], dtype=float)
    mse = np.asarray([row["h_oracle_mse"] for row in diagnostics], dtype=float)
    return float(np.sqrt(np.average(mse, weights=weights)))


def _compact_record(record: dict) -> dict:
    """Keep reporting statistics in memory; retain training histories on disk.

    The full record includes an epoch history for every stage/fold/nuisance.
    Caching those histories across a publication grid can exhaust memory.
    The coordinator needs only estimates, timing, identities, and one weighted
    held-out score error per replication. No disk checkpoint is modified.
    """
    keys = ("state", "config_id", "replication", "seed", "fit_seed", "started_at", "finished_at",
            "elapsed_seconds", "simulation_seconds", "fit_seconds", "methods", "error", "invalid_checkpoint")
    result = {key: record[key] for key in keys if key in record}
    result["score_heldout_rmse"] = _heldout_score_rmse(record)
    return result


def load_records(run_dir: Path, config: dict, *, compact: bool = False) -> list[dict]:
    """Read checkpoints one at a time, optionally retaining reporting fields only."""
    records = []
    for replication in range(config["replications"]):
        path = replication_directory(run_dir, config, replication) / "result.json"
        if path.exists():
            try:
                record = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError) as error:
                record = {"state": "failed", "config_id": config["config_id"],
                          "replication": replication, "elapsed_seconds": 0.0,
                          "error": f"Unreadable checkpoint: {error}", "invalid_checkpoint": True}
            records.append(_compact_record(record) if compact else record)
    return records


def _reference(config: dict, run_dir: Path, manifest: dict, callback) -> dict:
    from .dgp import build_dgp
    from .reference import baseline_score_reference, compute_reference
    dgp = build_dgp(config["design"], config["dgp"])
    settings = config["reference"]
    key = fingerprint({"dgp": asdict(dgp), "design": config["design"],
                       "settings": settings, "source_hash": manifest["source_hash"]}, 20)
    path = run_dir / "references" / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    if settings["method"] == "forward":
        reference = compute_reference(
            dgp, n_mc=settings["n_mc"], seed=settings["seed"], step=settings["step"],
            batch_size=settings["batch_size"], steps=settings["steps"], progress=callback,
        )
    else:
        reference = baseline_score_reference(
            dgp, n_mc=settings["n_mc"], seed=settings["seed"],
            batch_size=settings["batch_size"], progress=callback,
        )
    if settings["oracle_check"] and settings["method"] == "forward":
        check = baseline_score_reference(
            dgp, n_mc=settings["n_mc"], seed=seed_for(settings["seed"], "independent_score_check"),
            batch_size=settings["batch_size"], progress=callback,
        )
        reference["independent_score_check"] = check
        reference["forward_minus_score_check"] = reference["estimate"] - check["estimate"]
        reference["difference_mc_se"] = float(np.hypot(reference["mc_se"], check["mc_se"]))
    reference["cache_key"] = key
    write_json(path, reference)
    return reference


def _diagnostic_metadata(records: list[dict]) -> dict:
    """Summarize replication times and trajectory-weighted held-out H errors."""
    completed = [record for record in records if record.get("state") == "completed"]
    elapsed = [float(record["elapsed_seconds"]) for record in completed
               if record.get("elapsed_seconds") is not None and np.isfinite(record["elapsed_seconds"])]
    score_rmse = [value for record in completed if (value := _heldout_score_rmse(record)) is not None]

    def moments(values: list[float], prefix: str) -> dict:
        return {prefix: float(np.mean(values)) if values else None,
                f"{prefix}_mcse": float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None}

    return {**moments(elapsed, "mean_elapsed_seconds"),
            **moments(score_rmse, "score_heldout_rmse")}


def export_reports(
    run_dir: Path, *, plots: bool = True, records_by_config: dict[str, list[dict]] | None = None
) -> list[dict]:
    """Export saved runs, or use the coordinator's in-memory record cache."""
    from .reporting import paired_comparisons, summarize, write_table_bundle
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    all_summaries, all_comparisons = [], []
    for config in manifest["configurations"]:
        directory = run_dir / "configurations" / config["config_id"]
        reference_path = directory / "reference.json"
        records = (records_by_config.get(config["config_id"], []) if records_by_config is not None
                   else load_records(run_dir, config, compact=True))
        if not reference_path.exists() or not records:
            continue
        reference = json.loads(reference_path.read_text())
        horizon, size = config["dgp"]["horizon"], config["sample_size"]
        dimension = config["dgp"].get("dimension", 6)
        metadata = {
            "config_id": config["config_id"], "design": config["design"],
            "horizon": horizon, "T": horizon, "sample_size": size, "n": size,
            "dimension": dimension, "p": dimension,
            "gamma": config["dgp"].get("gamma", 0.99),
            "planned_replications": config["replications"], **_diagnostic_metadata(records),
        }
        summary = summarize(records, reference, metadata=metadata)
        comparisons = paired_comparisons(records, reference, metadata=metadata)
        write_table_bundle(summary, comparisons, directory / "tables")
        all_summaries.extend(summary)
        all_comparisons.extend(comparisons)
    if all_summaries:
        write_table_bundle(all_summaries, all_comparisons, run_dir / "tables")
        write_json(run_dir / "summary.json", all_summaries)
        write_json(run_dir / "paired_comparisons.json", all_comparisons)
        if plots:
            from .visualization import plot_performance
            plot_performance(all_summaries, run_dir / "figures", comparison_rows=all_comparisons)
    return all_summaries


def _coordinator_failure(job: tuple, error: BaseException) -> dict:
    """Persist a job identity even when a process fails outside its job handler."""
    config, replication, directory = job
    record = {"state": "failed", "config_id": config["config_id"],
              "replication": replication, "elapsed_seconds": 0.0,
              "finished_at": utc_now(), "updated_at": utc_now(),
              "error": f"{type(error).__name__}: {error}",
              "traceback": "".join(traceback.format_exception(error))}
    destination = Path(directory)
    write_json(destination / "result.json", record)
    write_json(destination / "heartbeat.json", record)
    return record


def _stop_pool(pool: ProcessPoolExecutor) -> None:
    """Stop only this coordinator's workers before reporting interruption.

    Python 3.14 exposes terminate_workers. On older Python releases the owned
    Process objects are terminated directly, then joined by shutdown. No worker
    is left running after the coordinator releases its exclusive run lock.
    """
    terminate = getattr(pool, "terminate_workers", None)
    if terminate is not None:
        terminate()
    else:
        for process in list((getattr(pool, "_processes", None) or {}).values()):
            if process.is_alive():
                process.terminate()
        pool.shutdown(wait=True, cancel_futures=True)


def run_suite(suite: dict, configurations: list[dict], run_dir: str | Path, workers: int = 1) -> dict:
    if workers < 1:
        raise ValueError("workers must be a positive integer.")
    if workers > 1 and any(config["training"]["device"] != "cpu" for config in configurations):
        raise ValueError("Use one worker for CUDA/MPS jobs, or explicitly choose CPU workers.")
    if not configurations:
        raise ValueError("The suite has no configurations.")
    # Protect caller-owned configuration objects from saved-default materialization.
    configurations = deepcopy(configurations)
    from .dgp import build_dgp
    for config in configurations:
        config["dgp"] = asdict(build_dgp(config["design"], config.get("dgp", {})))
    run_dir = Path(run_dir).resolve()
    start = time.monotonic()
    source = source_manifest()
    with coordinator_lock(run_dir):
        old_path = run_dir / "manifest.json"
        if old_path.exists():
            old = json.loads(old_path.read_text())
            if old["source"]["source_hash"] != source["source_hash"]:
                raise ValueError("Source changed since this run. Use a new output directory to preserve reproducibility.")
        manifest = {"schema_version": 1, "name": suite.get("name", run_dir.name),
                    "description": suite.get("description", ""), "updated_at": utc_now(),
                    "source": source, "workers": workers, "configurations": configurations}
        write_json(old_path, manifest)
        total = sum(config["replications"] for config in configurations)
        status = {"state": "preparing", "started_at": utc_now(), "updated_at": utc_now(),
                  "total": total, "completed": 0, "failed": 0, "active": 0,
                  "workers": workers, "elapsed_seconds": 0.0, "eta_seconds": None,
                  "name": manifest["name"], "configurations": [], "reference": None}
        config_by_id = {config["config_id"]: config for config in configurations}
        # Each existing checkpoint is read once. Later completions replace one
        # cached record and update two counters; progress never rescans the run.
        records = {config["config_id"]: {record["replication"]: record for record in load_records(run_dir, config, compact=True)}
                   for config in configurations}
        counts = {config["config_id"]: {"completed": 0, "failed": 0} for config in configurations}
        jobs = []
        for config in configurations:
            config_id = config["config_id"]
            for replication in range(config["replications"]):
                previous = records[config_id].get(replication)
                if previous is not None and previous.get("state") == "completed":
                    counts[config_id]["completed"] += 1
                else:
                    if previous is not None:
                        append_event(run_dir / "events.jsonl", {"event": "retry_scheduled", "config_id": config_id,
                                                               "replication": replication, "previous_error": previous.get("error")})
                        # Current-run progress counts the retry as pending.
                        records[config_id][replication] = {**previous, "state": "pending"}
                    jobs.append((config, replication, str(replication_directory(run_dir, config, replication))))
        duration_sum, duration_count = 0.0, 0
        completed_jobs = 0
        report_interval = max(10, min(100, total // 5))
        last_reference_write = 0.0

        def cached_records() -> dict[str, list[dict]]:
            return {config_id: [record for record in values.values() if record.get("state") in {"completed", "failed"}]
                    for config_id, values in records.items()}

        def update_status():
            rows = [{"config_id": config_id, "design": config_by_id[config_id]["design"],
                     "horizon": config_by_id[config_id]["dgp"]["horizon"],
                     "dimension": config_by_id[config_id]["dgp"].get("dimension", 6),
                     "sample_size": config_by_id[config_id]["sample_size"],
                     "total": config_by_id[config_id]["replications"], **count}
                    for config_id, count in counts.items()]
            status["configurations"] = rows
            status["completed"] = sum(row["completed"] for row in rows)
            status["failed"] = sum(row["failed"] for row in rows)
            status["elapsed_seconds"] = time.monotonic() - start
            status["updated_at"] = utc_now()
            remaining = total - status["completed"] - status["failed"]
            status["eta_seconds"] = (duration_sum / duration_count * remaining / workers
                                     if duration_count and remaining else None)
            write_json(run_dir / "progress.json", status)

        def accept(result: dict, job: tuple):
            nonlocal duration_sum, duration_count, completed_jobs
            config, replication, directory = job
            config_id = config["config_id"]
            path = Path(directory) / "result.json"
            try:
                full_record = json.loads(path.read_text())
                if full_record.get("config_id") != config_id or full_record.get("replication") != replication:
                    raise ValueError("The worker checkpoint does not match its submitted job identity.")
                if full_record.get("state") not in {"completed", "failed"}:
                    raise ValueError("The worker returned without a terminal checkpoint.")
            except (OSError, json.JSONDecodeError, ValueError) as error:
                full_record = _coordinator_failure(job, error)
            previous = records[config_id].get(replication, {}).get("state")
            if previous in counts[config_id]:
                counts[config_id][previous] -= 1
            records[config_id][replication] = _compact_record(full_record)
            counts[config_id][full_record["state"]] += 1
            duration_sum += float(full_record.get("elapsed_seconds", 0.0))
            duration_count += 1
            completed_jobs += 1
            append_event(run_dir / "events.jsonl", {key: full_record[key] for key in
                         ("state", "config_id", "replication", "elapsed_seconds", "error") if key in full_record})
            update_status()
            count = status["completed"] + status["failed"]
            print(f"[{count}/{total}] {config_id} replication={replication} "
                  f"{full_record['state']} ({full_record.get('elapsed_seconds', 0.0):.2f}s)", flush=True)
            if completed_jobs % report_interval == 0:
                export_reports(run_dir, plots=False, records_by_config=cached_records())

        pool = None
        try:
            for config in configurations:
                directory = run_dir / "configurations" / config["config_id"]
                write_json(directory / "config.json", config)

                def reference_progress(event, config=config):
                    nonlocal last_reference_write
                    previous_phase = (status.get("reference") or {}).get("phase")
                    status["reference"] = {"config_id": config["config_id"], **event}
                    status["state"] = "reference"
                    now = time.monotonic()
                    if (now - last_reference_write >= 1.0 or event.get("completed") == event.get("total")
                            or previous_phase != event.get("phase")):
                        update_status()
                        last_reference_write = now

                reference = _reference(config, run_dir, source, reference_progress)
                write_json(directory / "reference.json", reference)
            status["state"] = "running"
            status["reference"] = None
            update_status()
            append_event(run_dir / "events.jsonl", {"event": "started", "pending_jobs": len(jobs), "workers": workers})
            if workers == 1:
                for job in jobs:
                    status["active"] = 1
                    update_status()
                    try:
                        result = _replication_job(*job)
                    except Exception as error:
                        result = _coordinator_failure(job, error)
                    status["active"] = 0
                    accept(result, job)
            elif jobs:
                context = multiprocessing.get_context("spawn")
                pool = ProcessPoolExecutor(max_workers=workers, mp_context=context)
                futures = {}
                for job in jobs:
                    try:
                        futures[pool.submit(_replication_job, *job)] = job
                    except Exception as error:
                        accept(_coordinator_failure(job, error), job)
                status["active"] = min(workers, len(futures))
                update_status()
                remaining_futures = len(futures)
                for future in as_completed(futures):
                    job = futures[future]
                    try:
                        result = future.result()
                    except Exception as error:
                        result = _coordinator_failure(job, error)
                    remaining_futures -= 1
                    status["active"] = min(workers, remaining_futures)
                    accept(result, job)
                pool.shutdown(wait=True)
                pool = None
        except KeyboardInterrupt:
            status["state"] = "stopping"
            update_status()
            if pool is not None:
                _stop_pool(pool)
                pool = None
            status["state"] = "interrupted"
            status["active"] = 0
            update_status()
            append_event(run_dir / "events.jsonl", {"event": "interrupted"})
            raise
        except Exception as error:
            if pool is not None:
                _stop_pool(pool)
                pool = None
            status["state"] = "failed"
            status["active"] = 0
            status["error"] = f"{type(error).__name__}: {error}"
            update_status()
            append_event(run_dir / "events.jsonl", {"event": "coordinator_failed", "error": status["error"]})
            raise
        status["active"] = 0
        status["state"] = "completed" if not status["failed"] else "completed_with_failures"
        update_status()
        export_reports(run_dir, records_by_config=cached_records())
        append_event(run_dir / "events.jsonl", {"event": status["state"]})
        return status
