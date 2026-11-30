"""Export completed manuscript reruns to the tables used by the figure renderer.

Run checkpoints are read only. The destination must be a new or empty directory;
the tables bundled with the submission are never overwritten.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
METHODS = ("direct", "srw", "asrw", "asrw_oracle_score")
STUDIES = {"benchmark": (24, 24000), "pricing": (1, 500), "horizon": (14, 2800)}
REPLICATION_FIELDS = (
    "study", "config_id", "design", "T", "n", "p", "gamma", "replication",
    "trajectory_seed", "fit_seed", "method", "estimate", "se", "reference_estimate",
    "reference_mc_se", "ci_lower", "ci_upper", "covered_reference",
)
STEP_FIELDS = ("design", "T", "p", "gamma", "cache_key", "n_mc", "step", "estimate",
               "mc_se", "difference_to_smallest_step", "difference_mc_se")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def _export_study(study, run_dir, expected_configs, current_source, writer, references):
    """Read one configuration's checkpoints at a time; retain no training histories."""
    from dynamic_mpe.config import seed_for
    manifest = read_json(run_dir / "manifest.json")
    progress = read_json(run_dir / "progress.json")
    expected_total = sum(c["replications"] for c in expected_configs)
    require(manifest.get("source", {}).get("source_hash") == current_source["source_hash"]
            and manifest["source"].get("files") == current_source["files"],
            f"Statistical source mismatch in {study}.")
    require(manifest.get("configurations") == expected_configs,
            f"Resolved settings or seeds differ from the exact {study} configuration.")
    require(progress.get("state") == "completed" and progress.get("failed") == 0
            and progress.get("completed") == progress.get("total") == expected_total,
            f"The {study} run is incomplete or has unresolved failures.")
    summaries = read_json(run_dir / "summary.json")
    keys = [(r["config_id"], r["method"]) for r in summaries]
    expected_keys = {(c["config_id"], m) for c in expected_configs for m in METHODS}
    require(len(keys) == len(set(keys)) == len(expected_keys) and set(keys) == expected_keys,
            f"The saved {study} summary is missing or duplicating configurations.")
    by_key = dict(zip(keys, summaries))
    output_rows, count = [], 0
    for index, config in enumerate(expected_configs, 1):
        cid, size = config["config_id"], config["replications"]
        print(json.dumps({"study": study, "configuration": index,
                          "configurations": len(expected_configs), "config_id": cid,
                          "replications": size}), flush=True)
        directory = run_dir / "configurations" / cid
        require(read_json(directory / "config.json") == config, f"Saved settings differ for {cid}.")
        reference = read_json(directory / "reference.json")
        require(reference.get("dgp") == config["dgp"]
                and reference.get("n_mc") == config["reference"]["n_mc"]
                and reference.get("seed") == config["reference"]["seed"]
                and reference.get("step") == config["reference"]["step"]
                and finite(reference.get("estimate")) and finite(reference.get("mc_se"))
                and reference["mc_se"] >= 0, f"Invalid numerical reference for {cid}.")
        meta = {"config_id": cid, "design": config["design"], "T": config["dgp"]["horizon"],
                "n": config["sample_size"], "p": config["dgp"].get("dimension", 6),
                "gamma": config["dgp"].get("gamma", 0.99)}
        critical_values = set()
        for method in METHODS:
            summary = by_key[(cid, method)]
            require(summary.get("n_replications") == summary.get("n_valid") == size
                    and summary.get("n_valid_intervals") == size
                    and summary.get("n_failed") == summary.get("n_failed_intervals") == 0,
                    f"The saved summary is incomplete for {cid}/{method}.")
            require(summary.get("reference_estimate") == reference["estimate"]
                    and summary.get("reference_mc_se") == reference["mc_se"],
                    f"Summary/reference mismatch for {cid}/{method}.")
            critical = summary.get("critical_value")
            require(finite(critical) and critical > 0, f"Invalid critical value for {cid}.")
            critical_values.add(critical)
            row = {**summary, "study": "horizon" if study == "horizon" else "paper"}
            row.update(meta)
            output_rows.append(row)
        require(len(critical_values) == 1, f"Inconsistent interval construction for {cid}.")
        critical = critical_values.pop()
        law = (config["design"], json.dumps(config["dgp"], sort_keys=True))
        if law in references:
            previous = references[law]
            require(all(previous.get(k) == reference.get(k)
                        for k in ("estimate", "mc_se", "step", "n_mc", "seed")),
                    f"Duplicate laws have inconsistent references for {cid}.")
        else:
            allowed = ("estimate", "mc_se", "step", "n_mc", "seed", "batch_size", "method",
                       "common_random_numbers", "dgp", "step_grid", "covariance_of_means",
                       "independent_score_check", "forward_minus_score_check", "difference_mc_se",
                       "cache_key")
            references[law] = {"design": meta["design"], "T": meta["T"], "p": meta["p"],
                               "gamma": meta["gamma"],
                               **{k: reference[k] for k in allowed if k in reference}}
        rep_dir = directory / "replications"
        require({p.name for p in rep_dir.iterdir() if p.is_dir()}
                == {f"{i:06d}" for i in range(size)}, f"Missing or unexpected checkpoints for {cid}.")
        for replication in range(size):
            # Parsing one JSON at a time avoids retaining large epoch histories.
            record = read_json(rep_dir / f"{replication:06d}" / "result.json")
            require(record.get("state") == "completed" and record.get("config_id") == cid
                    and record.get("replication") == replication,
                    f"Incomplete checkpoint for {cid}, replication {replication}.")
            require(record.get("seed") == seed_for(config["seed"], "trajectory", replication)
                    and record.get("fit_seed") == seed_for(config["seed"], "nuisance", replication),
                    f"Checkpoint seed mismatch for {cid}, replication {replication}.")
            for method in METHODS:
                result = record.get("methods", {}).get(method, {})
                estimate, se = result.get("estimate"), result.get("se")
                require(finite(estimate) and finite(se) and se >= 0,
                        f"Invalid estimate or SE for {cid}/{method}, replication {replication}.")
                lower, upper = estimate - critical * se, estimate + critical * se
                writer.writerow({"study": study, **meta, "replication": replication,
                                 "trajectory_seed": record["seed"], "fit_seed": record["fit_seed"],
                                 "method": method, "estimate": estimate, "se": se,
                                 "reference_estimate": reference["estimate"],
                                 "reference_mc_se": reference["mc_se"], "ci_lower": lower,
                                 "ci_upper": upper,
                                 "covered_reference": int(lower <= reference["estimate"] <= upper)})
                count += 1
    return output_rows, count


def _export_runs(run_dirs, output, plans, current_source):
    """Build a new table directory atomically after all supplied studies pass."""
    output = Path(output).resolve()
    require(output != (ROOT / "tables").resolve(), "The bundled tables cannot be overwritten.")
    require(not output.exists() or (output.is_dir() and not any(output.iterdir())),
            "The output directory must be new or empty.")
    require(all(output != p.resolve() and p.resolve() not in output.parents for p in run_dirs.values()),
            "The table destination must be outside the input run directories.")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".export-results-", dir=output.parent))
    summaries, references, total, manifests = [], {}, 0, {}
    try:
        with (staging / "replication_estimates.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=REPLICATION_FIELDS)
            writer.writeheader()
            for study in STUDIES:
                rows, count = _export_study(study, run_dirs[study], plans[study],
                                            current_source, writer, references)
                summaries.extend(rows)
                total += count
                manifests[study] = hashlib.sha256((run_dirs[study] / "manifest.json").read_bytes()).hexdigest()
        from dynamic_mpe.reporting import write_csv
        write_csv(summaries, staging / "simulation_summary.csv")
        reference_rows = list(references.values())
        (staging / "reference_values.json").write_text(json.dumps(reference_rows, indent=2) + "\n")
        with (staging / "reference_step_checks.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=STEP_FIELDS)
            writer.writeheader()
            for reference in reference_rows:
                meta = {k: reference.get(k, "") for k in ("design", "T", "p", "gamma", "cache_key", "n_mc")}
                for point in reference.get("step_grid", []):
                    writer.writerow({**meta, **{k: point[k] for k in STEP_FIELDS if k in point}})
        report = {"status": "passed", "statistical_source_hash": current_source["source_hash"],
                  "input_manifest_hashes": manifests, "estimator_records": total,
                  "summary_rows": len(summaries), "reference_laws": len(reference_rows),
                  "input_runs_modified": False}
        (staging / "export_audit.json").write_text(json.dumps(report, indent=2) + "\n")
        if output.exists():
            output.rmdir()  # Fail safely if another process added files meanwhile.
        staging.rename(output)
        return report
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs",
                        help="Parent directory containing completed benchmark, pricing and horizon runs")
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced-tables",
                        help="New or empty destination; defaults to reproduced-tables")
    args = parser.parse_args(argv)
    from dynamic_mpe.config import expand_suite
    from dynamic_mpe.storage import source_manifest
    source = source_manifest()
    frozen = read_json(ROOT / "reproducibility/source_manifest.json")
    require(source["source_hash"] == frozen["statistical_source_hash"],
            "Statistical source differs from the recorded submission source.")
    recorded = {s["study"]: s for s in read_json(ROOT / "reproducibility/experiments.json")["studies"]}
    plans = {}
    for study, (count, total) in STUDIES.items():
        config_path = ROOT / "configs" / f"shared_history_{study}.json"
        _, configs = expand_suite(config_path)
        require(configs == recorded[study]["configurations"]
                and hashlib.sha256(config_path.read_bytes()).hexdigest() == recorded[study]["config_sha256"],
                f"The {study} settings differ from the recorded manuscript settings.")
        require(len(configs) == count and sum(c["replications"] for c in configs) == total,
                f"The {study} configuration is not the complete manuscript plan.")
        require(all(c["features"]["q"] == c["features"]["score"] == "full_history" for c in configs),
                "Both nuisance learners must use full observed histories.")
        plans[study] = configs
    report = _export_runs({s: args.runs / s for s in STUDIES}, args.output, plans, source)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
