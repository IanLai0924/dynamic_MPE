"""Check all saved estimates against the manuscript summaries and exact configurations."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
METHODS = {"direct", "srw", "asrw", "asrw_oracle_score"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=ROOT / "tables")
    args = parser.parse_args(argv)
    tables = args.tables
    inputs = [tables / "replication_estimates.csv", tables / "simulation_summary.csv"]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    from dynamic_mpe.config import expand_suite, seed_for
    configs = {}
    expected = {"benchmark": (24, 24000), "pricing": (1, 500), "horizon": (14, 2800)}
    for study, (count, total) in expected.items():
        _, resolved = expand_suite(ROOT / "configs" / f"shared_history_{study}.json")
        assert len(resolved) == count and sum(c["replications"] for c in resolved) == total
        for config in resolved:
            assert config["features"]["q"] == config["features"]["score"] == "full_history"
            configs[(study, config["config_id"])] = config
    groups = defaultdict(list)
    with inputs[0].open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["study"], row["config_id"])
            config = configs[key]
            rep = int(row["replication"])
            assert row["method"] in METHODS
            assert int(row["trajectory_seed"]) == seed_for(config["seed"], "trajectory", rep)
            assert int(row["fit_seed"]) == seed_for(config["seed"], "nuisance", rep)
            groups[(*key, row["method"])].append(row)
    with inputs[1].open(newline="") as stream:
        summaries = list(csv.DictReader(stream))
    assert len(summaries) == len(groups) == 156
    seen = set()
    for summary in summaries:
        study = "horizon" if summary["study"] == "horizon" else summary["design"]
        key = (study, summary["config_id"], summary["method"])
        assert key not in seen
        seen.add(key)
        rows = groups[key]
        config = configs[key[:2]]
        size = config["replications"]
        assert len(rows) == int(summary["n_valid"]) == int(summary["n_replications"]) == size
        assert int(summary["n_failed"]) == 0
        assert {int(r["replication"]) for r in rows} == set(range(size))
        reference = float(summary["reference_estimate"])
        critical = float(summary["critical_value"])
        values = np.asarray([float(r["estimate"]) for r in rows])
        ses = np.asarray([float(r["se"]) for r in rows])
        covered = []
        for row in rows:
            assert float(row["reference_estimate"]) == reference
            x, se = float(row["estimate"]), float(row["se"])
            assert math.isclose(float(row["ci_lower"]), x - critical * se, rel_tol=1e-12, abs_tol=1e-12)
            assert math.isclose(float(row["ci_upper"]), x + critical * se, rel_tol=1e-12, abs_tol=1e-12)
            yes = x - critical * se <= reference <= x + critical * se
            assert yes == bool(int(row["covered_reference"]))
            covered.append(yes)
        calculated = {
            "mean_estimate": values.mean(),
            "bias": np.mean(values - reference),
            "rmse": np.sqrt(np.mean((values - reference) ** 2)),
            "empirical_sd": values.std(ddof=1),
            "mean_se": ses.mean(),
            "coverage": np.mean(covered),
        }
        for field, value in calculated.items():
            assert math.isclose(float(summary[field]), float(value), rel_tol=1e-10, abs_tol=1e-12), (key, field)
        for metric in ("bias", "rmse"):
            assert math.isclose(float(summary[f"{metric}_mcse"]),
                                math.hypot(float(summary[f"{metric}_conditional_mcse"]),
                                           float(summary[f"{metric}_reference_mcse"])),
                                rel_tol=1e-12, abs_tol=1e-15)
    assert sum(len(rows) for rows in groups.values()) == 109200
    assert seen == set(groups)
    assert hashes == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    print(json.dumps({"status": "passed", "replications": 27300,
                      "estimator_records": 109200, "summary_rows": len(summaries),
                      "source_tables_unchanged": True}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
