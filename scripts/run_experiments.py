"""Run the manuscript experiments without changing their recorded settings."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

STUDIES = {
    "benchmark": "shared_history_benchmark.json",
    "pricing": "shared_history_pricing.json",
    "horizon": "shared_history_horizon.json",
    "smoke": "smoke.json",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=[*STUDIES, "all"], required=True)
    parser.add_argument("--horizon", type=int,
                        help="Select an existing benchmark/horizon configuration, retaining its seed and ID")
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--plan", action="store_true", help="Display configurations without fitting models")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.horizon is not None and args.study not in {"benchmark", "horizon"}:
        parser.error("--horizon applies only to the benchmark or horizon study")
    from dynamic_mpe.config import expand_suite

    studies = ("benchmark", "pricing", "horizon") if args.study == "all" else (args.study,)
    failures = 0
    for study in studies:
        suite, configurations = expand_suite(ROOT / "configs" / STUDIES[study])
        if args.horizon is not None:
            configurations = [c for c in configurations if c["dgp"]["horizon"] == args.horizon]
        if not configurations:
            parser.error("No existing configuration matches that horizon")
        suffix = f"-T{args.horizon}" if args.horizon is not None else ""
        run_dir = args.output / (study + suffix)
        print(json.dumps({
            "study": study,
            "configurations": len(configurations),
            "replications": sum(c["replications"] for c in configurations),
            "config_ids": [c["config_id"] for c in configurations],
            "mode": "plan" if args.plan else "run",
        }), flush=True)
        if not args.plan:
            from dynamic_mpe.runner import run_suite
            status = run_suite(suite, configurations, run_dir, args.workers)
            print(json.dumps(status), flush=True)
            failures += status["failed"]
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
