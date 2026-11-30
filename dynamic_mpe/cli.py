"""Command-line entry points. Importing the package never starts simulations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _suite_arguments(parser):
    parser.add_argument("--config", type=Path, required=True, help="JSON experiment suite")
    parser.add_argument("--set", action="append", default=[], metavar="PATH=JSON",
                        help="Override a dotted suite key, e.g. defaults.training.epochs_q=80")
    parser.add_argument("--replications", type=int, help="Override R for every configuration")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Reproducible dynamic MPE experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Validate and display a suite without fitting models")
    _suite_arguments(plan)
    run = commands.add_parser("run", help="Run or resume a suite with atomic replication checkpoints")
    _suite_arguments(run)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--workers", type=int, default=1)
    status = commands.add_parser("status", help="Read progress without starting or interrupting work")
    status.add_argument("--run-dir", type=Path, required=True)
    report = commands.add_parser("report", help="Recreate tables and figures from saved replications")
    report.add_argument("--run-dir", type=Path, required=True)
    serve = commands.add_parser("serve", help="Serve a read-only live dashboard on localhost")
    serve.add_argument("--run-dir", type=Path, required=True)
    serve.add_argument("--port", type=int, default=8765)
    horizon = commands.add_parser("oracle-horizon", help="Run the analytically solvable oracle variance study")
    horizon.add_argument("--config", type=Path, required=True)
    horizon.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command in {"run", "plan"}:
        from .config import expand_suite
        suite, configs = expand_suite(args.config, args.set, args.replications)
        if args.command == "plan":
            payload = {"name": suite.get("name"), "configurations": len(configs),
                       "total_replications": sum(config["replications"] for config in configs),
                       "resolved_configurations": configs}
            print(json.dumps(payload, indent=2))
        else:
            from .runner import run_suite
            result = run_suite(suite, configs, args.output, args.workers)
            print(json.dumps(result, indent=2))
            return 1 if result["failed"] else 0
    elif args.command == "status":
        path = args.run_dir / "progress.json"
        if not path.exists():
            parser.error(f"No progress file at {path}")
        print(path.read_text())
    elif args.command == "report":
        from .runner import export_reports
        rows = export_reports(args.run_dir.resolve())
        print(f"Exported {len(rows)} estimator summary rows.")
    elif args.command == "serve":
        from .dashboard import serve_dashboard
        serve_dashboard(args.run_dir.resolve(), args.port)
    elif args.command == "oracle-horizon":
        from .horizon import run_oracle_horizon
        from .reporting import write_csv
        from .storage import source_manifest, utc_now, write_json
        from .visualization import plot_oracle_horizon
        options = json.loads(args.config.read_text())
        allowed = {"horizons", "n_mc", "gammas", "seed", "batch_size", "p"}
        if set(options) - allowed:
            parser.error("Unknown oracle-horizon configuration key.")
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / "manifest.json", {"kind": "oracle-horizon", "options": options,
                                                  "source": source_manifest(), "started_at": utc_now()})
        write_json(args.output / "progress.json", {"state": "running", "phase": "oracle variance simulation",
                                                  "updated_at": utc_now()})
        rows = run_oracle_horizon(**options)
        write_json(args.output / "oracle_horizon.json", rows)
        write_csv(rows, args.output / "oracle_horizon.csv")
        plot_oracle_horizon(rows, args.output / "figures")
        write_json(args.output / "progress.json", {"state": "completed", "updated_at": utc_now(),
                                                  "configurations": len(rows), "n_mc": options["n_mc"]})
        print(f"Saved {len(rows)} oracle variance configurations to {args.output}")
    return 0
