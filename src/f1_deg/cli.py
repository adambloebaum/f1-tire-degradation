"""Command-line interface for the f1-tire-degradation pipeline."""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="f1-deg",
        description="Hierarchical Bayesian F1 tire degradation & pit-strategy pipeline.",
    )
    parser.add_argument(
        "stage",
        choices=[
            "fetch",
            "pirelli",
            "prepare",
            "frequentist",
            "bayesian",
            "evaluate",
            "figures",
            "explorer",
            "all",
        ],
        help="Pipeline stage to execute.",
    )
    args = parser.parse_args(argv)

    stages = (
        ["pirelli", "prepare", "frequentist", "bayesian", "evaluate", "figures", "explorer"]
        if args.stage == "all"
        else [args.stage]
    )

    for st in stages:
        print(f"\n>>> Running stage: {st}", flush=True)
        if st == "fetch":
            from f1_deg.fetch_openf1 import main as run_stage
        elif st == "pirelli":
            from f1_deg.pirelli import main as run_stage
        elif st == "prepare":
            from f1_deg.prepare import main as run_stage
        elif st == "frequentist":
            from f1_deg.frequentist import main as run_stage
        elif st == "bayesian":
            from f1_deg.bayesian import main as run_stage
        elif st == "evaluate":
            from f1_deg.evaluate import main as run_stage
        elif st == "figures":
            from f1_deg.figures import main as run_stage
        elif st == "explorer":
            from f1_deg.explorer_data import main as run_stage
        else:
            raise ValueError(f"Unknown stage: {st}")
        run_stage()

    return 0


if __name__ == "__main__":
    sys.exit(main())
