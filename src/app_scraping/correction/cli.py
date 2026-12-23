"""Inspect frozen production evidence and replay the accepted Type 1 correction."""

import argparse
import csv
import json
from pathlib import Path
import sqlite3

from ..paths import PROJECT_ROOT
from ..pipeline_state import Pause
from .baseline import STAGES
from .exports import publish_type1
from .store import run_type1
from .type1_source import read_type1_source
from .type2_source import read_type2_source
from .validation import CORRECTION_DELIVERY, CORRECTION_ROOT


DATA = PROJECT_ROOT / "data"
DELIVERY = PROJECT_ROOT / "delivery"
TYPE1_REPORT = PROJECT_ROOT / "archive/analysis/type1-production-970-final/verification.json"


def source_options(command, kinds):
    command.add_argument("--type", choices=kinds, required=True)
    command.add_argument("--data-root", type=Path, default=DATA / "production")
    command.add_argument("--reviewed", type=Path, default=DELIVERY / "Type1/Type1-970-reviewed.utf8.csv")
    command.add_argument("--review-report", type=Path, default=TYPE1_REPORT)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect-source", help="verify sealed question and case evidence")
    source_options(inspect, ("type1", "type2"))
    inspect.add_argument("--delivery", type=Path, default=DELIVERY / "Type2", help="sealed Type 2 delivery")

    run = commands.add_parser("run", help="compare Type 1 stages with the offline historical benchmark")
    source_options(run, ("type1",))
    run.add_argument("--stage", choices=(*STAGES, "all"), default="all", help="run through this stage")
    run.add_argument("--run-id", required=True)
    run.add_argument("--evidence-dir", type=Path, required=True, help="root of the preserved historical evidence")

    export = commands.add_parser("export", help="publish the verified historical final to its own version directory")
    source_options(export, ("type1",))
    export.add_argument("--run-id", required=True)
    export.add_argument("--xlsx", action="store_true", help="also build and read back a Type 1 Excel file locally")
    args = parser.parse_args(argv)

    try:
        if args.type == "type2":
            output = read_type2_source(args.data_root, args.delivery).summary()
        else:
            snapshot = read_type1_source(args.data_root, args.reviewed, args.review_report)
            if args.command == "inspect-source":
                output = snapshot.identity
            elif args.command == "run":
                output = run_type1(CORRECTION_ROOT, args.run_id, snapshot, args.evidence_dir, args.stage)
            else:
                output = {"csv": str(publish_type1(CORRECTION_ROOT, CORRECTION_DELIVERY, args.run_id,
                                                   snapshot, xlsx=args.xlsx))}
    except (Pause, OSError, ValueError, KeyError, TypeError, AssertionError, csv.Error, sqlite3.DatabaseError) as error:
        parser.exit(1, f"correction: {error}\n")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
