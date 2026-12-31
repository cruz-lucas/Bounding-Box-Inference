"""Command-line entry point to run the incomplete trials of batches again. See docs/recovery.md."""

import argparse
import sys
from pathlib import Path
from typing import Optional

from bbi.recovery import RecoveryRefused, lock, plan
from train import resume_training


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Run the incomplete trials of batches again.")
    parser.add_argument("batches", nargs="+", type=Path, help="Batch directories")
    parser.add_argument("--dry-run", action="store_true", help="Show the plan and run nothing")
    parser.add_argument(
        "--max_workers", type=int, default=None, help="Maximum number of parallel workers"
    )
    args = parser.parse_args(argv)

    try:
        with lock(args.batches):
            recovery = plan(args.batches)
            print(recovery.describe(), flush=True)
            if not args.dry_run:
                resume_training(recovery, max_workers=args.max_workers)
    except RecoveryRefused as e:
        print(e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
