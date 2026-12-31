"""Cost pilot of one configuration of the matrix: time, memory and disk. See docs/benchmarks/."""

import argparse
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Optional

import reproduce
from bbi.utils import TrainingConfig
from bbi.validation import summarize, validate

# Pilots are not trials: their seeds are outside the matrix, and their labels, MLflow experiment
# and directory differ from those of a matrix run.
PILOT_SEEDS = range(9001, 10000)
PILOT_LABELS = {
    "experiment_name": "BBI_pilot",
    "run_group": "pilot",
    "notes": "Cost pilot: not a trial, never analyzed",
}


def parse_args(argv: Optional[list]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure one full-length pilot of a configuration."
    )
    parser.add_argument("--discount", required=True, type=float, choices=reproduce.DISCOUNTS)
    parser.add_argument("--variant", required=True, choices=reproduce.VARIANTS)
    parser.add_argument(
        "--seeds", default="9001", help="Pilot seeds in 9001-9999, such as 9001-9004"
    )
    parser.add_argument("--max_workers", type=reproduce.positive, default=None)
    parser.add_argument("--output", type=Path, default=Path("logs/pilot"), help="Pilot directory")
    args = parser.parse_args(argv)
    first, _, last = args.seeds.partition("-")
    args.seeds = list(range(int(first), int(last or first) + 1))
    if not args.seeds or not set(args.seeds) <= set(PILOT_SEEDS):
        parser.error(f"pilot seeds must be in {PILOT_SEEDS[0]}-{PILOT_SEEDS[-1]}")
    return args


def peak_rss(who: int) -> int:
    """Peak resident memory in bytes. Linux reports kilobytes, macOS bytes."""
    peak = resource.getrusage(who).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def disk_use(paths) -> dict:
    """Files and allocated bytes under the paths."""
    files = allocated = 0
    for path in paths:
        for item in [path, *path.rglob("*")]:
            if item.is_file():
                files += 1
                allocated += item.stat().st_blocks * 512
    return {"files": files, "bytes": allocated}


def mlflow_runs(batch_id: str) -> list:
    """Run directories of the batch in the MLflow file store of the current directory."""
    return [
        tag.parents[1]
        for tag in Path("mlruns").glob("*/*/tags/batch_id")
        if tag.read_text().strip() == batch_id
    ]


def hardware() -> dict:
    return {
        "machine": platform.machine(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "memory_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
    }


def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)
    trial = next(
        t for t in reproduce.TRIALS if (t.discount, t.variant) == (args.discount, args.variant)
    )
    config = TrainingConfig(**{**trial.parameters, **PILOT_LABELS})
    workers = args.max_workers or len(args.seeds)

    # MLflow writes to ./mlruns, so the pilots keep their own store in the pilot directory.
    args.output.mkdir(parents=True, exist_ok=True)
    os.chdir(args.output)
    before, start = resource.getrusage(resource.RUSAGE_CHILDREN), time.perf_counter()
    batch_dir = reproduce.launch(
        config, args.seeds, Path(str(args.discount)) / args.variant, workers
    )
    wall = time.perf_counter() - start
    after = resource.getrusage(resource.RUSAGE_CHILDREN)

    report = validate([batch_dir], discounts=[args.discount], variants=[args.variant], example=True)
    print(summarize(report))
    episodes = report["counts"]["episode_rows"]
    full_length = (config.n_episodes, config.n_steps) == (600, 500)
    manifest = json.loads((batch_dir / "manifest.json").read_text())
    result = {
        "batch_id": batch_dir.name,
        "discount": args.discount,
        "variant": args.variant,
        "seeds": args.seeds,
        "workers": workers,
        "source": manifest["source"],
        "hardware": hardware(),
        "wall_seconds": round(wall, 2),
        "cpu_seconds": round(
            after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime, 2
        ),
        "peak_rss_bytes": {
            "parent": peak_rss(resource.RUSAGE_SELF),
            "largest_worker": peak_rss(resource.RUSAGE_CHILDREN),
        },
        "records": disk_use([batch_dir]),
        "mlflow": disk_use(mlflow_runs(batch_dir.name)),
        "episodes": episodes,
        "valid": report["valid"] and full_length and episodes == 600 * len(args.seeds),
    }
    with open("pilots.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
