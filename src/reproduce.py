"""Short example and trials of the matrix, from the command line. See docs/reproduction.md."""

import argparse
import multiprocessing as mp
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import train
from bbi.logging.batch import start_batch
from bbi.protocol import Trial, load_trials
from bbi.recovery import Plan, RecoveryRefused, lock, plan, read_manifest
from bbi.utils import TrainingConfig
from bbi.validation import summarize, validate

TRIALS = load_trials()
DISCOUNTS = sorted({trial.discount for trial in TRIALS}, reverse=True)
VARIANTS = list(dict.fromkeys(trial.variant for trial in TRIALS))
SEEDS = sorted({trial.seed for trial in TRIALS})

# The example: two seeds of BBI at discount 0.9, with short episodes.
EXAMPLE = {"discount": 0.9, "variant": "bbi", "seeds": (11, 12), "n_episodes": 5, "n_steps": 50}
# A full resume refuses batches whose values of these keys differ from the selected trials.
PROTOCOL_KEYS = ("discount", "variant", "n_episodes", "n_steps")
EXAMPLE_LABELS = {
    "experiment_name": "BBI_example",
    "run_group": "example",
    "notes": "Example data: not a reproduction",
}


def parse_seeds(text: str) -> List[int]:
    """Seeds from a list of numbers and ascending ranges, such as 11-20,25."""
    seeds = set()
    for part in text.split(","):
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", part.strip())
        if match is None or int(match[2] or match[1]) < int(match[1]):
            raise argparse.ArgumentTypeError(f"not a seed or an ascending range: {part!r}")
        seeds.update(range(int(match[1]), int(match[2] or match[1]) + 1))
    outside = sorted(seeds - set(SEEDS))
    if outside:
        raise argparse.ArgumentTypeError(
            f"seeds must be in {SEEDS[0]}-{SEEDS[-1]}. Got: {', '.join(map(str, outside))}"
        )
    return sorted(seeds)


def positive(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer. Got: {text}")
    return value


def parse_args(argv: Optional[list]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the example or trials of the matrix.")
    commands = parser.add_subparsers(dest="command", required=True)

    example = commands.add_parser("example", help="Short run with example data, then validate it")
    full = commands.add_parser("full", help="Trials of the experiment matrix")
    for command in (example, full):
        command.add_argument(
            "--output", type=Path, default=Path("logs"), help="Directory of the batches"
        )
        command.add_argument(
            "--max_workers", type=positive, default=None, help="Maximum number of parallel workers"
        )

    full.add_argument(
        "--discount",
        required=True,
        choices=[str(d) for d in DISCOUNTS] + ["all"],
        help="Discount to run, or all",
    )
    full.add_argument(
        "--variant",
        required=True,
        action="append",
        choices=VARIANTS + ["all"],
        help="Variant to run, or all. Repeat it for more",
    )
    full.add_argument(
        "--seeds",
        type=parse_seeds,
        default=SEEDS,
        help=f"Seeds, such as 11-20,25. The default is {SEEDS[0]}-{SEEDS[-1]}",
    )
    full.add_argument("--dry-run", action="store_true", help="List the trials and run nothing")
    full.add_argument(
        "--resume", action="store_true", help="Run only the trials without a completed attempt"
    )
    return parser.parse_args(argv)


def select(args: argparse.Namespace) -> Dict[Tuple[float, str], List[Trial]]:
    """Selected trials, by configuration, in the order of the matrix."""
    discounts = DISCOUNTS if args.discount == "all" else [float(args.discount)]
    variants = VARIANTS if "all" in args.variant else args.variant
    selection: Dict[Tuple[float, str], List[Trial]] = {}
    for trial in TRIALS:
        if trial.discount in discounts and trial.variant in variants and trial.seed in args.seeds:
            selection.setdefault((trial.discount, trial.variant), []).append(trial)
    return selection


def matrix_config(trial: Trial) -> TrainingConfig:
    """Settings of a trial from the matrix, with the labels of a matrix run."""
    labels = {"experiment_name": "BBI_matrix", "run_group": trial.variant}
    return TrainingConfig(**{**trial.parameters, **labels})


def launch(config: TrainingConfig, seeds: List[int], directory: Path, max_workers: int) -> Path:
    """Train the seeds of a configuration in a new batch, as src/main.py does."""
    train.setup_experiment(config)
    batch_dir = start_batch(config, seeds, directory=directory)
    print(f"Batch: {batch_dir}", flush=True)
    train.run_batch(
        [TrainingConfig(**{**config.to_dict(), "seed": s}) for s in seeds], batch_dir, max_workers
    )
    return batch_dir


def batches_in(directory: Path) -> List[Path]:
    """Batch directories of a configuration."""
    return sorted(path for path in directory.glob("*") if (path / "manifest.json").is_file())


def check_protocol(args: argparse.Namespace, selection: Dict) -> None:
    """Refuse to resume when a batch of a selected configuration is outside the protocol.

    It runs before any launch and any lock, so that a refusal trains and creates nothing.

    Raises:
        RecoveryRefused: A batch has another configuration or other lengths than the protocol.
    """
    for (discount, variant), trials in selection.items():
        expected = trials[0].parameters
        for path in batches_in(args.output / str(discount) / variant):
            config = (read_manifest(path) or {}).get("config")
            if not isinstance(config, dict):
                continue  # The validator in plan reports it.
            differ = [key for key in PROTOCOL_KEYS if config.get(key) != expected[key]]
            if differ:
                values = ", ".join(
                    f"{key} {config.get(key)!r}, not {expected[key]!r}" for key in differ
                )
                raise RecoveryRefused(
                    f"Cannot resume: batch {path.name} differs from the protocol: {values}"
                )


def recovery_plan(batch_dirs: List[Path], trials: List[Trial]) -> Plan:
    """Plan to complete the selected trials: those of the batches, and those never planned."""
    recovery = plan(batch_dirs)
    selected = {trial.seed for trial in trials}
    seed = {trial_id: int(trial_id.rsplit("/", 1)[1]) for trial_id in recovery.skipped}
    known = {s for _, s, _ in recovery.reruns} | set(seed.values())
    reruns = [rerun for rerun in recovery.reruns if rerun[1] in selected]
    reruns += [
        (f"{trial.discount}/{trial.variant}/{trial.seed}", trial.seed, "not planned")
        for trial in trials
        if trial.seed not in known
    ]
    skipped = [trial_id for trial_id in recovery.skipped if seed[trial_id] in selected]
    return Plan(recovery.batches, recovery.config, skipped, sorted(reruns, key=lambda r: r[1]))


def run_configuration(args, discount: float, variant: str, trials: List[Trial], workers: int):
    """Plan, launch or resume the selected trials of one configuration."""
    directory = args.output / str(discount) / variant
    print(f"{discount}/{variant}: {len(trials)} trials in {directory}", flush=True)
    existing = batches_in(directory) if args.resume else []
    with lock(existing):
        if existing:
            recovery = recovery_plan(existing, trials)
            print(recovery.describe(), flush=True)
            if not args.dry_run:
                batch_dir = train.resume_training(recovery, max_workers=workers)
                print(f"Batch: {batch_dir or 'none, nothing to run'}", flush=True)
        elif args.dry_run:
            print("\n".join(f"  {discount}/{variant}/{trial.seed}" for trial in trials))
        else:
            launch(matrix_config(trials[0]), [trial.seed for trial in trials], directory, workers)


def run_full(args: argparse.Namespace) -> int:
    selection = select(args)
    if args.resume:
        try:
            check_protocol(args, selection)
        except RecoveryRefused as e:
            print(e, file=sys.stderr)
            return 2
    workers = args.max_workers or mp.cpu_count()
    n_trials = sum(len(trials) for trials in selection.values())
    lengths = next(iter(selection.values()))[0].parameters
    episodes = n_trials * lengths["n_episodes"]
    steps = episodes * lengths["n_steps"]

    print(
        f"{'Plan' if args.dry_run else 'Run'}: {len(selection)} configurations, {n_trials} trials"
    )
    print(
        f"Episodes: {episodes}. Steps: {steps} training and {steps} evaluation. Workers: {workers}"
    )
    failed = []
    for (discount, variant), trials in selection.items():
        try:
            run_configuration(args, discount, variant, trials, workers)
        except RecoveryRefused as e:
            print(e, file=sys.stderr)
            return 2
        except RuntimeError as e:  # A seed failed. The other configurations still run.
            print(f"{discount}/{variant}: {e}", file=sys.stderr)
            failed.append(f"{discount}/{variant}")

    if args.dry_run:
        print("Dry run: nothing was trained.")
    elif failed:
        print(
            f"Failed: {', '.join(failed)}. Run the same command with --resume to run the "
            "incomplete trials again.",
            file=sys.stderr,
        )
        return 1
    else:
        print(
            f"Done. Validate the batches in {args.output}/<discount>/<variant>/ with src/validate.py."
        )
    return 0


def run_example(args: argparse.Namespace) -> int:
    trial = next(
        t for t in TRIALS if (t.discount, t.variant) == (EXAMPLE["discount"], EXAMPLE["variant"])
    )
    lengths = {"n_episodes": EXAMPLE["n_episodes"], "n_steps": EXAMPLE["n_steps"]}
    config = TrainingConfig(**{**trial.parameters, **lengths, **EXAMPLE_LABELS})
    seeds = list(EXAMPLE["seeds"])
    workers = args.max_workers or min(len(seeds), mp.cpu_count())
    print(
        f"Example: {trial.discount}/{trial.variant}, seeds {seeds}, "
        f"{config.n_episodes} episodes of {config.n_steps} steps. Not a reproduction.",
        flush=True,
    )
    try:
        batch_dir = launch(config, seeds, args.output / "example", workers)
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1

    report = validate(
        [batch_dir], discounts=[trial.discount], variants=[trial.variant], example=True
    )
    print(summarize(report))
    if any(issue["class"] == "provenance" for issue in report["issues"]):
        print("Commit or stash your local changes, then run the example again.")
    print(f"Example data: {batch_dir}")
    return 0 if report["valid"] else 1


def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)
    return run_example(args) if args.command == "example" else run_full(args)


if __name__ == "__main__":
    sys.exit(main())
