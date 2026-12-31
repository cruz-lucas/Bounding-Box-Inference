"""Validate the batches of a matrix run before analysis. See docs/validation.md.

The validator only reads. Its result depends on the set of records, not on their order or on the
order of the batches.
"""

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from bbi.logging.batch import SCHEMA_VERSION, trial_key
from bbi.protocol import load_trials

REPORT_VERSION = 1
DECLARATION_VERSION = 1

CLASSES = (
    "missing",
    "extra",
    "duplicate",
    "truncated",
    "malformed",
    "metrics",
    "stale",
    "mixed_protocol",
    "provenance",
)
# Fields of TrainingConfig that name a run and cannot change a value.
LABELS = {"experiment_name", "run_group", "notes", "debug"}
LENGTHS = {"n_episodes", "n_steps"}
IDENTITY = {
    "batch_id": (str,),
    "trial_id": (str,),
    "discount": (int, float),
    "variant": (str,),
    "seed": (int,),
    "attempt_id": (str,),
}
COUNTS = ("train/steps", "train/left_actions", "eval/steps", "eval/left_actions")
VALUES = (
    "train/total_reward",
    "train/discounted_return",
    "train/avg_td_error",
    "train/max_td_error",
    "eval/total_reward",
    "eval/discounted_return",
)
EPISODE_FIELDS = {"record", *IDENTITY, "episode", "env_step", *COUNTS, *VALUES}
MANIFEST_FIELDS = (
    "schema_version",
    "batch_id",
    "status",
    "config",
    "trials",
    "source",
    "python",
    "packages",
    "package_commits",
)
# Provenance that every batch of a matrix run shares.
SHARED = ("revision", "lockfile_sha256", "python", "packages", "package_commits")


def has_type(value, types) -> bool:
    """Type check that does not take a bool for a number."""
    return type(value) in types


@dataclass
class Attempt:
    """What the records of one attempt show."""

    batch_id: str
    trial_id: str
    starts: int = 0
    ends: list = field(default_factory=list)  # (status, error)
    episodes: Counter = field(default_factory=Counter)
    problems: dict = field(default_factory=dict)  # class: [count, first detail]

    def problem(self, kind: str, detail: str) -> None:
        if kind in self.problems:
            self.problems[kind][0] += 1
        else:
            self.problems[kind] = [1, detail]

    def summary(self, attempt_id: str) -> dict:
        """Failed attempt for the history of its trial."""
        status, error = self.ends[0] if len(self.ends) == 1 else ("interrupted", None)
        return {
            "batch_id": self.batch_id,
            "attempt_id": attempt_id,
            "status": status,
            "error": error,
            "episodes": len(self.episodes),
            "last_episode": max(self.episodes, default=0),
        }


class Validation:
    """State of one validation."""

    def __init__(self, discounts, variants, example: bool, revision: Optional[str]):
        self.example = example
        self.revision = revision
        matrix = load_trials()
        self.selected = [
            trial
            for trial in matrix
            if (discounts is None or trial.discount in discounts)
            and (variants is None or trial.variant in variants)
        ]
        self.configurations = {
            (trial.discount, trial.variant): comparable(trial.parameters) for trial in self.selected
        }
        self.seeds = {trial.seed for trial in matrix}
        self.issues: list = []
        self.batches: dict = {}  # batch_id: manifest
        self.batch_notes: dict = {}  # batch_id: summary for the report
        self.planned: dict = defaultdict(set)  # trial_id: batch_ids
        self.identities: dict = {}  # trial_id: (discount, variant, seed)
        self.attempts: dict = {}  # attempt_id: Attempt
        self.lengths: set = set()

    def issue(self, kind, detail, *, trial_id=None, batch_id=None, attempt_id=None, line=None):
        self.issues.append(
            {
                "class": kind,
                "trial_id": trial_id,
                "batch_id": batch_id,
                "attempt_id": attempt_id,
                "line": line,
                "detail": detail,
            }
        )

    # Batches

    def read_batch(self, path: Path) -> None:
        name = path.name
        if path.is_file():
            self.issue("stale", "a file of an older version, without a manifest", batch_id=name)
            return
        try:
            manifest = json.loads((path / "manifest.json").read_text())
        except (OSError, ValueError):
            self.issue("malformed", "manifest.json is missing or is not JSON", batch_id=name)
            return
        if not isinstance(manifest, dict):
            self.issue("malformed", "manifest.json is not an object", batch_id=name)
            return
        if manifest.get("schema_version") != SCHEMA_VERSION:
            version = manifest.get("schema_version")
            self.issue("stale", f"schema_version {version}, not {SCHEMA_VERSION}", batch_id=name)
            return
        absent = [key for key in MANIFEST_FIELDS if key not in manifest]
        if absent:
            self.issue("malformed", f"manifest has no {', '.join(absent)}", batch_id=name)
            return
        batch_id = manifest["batch_id"]
        if batch_id != name:
            self.issue("malformed", f"manifest names batch {batch_id}", batch_id=name)
            return
        if batch_id in self.batches:
            self.issue("duplicate", "the same batch is given twice", batch_id=batch_id)
            return

        config, source = manifest["config"], manifest["source"]
        if not isinstance(config, dict) or not isinstance(source, dict):
            self.issue("malformed", "config or source is not an object", batch_id=batch_id)
            return
        if not self.read_config(batch_id, config):
            return
        self.check_source(batch_id, source)
        if not self.read_planned(batch_id, config, manifest["trials"]):
            return
        self.batches[batch_id] = manifest
        self.batch_notes[batch_id] = {
            "batch_id": batch_id,
            "status": manifest["status"],
            "revision": source.get("revision"),
            "trials": len(manifest["trials"]),
            "attempts": 0,
            "torn_tail": False,
        }
        self.read_records(path / "records.jsonl", batch_id, config)

    def read_config(self, batch_id: str, config: dict) -> bool:
        """Compare the configuration of a batch with the matrix. False if it is not selected."""
        expected = self.configurations.get((config.get("discount"), config.get("variant")))
        if expected is None:
            detail = (
                f"configuration {config.get('discount')}/{config.get('variant')} is not selected"
            )
            self.issue("extra", detail, batch_id=batch_id)
            return False
        ignored = LABELS | (LENGTHS if self.example else set())
        differ = sorted(
            key
            for key in (expected.keys() | config.keys()) - ignored
            if key not in expected or key not in config or expected[key] != config[key]
        )
        if differ:
            detail = f"settings differ from the matrix: {', '.join(differ)}"
            self.issue("mixed_protocol", detail, batch_id=batch_id)
        lengths = (config.get("n_episodes"), config.get("n_steps"))
        if not all(has_type(value, (int,)) and value > 0 for value in lengths):
            self.issue("malformed", "n_episodes and n_steps must be positive", batch_id=batch_id)
            return False
        self.lengths.add(lengths)
        return True

    def check_source(self, batch_id: str, source: dict) -> None:
        if source.get("revision") is None or source.get("lockfile_sha256") is None:
            self.issue("provenance", "unknown revision or lockfile", batch_id=batch_id)
        if source.get("dirty") is not False:
            self.issue(
                "provenance", "source had local changes or an unknown state", batch_id=batch_id
            )
        if self.revision is not None and source.get("revision") != self.revision:
            detail = f"revision {source.get('revision')}, not {self.revision}"
            self.issue("stale", detail, batch_id=batch_id)

    def read_planned(self, batch_id: str, config: dict, trials) -> bool:
        if not isinstance(trials, list):
            self.issue("malformed", "trials is not a list", batch_id=batch_id)
            return False
        seen = set()
        for entry in trials:
            seed = entry.get("seed") if isinstance(entry, dict) else None
            if not has_type(seed, (int,)) or entry != trial_key(
                config["discount"], config["variant"], seed
            ):
                self.issue(
                    "malformed",
                    f"planned trial {entry} does not match the configuration",
                    batch_id=batch_id,
                )
                continue
            trial_id = entry["trial_id"]
            if trial_id in seen:
                self.issue("duplicate", "planned twice", trial_id=trial_id, batch_id=batch_id)
            seen.add(trial_id)
            if not self.example and seed not in self.seeds:
                self.issue(
                    "extra", "seed is not in the matrix", trial_id=trial_id, batch_id=batch_id
                )
                continue
            self.planned[trial_id].add(batch_id)
            self.identities[trial_id] = (entry["discount"], entry["variant"], seed)
        return True

    def read_records(self, path: Path, batch_id: str, config: dict) -> None:
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return  # No attempt started.
        lines = data.split(b"\n")
        # A process that is killed while it writes can leave a partial last line. It is the last
        # record of its attempt, so that attempt is not complete in any case.
        if lines.pop():
            self.batch_notes[batch_id]["torn_tail"] = True
        planned = {trial_id for trial_id, batches in self.planned.items() if batch_id in batches}
        for number, raw in enumerate(lines, 1):
            try:
                row = json.loads(raw)
            except ValueError:
                self.issue("malformed", "line is not JSON", batch_id=batch_id, line=number)
                continue
            self.read_record(row, batch_id, config, planned, number)

    def read_record(self, row, batch_id, config, planned, line) -> None:
        def malformed(detail):
            self.issue("malformed", detail, batch_id=batch_id, line=line)

        if not isinstance(row, dict) or row.get("record") not in (
            "attempt_start",
            "episode",
            "attempt_end",
        ):
            return malformed("unknown record")
        if not all(has_type(row.get(key), types) for key, types in IDENTITY.items()):
            return malformed("identity fields are missing or have the wrong type")
        trial_id, attempt_id = row["trial_id"], row["attempt_id"]
        if row["batch_id"] != batch_id:
            detail = f"record of batch {row['batch_id']}"
            self.issue("stale", detail, trial_id=trial_id, batch_id=batch_id, line=line)
            return
        if trial_key(row["discount"], row["variant"], row["seed"])["trial_id"] != trial_id:
            return malformed("trial_id does not match discount, variant and seed")
        if trial_id not in planned:
            detail = "trial is not planned in the manifest"
            self.issue("extra", detail, trial_id=trial_id, batch_id=batch_id, line=line)
            return

        attempt = self.attempts.get(attempt_id)
        if attempt is None:
            attempt = self.attempts[attempt_id] = Attempt(batch_id, trial_id)
            self.batch_notes[batch_id]["attempts"] += 1
        elif attempt.batch_id != batch_id:
            detail = f"attempt is also in batch {attempt.batch_id}"
            self.issue(
                "duplicate", detail, trial_id=trial_id, batch_id=batch_id, attempt_id=attempt_id
            )
            return
        elif attempt.trial_id != trial_id:
            return malformed(f"attempt {attempt_id} has records of two trials")

        if row["record"] == "attempt_start":
            attempt.starts += 1
        elif row["record"] == "attempt_end":
            status, error = row.get("status"), row.get("error")
            if status == "completed" or (status == "failed" and has_type(error, (str,))):
                attempt.ends.append((status, error if status == "failed" else None))
            else:
                malformed("attempt_end needs the status completed, or failed with an error")
        else:
            self.read_episode(row, attempt, config, malformed)

    def read_episode(self, row, attempt, config, malformed) -> None:
        if row.keys() != EPISODE_FIELDS:
            differ = sorted(row.keys() ^ EPISODE_FIELDS)
            return malformed(f"episode fields differ: {', '.join(differ)}")
        integers = ("episode", "env_step", *COUNTS)
        if not all(has_type(row[key], (int,)) for key in integers) or not all(
            has_type(row[key], (int, float)) for key in VALUES
        ):
            return malformed("episode values have the wrong type")
        episode, n_steps = row["episode"], config["n_steps"]
        attempt.episodes[episode] += 1
        if not 1 <= episode <= config["n_episodes"]:
            attempt.problem("extra", f"episode {episode} is outside 1 to {config['n_episodes']}")
        if row["env_step"] != episode * n_steps:
            attempt.problem("metrics", f"episode {episode}: env_step is {row['env_step']}")
        for key in ("train/steps", "eval/steps"):
            if row[key] != n_steps:
                attempt.problem("metrics", f"episode {episode}: {key} is {row[key]}, not {n_steps}")
        for key in VALUES:
            if not math.isfinite(row[key]):
                attempt.problem("metrics", f"episode {episode}: {key} is {row[key]}")

    # Results

    def check_shared_provenance(self) -> dict:
        """All batches have one revision, lockfile and set of packages. Returns the reference."""
        if not self.batches:
            return {}
        values = {
            batch_id: {
                "revision": manifest["source"].get("revision"),
                "lockfile_sha256": manifest["source"].get("lockfile_sha256"),
                **{key: manifest[key] for key in ("python", "packages", "package_commits")},
            }
            for batch_id, manifest in self.batches.items()
        }
        reference_id = min(values)
        reference = values[reference_id]
        for batch_id, value in values.items():
            differ = [key for key in SHARED if value[key] != reference[key]]
            if differ:
                detail = f"{', '.join(differ)} differ from batch {reference_id}"
                self.issue("mixed_protocol", detail, batch_id=batch_id)
        return {
            "batch_id": reference_id,
            **{k: reference[k] for k in ("revision", "lockfile_sha256")},
        }

    def expected_trials(self) -> dict:
        """trial_id: (discount, variant, seed) of every trial that the selection needs."""
        if self.example:
            return dict(self.identities)
        return {
            trial_key(t.discount, t.variant, t.seed)["trial_id"]: (t.discount, t.variant, t.seed)
            for t in self.selected
        }

    def classify_attempts(self, expected: dict, n_episodes: int):
        completed, failed = defaultdict(list), defaultdict(list)
        for attempt_id, attempt in self.attempts.items():
            if attempt.trial_id not in expected:
                continue  # Reported as extra.
            where = {
                "trial_id": attempt.trial_id,
                "batch_id": attempt.batch_id,
                "attempt_id": attempt_id,
            }
            if len(attempt.ends) > 1:
                self.issue("duplicate", f"{len(attempt.ends)} attempt_end records", **where)
            if attempt.starts > 1:
                self.issue("duplicate", f"{attempt.starts} attempt_start records", **where)
            if attempt.ends != [("completed", None)]:
                failed[attempt.trial_id].append(attempt.summary(attempt_id))
                continue

            completed[attempt.trial_id].append(attempt_id)
            if attempt.starts == 0:
                self.issue("truncated", "completed attempt has no attempt_start", **where)
            absent = [e for e in range(1, n_episodes + 1) if e not in attempt.episodes]
            if absent:
                detail = f"{len(absent)} of {n_episodes} episodes are missing, first {absent[0]}"
                self.issue("truncated", detail, **where)
            repeated = sorted(e for e, count in attempt.episodes.items() if count > 1)
            if repeated:
                detail = f"{len(repeated)} episodes appear more than once, first {repeated[0]}"
                self.issue("duplicate", detail, **where)
            for kind, (count, first) in attempt.problems.items():
                more = f" and {count - 1} more" if count > 1 else ""
                self.issue(kind, f"{first}{more}", **where)
        return completed, failed

    def check_declarations(self, path: Optional[Path], expected, completed, failed) -> set:
        """Trial ids whose missing record is valid. docs/validation.md defines the record."""
        if path is None:
            return set()
        try:
            declaration = json.loads(Path(path).read_text())
            entries = declaration["missing"]
            assert declaration["schema_version"] == DECLARATION_VERSION
            assert isinstance(entries, list)
        except (OSError, ValueError, KeyError, TypeError, AssertionError):
            detail = f"declaration of missing trials needs schema_version {DECLARATION_VERSION} and a list missing"
            self.issue("malformed", detail)
            return set()

        declared = set()
        for entry in entries:
            if not (
                isinstance(entry, dict)
                and has_type(entry.get("trial_id"), (str,))
                and isinstance(entry.get("attempts"), list)
                and isinstance(entry.get("search"), str)
                and entry["search"].strip()
            ):
                self.issue("malformed", f"declaration {entry} needs trial_id, attempts and search")
                continue
            trial_id = entry["trial_id"]
            if trial_id not in expected:
                self.issue("extra", "declared missing, but not selected", trial_id=trial_id)
                continue
            if trial_id in declared:
                self.issue("duplicate", "declared missing twice", trial_id=trial_id)
                continue
            if completed[trial_id]:
                self.issue(
                    "duplicate", "declared missing, but has a completed attempt", trial_id=trial_id
                )
                continue
            known = {attempt["attempt_id"]: attempt for attempt in failed[trial_id]}
            ids = entry["attempts"]
            listed = [known.get(attempt_id) for attempt_id in set(ids)]
            points = {(a["episodes"], a["error"]) for a in listed if a is not None}
            if len(ids) < 2 or len(set(ids)) < len(ids) or None in listed or len(points) != 1:
                detail = (
                    "declaration needs two or more failed attempts of the trial at the same point"
                )
                self.issue("missing", detail, trial_id=trial_id)
                continue
            declared.add(trial_id)
        return declared

    def report(self, declaration: Optional[Path]) -> dict:
        provenance = self.check_shared_provenance()
        if self.example:
            if len(self.lengths) > 1:
                self.issue("mixed_protocol", "batches have different n_episodes or n_steps")
            n_episodes, n_steps = min(self.lengths, default=(0, 0))
        else:
            n_episodes, n_steps = (
                self.selected[0].parameters["n_episodes"],
                self.selected[0].parameters["n_steps"],
            )

        expected = self.expected_trials()
        completed, failed = self.classify_attempts(expected, n_episodes)
        declared = self.check_declarations(declaration, expected, completed, failed)
        for trial_id in expected:
            if len(completed[trial_id]) > 1:
                detail = f"{len(completed[trial_id])} completed attempts"
                self.issue("duplicate", detail, trial_id=trial_id)
            if not completed[trial_id] and trial_id not in declared:
                self.issue("missing", "no completed attempt", trial_id=trial_id)

        # A batch-level issue concerns every trial that the batch planned or has records of.
        touched = defaultdict(set)
        for trial_id, batches in self.planned.items():
            touched[trial_id] |= batches
        for attempt in self.attempts.values():
            touched[attempt.trial_id].add(attempt.batch_id)
        by_trial = defaultdict(list)
        for issue in self.issues:
            if issue["trial_id"] is not None:
                by_trial[issue["trial_id"]].append(issue)
        by_batch = defaultdict(list)
        for issue in self.issues:
            if issue["trial_id"] is None and issue["batch_id"] is not None:
                by_batch[issue["batch_id"]].append(issue)

        trials, counts = [], Counter()
        for trial_id, (discount, variant, seed) in sorted(expected.items(), key=lambda i: i[1]):
            issues = by_trial[trial_id] + [
                issue for batch_id in sorted(touched[trial_id]) for issue in by_batch[batch_id]
            ]
            attempt = None
            if any(issue["class"] != "missing" for issue in issues):
                status = "invalid"
            elif issues:
                status = "missing"
            elif trial_id in declared:
                status = "declared_missing"
            else:
                status = "valid"
                attempt_id = completed[trial_id][0]
                attempt = {"batch_id": self.attempts[attempt_id].batch_id, "attempt_id": attempt_id}
                counts["episode_rows"] += n_episodes
            counts[status] += 1
            counts["failed_attempts"] += len(failed[trial_id])
            trials.append(
                {
                    "trial_id": trial_id,
                    "discount": discount,
                    "variant": variant,
                    "seed": seed,
                    "status": status,
                    "attempt": attempt,
                    "failed_attempts": sorted(failed[trial_id], key=lambda a: a["attempt_id"]),
                    "issues": sort_issues(issues),
                }
            )

        return {
            "report_version": REPORT_VERSION,
            "mode": "example" if self.example else "full",
            "valid": not self.issues,
            "selection": {
                "discounts": sorted({t.discount for t in self.selected}),
                "variants": sorted({t.variant for t in self.selected}),
            },
            "expected": {
                "trials": len(expected),
                "episodes": n_episodes,
                "steps": n_steps,
                "episode_rows": len(expected) * n_episodes,
            },
            "counts": {
                key: counts[key]
                for key in (
                    "valid",
                    "declared_missing",
                    "missing",
                    "invalid",
                    "episode_rows",
                    "failed_attempts",
                )
            },
            "provenance": provenance,
            "batches": [self.batch_notes[batch_id] for batch_id in sorted(self.batch_notes)],
            "issues": sort_issues(self.issues),
            "trials": trials,
        }


def comparable(parameters: dict) -> dict:
    """Settings of a trial as a manifest stores them, without the seed."""
    return json.loads(json.dumps({k: v for k, v in parameters.items() if k != "seed"}))


def sort_issues(issues: list) -> list:
    def key(issue):
        return tuple("" if issue[k] is None else str(issue[k]) for k in issue)

    return sorted(issues, key=lambda issue: (CLASSES.index(issue["class"]), key(issue)))


def validate(
    batch_dirs: Iterable[Path],
    *,
    discounts: Optional[Iterable[float]] = None,
    variants: Optional[Iterable[str]] = None,
    example: bool = False,
    revision: Optional[str] = None,
    declaration: Optional[Path] = None,
) -> dict:
    """Validate batches against a selection of the experiment matrix.

    Args:
        batch_dirs: Directories of the batches, logs/<run_group>/<batch_id>.
        discounts: Discounts to select. All by default.
        variants: Variants to select. All by default.
        example: Short-example mode: lengths and seeds come from the manifests, and the report
            can never count as a reproduction.
        revision: Git revision that every batch must have.
        declaration: File that declares missing trials.

    Returns:
        The report that docs/validation.md describes.
    """
    discounts = None if discounts is None else set(discounts)
    variants = None if variants is None else set(variants)
    validation = Validation(discounts, variants, example, revision)
    if not validation.selected:
        raise ValueError("The selection has no trial of the matrix")
    for path in batch_dirs:
        validation.read_batch(Path(path))
    return validation.report(declaration)


def summarize(report: dict, limit: int = 10) -> str:
    """Text for the terminal."""
    counts, expected, selection = report["counts"], report["expected"], report["selection"]
    verdict = "VALID" if report["valid"] else "INVALID"
    lines = [
        f"Validation: {verdict}, {report['mode']} mode, "
        f"discounts {', '.join(map(str, selection['discounts']))}, "
        f"{len(selection['variants'])} variants",
        f"Trials: {expected['trials']} expected, {counts['valid']} valid, "
        f"{counts['declared_missing']} declared missing, {counts['missing']} missing, "
        f"{counts['invalid']} invalid",
        f"Episode rows: {counts['episode_rows']} of {expected['episode_rows']}. "
        f"Failed attempts: {counts['failed_attempts']}",
    ]
    if report["mode"] == "example":
        lines.append("EXAMPLE: these data are not a reproduction and never enter the analysis.")
    by_class = defaultdict(list)
    for issue in report["issues"]:
        by_class[issue["class"]].append(issue)
    for kind in CLASSES:
        issues = by_class[kind]
        if not issues:
            continue
        lines.append(f"{kind} ({len(issues)}):")
        for issue in issues[:limit]:
            where = [
                f"{key} {issue[key]}"
                for key in ("trial_id", "batch_id", "attempt_id", "line")
                if issue[key] is not None
            ]
            lines.append(f"  {', '.join(where) or 'run'}: {issue['detail']}")
        if len(issues) > limit:
            lines.append(f"  ... and {len(issues) - limit} more in the report")
    return "\n".join(lines)


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the batches of a matrix run.")
    parser.add_argument("batches", nargs="+", type=Path, help="Batch directories")
    parser.add_argument("--discount", type=float, action="append", help="Select a discount")
    parser.add_argument("--variant", action="append", help="Select a variant")
    parser.add_argument("--example", action="store_true", help="Short-example mode")
    parser.add_argument("--revision", help="Git revision that every batch must have")
    parser.add_argument("--missing", type=Path, help="Declaration of missing trials")
    parser.add_argument("--report", type=Path, help="Write the JSON report to this file")
    parser.add_argument("--limit", type=int, default=10, help="Issues shown for each class")
    args = parser.parse_args(argv)

    try:
        report = validate(
            args.batches,
            discounts=args.discount,
            variants=args.variant,
            example=args.example,
            revision=args.revision,
            declaration=args.missing,
        )
    except ValueError as e:
        parser.error(str(e))
    if args.report is not None:
        args.report.write_text(json.dumps(report, indent=1) + "\n")
    print(summarize(report, args.limit))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
