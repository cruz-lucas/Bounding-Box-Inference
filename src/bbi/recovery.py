"""Plan the recovery of interrupted batches. See docs/recovery.md.

The plan comes from the validator: a trial runs again only when its status is missing. Any other
issue stops the recovery, because a new attempt does not remove it.
"""

import fcntl
import json
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Tuple

from bbi.logging import batch
from bbi.validation import validate

LOCK_NAME = ".resume.lock"
ENVIRONMENT = ("python", "packages", "package_commits")


class RecoveryRefused(Exception):
    """The batches cannot be resumed. The message gives the reasons."""


@dataclass
class Plan:
    """Trials of a set of batches that must run again."""

    batches: dict  # batch_id: directory, of every batch of the trials
    config: dict  # settings of the trials, without the seed, from the latest batch
    skipped: List[str]  # trial_id of each validated success
    reruns: List[Tuple[str, int, str]]  # trial_id, seed and reason

    @property
    def directory(self) -> Path:
        """Directory of the latest batch, where the new batch goes."""
        return self.batches[max(self.batches)].parent

    def describe(self) -> str:
        """Preview for the terminal."""
        lines = [f"Batches: {', '.join(sorted(self.batches))}"]
        lines.append(f"Skip {len(self.skipped)} validated trials.")
        lines.append(f"Run {len(self.reruns)} trials again:")
        lines += [f"  {trial_id}: {reason}" for trial_id, _, reason in self.reruns]
        return "\n".join(lines)


@contextmanager
def lock(batch_dirs: Iterable[Path]) -> Iterator[None]:
    """Hold the resume lock of each directory of the batches, or refuse when another holds it.

    The operating system releases the lock when the process ends, also when it is killed.
    """
    batch_dirs = [Path(path) for path in batch_dirs]
    for path in batch_dirs:
        if not path.is_dir():
            raise RecoveryRefused(f"{path.name} is not a batch directory")
    parents = sorted({path.resolve().parent for path in batch_dirs})
    with ExitStack() as stack:
        for parent in parents:
            file = stack.enter_context(open(parent / LOCK_NAME, "a"))
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RecoveryRefused(
                    f"Another resume of the batches in {parent.name} is running"
                ) from None
        yield


def read_manifest(path: Path) -> Optional[dict]:
    """Manifest of a batch directory, or None when it cannot be read."""
    try:
        manifest = json.loads((path / "manifest.json").read_text())
    except (OSError, ValueError):
        return None
    return manifest if isinstance(manifest, dict) else None


def resumed(manifest: Optional[dict]) -> set:
    """Batches that a batch resumes. Batches from before recovery have no such field."""
    value = (manifest or {}).get("resumes", [])
    if not isinstance(value, list):
        return set()
    return {batch_id for batch_id in value if isinstance(batch_id, str)}


def collect_batches(batch_dirs: Iterable[Path]) -> dict:
    """The given batches, the batches they resume and the batches that resume them.

    A resume writes its batch next to the latest batch, so the search reads only the directories
    of the given batches.
    """
    members: dict = {}
    for path in map(Path, batch_dirs):
        if path.name in members and members[path.name].resolve() != path.resolve():
            raise RecoveryRefused(f"Batch {path.name} is in two directories")
        members[path.name] = path
    known = {
        path.name: (path, resumed(read_manifest(path)))
        for parent in {path.parent for path in members.values()}
        for path in parent.iterdir()
        if path.is_dir()
    }

    added = True
    while added:
        added = False
        for batch_id, (path, links) in known.items():
            if batch_id not in members and links & members.keys():
                members[batch_id], added = path, True
        for batch_id in list(members):
            for link in known.get(batch_id, (None, set()))[1] - members.keys():
                if link not in known:
                    raise RecoveryRefused(f"Batch {batch_id} resumes {link}, which is not found")
                members[link], added = known[link][0], True
    return members


def check_environment(manifest: dict) -> None:
    """Refuse when this process has other code, lockfile, Python or packages than the batches."""
    current = batch.describe_environment()
    source, recorded = current["source"], manifest.get("source") or {}
    reasons = []
    if source["dirty"] is not False or None in (source["revision"], source["lockfile_sha256"]):
        reasons.append("this checkout has local changes, or an unknown revision or lockfile")
    if source["revision"] != recorded.get("revision"):
        reasons.append(f"code: revision {source['revision']}, not {recorded.get('revision')}")
    if source["lockfile_sha256"] != recorded.get("lockfile_sha256"):
        reasons.append("lockfile: uv.lock differs from the batches")
    reasons += [
        f"{key}: differs from the batches"
        for key in ENVIRONMENT
        if current[key] != manifest.get(key)
    ]
    if reasons:
        lines = "\n".join(f"  {reason}" for reason in reasons)
        raise RecoveryRefused(f"Cannot resume with this environment:\n{lines}")


def describe_attempts(attempts: list, n_episodes: int) -> str:
    """Reason to run a trial again."""
    if not attempts:
        return "not started"
    history = []
    for attempt in sorted(attempts, key=lambda a: (a["batch_id"], a["attempt_id"])):
        error = f" ({attempt['error']})" if attempt["error"] else ""
        history.append(
            f"{attempt['status']}{error} after {attempt['episodes']} of {n_episodes} episodes"
        )
    return f"failed attempts {len(attempts)}: {'; '.join(history)}"


def plan(batch_dirs: Iterable[Path]) -> Plan:
    """Validate the batches and choose the trials to run again.

    Raises:
        RecoveryRefused: The batches have an issue other than missing trials, or this process
            would run the trials with other code, lockfile or packages.
    """
    batches = collect_batches(batch_dirs)
    latest = read_manifest(batches[max(batches)])
    config = (latest or {}).get("config")
    if not isinstance(config, dict):
        raise RecoveryRefused(f"Batch {max(batches)} has no readable configuration")

    try:
        report = validate(
            batches.values(),
            discounts=[config.get("discount")],
            variants=[config.get("variant")],
            example=True,
        )
    except ValueError:
        name = f"{config.get('discount')}/{config.get('variant')}"
        raise RecoveryRefused(
            f"Cannot resume: {name} is not a configuration of the protocol"
        ) from None
    blocking = [issue for issue in report["issues"] if issue["class"] != "missing"]
    if blocking:
        lines = [
            f"  {issue['class']}: "
            + ", ".join(
                f"{key} {issue[key]}"
                for key in ("trial_id", "batch_id", "attempt_id", "line")
                if issue[key] is not None
            )
            + f": {issue['detail']}"
            for issue in blocking
        ]
        raise RecoveryRefused(
            "Cannot resume: the validator found issues that a new attempt does not remove:\n"
            + "\n".join(lines)
        )
    check_environment(latest)

    n_episodes = report["expected"]["episodes"]
    skipped = [t["trial_id"] for t in report["trials"] if t["status"] == "valid"]
    reruns = [
        (t["trial_id"], t["seed"], describe_attempts(t["failed_attempts"], n_episodes))
        for t in report["trials"]
        if t["status"] == "missing"
    ]
    return Plan(batches, config, skipped, reruns)
