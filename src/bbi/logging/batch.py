"""Identity, provenance and status of a batch, which is one launch of the training.

docs/experiment_records.md describes the files of a batch.
"""

import hashlib
import json
import os
import platform
import subprocess
import uuid
from collections.abc import Iterable
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from bbi.utils import TrainingConfig

SCHEMA_VERSION = 1
ROOT = Path(__file__).resolve().parents[3]


def trial_key(discount: float, variant: str, seed: int) -> dict:
    """Identity of a trial, which is the same in every batch."""
    return {
        "trial_id": f"{discount}/{variant}/{seed}",
        "discount": discount,
        "variant": variant,
        "seed": seed,
    }


def start_batch(
    config: TrainingConfig,
    seeds: Iterable[int],
    resumes: Iterable[str] = (),
    directory: Path | None = None,
) -> Path:
    """Create the directory and the manifest of a new batch.

    Args:
        config: Configuration of every trial. Its own seed is not used.
        seeds: Seed of each trial.
        resumes: Identities of the batches whose trials this batch runs again.
        directory: Directory of the batch directories. The default is logs/<run_group>.

    Returns:
        Directory of the batch. Its name is the batch identity.
    """
    batch_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
    batch_dir = (directory or Path("logs") / config.run_group) / batch_id
    batch_dir.mkdir(parents=True)

    shared_config = config.to_dict()
    del shared_config["seed"]
    write_manifest(
        batch_dir,
        {
            "schema_version": SCHEMA_VERSION,
            "batch_id": batch_id,
            "status": "started",
            "config": shared_config,
            "trials": [trial_key(config.discount, config.variant, seed) for seed in seeds],
            "resumes": sorted(resumes),
            **describe_environment(),
        },
    )
    return batch_dir


def describe_environment() -> dict:
    """Source, Python and packages of this process, as a manifest stores them."""
    return {"source": describe_source(), "python": platform.python_version(), **describe_packages()}


def finish_batch(batch_dir: Path, status: str) -> None:
    """Record the final status of a batch: completed or failed."""
    manifest = json.loads((batch_dir / "manifest.json").read_text())
    write_manifest(batch_dir, {**manifest, "status": status})


def write_manifest(batch_dir: Path, manifest: dict) -> None:
    """Replace the manifest in one step, so that a killed process cannot leave half of it."""
    partial = batch_dir / "manifest.json.partial"
    partial.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(partial, batch_dir / "manifest.json")


def describe_source() -> dict:
    """Revision, dirty state and lockfile of the source. Unknown values are None."""
    revision = dirty = None
    # A prefix means that the repository is a parent folder with other content.
    if git("rev-parse", "--show-prefix") == "":
        revision = git("rev-parse", "HEAD")
        changes = git("status", "--porcelain")
        dirty = None if changes is None else changes != ""

    lockfile = ROOT / "uv.lock"
    return {
        "revision": revision,
        "dirty": dirty,
        "lockfile_sha256": hashlib.sha256(lockfile.read_bytes()).hexdigest()
        if lockfile.exists()
        else None,
    }


def git(*args: str) -> str | None:
    """Output of a Git command on the source, or None when it fails or Git is not installed."""
    try:
        done = subprocess.run(
            ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip()


def describe_packages() -> dict:
    """Versions of the installed packages, and the commits of those installed from Git."""
    versions, commits = {}, {}
    for package in metadata.distributions():
        if package.name in versions:
            continue  # Python imports the first one on the path.
        versions[package.name] = package.version
        # The rest of this file can have a local path or a token in the URL.
        origin = json.loads(package.read_text("direct_url.json") or "{}")
        if "vcs_info" in origin:
            commits[package.name] = origin["vcs_info"]["commit_id"]
    return {"packages": versions, "package_commits": commits}
