"""Evidence bundle of a matrix run: build it from the staged data, and verify it.

See docs/reproduction.md#evidence-bundle and docs/adr/0006-package-the-evidence-bundle.md.
"""

import argparse
import getpass
import gzip
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tarfile
from importlib import metadata
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from bbi import analysis

REPO = Path(__file__).resolve().parents[2]
PREFIX = "bbi-evidence-"
FORMAT = 1
INVENTORY = "SHA256SUMS"
DISCOUNTS = ("0.9", "0.85")
# Parts of the staging directory that hold host paths or the user name (docs/results).
NOT_PORTABLE = ("mlruns/", "console/")
# Bundle path: repository path, read at the training revision.
PROTOCOL = {
    "protocol/experiments.md": "docs/experiments.md",
    "protocol/experiment_matrix.json": "configs/experiment_matrix.json",
    "protocol/experiment_records.md": "docs/experiment_records.md",
    "protocol/validation.md": "docs/validation.md",
    "environment/uv.lock": "uv.lock",
}
# Bundle path: repository path, read at the analysis revision.
ANALYSIS_DOCS = {
    "REPRODUCTION.md": "docs/reproduction.md",
    "protocol/analysis.md": "docs/analysis.md",
    "CITATION.cff": "CITATION.cff",
    "LICENSE-CODE": "LICENSE",
}
TRAINING_KEYS = ("source", "python", "packages", "package_commits")
SECRETS = [
    rb"(?i)\b(password|passwd|secret|api[_-]?key|access[_-]?key|auth[_-]?token)\b\s*[\"']?\s*[:=]",
    rb"-----BEGIN [A-Z ]*PRIVATE KEY",
    rb"\bAKIA[0-9A-Z]{16}\b",
    rb"\bgh[pousr]_[A-Za-z0-9]{36}\b",
    rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}",
    rb"/Users/[^/\s\"']+",
    rb"/home/[^/\s\"']+",
    rb"(?i)[A-Z]:\\+Users\\+",
]

README = """# Evidence bundle {name}

Episode-level data, validation reports and analysis outputs of the Go-Right matrix run of
protocol {protocol}: discounts 0.9 and 0.85, 7 variants, seeds 11 to 60, {trials} trials.
The training and analysis versions are in `identity.json`. `REPRODUCTION.md` explains the
layout, the units, the integrity check and the offline regeneration, in its section
"Evidence bundle".

Check the bundle before use, from this directory:

    shasum -a 256 -c SHA256SUMS

Reuse: the data and the analysis outputs are under CC BY 4.0 (`LICENSE-DATA`). The code
and documentation files are under the MIT license (`LICENSE-CODE`). Cite the software as
`CITATION.cff` says, and the paper of the method and the task, Talvitie et al. (2024).
"""

LICENSE_DATA = """The data and the analysis outputs of this bundle (data/, configs/, analysis/ and
identity.json) are licensed under the Creative Commons Attribution 4.0 International
License (CC BY 4.0): https://creativecommons.org/licenses/by/4.0/legalcode

Attribution: Lucas Cruz, bbi evidence bundle {name}, produced with the software described
in CITATION.cff. The method and the Go-Right task are from Talvitie et al. (2024),
"Bounding-Box Inference for Error-Aware Model-Based Reinforcement Learning",
Reinforcement Learning Journal 5, 2440-2460.

The files under protocol/ and environment/, REPRODUCTION.md and CITATION.cff come from the
software repository and are under its MIT license (LICENSE-CODE).
"""


class BundleError(Exception):
    """The bundle cannot be built from these inputs."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_inventory(path: Path) -> Dict[str, str]:
    """Read a SHA256SUMS file as {relative path: digest}. Refuse paths outside its directory."""
    entries = {}
    for number, line in enumerate(path.read_text().splitlines(), 1):
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        if not match:
            raise BundleError(f"{path.name}:{number}: malformed line")
        name = match.group(2).removeprefix("./")
        if name.startswith("/") or ".." in Path(name).parts or name in entries:
            raise BundleError(f"{path.name}:{number}: invalid or repeated path {name}")
        entries[name] = match.group(1)
    return entries


def files_under(root: Path) -> List[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if not p.is_dir())


def write_inventory(root: Path) -> Path:
    path = root / INVENTORY
    names = [n for n in files_under(root) if n != INVENTORY]
    path.write_text("".join(f"{sha256(root / n)}  {n}\n" for n in names))
    return path


def verify(root: Path) -> List[str]:
    """Problems of a bundle directory against its inventory: modified, missing or unlisted files."""
    inventory = root / INVENTORY
    if not inventory.is_file():
        return [f"missing: {INVENTORY}"]
    try:
        entries = read_inventory(inventory)
    except BundleError as e:
        return [f"inventory: {e}"]
    problems = []
    for name, digest in sorted(entries.items()):
        path = root / name
        if path.is_symlink() or not path.is_file():
            problems.append(f"missing: {name}")
        elif sha256(path) != digest:
            problems.append(f"modified: {name}")
    for name in files_under(root):
        if name != INVENTORY and name not in entries:
            problems.append(f"unlisted: {name}")
    return problems


def scan(root: Path, words: Tuple[str, ...] = ()) -> List[str]:
    """Files that hold a credential, an e-mail address, a home path or one of the words."""
    patterns = [re.compile(p) for p in SECRETS]
    patterns += [re.compile(re.escape(w.encode()), re.IGNORECASE) for w in words if len(w) >= 4]
    found = []
    for name in files_under(root):
        content = (root / name).read_bytes()
        for pattern in patterns:
            match = pattern.search(content)
            if match:
                found.append(f"{name}: {match.group(0)[:40]!r}")
                break
    return found


def host_words() -> Tuple[str, ...]:
    """Names of this host and user, which the bundle must not hold."""
    hostname = socket.gethostname()
    names = (getpass.getuser(), hostname, hostname.split(".")[0], str(Path.home()))
    return tuple(n for n in names if n != "localhost")


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO, check=True, capture_output=True, text=True
    ).stdout


def copy_staged(staged: Path, target: Path) -> List[str]:
    """Copy the portable files listed in the staged inventory, checking each digest."""
    inventory = staged / INVENTORY
    if not inventory.is_file():
        raise BundleError(f"no {INVENTORY} in {staged.name}")
    copied = []
    for name, digest in sorted(read_inventory(inventory).items()):
        if name.startswith(NOT_PORTABLE):
            continue
        source = staged / name
        if not source.is_file():
            raise BundleError(f"{staged.name}/{name}: missing")
        if sha256(source) != digest:
            raise BundleError(f"{staged.name}/{name}: modified since staging")
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target / name)
        copied.append(name)
    return copied


def training_identity(manifests: List[Path]) -> Tuple[dict, dict, Dict[str, dict]]:
    """Identity shared by every manifest, batch IDs and resolved config of each configuration."""
    identity, batches, configs = None, {}, {}
    for path in manifests:
        manifest = json.loads(path.read_text())
        config = manifest["config"]
        this = {k: manifest.get(k) for k in TRAINING_KEYS}
        this["environment_id"] = config["environment_id"]
        if identity is None:
            identity = this
        elif this != identity:
            raise BundleError(f"{manifest['batch_id']}: training identity differs")
        discount, variant = str(config["discount"]), config["variant"]
        batches.setdefault(discount, {}).setdefault(variant, []).append(manifest["batch_id"])
        configs[f"{discount}/{variant}"] = config
    if identity is None:
        raise BundleError("no manifests")
    if identity["source"]["dirty"]:
        raise BundleError("the batches come from a checkout with local changes")
    for variants in batches.values():
        for ids in variants.values():
            ids.sort()
    return identity, batches, configs


def analysis_identity(changed: List[str]) -> dict:
    return {
        "revision": git("rev-parse", "HEAD").strip(),
        "dirty": bool(changed),
        "changed": changed,
        "lockfile_sha256": sha256(REPO / "uv.lock"),
        "python": platform.python_version(),
        "packages": {p: metadata.version(p) for p in ("numpy", "matplotlib")},
    }


def archive(root: Path) -> Path:
    """Write root.tar.gz with sorted entries and no times, owners or host names."""
    path = root.with_name(root.name + ".tar.gz")

    def clean(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
        info.mode = 0o755 if info.isdir() else 0o644
        return info

    with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
            tar.add(root, arcname=root.name, recursive=False, filter=clean)
            for p in sorted(root.rglob("*")):
                tar.add(p, arcname=f"{root.name}/{p.relative_to(root).as_posix()}",
                        recursive=False, filter=clean)
    path.with_name(path.name + ".sha256").write_text(f"{sha256(path)}  {path.name}\n")
    return path


def build(
    artifacts: Path,
    out: Path,
    *,
    allow_dirty: bool = False,
    analyse: Callable[..., dict] = analysis.run,
    words: Optional[Tuple[str, ...]] = None,
) -> Path:
    """Build out/bbi-evidence-<version>/ and its archive from $BBI_ARTIFACTS/<version>."""
    changed = [line[3:] for line in git("status", "--porcelain").splitlines()]
    if changed and not allow_dirty:
        raise BundleError("the checkout has local changes: commit them, or pass --allow-dirty")
    root = out / f"{PREFIX}{artifacts.name}"
    if root.exists() or root.with_name(root.name + ".tar.gz").exists():
        raise BundleError(f"{root.name} already exists in the output directory")
    root.mkdir(parents=True)
    try:
        return assemble(artifacts, root, changed, analyse, words)
    except BaseException:
        shutil.rmtree(root)
        raise


def assemble(artifacts: Path, root: Path, changed, analyse, words) -> Path:
    for discount in DISCOUNTS:
        copy_staged(artifacts / f"gamma-{discount}", root / "data" / f"gamma-{discount}")
    manifests = sorted(root.glob("data/*/batches/*/*/*/manifest.json"))
    training, batches, configs = training_identity(manifests)
    revision = training["source"]["revision"]

    for name, config in configs.items():
        path = root / "configs" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(config, indent=1, sort_keys=True) + "\n")
    for name, source in PROTOCOL.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(git("show", f"{revision}:{source}"))
    for name, source in ANALYSIS_DOCS.items():
        shutil.copyfile(REPO / source, root / name)

    analyse([m.parent for m in manifests], root / "analysis", revision=revision)
    protocol = json.loads((root / "protocol/experiment_matrix.json").read_text())["protocol_version"]
    trials = sum(len(json.loads(m.read_text())["trials"]) for m in manifests)
    identity = {
        "bundle": root.name,
        "bundle_format": FORMAT,
        "protocol_version": protocol,
        "trials": trials,
        "training": training,
        "analysis": analysis_identity(changed),
        "batches": batches,
    }
    (root / "identity.json").write_text(json.dumps(identity, indent=1) + "\n")
    (root / "README.md").write_text(README.format(name=root.name, protocol=protocol, trials=trials))
    (root / "LICENSE-DATA").write_text(LICENSE_DATA.format(name=root.name))

    found = scan(root, host_words() if words is None else words)
    if found:
        raise BundleError("private content:\n  " + "\n  ".join(found))
    write_inventory(root)
    problems = verify(root)
    if problems:
        raise BundleError("inventory check failed:\n  " + "\n  ".join(problems))
    return archive(root)


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Build or verify the evidence bundle.")
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("build", help="Build the bundle from the staged matrix run")
    make.add_argument("artifacts", type=Path, help="Staging directory, $BBI_ARTIFACTS/<version>")
    make.add_argument("--out", type=Path, required=True, help="Directory for the bundle")
    make.add_argument("--allow-dirty", action="store_true", help="Build with local changes")
    check = commands.add_parser("verify", help="Check a bundle directory against SHA256SUMS")
    check.add_argument("bundle", type=Path, help="Bundle directory")
    args = parser.parse_args(argv)

    if args.command == "verify":
        problems = verify(args.bundle)
        for problem in problems:
            print(problem)
        count = len(read_inventory(args.bundle / INVENTORY)) if not problems else 0
        print(f"Bundle: {'REJECTED' if problems else 'OK'}" + (f", {count} files" if count else ""))
        return 1 if problems else 0
    try:
        path = build(args.artifacts, args.out, allow_dirty=args.allow_dirty)
    except (BundleError, analysis.AnalysisError) as e:
        print(f"Bundle refused: {e}", file=sys.stderr)
        return 1
    size = os.path.getsize(path)
    print(f"Bundle: {path.name}, {size} bytes, SHA-256 {sha256(path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
