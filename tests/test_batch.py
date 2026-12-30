"""Provenance in the manifest of a batch."""

import hashlib
import json
import subprocess
from importlib import metadata
from pathlib import Path

import gin
import pytest

from bbi.logging import batch
from bbi.utils import TrainingConfig

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def no_bindings():
    gin.clear_config()


def git(folder, *args):
    """Run Git without the identity of the user."""
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    command = ["git", "-C", str(folder), *identity, "-c", "commit.gpgsign=false", *args]
    subprocess.run(command, check=True, capture_output=True)


def test_manifest_has_the_resolved_configuration_and_packages(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    gin.parse_config_file(str(ROOT / "configs" / "goright_bbi.gin"))
    gin.parse_config("TrainingConfig.discount = 0.85")
    config = TrainingConfig(seed=0)

    batch_dir = batch.start_batch(config, [11, 12])

    text = (batch_dir / "manifest.json").read_text()
    manifest = json.loads(text)
    assert (manifest["schema_version"], manifest["status"]) == (1, "started")
    assert {**manifest["config"], "seed": 0} == json.loads(json.dumps(config.to_dict()))
    assert manifest["trials"] == [
        {"trial_id": f"0.85/bbi/{seed}", "discount": 0.85, "variant": "bbi", "seed": seed}
        for seed in (11, 12)
    ]
    lockfile = (ROOT / "uv.lock").read_bytes()
    assert manifest["source"]["lockfile_sha256"] == hashlib.sha256(lockfile).hexdigest()
    assert manifest["packages"]["goright"] == metadata.version("goright")
    assert manifest["packages"]["numpy"] == metadata.version("numpy")
    # The version of goright is the same in every commit.
    assert f"goright.git#{manifest['package_commits']['goright']}" in lockfile.decode()
    for path in (Path.home(), ROOT, tmp_path):
        assert str(path) not in text


def test_package_origin_has_no_path_or_token(monkeypatch):
    class Package:
        version = "1.0"

        def __init__(self, name, origin):
            self.name, self.origin = name, origin

        def read_text(self, _):
            return json.dumps(self.origin)

    remote = {"url": "https://user:token@example.com/a.git", "vcs_info": {"commit_id": "abc"}}
    local = {"url": "file:///home/user/b", "dir_info": {"editable": True}}
    packages = [Package("a", remote), Package("b", local)]
    monkeypatch.setattr(batch.metadata, "distributions", lambda: packages)

    assert batch.describe_packages() == {
        "packages": {"a": "1.0", "b": "1.0"},
        "package_commits": {"a": "abc"},
    }


def test_source_state_follows_the_repository(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "ROOT", tmp_path)
    assert batch.describe_source() == {"revision": None, "dirty": None, "lockfile_sha256": None}

    git(tmp_path, "init")
    (tmp_path / "uv.lock").write_text("a")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-m", "first")
    clean = batch.describe_source()
    assert len(clean["revision"]) == 40
    assert clean["dirty"] is False

    (tmp_path / "uv.lock").write_text("b")
    changed = batch.describe_source()
    assert (changed["revision"], changed["dirty"]) == (clean["revision"], True)
    assert changed["lockfile_sha256"] != clean["lockfile_sha256"]

    # A copy of the source in another repository does not have the revision of that repository.
    (tmp_path / "copy").mkdir()
    monkeypatch.setattr(batch, "ROOT", tmp_path / "copy")
    assert batch.describe_source()["revision"] is None


def test_variant_defaults_to_the_run_group():
    assert TrainingConfig(seed=0, run_group="mine").variant == "mine"
    assert TrainingConfig(seed=0, run_group="mine", variant="bbi").variant == "bbi"
