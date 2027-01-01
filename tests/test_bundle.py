"""Evidence bundle: staged inputs, private content, inventory and archive."""

import json
import subprocess

import pytest

from bbi import bundle
from bbi.bundle import BundleError, build, read_inventory, scan, verify, write_inventory

HEAD = subprocess.run(
    ["git", "rev-parse", "HEAD"], cwd=bundle.REPO, check=True, capture_output=True, text=True
).stdout.strip()
VARIANTS = ("q_learning", "bbi")


def manifest(discount, variant, batch_id, revision=HEAD):
    return {
        "schema_version": 1,
        "batch_id": batch_id,
        "config": {"discount": float(discount), "variant": variant, "environment_id": "GoRight-v0"},
        "trials": [{"trial_id": f"{discount}/{variant}/{s}"} for s in (11, 12)],
        "source": {"revision": revision, "dirty": False, "lockfile_sha256": "b" * 64},
        "python": "3.13.7",
        "packages": {"numpy": "2.2.5"},
        "package_commits": {"goright": "c" * 40},
    }


@pytest.fixture
def staged(tmp_path):
    """$BBI_ARTIFACTS/v9.9.9 with two variants per discount, MLflow data and a console log."""
    root = tmp_path / "artifacts" / "v9.9.9"
    for discount in bundle.DISCOUNTS:
        staging = root / f"gamma-{discount}"
        for variant in VARIANTS:
            batch_id = f"20270101T000000Z-{variant}"
            batch = staging / "batches" / discount / variant / batch_id
            batch.mkdir(parents=True)
            (batch / "manifest.json").write_text(json.dumps(manifest(discount, variant, batch_id)))
            (batch / "records.jsonl").write_text('{"record": "episode", "episode": 1}\n')
        (staging / f"validation-{discount}.json").write_text('{"valid": true}\n')
        (staging / "mlruns").mkdir()
        (staging / "mlruns" / "meta.yaml").write_text("artifact_location: /Users/someone/mlruns\n")
        (staging / "console").mkdir()
        (staging / "console" / "run1.log").write_text("/home/someone/repo\n")
        write_inventory(staging)
    return root


def fake_analysis(batch_dirs, out, **options):
    out.mkdir()
    (out / "summary.json").write_text(json.dumps({"batches": len(batch_dirs), **options}) + "\n")
    return {}


def make(staged, out, **kwargs):
    kwargs.setdefault("analyse", fake_analysis)
    return build(staged, out, allow_dirty=True, words=("someone",), **kwargs)


def test_build_writes_a_verified_portable_bundle(staged, tmp_path):
    archive = make(staged, tmp_path / "out")
    root = tmp_path / "out" / "bbi-evidence-v9.9.9"

    assert archive == root.with_name("bbi-evidence-v9.9.9.tar.gz")
    assert verify(root) == []
    names = set(read_inventory(root / "SHA256SUMS"))
    assert "data/gamma-0.9/batches/0.9/bbi/20270101T000000Z-bbi/records.jsonl" in names
    assert "data/gamma-0.85/validation-0.85.json" in names
    assert not any("mlruns" in n or "console" in n for n in names)
    for name in ("protocol/experiments.md", "environment/uv.lock", "REPRODUCTION.md",
                 "LICENSE-DATA", "LICENSE-CODE", "CITATION.cff", "README.md"):
        assert name in names
    config = json.loads((root / "configs/0.85/bbi.json").read_text())
    assert config["discount"] == 0.85 and config["variant"] == "bbi"

    identity = json.loads((root / "identity.json").read_text())
    assert identity["trials"] == 8
    assert identity["training"]["source"]["revision"] == HEAD
    assert identity["training"]["package_commits"] == {"goright": "c" * 40}
    assert identity["analysis"]["revision"] == HEAD
    assert identity["batches"]["0.9"]["bbi"] == ["20270101T000000Z-bbi"]
    assert json.loads((root / "analysis/summary.json").read_text()) == {
        "batches": 4, "revision": HEAD
    }
    digest = (tmp_path / "out" / "bbi-evidence-v9.9.9.tar.gz.sha256").read_text().split()[0]
    assert digest == bundle.sha256(archive)


def test_archive_is_reproducible(staged, tmp_path):
    first = make(staged, tmp_path / "a").read_bytes()
    assert make(staged, tmp_path / "b").read_bytes() == first


@pytest.mark.parametrize("change", ["modify", "delete", "add"])
def test_verify_rejects_a_changed_bundle(staged, tmp_path, change, capsys):
    make(staged, tmp_path / "out")
    root = tmp_path / "out" / "bbi-evidence-v9.9.9"
    target = root / "data/gamma-0.9/batches/0.9/bbi/20270101T000000Z-bbi/records.jsonl"
    if change == "modify":
        target.write_text(target.read_text().replace("1", "2"))
    elif change == "delete":
        target.unlink()
    else:
        (root / "extra.txt").write_text("x")
    expected = {"modify": "modified: data/", "delete": "missing: data/", "add": "unlisted: extra"}

    assert bundle.main(["verify", str(root)]) == 1
    out = capsys.readouterr().out
    assert expected[change] in out and "REJECTED" in out


def test_verify_accepts_an_intact_bundle(staged, tmp_path, capsys):
    make(staged, tmp_path / "out")
    assert bundle.main(["verify", str(tmp_path / "out" / "bbi-evidence-v9.9.9")]) == 0
    assert "Bundle: OK" in capsys.readouterr().out


def test_verify_rejects_paths_outside_the_bundle(tmp_path):
    (tmp_path / "SHA256SUMS").write_text(f"{'0' * 64}  ../secret\n")
    assert verify(tmp_path)[0].startswith("inventory:")


@pytest.mark.parametrize("change", ["modify", "delete"])
def test_build_refuses_a_staged_file_changed_after_staging(staged, tmp_path, change):
    target = staged / "gamma-0.85" / "validation-0.85.json"
    target.write_text("{}") if change == "modify" else target.unlink()
    with pytest.raises(BundleError, match="validation-0.85.json"):
        make(staged, tmp_path / "out")
    assert not (tmp_path / "out" / "bbi-evidence-v9.9.9").exists()


def test_build_refuses_mixed_training_identities(staged, tmp_path):
    path = next(staged.glob("gamma-0.85/batches/*/bbi/*/manifest.json"))
    path.write_text(json.dumps(manifest("0.85", "bbi", path.parent.name, revision="d" * 40)))
    write_inventory(staged / "gamma-0.85")
    with pytest.raises(BundleError, match="training identity differs"):
        make(staged, tmp_path / "out")


def test_build_refuses_private_content(staged, tmp_path):
    def leaky(batch_dirs, out, **options):
        out.mkdir()
        (out / "summary.json").write_text('{"path": "/Users/someone/data"}')

    with pytest.raises(BundleError, match="analysis/summary.json"):
        make(staged, tmp_path / "out", analyse=leaky)
    assert not (tmp_path / "out" / "bbi-evidence-v9.9.9").exists()


def test_build_refuses_local_changes(staged, tmp_path, monkeypatch):
    real = bundle.git
    monkeypatch.setattr(bundle, "git", lambda *a: " M src/x.py\n" if a[0] == "status" else real(*a))
    with pytest.raises(BundleError, match="local changes"):
        build(staged, tmp_path / "out", analyse=fake_analysis, words=())


@pytest.mark.parametrize(
    "text",
    [
        "author: someone@example.org",
        "api_key = abc",
        '"password": "x"',
        # Split so that the detect-private-key hook does not flag this test.
        "-----BEGIN RSA " + "PRIVATE KEY-----",
        "/Users/jane/data",
        "/home/jane/data",
        "C:\\Users\\jane",
        "built on SOMEONE-laptop",
    ],
)
def test_scan_finds_private_content(tmp_path, text):
    (tmp_path / "file.txt").write_text(text)
    assert scan(tmp_path, ("someone",)) != []


def test_scan_accepts_ordinary_records(tmp_path):
    (tmp_path / "r.jsonl").write_text('{"train/avg_td_error": 0.1, "goright": "git+https://x/y"}')
    assert scan(tmp_path, ("someone",)) == []
