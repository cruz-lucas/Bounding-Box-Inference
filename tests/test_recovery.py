"""Recovery of interrupted batches: plan, refusals, lock and a resumed run."""

import json
import os
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path

import gin
import pytest
from test_validation import SOURCE, attempt_lines, read_lines, write_batch, write_lines

import resume
from bbi import recovery
from bbi.logging import batch
from bbi.validation import validate

ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENT = {
    "source": SOURCE,
    "python": "3.13.0",
    "packages": {"numpy": "2.0"},
    "package_commits": {"goright": "c" * 40},
}
SHORT = {"n_episodes": 3, "n_steps": 20}


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    """One directory for all runs in this process, because MLflow keeps its first ./mlruns."""
    return tmp_path_factory.mktemp("runs")


@pytest.fixture(autouse=True)
def environment(run_dir, monkeypatch):
    """The environment of the generated batches, as if this checkout were clean."""
    monkeypatch.chdir(run_dir)
    monkeypatch.setattr(batch, "describe_environment", lambda: json.loads(json.dumps(ENVIRONMENT)))
    gin.clear_config()


def short_batch(root, seeds=(11, 12, 13), completed=(11,), **changes):
    """A short Q-learning batch that completed some of its seeds."""
    config = {**SHORT, **changes.pop("config", {})}
    return write_batch(
        root, 0.9, "q_learning", seeds, completed=completed, config=config, **changes
    )


def snapshot(root):
    """Content of every file under root, except the empty lock files."""
    paths = root.rglob("*")
    return {p: p.read_bytes() for p in paths if p.is_file() and p.name != recovery.LOCK_NAME}


def batches_in(root):
    return sorted(path for path in (root / "q_learning").iterdir() if path.is_dir())


def test_preview_names_each_trial_to_run_again_and_why(tmp_path, capsys):
    path = short_batch(tmp_path, seeds=(11, 12, 13, 14))
    lines = read_lines(path)
    lines += attempt_lines(path.name, 0.9, "q_learning", 12, episodes=2, n_steps=20, end=None)
    lines += attempt_lines(path.name, 0.9, "q_learning", 13, episodes=1, n_steps=20, end="failed")
    write_lines(path, lines)
    with open(path / "records.jsonl", "a") as file:
        file.write('{"record": "episode", "batch_id"')  # Torn by a kill.
    before = snapshot(tmp_path)

    assert resume.main([str(path), "--dry-run"]) == 0

    out = capsys.readouterr().out
    assert "Skip 1 validated trials." in out
    assert "Run 3 trials again:" in out
    assert "0.9/q_learning/12: failed attempts 1: interrupted after 2 of 3 episodes" in out
    assert "0.9/q_learning/13: failed attempts 1: failed (X) after 1 of 3 episodes" in out
    assert "0.9/q_learning/14: not started" in out
    assert "0.9/q_learning/11" not in out.split("Run")[1]
    assert snapshot(tmp_path) == before


def test_resume_finds_the_batches_that_resumed_the_given_ones(tmp_path):
    first = short_batch(tmp_path)
    second = short_batch(tmp_path, seeds=(12, 13), completed=(12,), resumes=[first.name])
    third = short_batch(tmp_path, seeds=(13,), completed=(13,), resumes=[first.name, second.name])
    short_batch(tmp_path, seeds=(14,), completed=())  # Another launch: not part of the trials.

    for given in (first, second, third):
        plan = recovery.plan([given])
        assert sorted(plan.batches) == sorted(p.name for p in (first, second, third))
        assert plan.reruns == []
        assert plan.skipped == [f"0.9/q_learning/{seed}" for seed in (11, 12, 13)]

    plan = recovery.plan([first, second])
    assert plan.reruns == [] and plan.directory == first.parent


def test_resume_refuses_a_batch_that_resumes_an_unknown_batch(tmp_path):
    path = short_batch(tmp_path, resumes=["20261231T000000Z-gone"])
    with pytest.raises(recovery.RecoveryRefused, match="resumes 20261231T000000Z-gone"):
        recovery.plan([path])


def test_resume_refuses_duplicate_successes(tmp_path, capsys):
    first = short_batch(tmp_path)
    second = short_batch(tmp_path, seeds=(11,), completed=(11,), resumes=[first.name])
    before = snapshot(tmp_path)

    assert resume.main([str(first)]) == 2

    err = capsys.readouterr().err
    assert "duplicate: trial_id 0.9/q_learning/11: 2 completed attempts" in err
    assert snapshot(tmp_path) == before
    assert batches_in(tmp_path) == sorted([first, second])


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"source": {**SOURCE, "revision": "d" * 40}}, "code: revision dddd"),
        ({"source": {**SOURCE, "lockfile_sha256": "e" * 64}}, "lockfile: uv.lock differs"),
        ({"source": {**SOURCE, "dirty": True}}, "this checkout has local changes"),
        ({"packages": {"numpy": "2.1"}}, "packages: differs from the batches"),
        ({"python": "3.12.0"}, "python: differs from the batches"),
    ],
)
def test_resume_refuses_another_environment(change, reason, tmp_path, monkeypatch, capsys):
    path = short_batch(tmp_path)
    current = {**ENVIRONMENT, **change}
    monkeypatch.setattr(batch, "describe_environment", lambda: current)

    assert resume.main([str(path)]) == 2

    assert reason in capsys.readouterr().err
    assert batches_in(tmp_path) == [path]


@pytest.mark.parametrize(
    ("changes", "issue"),
    [
        ({"config": {"step_size": 0.5}}, "mixed_protocol"),
        ({"packages": {"numpy": "2.1"}}, "mixed_protocol"),
        ({"source": {**SOURCE, "revision": "d" * 40}}, "mixed_protocol"),
        ({"schema_version": 2}, "stale"),
    ],
)
def test_resume_refuses_batches_with_conflicting_provenance_or_protocol(changes, issue, tmp_path):
    first = short_batch(tmp_path)
    second = short_batch(tmp_path, seeds=(12,), completed=(), resumes=[first.name], **changes)

    with pytest.raises(recovery.RecoveryRefused, match=f"{issue}: batch_id {second.name}"):
        recovery.plan([first])


def test_resume_refuses_a_configuration_outside_the_protocol(tmp_path):
    path = short_batch(tmp_path, config={"variant": "goright_qlearning"})
    with pytest.raises(recovery.RecoveryRefused, match="not a configuration of the protocol"):
        recovery.plan([path])


def test_competing_resume_is_refused(tmp_path, capsys):
    path = short_batch(tmp_path)

    with recovery.lock([path]):
        assert resume.main([str(path)]) == 2
        assert resume.main([str(path), "--dry-run"]) == 2

    assert "Another resume of the batches in q_learning is running" in capsys.readouterr().err
    assert batches_in(tmp_path) == [path]
    assert resume.main([str(path), "--dry-run"]) == 0  # The lock is free again.


def test_worker_exception_keeps_the_history_and_fails_the_command(tmp_path, monkeypatch):
    # The command runs with the packages of this process.
    current = {"source": SOURCE, "python": platform.python_version(), **batch.describe_packages()}
    monkeypatch.setattr(batch, "describe_environment", lambda: current)
    # NumPy rejects the seed -1, in the worker. The seed 12 is valid.
    path = short_batch(tmp_path, seeds=(-1, 11, 12), **{k: current[k] for k in ENVIRONMENT})
    before = snapshot(tmp_path)

    code, _, err = finish(command(tmp_path, RESUME, str(path), "--max_workers", "1"))

    assert code != 0
    assert "Training failed for seeds [-1]" in err
    after = snapshot(tmp_path)
    assert {p: after[p] for p in before} == before
    (new,) = set(batches_in(tmp_path)) - {path}
    manifest = json.loads((new / "manifest.json").read_text())
    assert manifest["resumes"] == [path.name]
    assert [t["seed"] for t in manifest["trials"]] == [-1, 12]
    assert manifest["status"] == "failed"
    ends = {
        row["seed"]: row["status"]
        for row in map(json.loads, read_lines(new))
        if row["record"] == "attempt_end"
    }
    assert ends == {-1: "failed", 12: "completed"}

    plan = recovery.plan([path])
    assert [(trial_id, reason) for trial_id, _, reason in plan.reruns] == [
        ("0.9/q_learning/-1", "failed attempts 1: failed (ValueError) after 0 of 3 episodes")
    ]
    assert sorted(plan.skipped) == ["0.9/q_learning/11", "0.9/q_learning/12"]


# A clean checkout for the commands, whose revision is the same in every batch of the test.
COMMAND = f"""
import json, sys
sys.path.insert(0, {str(ROOT / "src")!r})
from bbi.logging import batch
source = {SOURCE!r}
batch.describe_source = lambda: source
"""
TRAIN = """
from bbi.protocol import load_trials
from bbi.utils import TrainingConfig
from train import run_training
if __name__ == "__main__":
    trial = next(t for t in load_trials() if (t.discount, t.variant) == (0.9, "q_learning"))
    changes = {"n_episodes": 20, "n_steps": 50, "run_group": "q_learning"}
    run_training(TrainingConfig(**{**trial.parameters, **changes}), max_workers=1, n_seeds=3,
                 start_seed=11)
"""
RESUME = """
import resume
if __name__ == "__main__":
    sys.exit(resume.main(sys.argv[1:]))
"""


def command(directory, script, *args):
    return subprocess.Popen(
        [sys.executable, "-c", COMMAND + script, *args],
        cwd=directory,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )


def finish(process):
    stdout, stderr = process.communicate(timeout=300)
    return process.returncode, stdout, stderr


def final_metrics(paths):
    """Episode records of each completed trial, without the identity of its attempt."""
    rows = [json.loads(line) for path in paths for line in read_lines(path)]
    completed = {
        row["attempt_id"]
        for row in rows
        if row["record"] == "attempt_end" and row["status"] == "completed"
    }
    metrics = {}
    for row in rows:
        if row["record"] == "episode" and row["attempt_id"] in completed:
            values = {k: v for k, v in row.items() if k not in ("batch_id", "attempt_id")}
            metrics[(row["trial_id"], row["episode"])] = values
    return metrics


def test_interrupted_batch_resumes_to_the_metrics_of_an_uninterrupted_run(tmp_path):
    interrupted, uninterrupted = tmp_path / "interrupted", tmp_path / "uninterrupted"
    interrupted.mkdir()
    uninterrupted.mkdir()
    reference = command(uninterrupted, TRAIN)

    # The worker trains the seeds in order. Kill everything in the second one.
    with command(interrupted, TRAIN) as process:
        try:
            deadline = time.monotonic() + 120
            logs = interrupted / "logs"
            while not any('"seed": 12' in p.read_text() for p in logs.glob("*/*/records.jsonl")):
                assert process.poll() is None and time.monotonic() < deadline
                time.sleep(0.01)
        finally:
            os.killpg(process.pid, signal.SIGKILL)
    (first,) = (interrupted / "logs" / "q_learning").iterdir()
    ends = [row for row in map(json.loads, read_lines(first)) if row["record"] == "attempt_end"]
    assert [(row["seed"], row["status"]) for row in ends] == [(11, "completed")]
    before = snapshot(first)

    code, out, err = finish(command(interrupted, RESUME, str(first), "--dry-run"))
    assert code == 0, err
    assert "Skip 1 validated trials." in out
    assert "0.9/q_learning/12: failed attempts 1: interrupted after" in out
    assert "0.9/q_learning/13: not started" in out

    code, out, err = finish(command(interrupted, RESUME, str(first), "--max_workers", "2"))
    assert code == 0, err
    assert snapshot(first) == before
    batch_dirs = sorted(p for p in (interrupted / "logs" / "q_learning").iterdir() if p.is_dir())
    assert len(batch_dirs) == 2

    code, out, err = finish(command(interrupted, RESUME, str(first)))
    assert code == 0, err
    assert "Run 0 trials again:" in out
    assert sorted(p for p in (interrupted / "logs" / "q_learning").iterdir() if p.is_dir()) == (
        batch_dirs
    )

    code, _, err = finish(reference)
    assert code == 0, err
    resumed = final_metrics(batch_dirs)
    assert len(resumed) == 3 * 20
    assert resumed == final_metrics((uninterrupted / "logs" / "q_learning").iterdir())

    report = validate(batch_dirs, discounts=[0.9], variants=["q_learning"], example=True)
    assert report["valid"], report["issues"]
    histories = {t["seed"]: len(t["failed_attempts"]) for t in report["trials"]}
    assert histories == {11: 0, 12: 1, 13: 0}
