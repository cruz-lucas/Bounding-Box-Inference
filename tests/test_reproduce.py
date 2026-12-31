"""The short example and the full command of src/reproduce.py. No test runs the full workload."""

import json
import math
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path

import pytest
from test_validation import SOURCE, write_batch

import reproduce
import train
from bbi.logging import batch
from bbi.protocol import load_trials
from bbi.validation import validate

ROOT = Path(__file__).resolve().parents[1]
TRIALS = load_trials()
ENVIRONMENT = {
    "source": SOURCE,
    "python": "3.13.0",
    "packages": {"numpy": "2.0"},
    "package_commits": {"goright": "c" * 40},
}


def files_in(root):
    """Every path under root, files and directories."""
    return sorted(root.rglob("*"))


@pytest.fixture
def launches(tmp_path, monkeypatch):
    """Record each batch that the command trains, and train nothing."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(batch, "describe_environment", lambda: json.loads(json.dumps(ENVIRONMENT)))
    monkeypatch.setattr(train, "setup_experiment", lambda config: None)
    calls = []

    def run_batch(configs, batch_dir, max_workers):
        calls.append({"configs": configs, "batch_dir": batch_dir, "max_workers": max_workers})

    monkeypatch.setattr(train, "run_batch", run_batch)
    return calls


def test_example_trains_validates_and_names_its_batch(tmp_path):
    # A clean checkout, so that the validator accepts the provenance.
    script = f"""
import sys
sys.path.insert(0, {str(ROOT / "src")!r})
from bbi.logging import batch
batch.describe_source = lambda: {SOURCE!r}
import reproduce
sys.exit(reproduce.main(["example", "--max_workers", "1"]))
"""
    done = subprocess.run(
        [sys.executable, "-c", script], cwd=tmp_path, capture_output=True, text=True, timeout=300
    )

    assert done.returncode == 0, done.stdout + done.stderr
    assert "Validation: VALID, example mode" in done.stdout
    assert "EXAMPLE: these data are not a reproduction" in done.stdout
    (batch_dir,) = (tmp_path / "logs" / "example").iterdir()
    assert f"Example data: {Path('logs') / 'example' / batch_dir.name}" in done.stdout
    manifest = json.loads((batch_dir / "manifest.json").read_text())
    assert manifest["config"]["run_group"] == "example"
    assert manifest["config"]["notes"] == "Example data: not a reproduction"
    rows = [json.loads(line) for line in (batch_dir / "records.jsonl").read_text().splitlines()]
    episodes = [row for row in rows if row["record"] == "episode"]
    assert len(episodes) == 2 * 5
    assert all(math.isfinite(v) for row in episodes for k, v in row.items() if "/" in k)


@pytest.mark.parametrize(
    "arguments",
    [
        ["full", "--variant", "bbi"],  # no discount
        ["full", "--discount", "0.9"],  # no variant
        ["full", "--discount", "0.8", "--variant", "bbi"],
        ["full", "--discount", "0.9", "--variant", "dqn"],
        ["full", "--discount", "0.9", "--variant", "bbi", "--seeds", "10-12"],
        ["full", "--discount", "0.9", "--variant", "bbi", "--seeds", "eleven"],
        ["full", "--discount", "0.9", "--variant", "bbi", "--seeds", "12-11"],
        ["full", "--discount", "0.9", "--variant", "bbi", "--seeds", "11,12-11"],
        ["full", "--discount", "0.9", "--variant", "bbi", "--seeds", "11,20-15"],
        ["full", "--discount", "0.9", "--variant", "bbi", "--seeds", "11,x"],
        ["full", "--discount", "0.9", "--variant", "bbi", "--seeds", "11,"],
        ["full", "--discount", "0.9", "--variant", "bbi", "--seeds", "11-12-13"],
        ["full", "--discount", "0.9", "--variant", "bbi", "--seeds", "-5"],
        ["full", "--discount", "0.9", "--variant", "bbi", "--seeds", ""],
        ["full", "--discount", "0.9", "--variant", "bbi", "--max_workers", "0"],
        ["example", "--max_workers", "-1"],
    ],
)
def test_invalid_selection_is_refused(arguments, launches, capsys):
    with pytest.raises(SystemExit) as stop:
        reproduce.main([*arguments, "--dry-run"] if arguments[0] == "full" else arguments)

    assert stop.value.code == 2
    assert "error:" in capsys.readouterr().err
    assert launches == []


@pytest.mark.parametrize(("arguments", "expected"), [(["--max_workers", "3"], 3), ([], None)])
def test_worker_limit(arguments, expected, launches):
    command = ["full", "--discount", "0.9", "--variant", "bbi", "--seeds", "11-12"]
    assert reproduce.main(command + arguments) == 0

    (call,) = launches
    assert call["max_workers"] == (expected or mp.cpu_count())


def test_example_uses_at_most_one_worker_per_seed(launches, monkeypatch):
    monkeypatch.setattr(reproduce, "validate", lambda *a, **k: {"valid": True, "issues": []})
    monkeypatch.setattr(reproduce, "summarize", lambda report: "")
    assert reproduce.main(["example"]) == 0

    (call,) = launches
    assert call["max_workers"] == min(2, mp.cpu_count())
    assert [config.seed for config in call["configs"]] == [11, 12]


def test_failed_configuration_fails_the_command_after_the_others(launches, monkeypatch, capsys):
    record = train.run_batch

    def fail_bbi(configs, batch_dir, max_workers):
        record(configs, batch_dir, max_workers)
        if configs[0].variant == "bbi":
            raise RuntimeError("Training failed for seeds [11]")

    monkeypatch.setattr(train, "run_batch", fail_bbi)
    command = ["full", "--discount", "0.9", "--variant", "bbi", "--variant", "perfect"]

    assert reproduce.main(command + ["--seeds", "11"]) == 1

    assert [call["configs"][0].variant for call in launches] == ["perfect", "bbi"]
    err = capsys.readouterr().err
    assert "0.9/bbi: Training failed for seeds [11]" in err
    assert "Failed: 0.9/bbi. Run the same command with --resume" in err


@pytest.mark.parametrize("discount", [0.9, 0.85])
def test_dry_run_lists_the_trials_of_a_discount(discount, launches, tmp_path, capsys):
    assert (
        reproduce.main(["full", "--discount", str(discount), "--variant", "all", "--dry-run"]) == 0
    )

    out = capsys.readouterr().out
    listed = [line.strip() for line in out.splitlines() if line.startswith("  ")]
    assert listed == [
        f"{t.discount}/{t.variant}/{t.seed}" for t in TRIALS if t.discount == discount
    ]
    assert "Plan: 7 configurations, 350 trials" in out
    assert "Episodes: 210000. Steps: 105000000 training and 105000000 evaluation" in out
    assert "Dry run: nothing was trained." in out
    assert launches == []
    assert not (tmp_path / "logs").exists()


def test_full_matrix_is_the_protocol_matrix(launches, tmp_path, capsys):
    command = ["full", "--discount", "all", "--variant", "all"]
    assert reproduce.main(command + ["--dry-run"]) == 0
    listed = [line.strip() for line in capsys.readouterr().out.splitlines() if line[:2] == "  "]
    assert listed == [f"{t.discount}/{t.variant}/{t.seed}" for t in TRIALS]

    assert reproduce.main(command + ["--max_workers", "2"]) == 0

    # Each configuration trains with the settings of the matrix, by the same training loop.
    trained = {
        (config.discount, config.variant, config.seed): config
        for call in launches
        for config in call["configs"]
    }
    assert len(launches) == 14 and len(trained) == 700
    for trial in TRIALS:
        config = trained[trial.discount, trial.variant, trial.seed].to_dict()
        assert {key: config[key] for key in trial.parameters} == trial.parameters
        assert (config["n_episodes"], config["n_steps"]) == (600, 500)
    # The validator accepts the batches as a matrix run that has not trained yet.
    report = validate([call["batch_dir"] for call in launches])
    assert {issue["class"] for issue in report["issues"]} == {"missing"}
    assert report["counts"]["missing"] == 700
    for call in launches:
        manifest = json.loads((call["batch_dir"] / "manifest.json").read_text())
        config = manifest["config"]
        assert (
            call["batch_dir"].parent == Path("logs") / str(config["discount"]) / config["variant"]
        )


def test_resume_runs_only_the_incomplete_selected_trials(launches, tmp_path, capsys):
    write_batch(tmp_path / "logs" / "0.9", 0.9, "q_learning", (11, 12, 13), completed=(11,))
    (old,) = (tmp_path / "logs" / "0.9" / "q_learning").iterdir()
    command = ["full", "--discount", "0.9", "--variant", "q_learning", "--variant", "bbi"]
    command += ["--seeds", "11-14", "--resume", "--output", "logs"]

    assert reproduce.main(command + ["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "Skip 1 validated trials." in out
    assert "0.9/q_learning/12: not started" in out
    assert "0.9/q_learning/14: not planned" in out
    assert "  0.9/bbi/14" in out  # No batch yet: a new launch.
    assert launches == []

    assert reproduce.main(command) == 0
    resumed, launched = launches
    assert [config.seed for config in resumed["configs"]] == [12, 13, 14]
    manifest = json.loads((resumed["batch_dir"] / "manifest.json").read_text())
    assert manifest["resumes"] == [old.name]
    assert resumed["batch_dir"].parent.resolve() == old.parent.resolve()
    assert [config.seed for config in launched["configs"]] == [11, 12, 13, 14]
    assert launched["configs"][0].variant == "bbi"


@pytest.mark.parametrize(
    "change",
    [{"discount": 0.85}, {"variant": "perfect"}, {"n_episodes": 3}, {"n_steps": 20}],
    ids=lambda change: next(iter(change)),
)
@pytest.mark.parametrize("dry_run", [True, False])
def test_resume_refuses_a_batch_outside_the_protocol(change, dry_run, launches, tmp_path, capsys):
    write_batch(
        tmp_path / "logs" / "0.9", 0.9, "q_learning", (11, 12), completed=(11,), config=change
    )
    (old,) = (tmp_path / "logs" / "0.9" / "q_learning").iterdir()
    before = files_in(tmp_path / "logs")
    command = ["full", "--discount", "0.9", "--variant", "q_learning", "--seeds", "11-12"]

    assert reproduce.main(command + ["--resume"] + ["--dry-run"] * dry_run) == 2

    key, value = next(iter(change.items()))
    err = capsys.readouterr().err
    assert f"Cannot resume: batch {old.name} differs from the protocol: {key} {value!r}" in err
    assert launches == []
    assert files_in(tmp_path / "logs") == before


@pytest.mark.parametrize("earlier", ["empty", "valid"])
@pytest.mark.parametrize("dry_run", [True, False])
def test_resume_refuses_before_any_configuration_runs(earlier, dry_run, launches, tmp_path, capsys):
    if earlier == "valid":
        write_batch(tmp_path / "logs" / "0.9", 0.9, "q_learning", (11, 12), completed=(11,))
    write_batch(tmp_path / "logs" / "0.9", 0.9, "perfect", (11, 12), config={"n_steps": 20})
    before = files_in(tmp_path / "logs")
    command = ["full", "--discount", "0.9", "--variant", "q_learning", "--variant", "perfect"]

    assert reproduce.main(command + ["--seeds", "11-12", "--resume"] + ["--dry-run"] * dry_run) == 2

    assert "differs from the protocol: n_steps 20, not 500" in capsys.readouterr().err
    assert launches == []
    assert files_in(tmp_path / "logs") == before
