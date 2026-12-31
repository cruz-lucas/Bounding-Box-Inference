"""Validation of the batches of a matrix run, with generated batches."""

import itertools
import json
import random

import pytest

import train
from bbi.logging import batch
from bbi.protocol import load_trials
from bbi.utils import TrainingConfig
from bbi.validation import main, validate

TRIALS = load_trials()
SEEDS = range(11, 61)
SOURCE = {"revision": "a" * 40, "dirty": False, "lockfile_sha256": "b" * 64}
METRICS = {
    "train/total_reward": 1.0,
    "train/discounted_return": 0.5,
    "train/steps": 500,
    "train/left_actions": 250,
    "train/avg_td_error": 0.1,
    "train/max_td_error": 0.2,
    "eval/total_reward": 0.0,
    "eval/discounted_return": 0.0,
    "eval/steps": 500,
    "eval/left_actions": 500,
}
counter = itertools.count()


def parameters(discount, variant):
    return next(t.parameters for t in TRIALS if (t.discount, t.variant) == (discount, variant))


def attempt_lines(batch_id, discount, variant, seed, *, episodes=600, n_steps=500, end="completed"):
    """Records of one attempt, as train_single_seed writes them."""
    identity = {
        "batch_id": batch_id,
        **batch.trial_key(discount, variant, seed),
        "attempt_id": f"attempt-{next(counter)}",
    }
    prefix = json.dumps({"record": "episode", **identity})[:-1]
    metrics = json.dumps({**METRICS, "train/steps": n_steps, "eval/steps": n_steps})[1:]
    lines = [json.dumps({"record": "attempt_start", **identity, "mlflow_run_id": None})]
    lines += [
        f'{prefix}, "episode": {e}, "env_step": {e * n_steps}, {metrics}'
        for e in range(1, episodes + 1)
    ]
    if end == "completed":
        lines.append(json.dumps({"record": "attempt_end", **identity, "status": end}))
    elif end is not None:
        lines.append(json.dumps({"record": "attempt_end", **identity, "status": end, "error": "X"}))
    return lines


def write_batch(root, discount=0.9, variant="bbi", seeds=SEEDS, *, completed=None, **changes):
    """A batch with one completed attempt for each seed in completed (all by default)."""
    batch_id = f"20261231T000000Z-{next(counter):08x}"
    config = {**parameters(discount, variant), "run_group": variant, "notes": ""}
    del config["seed"]
    config = json.loads(json.dumps({**config, **changes.pop("config", {})}))
    manifest = {
        "schema_version": 1,
        "batch_id": batch_id,
        "status": "completed",
        "config": config,
        "trials": [batch.trial_key(discount, variant, seed) for seed in seeds],
        "source": SOURCE,
        "python": "3.13.0",
        "packages": {"numpy": "2.0"},
        "package_commits": {"goright": "c" * 40},
        **changes,
    }
    path = root / variant / batch_id
    path.mkdir(parents=True)
    (path / "manifest.json").write_text(json.dumps(manifest))
    lines = []
    for seed in seeds if completed is None else completed:
        lines += attempt_lines(
            batch_id,
            discount,
            variant,
            seed,
            episodes=config["n_episodes"],
            n_steps=config["n_steps"],
        )
    write_lines(path, lines)
    return path


def read_lines(path):
    return (path / "records.jsonl").read_text().splitlines()


def write_lines(path, lines):
    (path / "records.jsonl").write_text("".join(f"{line}\n" for line in lines))


def edit_episode(path, seed, episode, **changes):
    """Change one episode record of a seed."""
    lines = read_lines(path)
    for i, line in enumerate(lines):
        row = json.loads(line)
        if (row["record"], row["seed"], row.get("episode")) == ("episode", seed, episode):
            lines[i] = json.dumps({k: v for k, v in {**row, **changes}.items() if v is not ...})
    write_lines(path, lines)


def run(paths, **options):
    return validate(paths, discounts=[0.9], variants=["bbi"], **options)


def classes(report):
    return {issue["class"] for issue in report["issues"]}


def trial(report, seed):
    return next(t for t in report["trials"] if t["seed"] == seed)


@pytest.fixture
def one_batch(tmp_path):
    """The 50 trials of BBI with the discount 0.9, all completed."""
    return write_batch(tmp_path)


@pytest.fixture(scope="module")
def matrix_run(tmp_path_factory):
    """All 700 trials, one batch for each configuration, as a matrix run has them."""
    root = tmp_path_factory.mktemp("logs")
    configurations = sorted({(t.discount, t.variant) for t in TRIALS})
    return {key: write_batch(root, *key) for key in configurations}


def test_full_matrix_run_is_valid(matrix_run):
    report = validate(matrix_run.values())

    assert report["valid"], report["issues"]
    assert report["mode"] == "full"
    assert report["expected"] == {
        "trials": 700,
        "episodes": 600,
        "steps": 500,
        "episode_rows": 420_000,
    }
    assert report["counts"]["valid"] == 700
    assert report["counts"]["episode_rows"] == 420_000
    assert all(t["status"] == "valid" and t["attempt"] for t in report["trials"])


@pytest.mark.parametrize("discount", [0.9, 0.85])
def test_each_discount_is_valid_alone(matrix_run, discount):
    paths = [path for (d, _), path in matrix_run.items() if d == discount]

    report = validate(paths, discounts=[discount])

    assert report["valid"], report["issues"]
    assert (report["counts"]["valid"], report["counts"]["episode_rows"]) == (350, 210_000)
    # The other discount is extra data.
    other = validate(matrix_run.values(), discounts=[discount])
    assert classes(other) == {"extra"}


def test_order_does_not_matter(tmp_path, one_batch):
    first = write_batch(tmp_path, seeds=range(11, 36))
    second = write_batch(tmp_path, seeds=range(36, 61))
    for path in (first, second):
        lines = read_lines(path)
        random.Random(0).shuffle(lines)
        write_lines(path, lines)

    report = run([second, first])

    assert report["valid"], report["issues"]
    assert report == {**run([first, second]), "batches": report["batches"]}
    assert report["counts"]["episode_rows"] == 30_000


def test_retries_are_clean_and_kept_as_history(tmp_path):
    first = write_batch(tmp_path, completed=range(11, 59))
    lines = attempt_lines(first.name, 0.9, "bbi", 59, episodes=10, end="failed")
    lines += attempt_lines(first.name, 0.9, "bbi", 60, episodes=3, end=None)
    write_lines(first, read_lines(first) + lines)
    retry = write_batch(tmp_path, seeds=[59, 60])

    report = run([first, retry])

    assert report["valid"], report["issues"]
    assert report["counts"]["failed_attempts"] == 2
    history = trial(report, 59)["failed_attempts"]
    assert [(a["batch_id"], a["status"], a["error"], a["episodes"]) for a in history] == [
        (first.name, "failed", "X", 10)
    ]
    assert trial(report, 60)["failed_attempts"][0]["status"] == "interrupted"
    assert trial(report, 60)["attempt"]["batch_id"] == retry.name


def test_partial_last_line_of_a_killed_process(one_batch):
    with open(one_batch / "records.jsonl", "a") as file:
        file.write('{"record": "epis')

    report = run([one_batch])

    assert report["valid"], report["issues"]
    assert report["batches"][0]["torn_tail"]


def test_missing_trial(tmp_path, capsys):
    path = write_batch(tmp_path, completed=[s for s in SEEDS if s != 17])

    report = run([path])

    assert classes(report) == {"missing"}
    assert trial(report, 17)["status"] == "missing"
    assert report["counts"]["valid"] == 49
    assert main([str(path), "--discount", "0.9", "--variant", "bbi"]) == 1
    assert "0.9/bbi/17" in capsys.readouterr().out


def test_partial_seeds_are_missing(tmp_path):
    report = run([write_batch(tmp_path, seeds=range(11, 21))])

    assert report["counts"]["missing"] == 40


def test_declared_missing_trial(tmp_path):
    path = write_batch(tmp_path, completed=[s for s in SEEDS if s != 17])
    failures = [attempt_lines(path.name, 0.9, "bbi", 17, episodes=5, end="failed") for _ in "ab"]
    write_lines(path, read_lines(path) + failures[0] + failures[1])
    ids = [json.loads(lines[0])["attempt_id"] for lines in failures]
    declaration = tmp_path / "missing.json"

    def declare(attempts, search="Reran with a debugger; no cause found."):
        entry = {"trial_id": "0.9/bbi/17", "attempts": attempts, "search": search}
        declaration.write_text(json.dumps({"schema_version": 1, "missing": [entry]}))
        return run([path], declaration=declaration)

    report = declare(ids)
    assert report["valid"], report["issues"]
    assert trial(report, 17)["status"] == "declared_missing"
    assert report["counts"]["declared_missing"] == 1

    assert classes(declare(ids[:1])) == {"missing"}
    assert classes(declare(ids, search=" ")) == {"malformed", "missing"}
    # Two failures at different points do not show a reproducible failure.
    write_lines(path, read_lines(path)[:-2] + read_lines(path)[-1:])
    assert classes(declare(ids)) == {"missing"}


def test_extra_data(tmp_path, one_batch):
    other = write_batch(tmp_path, 0.85, "bbi")
    report = run([one_batch, other])
    assert classes(report) == {"extra"}
    assert report["issues"][0]["batch_id"] == other.name

    pilot = write_batch(tmp_path, seeds=[*SEEDS, 61])
    assert {(i["class"], i["trial_id"]) for i in run([pilot])["issues"]} == {
        ("extra", "0.9/bbi/61")
    }

    write_lines(one_batch, read_lines(one_batch) + attempt_lines(one_batch.name, 0.9, "bbi", 70))
    assert classes(run([one_batch])) == {"extra"}


def test_duplicate_data(tmp_path, one_batch):
    again = write_batch(tmp_path, seeds=[12])
    report = run([one_batch, again])
    assert classes(report) == {"duplicate"}
    assert trial(report, 12)["status"] == "invalid"
    assert report["counts"]["valid"] == 49

    assert classes(run([one_batch, one_batch])) == {"duplicate"}

    lines = read_lines(one_batch)
    write_lines(one_batch, lines + lines[5:6])  # One episode twice.
    report = run([one_batch])
    assert classes(report) == {"duplicate"}
    assert report["issues"][0]["trial_id"] == "0.9/bbi/11"


def test_copied_attempt_is_a_duplicate(tmp_path, one_batch):
    copy = tmp_path / "copy" / one_batch.name
    copy.mkdir(parents=True)
    (copy / "manifest.json").write_text((one_batch / "manifest.json").read_text())
    write_lines(copy, read_lines(one_batch))

    assert "duplicate" in classes(run([one_batch, copy]))


def test_truncated_attempt(one_batch):
    lines = read_lines(one_batch)
    write_lines(one_batch, lines[:100] + lines[101:])  # An episode of seed 11.

    report = run([one_batch])

    assert classes(report) == {"truncated"}
    assert trial(report, 11)["status"] == "invalid"
    assert "first 100" in report["issues"][0]["detail"]


def test_malformed_records(one_batch):
    lines = read_lines(one_batch)
    write_lines(one_batch, lines[:3] + ["{not json"] + lines[3:])
    report = run([one_batch])
    assert classes(report) == {"malformed"}
    assert report["issues"][0]["line"] == 4
    # A line that cannot be attributed makes every trial of its batch invalid.
    assert report["counts"]["invalid"] == 50

    write_lines(one_batch, lines)
    # The attempt also lacks the episode that cannot be read.
    edit_episode(one_batch, 13, 7, **{"eval/discounted_return": ...})
    assert classes(run([one_batch])) == {"malformed", "truncated"}

    write_lines(one_batch, lines)
    edit_episode(one_batch, 13, 7, **{"eval/steps": "500"})
    assert classes(run([one_batch])) == {"malformed", "truncated"}

    (one_batch / "manifest.json").write_text("{")
    assert classes(run([one_batch])) == {"malformed", "missing"}


@pytest.mark.parametrize(
    "changes",
    [
        {"eval/discounted_return": float("nan")},
        {"train/max_td_error": float("inf")},
        {"eval/steps": 499},
        {"env_step": 7},
    ],
)
def test_wrong_metrics(one_batch, changes):
    edit_episode(one_batch, 13, 7, **changes)

    report = run([one_batch])

    assert classes(report) == {"metrics"}
    assert [t["seed"] for t in report["trials"] if t["status"] == "invalid"] == [13]


def test_stale_data(tmp_path, one_batch):
    old = write_batch(tmp_path, schema_version=0)
    assert classes(run([old])) == {"stale", "missing"}

    legacy = tmp_path / "bbi.jsonl"
    legacy.write_text("")
    assert classes(run([one_batch, legacy])) == {"stale"}

    assert classes(run([one_batch], revision="d" * 40)) == {"stale"}

    other = write_batch(tmp_path, seeds=[])
    lines = read_lines(one_batch)
    write_lines(one_batch, lines + attempt_lines(other.name, 0.9, "bbi", 11))
    assert classes(run([one_batch])) == {"stale"}


def test_mixed_protocol(tmp_path):
    report = run([write_batch(tmp_path, config={"step_size": 0.2})])
    assert classes(report) == {"mixed_protocol"}
    assert "step_size" in report["issues"][0]["detail"]

    first = write_batch(tmp_path, seeds=range(11, 36))
    second = write_batch(tmp_path, seeds=range(36, 61), source={**SOURCE, "lockfile_sha256": "e"})
    report = run([first, second])
    assert classes(report) == {"mixed_protocol"}
    assert report["counts"]["invalid"] == 25


def test_unknown_or_dirty_source(tmp_path):
    assert classes(run([write_batch(tmp_path, source={**SOURCE, "dirty": True})])) == {"provenance"}
    assert classes(run([write_batch(tmp_path, source={**SOURCE, "revision": None})])) == {
        "provenance"
    }


def test_short_example_cannot_pass_as_reproduction(tmp_path, capsys):
    path = write_batch(tmp_path, seeds=[11, 12], config={"n_episodes": 3, "n_steps": 4})

    assert classes(run([path])) == {"missing", "truncated", "mixed_protocol"}

    report = run([path], example=True)
    assert report["valid"], report["issues"]
    assert report["mode"] == "example"
    assert report["expected"] == {"trials": 2, "episodes": 3, "steps": 4, "episode_rows": 6}
    out = tmp_path / "report.json"
    assert main([str(path), "--variant", "bbi", "--example", "--report", str(out)]) == 0
    assert json.loads(out.read_text())["mode"] == "example"
    assert "not a reproduction" in capsys.readouterr().out


def test_example_from_the_training_code(tmp_path, monkeypatch):
    """The validator accepts what train_single_seed writes."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "setup_mlflow", lambda config, identity: None)
    monkeypatch.setattr(train.mlflow, "log_metrics", lambda *args, **kwargs: None)
    monkeypatch.setattr(batch, "describe_source", lambda: SOURCE)
    config = TrainingConfig(**{**parameters(0.85, "bbi"), "n_episodes": 2, "n_steps": 5})
    batch_dir = batch.start_batch(config, [11, 12])
    for seed in (11, 12):
        train.train_single_seed(TrainingConfig(**{**config.to_dict(), "seed": seed}), batch_dir)

    report = validate([batch_dir], discounts=[0.85], variants=["bbi"], example=True)

    assert report["valid"], report["issues"]
    assert report["counts"]["episode_rows"] == 4


def test_validation_only_reads(tmp_path, one_batch):
    """The validator never changes, moves or deletes a file, also on defective data."""
    torn = write_batch(tmp_path, seeds=[11, 12])
    with open(torn / "records.jsonl", "a") as file:
        file.write('{"record": "epis')
    broken = write_batch(tmp_path, 0.85, "bbi", seeds=[11])
    (broken / "manifest.json").write_text("{")
    legacy = tmp_path / "bbi.jsonl"
    legacy.write_text("{}\n")

    def snapshot():
        return {
            path: (path.read_bytes(), path.stat().st_mtime_ns)
            for path in sorted(tmp_path.rglob("*"))
            if path.is_file()
        }

    before = snapshot()
    run([one_batch, torn, broken, legacy])
    run([one_batch, torn], example=True)
    out = tmp_path / "out" / "report.json"
    out.parent.mkdir()
    main([str(one_batch), "--variant", "bbi", "--report", str(out)])
    out.unlink()
    out.parent.rmdir()

    assert snapshot() == before
