"""Analysis of a validated matrix run, with hand-computed data and generated batches."""

import csv
import json
import math
import random
import shutil

import numpy as np
import pytest

from bbi import analysis
from bbi.analysis import (
    AnalysisError,
    TrialData,
    analyse,
    area,
    check_alignment,
    curve,
    final_mean,
    interval,
    load,
    t_quantile,
    trailing_mean,
)
from bbi.logging import batch
from bbi.protocol import load_trials

TRIALS = load_trials()
SEEDS = range(11, 61)
EPISODES = np.arange(1, 601)
SOURCE = {"revision": "a" * 40, "dirty": False, "lockfile_sha256": "b" * 64}
# Level and first episode above 0 of each variant at gamma = 0.9. Every seed adds DELTA.
LEVELS = {
    "q_learning": (1.56, 380),
    "perfect": (1.75, 40),
    "expectation_h2": (0.0, 0),
    "expectation_h5": (0.0, 0),
    "sampling_h2": (0.1, 0),
    "sampling_h5": (0.0, 0),
    "bbi": (1.56, 100),
}
# Right actions at gamma = 0.85: (variant, seed, episode).
RIGHT = {("bbi", 60, 550), ("q_learning", 11, 10)}


def delta(seed):
    return 0.001 * (seed - 35.5)


def returns(discount, variant, seed):
    if discount == 0.85:
        return np.full(600, delta(seed))
    level, onset = LEVELS[variant]
    return np.where(EPISODES > onset, level, 0.0) + delta(seed)


def left(discount, variant, seed):
    counts = np.full(600, 500)
    for v, s, e in RIGHT:
        if discount == 0.85 and (v, s) == (variant, seed):
            counts[e - 1] = 499
    return counts


def make_data(discounts=(0.9, 0.85), drop=()):
    """In-memory trials as load() returns them. drop: (discount, variant, seed) to leave out."""
    data, expected = {}, {}
    for discount in discounts:
        for variant in analysis.VARIANTS:
            key = (discount, variant)
            expected[key] = list(SEEDS)
            data[key] = {
                s: TrialData(
                    batch.trial_key(discount, variant, s)["trial_id"],
                    returns(discount, variant, s),
                    left(discount, variant, s),
                    500 * EPISODES,
                )
                for s in SEEDS
                if (discount, variant, s) not in drop
            }
    return data, expected


# Batches as src/main.py writes them.


def write_batch(root, discount, variant):
    batch_id = f"20261231T000000Z-{round(discount * 100)}{analysis.VARIANTS.index(variant)}"
    parameters = next(
        t.parameters for t in TRIALS if (t.discount, t.variant) == (discount, variant)
    )
    config = {k: v for k, v in parameters.items() if k != "seed"}
    config = json.loads(json.dumps({**config, "run_group": variant, "notes": ""}))
    manifest = {
        "schema_version": 1,
        "batch_id": batch_id,
        "status": "completed",
        "config": config,
        "trials": [batch.trial_key(discount, variant, s) for s in SEEDS],
        "source": SOURCE,
        "python": "3.13.0",
        "packages": {"numpy": "2.0"},
        "package_commits": {"goright": "c" * 40},
    }
    path = root / variant / batch_id
    path.mkdir(parents=True)
    (path / "manifest.json").write_text(json.dumps(manifest))
    lines = []
    for seed in SEEDS:
        identity = {
            "batch_id": batch_id,
            **batch.trial_key(discount, variant, seed),
            "attempt_id": f"{batch_id}-{seed}",
        }
        lines.append(json.dumps({"record": "attempt_start", **identity, "mlflow_run_id": None}))
        prefix = json.dumps({"record": "episode", **identity})[:-1]
        for e, g, n_left in zip(
            EPISODES, returns(discount, variant, seed), left(discount, variant, seed), strict=True
        ):
            metrics = {
                "train/total_reward": 0.0,
                "train/discounted_return": 0.0,
                "train/steps": 500,
                "train/left_actions": 250,
                "train/avg_td_error": 0.1,
                "train/max_td_error": 0.2,
                "eval/total_reward": 0.0,
                "eval/discounted_return": float(g),
                "eval/steps": 500,
                "eval/left_actions": int(n_left),
            }
            lines.append(
                f'{prefix}, "episode": {e}, "env_step": {500 * e}, {json.dumps(metrics)[1:]}'
            )
        lines.append(json.dumps({"record": "attempt_end", **identity, "status": "completed"}))
    (path / "records.jsonl").write_text("".join(f"{line}\n" for line in lines))
    return path


@pytest.fixture(scope="module")
def matrix_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("logs")
    keys = sorted({(t.discount, t.variant) for t in TRIALS})
    return {key: write_batch(root, *key) for key in keys}


def control(matrix_run):
    return [path for (d, _), path in matrix_run.items() if d == 0.85]


def run_control(paths, out):
    return analysis.main([*map(str, paths), "--discount", "0.85", "--out", str(out)])


def lines_of(path):
    return (path / "records.jsonl").read_text().splitlines()


def edit_copy(tmp_path, path, change):
    """Copy a batch and change the list of its record lines."""
    copy = tmp_path / "copy" / path.parent.name / path.name
    shutil.copytree(path, copy)
    (copy / "records.jsonl").write_text("".join(f"{line}\n" for line in change(lines_of(path))))
    return copy


# Hand-computed statistics


def test_t_quantile_matches_the_protocol_and_tables():
    assert round(t_quantile(49), 3) == 2.010
    assert round(t_quantile(44), 3) == 2.015
    for df, value in ((1, 12.706), (2, 4.303), (3, 3.182), (4, 2.776), (10, 2.228)):
        assert round(t_quantile(df), 3) == value


def test_interval_by_hand():
    result = interval([1, 2, 3, 4])

    sd = math.sqrt(5 / 3)
    assert result["n"] == 4
    assert result["mean"] == 2.5
    assert result["sd"] == pytest.approx(sd)
    assert result["se"] == pytest.approx(sd / 2)
    assert result["lower"] == pytest.approx(2.5 - 3.182446 * sd / 2, abs=1e-6)
    assert result["upper"] == pytest.approx(2.5 + 3.182446 * sd / 2, abs=1e-6)


def test_interval_of_equal_values_is_that_value():
    result = interval([0.1] * 50)

    assert (result["mean"], result["se"], result["lower"], result["upper"]) == (0.1, 0, 0.1, 0.1)
    assert interval([0.3])["se"] is None
    assert interval([])["mean"] is None


def test_trial_measures_by_hand():
    g = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    assert trailing_mean(g, 2).tolist() == [1.5, 2.5, 3.5, 4.5]
    assert trailing_mean(g, 3).tolist() == [2.0, 3.0, 4.0]
    assert final_mean(g, 2) == 4.5
    assert area(g) == 3.0


def test_curve_smooths_each_trial_before_the_mean():
    steps = np.array([500, 1000, 1500])
    a = TrialData("a", np.array([0.0, 2.0, 4.0]), np.zeros(3), steps)
    b = TrialData("b", np.array([2.0, 2.0, 2.0]), np.zeros(3), steps)

    result = curve([a, b], window=2)

    # Trailing means: a [1, 3], b [2, 2].
    assert result["mean"].tolist() == [1.5, 2.5]
    assert result["se"] == pytest.approx([0.5, 0.5])
    assert result["step"].tolist() == [1000, 1500]
    assert result["episode"].tolist() == [2, 3]


def test_alignment_of_the_protocol():
    assert check_alignment(500 * np.arange(100, 601)) == {
        "first_step": 50_000,
        "last_step": 300_000,
        "windows": 501,
    }
    with pytest.raises(AnalysisError):
        check_alignment(500 * np.arange(101, 601))
    with pytest.raises(AnalysisError):
        check_alignment(1000 * np.arange(100, 601))


def test_curves_need_the_same_steps():
    a = TrialData("a", np.zeros(3), np.zeros(3), np.array([500, 1000, 1500]))
    b = TrialData("b", np.zeros(3), np.zeros(3), np.array([500, 1000, 2000]))

    with pytest.raises(AnalysisError):
        curve([a, b], window=2)


# Rules of docs/experiments.md on hand-computed data


def test_claims_on_hand_computed_data():
    summary, curves = analyse(*make_data())

    configurations = {(c["discount"], c["variant"]): c for c in summary["configurations"]}
    q = configurations[(0.9, "q_learning")]
    assert q["final_mean"]["mean"] == pytest.approx(1.56)
    assert q["area"]["mean"] == pytest.approx(1.56 * 220 / 600)
    sd = 0.001 * np.std(np.arange(11, 61), ddof=1)
    assert q["final_mean"]["se"] == pytest.approx(sd / math.sqrt(50))
    assert configurations[(0.9, "perfect")]["area"]["mean"] == pytest.approx(1.75 * 560 / 600)
    assert configurations[(0.9, "bbi")]["area"]["mean"] == pytest.approx(1.3)
    assert summary["alignment"] == {"first_step": 50_000, "last_step": 300_000, "windows": 501}
    assert all(c["n"] == 50 and len(c["step"]) == 501 for c in curves.values())

    claims = summary["claims"]
    assert claims["baseline_check"]["passes"]
    assert claims["claim_1"]["outcome"] == "reproduced"
    assert claims["claim_1"]["failing"] == 4
    assert claims["claim_2"]["outcome"] == "reproduced"
    assert claims["claim_2"]["bbi_minus_q_learning"]["mean"] == pytest.approx(0)
    assert claims["claim_3"]["outcome"] == "reproduced"
    difference = claims["claim_3"]["area_bbi_minus_q_learning"]
    assert difference["mean"] == pytest.approx(1.3 - 1.56 * 220 / 600)
    assert difference["lower"] == pytest.approx(difference["mean"])
    assert claims["claim_4"]["outcome"] == "partially reproduced"
    assert claims["claim_4"]["variants"]["bbi"]["passing"] == 49
    assert claims["claim_4"]["variants"]["q_learning"]["passing"] == 50
    assert (
        claims["claim_4"]["variants"]["q_learning"]["trials_with_right_action_in_any_episode"] == 1
    )

    reported = summary["reported"]
    marked = {entry["variant"] for entry in reported["harness"] if entry["marked"]}
    assert marked == set()
    assert reported["perfect_minus_q_learning"]["final_mean"]["mean"] == pytest.approx(0.19)
    # Q-learning reaches 0.775 with 50 of 100 episodes after 380, BBI with 50 after 100.
    reach = reported["first_reach"]["variants"]
    assert reach["q_learning"] == {"episode": 430, "step": 215_000}
    assert reach["bbi"] == {"episode": 150, "step": 75_000}
    assert reach["perfect"] == {"episode": 100, "step": 50_000}


def test_a_missing_trial_limits_reproduced_to_partial():
    summary, _ = analyse(*make_data(discounts=(0.9,), drop={(0.9, "bbi", 60)}))

    claims = summary["claims"]
    assert claims["claim_3"]["seeds"] == 49
    assert claims["claim_3"]["outcome"] == "partially reproduced"
    assert claims["claim_3"]["limited_by"] == ["trials of bbi are missing"]
    assert claims["claim_1"]["outcome"] == "reproduced"
    bbi = next(c for c in summary["configurations"] if c["variant"] == "bbi")
    assert (bbi["complete"], bbi["expected"], bbi["missing_seeds"]) == (49, 50, [60])
    assert "claim_4" not in claims


def test_fewer_than_45_shared_seeds_give_no_verdict():
    drop = {(0.9, "bbi", s) for s in range(11, 17)}

    claims = analyse(*make_data(discounts=(0.9,), drop=drop))[0]["claims"]

    assert claims["claim_3"]["outcome"] == "no verdict, insufficient data"
    assert claims["claim_2"]["outcome"] == "no verdict, insufficient data"
    assert claims["claim_1"]["outcome"] == "reproduced"


def test_a_failed_baseline_limits_reproduced_to_partial(monkeypatch):
    monkeypatch.setattr(analysis, "BASELINE_FINAL", (1.60, 1.70))

    claims = analyse(*make_data(discounts=(0.9,)))[0]["claims"]

    assert not claims["baseline_check"]["passes"]
    assert claims["claim_3"]["outcome"] == "partially reproduced"
    assert claims["claim_3"]["limited_by"] == ["the baseline check fails"]


@pytest.mark.parametrize(
    ("right", "missing", "outcome"),
    [
        ((), (), "reproduced"),
        ((60,), (), "partially reproduced"),
        (range(11, 17), (), "not reproduced"),
        (range(11, 14), range(57, 61), "no verdict, insufficient data"),
    ],
)
def test_control_outcomes(right, missing, outcome):
    data, expected = make_data(discounts=(0.85,))
    for key, trials in data.items():
        for seed, trial in trials.items():
            counts = np.full(600, 500)
            if key[1] == "bbi" and seed in right:
                counts[-1] = 0  # One right action in the last episode.
            trials[seed] = TrialData(trial.trial_id, trial.returns, counts, trial.steps)
    for seed in missing:
        del data[(0.85, "bbi")][seed]

    claim = analyse(data, expected)[0]["claims"]["claim_4"]

    assert claim["outcome"] == outcome
    bbi = claim["variants"]["bbi"]
    assert bbi["right_action"] == len(right) - len(set(right) & set(missing))
    assert bbi["passing"] + bbi["right_action"] + bbi["missing"] == 50


def test_load_rejects_reports_that_are_not_valid_full_runs():
    report = {
        "report_version": 1,
        "mode": "full",
        "valid": True,
        "selection": {"discounts": [0.9], "variants": list(analysis.VARIANTS)},
        "expected": {"episodes": 600, "steps": 500},
        "trials": [],
    }
    for change in ({"mode": "example"}, {"valid": False}, {"report_version": 2}):
        with pytest.raises(AnalysisError):
            load({**report, **change}, [])
    with pytest.raises(AnalysisError, match="seven variants"):
        load({**report, "selection": {"discounts": [0.9], "variants": ["bbi"]}}, [])
    invalid = {"trial_id": "0.9/bbi/11", "discount": 0.9, "variant": "bbi", "seed": 11}
    with pytest.raises(AnalysisError, match="missing"):
        load({**report, "trials": [{**invalid, "status": "missing", "attempt": None}]}, [])


# Command line on generated batches


def test_full_run_writes_every_output(matrix_run, tmp_path):
    out = tmp_path / "analysis"

    assert analysis.main([*map(str, matrix_run.values()), "--out", str(out)]) == 0

    summary = json.loads((out / "summary.json").read_text())
    assert summary["discounts"] == [0.9, 0.85]
    assert summary["alignment"] == {"first_step": 50_000, "last_step": 300_000, "windows": 501}
    assert {
        name: claim["outcome"] for name, claim in summary["claims"].items() if "outcome" in claim
    } == {
        "claim_1": "reproduced",
        "claim_2": "reproduced",
        "claim_3": "reproduced",
        "claim_4": "partially reproduced",
    }
    assert summary == json.loads(json.dumps(analyse(*make_data())[0]))
    assert json.loads((out / "validation.json").read_text())["valid"]

    with (out / "curves.csv").open() as file:
        curves = list(csv.DictReader(file))
    assert len(curves) == 14 * 501
    first = curves[0]
    assert (first["episode"], first["step"], first["n"]) == ("100", "50000", "50")
    assert curves[500]["step"] == "300000"
    with (out / "metrics.csv").open() as file:
        assert len(list(csv.DictReader(file))) == 28
    with (out / "trials.csv").open() as file:
        assert len(list(csv.DictReader(file))) == 700
    with (out / "right_actions.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert {(r["variant"], int(r["seed"]), int(r["episode"]), r["final_100"]) for r in rows} == {
        ("bbi", 60, 550, "True"),
        ("q_learning", 11, 10, "False"),
    }
    for name in ("figure1_right", "figure2_left"):
        for discount in (0.9, 0.85):
            for suffix in ("png", "pdf"):
                assert (out / f"{name}_gamma{discount}.{suffix}").stat().st_size > 10_000


def test_shuffled_rows_give_the_same_outputs(matrix_run, tmp_path):
    def shuffle(lines):
        random.Random(1).shuffle(lines)
        return lines

    shuffled = [edit_copy(tmp_path, path, shuffle) for path in control(matrix_run)]

    assert run_control(control(matrix_run), tmp_path / "a") == 0
    assert run_control(reversed(shuffled), tmp_path / "b") == 0
    for name in ("summary.json", "metrics.csv", "curves.csv", "trials.csv", "right_actions.csv"):
        assert (tmp_path / "a" / name).read_text() == (tmp_path / "b" / name).read_text()


def set_episode(seed, episode, **changes):
    def change(lines):
        for i, line in enumerate(lines):
            row = json.loads(line)
            if (row["record"], row["seed"], row.get("episode")) == ("episode", seed, episode):
                lines[i] = json.dumps({**row, **changes})
        return lines

    return change


@pytest.mark.parametrize(
    "change",
    [
        set_episode(20, 300, **{"eval/discounted_return": float("nan")}),
        set_episode(20, 300, **{"eval/left_actions": 501}),
        set_episode(20, 300, **{"eval/left_actions": -1}),
        lambda lines: [line for line in lines if '"seed": 20, "attempt_id"' not in line],
        lambda lines: [line for line in lines if '"episode": 300,' not in line],
        lambda lines: lines[:10] + [lines[10][:40]] + lines[10:],
        lambda lines: lines + lines[1:3],
    ],
    ids=[
        "nan",
        "left-above-steps",
        "left-negative",
        "missing-trial",
        "missing-episode",
        "torn",
        "duplicate",
    ],
)
def test_corrupt_or_incomplete_evidence_is_refused(matrix_run, tmp_path, change, capsys):
    paths = control(matrix_run)
    paths[-1] = edit_copy(tmp_path, paths[-1], change)
    out = tmp_path / "out"

    assert run_control(paths, out) == 1

    assert not out.exists()
    assert "Analysis refused, nothing written" in capsys.readouterr().err


def test_an_incomplete_selection_is_refused(matrix_run, tmp_path):
    paths = control(matrix_run)[1:]

    assert run_control(paths, tmp_path / "out") == 1
    assert not (tmp_path / "out").exists()
