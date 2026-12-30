"""Short training runs of every configuration, and of the command."""

import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import gin
import gymnasium as gym
import numpy as np
import pygame
import pytest

import train
from bbi.agents import agent as agent_module
from bbi.agents.agent import BoundingBoxPlanningAgent
from bbi.logging.batch import start_batch
from bbi.models import PerfectModel
from bbi.utils import TrainingConfig

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted(path.stem for path in (ROOT / "configs").glob("*.gin"))


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    """One directory for all runs in this process, because MLflow keeps its first ./mlruns."""
    return tmp_path_factory.mktemp("runs")


@pytest.fixture(autouse=True)
def clean_run(run_dir, monkeypatch):
    """Run without bindings from another test and without a window."""

    def no_window(*args, **kwargs):
        raise AssertionError("training opened a window")

    monkeypatch.chdir(run_dir)
    monkeypatch.setattr(pygame.display, "set_mode", no_window)
    gin.clear_config()


def read_batch(batch_dir):
    """Manifest and records of a batch."""
    manifest = json.loads((batch_dir / "manifest.json").read_text())
    lines = (batch_dir / "records.jsonl").read_text().splitlines()
    return manifest, [json.loads(line) for line in lines]


def of_type(records, record):
    """Records of one type."""
    return [row for row in records if row["record"] == record]


def train_in_new_batch(config):
    """Train the seed of a configuration in this process, and return its records."""
    batch_dir = start_batch(config, [config.seed])
    train.train_single_seed(config, batch_dir)
    return read_batch(batch_dir)[1]


@pytest.mark.parametrize("name", CONFIGS)
def test_configuration_trains(name):
    gin.parse_config_file(str(ROOT / "configs" / f"{name}.gin"))
    config = TrainingConfig(seed=0)
    config.n_episodes, config.n_steps = 2, 50

    rows = of_type(train_in_new_batch(config), "episode")
    assert [row["episode"] for row in rows] == [1, 2]
    for row in rows:
        assert math.isfinite(row["eval/total_reward"])
        assert math.isfinite(row["eval/discounted_return"])


def test_configured_temperature_reaches_the_weights(monkeypatch):
    gin.parse_config_file(str(ROOT / "configs" / "goright_bbi.gin"))
    gin.parse_config("TrainingConfig.tau = 10.0")
    config = TrainingConfig(seed=0, n_episodes=1, n_steps=50, run_group="temperature")
    softmin = agent_module.softmin
    updates = []

    def record(uncertainties, *args, **kwargs):
        updates.append((uncertainties, softmin(uncertainties, *args, **kwargs)))
        return updates[-1][1]

    monkeypatch.setattr(agent_module, "softmin", record)
    train_in_new_batch(config)

    assert any(uncertainties.max() > 0 for uncertainties, _ in updates)
    for uncertainties, weights in updates:
        expected = np.exp(-uncertainties / 10)
        np.testing.assert_allclose(weights, expected / expected.sum())


# Metrics of the first 3 episodes of 50 steps with seed 11, from the code before batches (fb28d31).
UNCHANGED = {
    "goright_bbi": {
        "train/total_reward": [-28.0, -25.0, -24.0],
        "train/discounted_return": [-6.4410187037584965, -5.03958746738566, -3.171920376691485],
        "train/avg_td_error": [-0.7635673295151642, -0.4210502096597263, -0.49374129384873916],
        "train/max_td_error": [0.037673018962912155, 0.037577740553392205, 0.028067882625620096],
        "eval/total_reward": [-12.0, 0.0, 0.0],
        "eval/discounted_return": [-1.3817505670085897, 0.0, 0.0],
        "episode": [1, 2, 3],
        "env_step": [50, 100, 150],
        "seed": [11, 11, 11],
    },
    "goright_sampling_h5": {
        "train/total_reward": [-23.0, -22.0, -22.0],
        "train/discounted_return": [-4.962504312119765, -3.4002707220217907, -3.8147063807209953],
        "train/avg_td_error": [-1.026694561651248, -0.8478321438926533, -0.4880288944294812],
        "train/max_td_error": [0.0914189850396604, 0.1373517707603386, 0.5047159999635964],
        "eval/total_reward": [-17.0, -17.0, 0.0],
        "eval/discounted_return": [-3.77664380389259, -3.7375622323426945, 0.0],
        "episode": [1, 2, 3],
        "env_step": [50, 100, 150],
        "seed": [11, 11, 11],
    },
}


@pytest.mark.parametrize("name", UNCHANGED)
def test_records_do_not_change_the_metrics(name):
    gin.parse_config_file(str(ROOT / "configs" / f"{name}.gin"))
    config = TrainingConfig(seed=11)
    config.n_episodes, config.n_steps = 3, 50

    rows = of_type(train_in_new_batch(config), "episode")

    for metric, expected in UNCHANGED[name].items():
        assert [row[metric] for row in rows] == pytest.approx(expected), metric


@pytest.mark.parametrize("training", [True, False])
def test_episode_counts_its_steps_and_left_actions(training, monkeypatch):
    env = gym.make("GoRight-v0", max_episode_steps=7)  # Fewer steps than the configuration.
    agent = BoundingBoxPlanningAgent((11, 3, 2, 2), 2, 0.1, 0.9, 1.0, horizon=1, seed=0)
    actions = []
    step = env.step

    def record(action):
        actions.append(action)
        return step(action)

    monkeypatch.setattr(env, "step", record)
    config = TrainingConfig(seed=0, n_steps=50)
    metrics, _ = train.run_episode(env, agent, None, config, episode_seed=0, training=training)

    assert set(actions) == {0, 1}
    assert metrics.to_dict()["steps"] == len(actions) == 7
    assert metrics.to_dict()["left_actions"] == actions.count(0)


@pytest.mark.parametrize("error", [FileNotFoundError, KeyboardInterrupt])
def test_stopped_attempt_is_failed_without_a_local_path(error, monkeypatch):
    config = TrainingConfig(seed=0, n_episodes=2, n_steps=5)
    batch_dir = start_batch(config, [0])
    ended = []
    end_run = train.mlflow.end_run
    log_metrics = train.mlflow.log_metrics

    def stop_in_second_episode(metrics, step):
        log_metrics(metrics, step=step)
        if metrics["episode"] == 2:
            raise error(str(Path.home() / "private"))

    def record_end(status="FINISHED"):
        ended.append(status)
        end_run(status)

    monkeypatch.setattr(train.mlflow, "log_metrics", stop_in_second_episode)
    monkeypatch.setattr(train.mlflow, "end_run", record_end)
    with pytest.raises(error):
        train.train_single_seed(config, batch_dir)

    _, records = read_batch(batch_dir)
    assert [row["record"] for row in records] == ["attempt_start", "episode", "attempt_end"]
    assert (records[-1]["status"], records[-1]["error"]) == ("failed", error.__name__)
    assert ended == ["FAILED"]
    for path in batch_dir.iterdir():
        assert str(Path.home()) not in path.read_text()


def start_command(directory, name, bindings, max_workers=1):
    """Start the command in directory, with bindings added to a copy of a configuration."""
    text = (ROOT / "configs" / f"{name}.gin").read_text()
    (directory / "configs").mkdir(exist_ok=True)
    (directory / "configs" / f"{name}.gin").write_text(text + bindings)

    command = [sys.executable, str(ROOT / "src" / "main.py")]
    command += ["--config_file", name, "--max_workers", str(max_workers)]
    return subprocess.Popen(
        command,
        cwd=directory,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )


def run_command(*args, **kwargs):
    """Run the command to its end."""
    process = start_command(*args, **kwargs)
    stdout, stderr = process.communicate()
    return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)


# With one worker, the successful seed runs in the process where the other one failed.
@pytest.mark.parametrize("max_workers", [1, 2])
def test_command_fails_when_one_seed_fails(max_workers, tmp_path):
    name = "goright_qlearning"
    # NumPy rejects the seed -1. The seed 0 is valid.
    bindings = """
TrainingConfig.n_episodes = 2
TrainingConfig.n_steps = 50
run_training.n_seeds = 2
run_training.start_seed = -1
"""
    done = run_command(tmp_path, name, bindings, max_workers)

    assert done.returncode != 0
    assert "Training failed for seeds [-1]" in done.stderr
    (batch_dir,) = (tmp_path / "logs" / name).iterdir()
    manifest, records = read_batch(batch_dir)
    rows = of_type(records, "episode")
    assert [(row["seed"], row["episode"]) for row in rows] == [(0, 1), (0, 2)]
    ends = {row["seed"]: row["status"] for row in of_type(records, "attempt_end")}
    assert ends == {-1: "failed", 0: "completed"}
    assert manifest["status"] == "failed"


def test_command_rejects_a_zero_temperature(tmp_path):
    name = "goright_qlearning"
    bindings = """
TrainingConfig.n_episodes = 2
TrainingConfig.n_steps = 50
TrainingConfig.tau = 0.0
run_training.n_seeds = 1
run_training.start_seed = 0
"""
    done = run_command(tmp_path, name, bindings)

    assert done.returncode != 0
    assert "tau must be positive. Got: 0.0." in done.stdout + done.stderr
    assert "Training failed for seeds [0]" in done.stderr
    (batch_dir,) = (tmp_path / "logs" / name).iterdir()
    _, records = read_batch(batch_dir)
    assert of_type(records, "episode") == []
    assert [row["status"] for row in of_type(records, "attempt_end")] == ["failed"]


def test_repeated_launches_with_concurrent_seeds_stay_separate(tmp_path):
    name = "goright_qlearning"
    bindings = """
TrainingConfig.n_episodes = 20
TrainingConfig.n_steps = 20
run_training.n_seeds = 3
run_training.start_seed = 11
"""
    for _ in range(2):
        done = run_command(tmp_path, name, bindings, max_workers=3)
        assert done.returncode == 0, done.stderr

    batch_dirs = list((tmp_path / "logs" / name).iterdir())
    assert len(batch_dirs) == 2
    trial_ids = [f"0.9/q_learning/{seed}" for seed in (11, 12, 13)]
    attempts, episodes, returns = set(), set(), []
    for batch_dir in batch_dirs:
        assert {path.name for path in batch_dir.iterdir()} == {"manifest.json", "records.jsonl"}
        manifest, records = read_batch(batch_dir)
        assert (manifest["batch_id"], manifest["status"]) == (batch_dir.name, "completed")
        assert [trial["trial_id"] for trial in manifest["trials"]] == trial_ids
        assert {row["batch_id"] for row in records} == {batch_dir.name}
        ends = of_type(records, "attempt_end")
        assert sorted(row["trial_id"] for row in ends) == trial_ids
        assert {row["status"] for row in ends} == {"completed"}
        for start in of_type(records, "attempt_start"):
            attempts.add(start["attempt_id"])
            (run,) = (tmp_path / "mlruns").glob(f"*/{start['mlflow_run_id']}")
            for tag in ("batch_id", "trial_id", "attempt_id"):
                assert (run / "tags" / tag).read_text() == start[tag]
        rows = of_type(records, "episode")
        episodes.update((row["attempt_id"], row["episode"]) for row in rows)
        returns.append(
            {(row["trial_id"], row["episode"]): row["eval/discounted_return"] for row in rows}
        )

    assert len(attempts) == 2 * 3
    assert len(episodes) == 2 * 3 * 20
    assert {attempt for attempt, _ in episodes} == attempts
    assert returns[0] == returns[1]


@pytest.mark.parametrize(("killed", "status"), [("workers", "failed"), ("launch", "started")])
def test_killed_attempt_does_not_appear_complete(killed, status, tmp_path):
    name = "goright_qlearning"
    bindings = """
TrainingConfig.n_episodes = 1000000
TrainingConfig.n_steps = 5
run_training.n_seeds = 1
"""
    with start_command(tmp_path, name, bindings) as process:
        try:
            deadline = time.monotonic() + 60
            logs = tmp_path / "logs"
            while not any('"episode"' in path.read_text() for path in logs.glob("*/*/*.jsonl")):
                assert process.poll() is None and time.monotonic() < deadline
                time.sleep(0.05)
            if killed == "workers":
                subprocess.run(["pkill", "-KILL", "-P", str(process.pid)], check=True)
                process.communicate(timeout=30)
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):  # Nothing is left of the launch.
                pass

    assert process.returncode != 0
    (batch_dir,) = (tmp_path / "logs" / name).iterdir()
    manifest, records = read_batch(batch_dir)
    assert manifest["status"] == status
    assert len(of_type(records, "attempt_start")) == 1
    assert of_type(records, "episode")
    assert of_type(records, "attempt_end") == []


def test_perfect_model_receives_the_previous_status():
    env = gym.make("GoRight-v0")
    model = PerfectModel(seed=0)
    model.reset()
    agent = BoundingBoxPlanningAgent((11, 3, 2, 2), 2, 0.1, 0.9, 1.0, horizon=5, seed=0)
    predict = model.predict
    received = []
    states = []

    def check(obs, prev_status, **kwargs):
        if len(received) % 4 == 0:
            # The agent plans from the state that the environment is in.
            assert prev_status == env.unwrapped.state.previous_status_indicator
        else:
            # The preceding simulated step started in states[-1].
            assert prev_status == [0, 5, 10][states[-1][1]]
        received.append(prev_status)
        states.append(obs)
        return predict(obs=obs, prev_status=prev_status, **kwargs)

    model.predict = check
    train.run_episode(env, agent, model, TrainingConfig(seed=0, n_steps=50), episode_seed=0)

    assert len(received) == 50 * 4
    assert set(received) == {0, 5, 10}
