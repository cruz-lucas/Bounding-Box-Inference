"""Short training runs of every configuration, and of the command."""

import json
import math
import subprocess
import sys
from pathlib import Path

import gin
import gymnasium as gym
import numpy as np
import pygame
import pytest

import train
from bbi.agents import agent as agent_module
from bbi.agents.agent import BoundingBoxPlanningAgent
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


def read_log(path):
    """Rows of a log file."""
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize("name", CONFIGS)
def test_configuration_trains(name):
    gin.parse_config_file(str(ROOT / "configs" / f"{name}.gin"))
    config = TrainingConfig(seed=0)
    config.n_episodes, config.n_steps = 2, 50

    train.train_single_seed(config)

    rows = read_log(Path("logs", f"{config.run_group}.jsonl"))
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
    train.train_single_seed(config)

    assert any(uncertainties.max() > 0 for uncertainties, _ in updates)
    for uncertainties, weights in updates:
        expected = np.exp(-uncertainties / 10)
        np.testing.assert_allclose(weights, expected / expected.sum())


def run_command(directory, name, bindings, max_workers=1):
    """Run the command in directory, with bindings added to a copy of a configuration."""
    text = (ROOT / "configs" / f"{name}.gin").read_text()
    (directory / "configs").mkdir()
    (directory / "configs" / f"{name}.gin").write_text(text + bindings)

    command = [sys.executable, str(ROOT / "src" / "main.py")]
    command += ["--config_file", name, "--max_workers", str(max_workers)]
    return subprocess.run(command, cwd=directory, capture_output=True, text=True)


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
    rows = read_log(tmp_path / "logs" / f"{name}.jsonl")
    assert [(row["seed"], row["episode"]) for row in rows] == [(0, 1), (0, 2)]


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
    assert read_log(tmp_path / "logs" / f"{name}.jsonl") == []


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
