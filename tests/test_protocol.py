"""The experiment matrix, against the protocol in docs/experiments.md."""

import json
from dataclasses import fields
from itertools import product
from pathlib import Path

import gin
import pytest
from goright.env import GoRight

import train
from bbi.agents.agent import BoundingBoxPlanningAgent
from bbi.logging.batch import start_batch
from bbi.protocol import MATRIX_PATH, load_trials
from bbi.utils import TrainingConfig

DOCUMENT = Path(__file__).resolve().parents[1] / "docs" / "experiments.md"
TRIALS = load_trials()
FIRST_SEED = [trial for trial in TRIALS if trial.seed == 11]

# discount, variant: model, uncertainty, horizon, step size, temperature
CONFIGURATIONS = {
    (0.9, "q_learning"): ("none", "none", 1, 0.05, 1.0),
    (0.9, "perfect"): ("perfect", "unselective", 5, 0.1, 1.0),
    (0.9, "expectation_h2"): ("expectation", "unselective", 2, 0.1, 1.0),
    (0.9, "expectation_h5"): ("expectation", "unselective", 5, 0.2, 1.0),
    (0.9, "sampling_h2"): ("sampling", "unselective", 2, 0.2, 1.0),
    (0.9, "sampling_h5"): ("sampling", "unselective", 5, 0.2, 1.0),
    (0.9, "bbi"): ("expectation", "bbi", 5, 0.1, 1.0),
    (0.85, "q_learning"): ("none", "none", 1, 0.2, 1.0),
    (0.85, "perfect"): ("perfect", "unselective", 5, 0.2, 1.0),
    (0.85, "expectation_h2"): ("expectation", "unselective", 2, 0.2, 1.0),
    (0.85, "expectation_h5"): ("expectation", "unselective", 5, 0.2, 1.0),
    (0.85, "sampling_h2"): ("sampling", "unselective", 2, 0.2, 1.0),
    (0.85, "sampling_h5"): ("sampling", "unselective", 5, 0.2, 1.0),
    (0.85, "bbi"): ("expectation", "bbi", 5, 0.2, 10.0),
}


@pytest.fixture(autouse=True)
def no_gin_bindings():
    """Run without bindings from another test."""
    gin.clear_config()


@pytest.fixture
def no_mlflow(monkeypatch, tmp_path):
    """Train in an empty folder and without MLflow."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "setup_mlflow", lambda config, identity: None)
    monkeypatch.setattr(train.mlflow, "log_metrics", lambda *args, **kwargs: None)


def train_in_new_batch(trial, **changes):
    """Train a trial with some settings changed, and return the directory of its batch."""
    config = TrainingConfig(**{**trial.parameters, **changes})
    batch_dir = start_batch(config, [config.seed])
    train.train_single_seed(config, batch_dir)
    return batch_dir


def test_there_are_700_unique_trials():
    keys = [(trial.discount, trial.variant, trial.seed) for trial in TRIALS]

    assert len(keys) == 700
    assert set(keys) == {(*key, seed) for key, seed in product(CONFIGURATIONS, range(11, 61))}


def test_resolved_parameters():
    for trial in TRIALS:
        model, uncertainty, horizon, step_size, tau = CONFIGURATIONS[trial.discount, trial.variant]
        assert trial.parameters == {
            "seed": trial.seed,
            "n_episodes": 600,
            "n_steps": 500,
            "step_size": step_size,
            "initial_value": 0.0,
            "discount": trial.discount,
            "variant": trial.variant,
            "max_horizon": horizon,
            "tau": tau,
            "environment_id": "GoRight-v0",
            "obs_shape": (11, 3, 2, 2),
            "status_intensities": [0, 5, 10],
            "show_status_ind": True,
            "show_prev_status_ind": False,
            "model_type": model,
            "uncertainty_type": uncertainty,
        }


def test_no_setting_depends_on_a_default():
    # A new field of TrainingConfig must enter the matrix, or this list if it cannot change a result.
    labels = {"experiment_name", "run_group", "notes", "debug"}
    assert {field.name for field in fields(TrainingConfig)} - labels == set(TRIALS[0].parameters)


def test_document_and_matrix_have_the_same_version():
    version = json.loads(MATRIX_PATH.read_text())["protocol_version"]
    assert f"Protocol version: **{version}**" in DOCUMENT.read_text(encoding="utf-8")


# One trial of each configuration, each with another seed.
@pytest.mark.parametrize("trial", TRIALS[::51], ids=lambda trial: f"{trial.variant}-{trial.discount}")
def test_records_have_the_identity_of_the_trial(trial, no_mlflow):
    discount, variant, seed, _ = trial
    identity = {
        "trial_id": f"{discount}/{variant}/{seed}",
        "discount": discount,
        "variant": variant,
        "seed": seed,
    }

    batch_dir = train_in_new_batch(trial, n_episodes=1, n_steps=1)

    manifest = json.loads((batch_dir / "manifest.json").read_text())
    records = [json.loads(line) for line in (batch_dir / "records.jsonl").read_text().splitlines()]
    assert manifest["trials"] == [identity]
    assert [row["record"] for row in records] == ["attempt_start", "episode", "attempt_end"]
    for row in records:
        assert {key: row[key] for key in identity} == identity


@pytest.mark.parametrize("trial", FIRST_SEED, ids=lambda trial: f"{trial.variant}-{trial.discount}")
def test_steps_of_an_episode(trial, no_mlflow, monkeypatch):
    """500 random training steps, 500 greedy steps without updates, and no update across a reset."""
    reset, step = GoRight.reset, GoRight.step
    act, update = BoundingBoxPlanningAgent.act, BoundingBoxPlanningAgent.update
    episodes = []
    last_epsilon = []

    def record_reset(self, **kwargs):
        obs, info = reset(self, **kwargs)
        if type(self) is GoRight:  # The models are subclasses, with their own resets and steps.
            episodes.append({"observations": [obs], "epsilons": [], "updates": []})
        return obs, info

    def record_step(self, action):
        result = step(self, action)
        if type(self) is GoRight:
            episodes[-1]["observations"].append(result[0])
            episodes[-1]["epsilons"].append(last_epsilon[-1])
        return result

    def record_act(self, obs, eps=None):
        last_epsilon.append(eps)
        return act(self, obs, eps)

    def record_update(self, **kwargs):
        episodes[-1]["updates"].append((kwargs["obs"], kwargs["next_obs"]))
        return update(self, **kwargs)

    monkeypatch.setattr(GoRight, "reset", record_reset)
    monkeypatch.setattr(GoRight, "step", record_step)
    monkeypatch.setattr(BoundingBoxPlanningAgent, "act", record_act)
    monkeypatch.setattr(BoundingBoxPlanningAgent, "update", record_update)

    train_in_new_batch(trial, n_episodes=2)

    assert len(episodes) == 4
    for training, evaluation in (episodes[:2], episodes[2:]):
        assert training["epsilons"] == [1.0] * 500
        assert evaluation["epsilons"] == [0.0] * 500
        assert evaluation["updates"] == []
        # Each update uses two successive observations of the same episode.
        observations = training["observations"]
        assert len(training["updates"]) == 500
        for i, (obs, next_obs) in enumerate(training["updates"]):
            assert obs is observations[i]
            assert next_obs is observations[i + 1]
