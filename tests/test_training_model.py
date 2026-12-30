"""The model that training builds from a configuration, against the environment."""

from itertools import product
from pathlib import Path

import gin
import gymnasium as gym
import numpy as np
import pytest

import train
from bbi.logging.batch import start_batch
from bbi.utils import TrainingConfig

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
RIGHT = 1
STATUS = [0, 5, 10]


@pytest.fixture(
    params=[("goright_bbi", (11, 3, 2, 2)), ("goright_bbi_wo_status", (11, 2, 2))],
    ids=lambda param: param[0],
)
def config(request):
    """Gin configuration for each observation shape."""
    name, shape = request.param
    gin.clear_config()
    gin.parse_config_file(str(CONFIGS / f"{name}.gin"))
    config = TrainingConfig(seed=0, n_episodes=0)
    assert config.obs_shape == shape
    yield config
    gin.clear_config()


@pytest.fixture
def model(config, monkeypatch, tmp_path):
    """The model of train_single_seed. A default light count here would hide a wrong one there."""
    models = []
    load_model = train.load_model

    def record(*args, **kwargs):
        models.append(load_model(*args, **kwargs))
        return models[-1]

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "load_model", record)
    monkeypatch.setattr(train, "setup_mlflow", lambda config, identity: None)
    train.train_single_seed(config, start_batch(config, [config.seed]))
    (model,) = models
    return model


@pytest.fixture
def env(config):
    """The environment of the configuration, without offsets."""
    env = gym.make(
        config.environment_id,
        has_state_offset=False,
        show_status_ind=config.show_status_ind,
        show_prev_status_ind=config.show_prev_status_ind,
    ).unwrapped
    env.reset(seed=0)
    return env


def table_state(config, position, status, lights):
    """Table state in the observation shape of the configuration."""
    return (position, *([STATUS.index(status)] if config.show_status_ind else []), *lights)


def test_training_gives_the_model_two_lights(model):
    assert model.num_prize_indicators == 2


def test_model_follows_the_lights_of_the_environment(config, model, env):
    env.state.set_state(10, 0, np.array([0, 0]))
    state = table_state(config, 10, 0, (0, 0))
    env_lights, model_lights = [], []
    for _ in range(4):
        obs, *_ = env.step(RIGHT)
        env_lights.append(tuple(map(int, obs["prize_indicators"])))
        # The model continues from its own predictions.
        state = model.predict(obs=state, action=RIGHT).obs
        model_lights.append(state[-2:])

    assert env_lights == [(1, 0), (0, 1), (0, 0), (1, 0)]
    assert model_lights == env_lights


def test_box_contains_the_second_light_and_the_reward(config, model, env):
    for prev_status, status in product(STATUS, repeat=2):
        env.state.set_state(10, status, np.array([1, 0]), prev_status)
        obs, reward, *_ = env.step(RIGHT)
        assert (int(obs["position"].item()), *map(int, obs["prize_indicators"])) == (10, 0, 1)
        next_state = table_state(config, 10, env.state.current_status_indicator, (0, 1))

        state = table_state(config, 10, status, (1, 0))
        box = model.predict(obs=state, action=RIGHT, state_bb=(state, state), action_bb=[RIGHT])

        bounds = zip(box.lower_obs, next_state, box.upper_obs, strict=True)
        assert all(low <= value <= high for low, value, high in bounds), (
            f"box {box.lower_obs} to {box.upper_obs} misses {next_state}"
        )
        assert box.lower_reward <= reward <= box.upper_reward
