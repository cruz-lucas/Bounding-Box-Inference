"""Predictions of the models, and how the agent uses them."""

from itertools import product

import numpy as np
import pytest
from goright.env import GoRight

from bbi.agents.agent import BoundingBoxPlanningAgent
from bbi.models import ExpectationModel, ModelBase, PerfectModel, SamplingModel
from bbi.utils import Prediction

SHAPE = (11, 3, 2, 2)  # position, status index, light 1, light 2
STATUS = [0, 5, 10]


def observation(state):
    """Turn a table state into an observation."""
    return {
        "position": np.array([state[0]]),
        "status_indicator": np.array([STATUS[state[1]]]),
        "prize_indicators": np.array(state[2:]),
    }


def test_perfect_model_matches_the_environment():
    env = GoRight(has_state_offset=False)
    env.reset(seed=0)
    model = PerfectModel(seed=0)
    model.reset()

    for state in product(*map(range, SHAPE)):
        for prev_status, action in product(STATUS, (0, 1)):
            env.state.set_state(state[0], STATUS[state[1]], np.array(state[2:]), prev_status)
            obs, reward, *_ = env.step(action)

            prediction = model.predict(obs=state, action=action, prev_status=prev_status)

            status = STATUS.index(obs["status_indicator"].item())
            assert prediction.obs == (obs["position"], status, *obs["prize_indicators"])
            assert prediction.reward == reward
            assert prediction.prev_status == STATUS[state[1]]


@pytest.mark.parametrize("model_class", [ExpectationModel, SamplingModel])
def test_model_predicts_a_table_state(model_class):
    model = model_class(seed=0)
    model.reset()
    for state in product(*map(range, SHAPE)):
        for action in (0, 1):
            prediction = model.predict(obs=state, action=action)
            assert all(0 <= value < size for value, size in zip(prediction.obs, SHAPE, strict=True))


def test_sampling_model_turns_on_each_light_with_probability_one_third():
    model = SamplingModel(seed=0)
    model.reset()
    lights = np.array([model.predict(obs=(9, 2, 0, 0), action=1).obs[2:] for _ in range(20000)])
    np.testing.assert_allclose(lights.mean(axis=0), 1 / 3, atol=0.015)
    assert lights.all(axis=1).mean() == pytest.approx(1 / 9, abs=0.01)


def test_unselective_planning_continues_from_the_predicted_observation():
    class Right(ModelBase):
        def predict(self, obs, action, **kwargs):
            return Prediction(obs=(obs[0] + 1, *obs[1:]), reward=-1.0)

    agent = BoundingBoxPlanningAgent(SHAPE, 2, 1.0, 0.5, 1.0, horizon=2, seed=0)
    agent.Q[4, 0, 0, 0] = 8.0

    agent.update(observation((1, 0, 0, 0)), 1, observation((2, 0, 0, 0)), -1.0, Right())

    # Targets: -1, -1 - 0.5 and -1 - 0.5 - 0.25 + 0.125 * 8.
    assert agent.Q[1, 0, 0, 0, 1] == pytest.approx((-1 - 1.5 - 0.75) / 3)


def test_q_learning_uses_only_the_real_target():
    agent = BoundingBoxPlanningAgent(
        SHAPE, 2, 0.5, 0.9, 1.0, horizon=1, seed=0, uncertainty_type="none"
    )
    agent.Q[2, 0, 0, 0] = 10.0

    # ModelBase.predict raises an error.
    agent.update(observation((1, 0, 0, 0)), 1, observation((2, 0, 0, 0)), -1.0, ModelBase())

    assert agent.Q[1, 0, 0, 0, 1] == pytest.approx(0.5 * (-1 + 0.9 * 10))
