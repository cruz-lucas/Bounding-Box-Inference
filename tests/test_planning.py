"""Predictions of the models, and how the agent uses them."""

from itertools import product

import numpy as np
import pytest
from goright.env import GoRight

from bbi.agents import agent as agent_module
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


class Box(ModelBase):
    """Moves right for -1. The box also covers staying in place for 0."""

    def predict(self, obs, action, state_bb, **kwargs):
        low, up = state_bb or (obs, obs)
        return Prediction(
            obs=(obs[0] + 1, *obs[1:]),
            reward=-1.0,
            lower_obs=low,
            upper_obs=(up[0] + 1, *up[1:]),
            lower_reward=-1.0,
            upper_reward=0.0,
        )


@pytest.fixture
def combined(monkeypatch):
    """The weights and the targets that each update combines."""
    calls = []
    dot = np.dot

    def record(weights, targets):
        calls.append((weights, targets))
        return dot(weights, targets)

    monkeypatch.setattr(agent_module.np, "dot", record)
    return calls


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

    agent = BoundingBoxPlanningAgent(SHAPE, 2, 1.0, 0.5, 1.0, horizon=3, seed=0)
    agent.Q[4, 0, 0, 0] = 8.0

    agent.update(observation((1, 0, 0, 0)), 1, observation((2, 0, 0, 0)), -1.0, Right())

    # Targets: -1, -1 - 0.5 and -1 - 0.5 - 0.25 + 0.125 * 8.
    assert agent.Q[1, 0, 0, 0, 1] == pytest.approx((-1 - 1.5 - 0.75) / 3)


def test_q_learning_uses_only_the_real_target():
    agent = BoundingBoxPlanningAgent(
        SHAPE, 2, 0.5, 0.9, 1.0, horizon=5, seed=0, uncertainty_type="none"
    )
    agent.Q[2, 0, 0, 0] = 10.0

    # ModelBase.predict raises an error.
    agent.update(observation((1, 0, 0, 0)), 1, observation((2, 0, 0, 0)), -1.0, ModelBase())

    assert agent.Q[1, 0, 0, 0, 1] == pytest.approx(0.5 * (-1 + 0.9 * 10))


@pytest.mark.parametrize("uncertainty_type", ["none", "unselective", "bbi"])
def test_horizon_one_is_q_learning_without_predictions(uncertainty_type):
    agent = BoundingBoxPlanningAgent(
        SHAPE, 2, 0.5, 0.9, 1.0, horizon=1, seed=0, uncertainty_type=uncertainty_type
    )
    agent.Q[2, 0, 0, 0] = 10.0

    # ModelBase.predict raises an error.
    agent.update(observation((1, 0, 0, 0)), 1, observation((2, 0, 0, 0)), -1.0, ModelBase())

    assert agent.Q[1, 0, 0, 0, 1] == pytest.approx(0.5 * (-1 + 0.9 * 10))


# Example F1 of docs/review.md. The values for BBI are also those of the authors' code.
@pytest.mark.parametrize("uncertainty_type", ["unselective", "bbi"])
@pytest.mark.parametrize("horizon, value", [(1, -0.1), (2, -0.145), (5, -0.262882)])
def test_horizon_counts_the_real_transition(uncertainty_type, horizon, value, combined):
    agent = BoundingBoxPlanningAgent(
        SHAPE, 2, 0.1, 0.9, 1.0, horizon=horizon, seed=0, uncertainty_type=uncertainty_type
    )
    agent.Q[..., 0] = -1.0  # Right is greedy everywhere and worth 0.
    model = ExpectationModel(seed=0)
    model.reset()
    predict = model.predict
    predictions = []

    def count(**kwargs):
        predictions.append(predict(**kwargs))
        return predictions[-1]

    model.predict = count
    agent.update(observation((1, 0, 0, 0)), 1, observation((2, 0, 0, 0)), -1.0, model)

    [(_, targets)] = combined
    assert len(predictions) == horizon - 1
    np.testing.assert_allclose(targets, [-1, -1.9, -2.71, -3.439, -4.0951][:horizon])
    assert agent.Q[1, 0, 0, 0, 1] == pytest.approx(value)


# The discount is 0.5 and the best values at positions 2, 3 and 4 are 4, 8 and 16.
#   h  target                             lower target           upper target          uncertainty
#   1  -1 + 4/2 = 1                                                                    0
#   2  -1 - 1/2 + 8/4 = 0.5               -1.5 + 4/4 = -0.5      -1 + 8/4 = 1          1.5
#   3  -1 - 1/2 - 1/4 + 16/8 = 0.25       -1.75 + 4/8 = -1.25    -1 + 16/8 = 1         2.25
# The weights are 1, exp(-1.5) = 0.223130 and exp(-2.25) = 0.105399, divided by their sum.
@pytest.mark.parametrize(
    "horizon, weights, final_target",
    [
        (1, [1.0], 1.0),
        (2, [0.817574, 0.182426], 0.908787),
        (3, [0.752712, 0.167953, 0.079335], 0.856522),
    ],
)
def test_bbi_update_by_hand(horizon, weights, final_target, combined):
    agent = BoundingBoxPlanningAgent(
        SHAPE, 2, 0.5, 0.5, 1.0, horizon=horizon, seed=0, uncertainty_type="bbi"
    )
    agent.Q[..., 0] = -1.0  # Right is greedy everywhere.
    agent.Q[1:5, 0, 0, 0, 1] = [2.0, 4.0, 8.0, 16.0]

    agent.update(observation((1, 0, 0, 0)), 1, observation((2, 0, 0, 0)), -1.0, Box())

    [(used_weights, used_targets)] = combined
    np.testing.assert_allclose(used_targets, [1.0, 0.5, 0.25][:horizon])
    np.testing.assert_allclose(used_weights, weights, atol=1e-6)
    assert agent.Q[1, 0, 0, 0, 1] == pytest.approx(2 + 0.5 * (final_target - 2), abs=1e-6)


# Example F2 of docs/review.md, with uncertainties 0 and 0.81.
# exp(-0.81) = 0.444858 and exp(-0.081) = 0.922194.
@pytest.mark.parametrize("tau, weights", [(1.0, [0.6921, 0.3079]), (10.0, [0.5202, 0.4798])])
def test_temperature_changes_the_bbi_weights(tau, weights, combined):
    agent = BoundingBoxPlanningAgent(
        SHAPE, 2, 0.1, 0.9, 1.0, horizon=2, seed=0, uncertainty_type="bbi", tau=tau
    )
    agent.Q[2, 0, 0, 0, 0] = 0.5  # Left is greedy at position 2.
    agent.Q[1, 0, 0, 0] = 1.0  # Only one status has value at position 1, so the box has a spread.
    model = ExpectationModel(seed=0)
    model.reset()

    agent.update(observation((3, 0, 0, 0)), 0, observation((2, 0, 0, 0)), 0.0, model)

    [(used_weights, _)] = combined
    np.testing.assert_allclose(used_weights, weights, atol=5e-5)


@pytest.mark.parametrize("tau", [0.1, 1.0, 10.0])
def test_unselective_planning_has_uniform_weights(tau, combined):
    agent = BoundingBoxPlanningAgent(SHAPE, 2, 0.5, 0.5, 1.0, horizon=3, seed=0, tau=tau)
    agent.Q[1:5, 0, 0, 0, 1] = [2.0, 4.0, 8.0, 16.0]

    agent.update(observation((1, 0, 0, 0)), 1, observation((2, 0, 0, 0)), -1.0, Box())

    [(used_weights, _)] = combined
    np.testing.assert_allclose(used_weights, [1 / 3] * 3)


@pytest.mark.parametrize("uncertainty_type", ["bbi", "unselective", "none"])
@pytest.mark.parametrize("tau", [0.0, -1.0, float("nan")])
def test_temperature_must_be_positive(uncertainty_type, tau):
    with pytest.raises(ValueError, match=f"^tau must be positive. Got: {tau}.$"):
        BoundingBoxPlanningAgent(
            SHAPE, 2, 0.1, 0.9, 1.0, horizon=2, uncertainty_type=uncertainty_type, tau=tau
        )


@pytest.mark.parametrize("horizon", [1, 5])
@pytest.mark.parametrize("uncertainty_type", ["b bi", ""])
def test_unknown_uncertainty_type_is_rejected(uncertainty_type, horizon):
    message = f"^uncertainty_type must be one of: none, unselective, bbi. Got: {uncertainty_type!r}.$"
    with pytest.raises(ValueError, match=message):
        BoundingBoxPlanningAgent(
            SHAPE, 2, 0.1, 0.9, 1.0, horizon=horizon, uncertainty_type=uncertainty_type
        )


# Examples F3 and F4 of docs/review.md, then equality at the lower value.
@pytest.mark.parametrize(
    "rows, low, high, actions",
    [
        ([[0, 2], [2, 0]], 0, 2, [0, 1]),  # The min over states of the max over actions is 2.
        ([[0, 1], [2, 1.5], [1, 3]], 1, 3, [0, 1]),  # Left is greedy only in the middle state.
        ([[0, 1], [1, 2]], 1, 2, [0, 1]),  # The upper value of left equals the lower value.
        ([[0, 1], [0.99, 2]], 1, 2, [1]),  # The upper value of left is below it.
    ],
)
def test_value_bounds_and_greedy_actions_of_a_box(rows, low, high, actions):
    agent = BoundingBoxPlanningAgent(SHAPE, 2, 0.1, 0.9, 1.0, horizon=2, seed=0)
    agent.Q[...] = 100.0  # The states outside the box must not count.
    last = 2 + len(rows)
    agent.Q[3 : last + 1, 0, 0, 0] = rows

    q_low, q_up, action_bb = agent.q_bounding_box((3, 0, 0, 0), (last, 0, 0, 0))

    assert (q_low, q_up) == (low, high)
    assert sorted(action_bb) == actions


def update_from_position_2(agent):
    """Run the real update of example F5 of docs/review.md and return the action sets the model received."""
    agent.Q[3, :, 0, 0] = 1.0  # Only position 3 has value.
    model = ExpectationModel(seed=0)
    model.reset()
    predict = model.predict
    action_sets = []

    def record(**kwargs):
        action_sets.append(kwargs["action_bb"])
        return predict(**kwargs)

    model.predict = record
    agent.update(observation((1, 0, 0, 0)), 1, observation((2, 0, 0, 0)), -1.0, model)
    return action_sets


# Example F5 of docs/review.md, with the authors' uncertainties. The box after the first planning step has
# positions 1 to 3 and rewards -1 to 0: (-1 + 0.81) - (-1 - 0.9) = 1.71.
def test_bbi_starts_with_every_tied_greedy_action(combined):
    for seed in range(8):
        agent = BoundingBoxPlanningAgent(
            SHAPE, 2, 0.1, 0.9, 1.0, horizon=2, seed=seed, uncertainty_type="bbi"
        )
        assert update_from_position_2(agent) == [[0, 1]]

        weights, _ = combined[-1]
        np.testing.assert_allclose(np.log(weights[0] / weights), [0, 1.71])

    # The point rollout still takes one of the tied actions: left or right.
    assert {round(targets[1], 6) for _, targets in combined} == {-1.0, -1.09}


@pytest.mark.parametrize("greedy", [0, 1])
def test_bbi_starts_with_only_the_unique_greedy_action(greedy, combined):
    agent = BoundingBoxPlanningAgent(
        SHAPE, 2, 0.1, 0.9, 1.0, horizon=2, seed=0, uncertainty_type="bbi"
    )
    agent.Q[2, 0, 0, 0, greedy] = 0.5

    assert update_from_position_2(agent) == [[greedy]]

    [(weights, _)] = combined
    np.testing.assert_allclose(weights, [0.5, 0.5])  # No uncertainty.
