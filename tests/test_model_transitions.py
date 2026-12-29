"""Hand-coded models (section 3.3 of the paper) and their bounding box (3.7) against the environment."""

from functools import lru_cache
from itertools import combinations_with_replacement, product

import numpy as np
import pytest
from goright.env import GoRight

from bbi.agents.agent import BoundingBoxPlanningAgent
from bbi.models import ExpectationModel, PerfectModel, SamplingModel

LEFT, RIGHT = 0, 1
STATUS = [0, 5, 10]
LIGHTS = [(0, 0), (1, 0), (0, 1), (1, 1)]
# Every table state that the environment can show: (position, status index, light 1, light 2).
# The lights are off outside the prize location, which is position 10.
STATES = [(p, s, *x) for p in range(11) for s in range(3) for x in (LIGHTS if p == 10 else LIGHTS[:1])]

ENV = GoRight(has_state_offset=False)
ENV.reset(seed=0)


def make(model_class):
    """Seeded model, ready to predict."""
    model = model_class(seed=0)
    model.reset()
    return model


def set_env(state, prev_status):
    """Put the environment in a table state."""
    ENV.state.set_state(state[0], STATUS[state[1]], np.array(state[2:]), prev_status)


def step_env(action):
    """Step the environment and return the next table state and the reward."""
    obs, reward, *_ = ENV.step(action)
    status = STATUS.index(obs["status_indicator"].item())
    return (int(obs["position"].item()), status, *map(int, obs["prize_indicators"])), reward


@lru_cache(maxsize=None)
def outcomes(state, action):
    """Next states and rewards of the environment, one for each previous status."""
    results = []
    for prev_status in STATUS:
        set_env(state, prev_status)
        results.append(step_env(action))
    return results


@pytest.mark.parametrize("status", range(3))
@pytest.mark.parametrize(
    "position, lights, action, next_position, next_lights, reward",
    [
        pytest.param(9, (0, 0), RIGHT, 10, (1 / 3, 1 / 3), -1, id="enter"),
        pytest.param(10, (1, 1), RIGHT, 10, (1, 1), 3, id="stay-prize"),
        pytest.param(10, (0, 0), RIGHT, 10, (1, 0), -1, id="stay-off"),
        pytest.param(10, (1, 0), RIGHT, 10, (0, 1), -1, id="stay-first"),
        pytest.param(10, (0, 1), RIGHT, 10, (0, 0), -1, id="stay-second"),
        *(pytest.param(10, x, LEFT, 9, (0, 0), 0, id=f"leave-{x[0]}{x[1]}") for x in LIGHTS),
    ],
)
def test_expectation_model_predicts_the_table_entry_of_the_mean(
    position, lights, action, next_position, next_lights, reward, status
):
    state = (position, status, *lights)
    # The three previous statuses lead to the three next statuses, so the mean status is 5.
    next_states, rewards = zip(*outcomes(state, action), strict=True)
    assert np.mean(next_states, axis=0) == pytest.approx([next_position, 1, *next_lights])
    assert set(rewards) == {reward}

    model = make(ExpectationModel)
    model.state.set_state(position, STATUS[status], np.array(lights))
    rule = model._compute_expected_next_prize_indicators(next_position)
    assert rule == pytest.approx(next_lights)

    # On entry the rule gives 1/3 and the prediction gives 0. The agent reads both as off.
    prediction = model.predict(obs=state, action=action)
    agent = BoundingBoxPlanningAgent((11, 3, 2, 2), 2, 0.1, 0.9, 1.0, horizon=1, seed=0)
    mean = {
        "position": np.array([next_position]),
        "status_indicator": np.array([5]),
        "prize_indicators": rule,
    }
    assert prediction.obs == agent._round_obs(mean)
    assert prediction.reward == reward


@pytest.mark.parametrize("status", range(3))
def test_sampling_model_samples_each_variable_on_entry(status):
    model = make(SamplingModel)
    predictions = [model.predict(obs=(9, status, 0, 0), action=RIGHT) for _ in range(20000)]
    assert {(p.obs[0], p.reward) for p in predictions} == {(10, -1)}

    # The tolerances are 4.5 standard errors.
    lights = np.array([p.obs[2:] for p in predictions])
    np.testing.assert_allclose(lights.mean(axis=0), 1 / 3, atol=0.015)
    assert lights.all(axis=1).mean() == pytest.approx(1 / 9, abs=0.01)
    statuses = np.bincount([p.obs[1] for p in predictions], minlength=3)
    np.testing.assert_allclose(statuses / len(predictions), 1 / 3, atol=0.015)


def check_stays(model, start):
    """Stay for two cycles of the lights. The model continues from its own predictions."""
    set_env(start, prev_status=0)
    state = start
    for step in range(6):
        (_, _, *lights), reward = step_env(RIGHT)
        prediction = model.predict(obs=state, action=RIGHT)
        state = prediction.obs
        assert state[0] == 10
        assert list(state[2:]) == lights, f"wrong lights at step {step}"
        assert prediction.reward == reward, f"wrong reward at step {step}"


PRIZE_LOCATION = [state for state in STATES if state[0] == 10]


@pytest.mark.parametrize("start", PRIZE_LOCATION)
def test_sampling_model_follows_the_environment_while_staying(start):
    check_stays(make(SamplingModel), start)


@pytest.mark.parametrize("start", PRIZE_LOCATION)
def test_stay_check_rejects_lights_sampled_on_every_stay(start):
    class Resampling(SamplingModel):
        def _compute_next_prize_indicators(self, **kwargs):
            return self._np_random.choice([0, 1], size=2, p=[2 / 3, 1 / 3])

    with pytest.raises(AssertionError, match="wrong lights"):
        check_stays(make(Resampling), start)


@pytest.mark.parametrize("start", PRIZE_LOCATION)
def test_sampling_model_turns_the_lights_off_on_leaving(start):
    model = make(SamplingModel)
    expected = {(position, *lights, reward) for (position, _, *lights), reward in outcomes(start, LEFT)}
    assert expected == {(9, 0, 0, 0)}
    for _ in range(100):
        prediction = model.predict(obs=start, action=LEFT)
        assert (prediction.obs[0], *prediction.obs[2:], prediction.reward) in expected


def test_perfect_model_follows_the_environment_from_its_own_predictions():
    model = make(PerfectModel)
    # Five steps from position 8 are enough to enter, stay, leave and enter again.
    starts = [state for state in STATES if state[0] >= 8]
    rollouts = product(starts, STATUS, product((LEFT, RIGHT), repeat=5))
    for start, start_prev_status, actions in rollouts:
        set_env(start, start_prev_status)
        state, prev_status = start, start_prev_status
        for action in actions:
            prediction = model.predict(obs=state, action=action, prev_status=prev_status)
            assert (prediction.obs, prediction.reward) == step_env(action), (
                f"start {start}, previous status {start_prev_status}, actions {actions}"
            )
            state, prev_status = prediction.obs, prediction.prev_status


def check_box(model, box, actions):
    """Check the box of the next states and the reward bounds. Return the box."""
    p = model.predict(box[0], actions[0], state_bb=box, action_bb=actions)
    states = product(*(range(low, high + 1) for low, high in zip(*box, strict=True)))
    for state, action in product(states, actions):
        if state not in STATES:
            continue
        for next_state, reward in outcomes(state, action):
            message = f"box {box}, actions {actions}: {state} -> {next_state}, reward {reward}"
            bounds = zip(p.lower_obs, next_state, p.upper_obs, strict=True)
            assert all(low <= value <= high for low, value, high in bounds), message
            assert p.lower_reward <= reward <= p.upper_reward, message
    return tuple(map(int, p.lower_obs)), tuple(map(int, p.upper_obs))


def test_box_contains_every_next_state():
    # Follow every action set from every real state until no new box appears.
    model = make(ExpectationModel)
    action_sets = ((LEFT,), (RIGHT,), (LEFT, RIGHT))
    seen, frontier, checked = set(), [(state, state) for state in STATES], set()
    while frontier:
        next_boxes = set()
        for box, actions in product(frontier, action_sets):
            next_boxes.add(check_box(model, box, actions))
            checked.add((box, actions))
        frontier = sorted(next_boxes - seen)
        seen |= next_boxes

    # Expected: the 42 real states, and 73 predicted boxes that each have every status.
    # The predicted boxes cover all 66 position ranges: both actions together widen a range by one
    # on each side, and the walls clamp it. The lights are off before position 10, and off to on
    # after an entry. From a real state at 10, RIGHT gives each of the 4 lights states, and both
    # actions give off to each of them. So 9-10 has 4 boxes, 10-10 has 5, and the others have 1.
    # Finding F15 in docs/review.md checked only the first four of the six steps, 279 pairs.
    off, on = (0, 0), (1, 1)
    lights = {
        (9, 10): [(off, x) for x in LIGHTS],
        (10, 10): [(off, on), *((x, x) for x in LIGHTS)],
    }
    expected = {(state, state) for state in STATES}
    for low, high in combinations_with_replacement(range(11), 2):
        for lower, upper in lights.get((low, high), [(off, on if high == 10 else off)]):
            expected.add(((low, 0, *lower), (high, 2, *upper)))
    assert len(checked) == 3 * (42 + 64 + 4 + 5) == 345
    assert checked == set(product(expected, action_sets))


def test_box_over_the_entry_keeps_the_lights_off_in_its_lower_bound():
    # From position 9 the lights can stay off. From position 10 the first light turns on.
    box = check_box(make(ExpectationModel), ((9, 0, 0, 0), (10, 2, 0, 0)), [RIGHT])
    assert box == ((10, 0, 0, 0), (10, 2, 1, 1))
