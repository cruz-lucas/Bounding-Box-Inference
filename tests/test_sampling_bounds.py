"""Bounds of the sampling model against every outcome that it can sample."""

from itertools import count, product

import numpy as np
import pytest

from bbi.models import SamplingModel

LEFT, RIGHT = 0, 1
LIGHTS = [(0, 0), (1, 0), (0, 1), (1, 1)]
NEXT_LIGHTS = {(0, 0): (1, 0), (1, 0): (0, 1), (0, 1): (0, 0), (1, 1): (1, 1)}
ENTRY = (9, 1, 0, 0)


def make(seed=0):
    """Seeded model, ready to predict."""
    model = SamplingModel(seed=seed)
    model.reset()
    return model


def outcomes(state, action):
    """Every next state and reward, written from the rules and without the model."""
    position, _, *lights = state
    next_position = min(position + 1, 10) if action == RIGHT else max(position - 1, 0)
    if (position, action) == (9, RIGHT):
        next_lights = LIGHTS
    elif (position, action) == (10, RIGHT):
        next_lights = [NEXT_LIGHTS[tuple(lights)]]
    else:
        next_lights = [(0, 0)]
    if next_position == 10 and lights == [1, 1]:
        reward = 3
    else:
        reward = 0 if action == LEFT else -1
    return {((next_position, status, *x), reward) for status in range(3) for x in next_lights}


def bounds(prediction):
    """Bounds of a prediction: lower state, upper state, lower reward and upper reward."""
    p = prediction
    return p.lower_obs, p.upper_obs, p.lower_reward, p.upper_reward


def test_entry_bounds_contain_every_light_for_every_seed():
    # Regression test: the bounds used lights sampled during the call.
    for seed in range(50):
        model = make(seed)
        for call in range(20):
            p = model.predict(ENTRY, RIGHT, state_bb=(ENTRY, ENTRY), action_bb=[RIGHT])
            assert bounds(p) == ((10, 0, 0, 0), (10, 2, 1, 1), -1, -1), f"seed {seed}, call {call}"


@pytest.mark.parametrize(
    "low, high, actions",
    [
        pytest.param(ENTRY, ENTRY, [RIGHT], id="enter"),
        *(
            pytest.param((10, 1, *x), (10, 1, *x), [RIGHT], id=f"stay-{x[0]}{x[1]}")
            for x in LIGHTS
        ),
        *(
            pytest.param((10, 1, *x), (10, 1, *x), [LEFT], id=f"leave-{x[0]}{x[1]}")
            for x in LIGHTS
        ),
        pytest.param((9, 0, 0, 0), (10, 2, 0, 0), [LEFT, RIGHT], id="9-to-10-lights-off"),
        pytest.param((9, 0, 0, 0), (10, 2, 1, 1), [LEFT, RIGHT], id="9-to-10-any-lights"),
    ],
)
def test_bounds_are_the_extrema_of_the_outcomes(low, high, actions):
    box = product(*(range(a, b + 1) for a, b in zip(low, high, strict=True)))
    possible = set().union(*(outcomes(s, a) for s, a in product(box, actions)))
    states, rewards = zip(*possible, strict=True)
    expected = (
        tuple(np.min(states, axis=0)),
        tuple(np.max(states, axis=0)),
        min(rewards),
        max(rewards),
    )
    for seed in range(10):
        model = make(seed)
        for _ in range(10):
            p = model.predict(low, actions[0], state_bb=(low, high), action_bb=actions)
            assert bounds(p) == expected


@pytest.mark.parametrize("state, action", [(ENTRY, RIGHT), ((10, 1, 1, 1), RIGHT), ((10, 1, 1, 1), LEFT)])
def test_model_samples_exactly_the_enumerated_outcomes(state, action):
    # The rarest outcome has probability 1/27, so 1000 draws miss one with probability below 1e-14.
    model = make()
    predictions = [model.predict(state, action) for _ in range(1000)]
    assert {(p.obs, p.reward) for p in predictions} == outcomes(state, action)


def test_bounds_do_not_change_the_sampled_predictions():
    plain, bounded = make(), make()
    for _ in range(200):
        expected = plain.predict(ENTRY, RIGHT)
        p = bounded.predict(ENTRY, RIGHT, state_bb=(ENTRY, ENTRY), action_bb=[RIGHT])
        assert (p.obs, p.reward) == (expected.obs, expected.reward)


def abort_bounded_call(step, actions, error):
    """Model after a bounded call that raised the error, and a control that used the same draws.

    An aborted step raises KeyboardInterrupt. Step 1 is the point prediction, 2 is the first
    lower bound and 3 is the first upper bound. Without a step, the actions raise the error.
    """
    model, control = make(), make()
    compute_reward, steps = model._compute_reward, count(1)

    def interrupted(**kwargs):
        if next(steps) == step:
            raise KeyboardInterrupt
        return compute_reward(**kwargs)

    model._compute_reward = interrupted
    with pytest.raises(error):
        model.predict(ENTRY, RIGHT, state_bb=(ENTRY, ENTRY), action_bb=actions)
    # Only the point prediction of the aborted call uses random draws.
    control.predict(ENTRY, RIGHT)
    return model, control


ABORTS = pytest.mark.parametrize(
    "step, actions, error",
    [
        pytest.param(2, [RIGHT], KeyboardInterrupt, id="ctrl-c-lower"),
        pytest.param(3, [RIGHT], KeyboardInterrupt, id="ctrl-c-upper"),
        pytest.param(None, [RIGHT, np.array([0, 1])], ValueError, id="malformed-action"),
    ],
)


@pytest.mark.parametrize("reseed", [None, 1], ids=["direct", "after-reset"])
@ABORTS
def test_aborted_bounds_do_not_change_later_predictions(step, actions, error, reseed):
    # Regression test: the fixed lights of the bounds survived the error, also across a reset.
    model, control = abort_bounded_call(step, actions, error)
    if reseed is not None:
        model.reset(seed=reseed)
        control.reset(seed=reseed)
    for _ in range(50):
        assert model.predict(ENTRY, RIGHT) == control.predict(ENTRY, RIGHT)


@ABORTS
def test_aborted_bounds_do_not_fix_the_next_status(step, actions, error):
    # Regression test: predict sets the status rule again, but reset used the fixed status.
    model, control = abort_bounded_call(step, actions, error)
    for seed in range(20):
        model.reset(seed=seed)
        control.reset(seed=seed)
        status, expected = (m.state.current_status_indicator for m in (model, control))
        assert status == expected
