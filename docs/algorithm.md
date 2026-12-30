# How bounding-box inference works

A planning agent can learn a bad policy when its model is wrong. Bounding-box inference (BBI) measures how far each planned target can vary, and gives doubtful targets less weight. This page explains the problem, then follows one update by hand.

It describes the current code. [`review.md`](review.md) audits an older revision, and several of its findings are fixed. "§" refers to sections of [the paper](https://arxiv.org/html/2406.16006v1) (Talvitie et al., 2024).

## Go-Right

The agent walks in a hallway with positions 0 to 10 ([§3.1](https://arxiv.org/html/2406.16006v1#S3.SS1), [environment code](https://github.com/cruz-lucas/goright/blob/808e7699f6fba77eb7ff9ca63cb479875af07101/goright/env.py)). Left gives reward 0. Right gives −1, but 3 at position 10 while both prize lights are on.

**Observation.** The agent sees its position, a status indicator (0, 5 or 10) and two prize lights (0 or 1). Each value has a small offset that stays the same until the reset. `_round_obs` in [`agent.py`](../src/bbi/agents/agent.py) removes the offsets and gives the table state: position, status index (0, 1 or 2), light 1, light 2. For example, `(9, 1, 0, 0)` is position 9, status 5 and both lights off.

**Hidden previous status.** The next status depends on the current status and on the one before it. The table state does not contain the one before it.

| Previous status | Next, if current is 0 | Next, if current is 5 | Next, if current is 10 |
|---|---|---|---|
| 0 | 5 | 0 | 5 |
| 5 | 10 | 10 | 10 |
| 10 | 0 | 5 | 0 |

**Prize lights.** They are off outside position 10. If the status becomes 10 in the step that enters position 10, both lights go on and stay on until the agent leaves. By the table above, this happens only when the previous status is 5: one case in three. So a winning entry and a losing one start from the same table state. After a losing entry the lights flash in a pattern, never both on.

**Training and greedy evaluation.** `train_single_seed` in [`train.py`](../src/train.py) alternates two kinds of episode, 500 steps each ([§3.2](https://arxiv.org/html/2406.16006v1#S3.SS2)):

| | Training | Greedy evaluation |
|---|---|---|
| Actions in the environment | Uniformly random (`epsilon` 1) | Best in the Q-table (`epsilon` 0) |
| Q-table | Updated after every step | Does not change |
| Model | Used inside the update only | Not used |

The random actions only collect data. The targets of the update, and the simulated steps, always use greedy actions.

## How a mean prediction misleads planning

The expectation model sees the table state, not the previous status, so it predicts the mean next state ([§3.3.1](https://arxiv.org/html/2406.16006v1#S3.SS3.SSS1)). On entering position 10, the mean of each light is 1/3. No real light has that value, and the table reads anything below 0.5 as off. The model therefore never predicts that an entry wins.

Take $\gamma = 0.9$ and these illustrative Q-values, with 0 everywhere else:

- 30 for right at position 10 with both lights on. This is $3 / (1 - 0.9)$, the value of going right forever.
- 8 for right at `(9, 1, 0, 0)`. This is the mean of the real targets for the three previous statuses: −1, 26 and −1.

The agent moves right from `(8, 1, 0, 0)` to `(9, 1, 0, 0)` with reward −1. The real target is $-1 + 0.9 \cdot 8 = 6.2$. The previous status is now 5, so the next entry would win. But the table state has no place for it, so the Q-value covers all three cases. Now the agent plans one more step, into position 10:

![Diagram in three rows. A real step from position 8 to 9 gives target 6.2. Row 1, reality: the next step gives lights off, on or off for previous status 0, 5 or 10, with targets −1.9, 22.4 and −1.9 and mean 6.2. Row 2, expectation model: lights always off and target −1.9, so equal weights give 2.15, which is too low. Row 3, bounding box: lights from off to on and targets from −1.9 to 22.4, so the uncertainty is 24.3 and the BBI weights give 6.2.](algorithm.svg)

The second target is $-1 - 0.9 + 0.81 v$, where $v$ is 30 with the lights on and 0 with the lights off. The model always gives −1.9. With equal weights, the combined target is $0.5 \cdot 6.2 + 0.5 \cdot (-1.9) = 2.15$.

The combined target is not the new Q-value. The Q-value of right at `(8, 1, 0, 0)` starts at zero, and one update with step size $\alpha = 0.1$ moves it to $0 + 0.1 \cdot (2.15 - 0) = 0.215$. Each such update pulls it toward 2.15 instead of 6.2. In the paper, the agent that plans this way with $h = 5$ never learns to go right.

BBI does not repair the prediction. It sees that the target could be anything from −1.9 to 22.4, and gives it a weight of about $3 \cdot 10^{-11}$.

## The update

`update` in [`agent.py`](../src/bbi/agents/agent.py) combines $H$ targets, where $H$ is `max_horizon` (the paper's $h$). Target 1 comes from the real transition. Each of the others needs one more simulated step, so there are $H - 1$ simulated steps. With $H = 1$ the update is Q-learning.

**1. Targets.** The point rollout starts at the real next state $s_{t+1}$ and follows the model and greedy actions. A hat marks a prediction ([§2.2](https://arxiv.org/html/2406.16006v1#S2.SS2)):

```math
\hat\rho_i = r_{t+1} + \sum_{j=2}^{i} \gamma^{j-1} \hat r_{t+j} + \gamma^i \max_a \hat q(\hat s_{t+i}, a)
```

**2. Box.** A second rollout carries a box $B$, with a lowest and a highest value for each state variable, and a set of actions $A$ ([§3.7](https://arxiv.org/html/2406.16006v1#S3.SS7)). `q_bounding_box` computes the value bounds and the action set of a box:

```math
\underline v(B) = \max_a \min_{s \in B} \hat q(s, a)
```

```math
\overline v(B) = \max_a \max_{s \in B} \hat q(s, a)
```

```math
A(B) = \{ a \mid \max_{s \in B} \hat q(s, a) \ge \underline v(B) \}
```

The box starts as the real next state alone. In each simulated step, `predict` tries every state in $B$ with every action in $A(B)$. It tries each pair with next status 0 and 10, because the previous status is unknown. It returns the next box and the lowest and highest reward.

**3. Uncertainty.** The bounds of a target use the reward bounds and the value bounds. The uncertainty is their distance:

```math
\overline\rho_i = r_{t+1} + \sum_{j=2}^{i} \gamma^{j-1} \overline r_{t+j} + \gamma^i \overline v(B_{t+i})
```

```math
u_1 = 0, \quad u_i = \overline\rho_i - \underline\rho_i
```

The lower bound $\underline\rho_i$ is the same with $\underline r$ and $\underline v$.

**4. Weights and update.** `softmin` turns the uncertainties into weights with sum 1, with temperature $\tau$ ([§2.3](https://arxiv.org/html/2406.16006v1#S2.SS3)). Then the Q-value moves toward the weighted target with step size $\alpha$:

```math
w_i = \frac{e^{-u_i / \tau}}{\sum_{j=1}^{H} e^{-u_j / \tau}}
```

```math
\hat q(s_t, a_t) \leftarrow \hat q(s_t, a_t) + \alpha \left( \sum_{i=1}^{H} w_i \hat\rho_i - \hat q(s_t, a_t) \right)
```

In the code, the loop variable `h` counts simulated steps. Step `h` gives target $i = h + 1$.

## Worked example

This is example F5, which [`tests/test_planning.py`](../tests/test_planning.py) checks. The settings are $H = 2$, $\alpha = 0.1$, $\gamma = 0.9$ and $\tau = 1$. Both actions are worth 1 at position 3 with the lights off, for every status. All other Q-values are 0.

**Real transition.** The agent moves right from `(1, 0, 0, 0)` to `(2, 0, 0, 0)` with reward −1. Target 1 is $-1 + 0.9 \cdot 0 = -1$, with uncertainty 0.

**Ties.** At position 2, left and right are both worth 0:

- The **box** takes every tied greedy action, so its action set is left and right. Nothing is random here.
- The **point rollout** takes one of the tied actions at random.

**Simulated step.** There is one, because $H - 1 = 1$.

| | Position | Status | Reward | Target 2 |
|---|---|---|---|---|
| Point rollout, right | 3 | 5 | −1 | $-1 - 0.9 + 0.81 \cdot 1 = -1.09$ |
| Point rollout, left | 1 | 5 | 0 | $-1 + 0 + 0.81 \cdot 0 = -1$ |
| Box, upper bound | 3 | 10 | 0 | $-1 + 0 + 0.81 \cdot 1 = -0.19$ |
| Box, lower bound | 1 | 0 | −1 | $-1 - 0.9 + 0.81 \cdot 0 = -1.9$ |

The value bounds are 1 and 0. Position 3 is in the box, and each action is worth 0 somewhere in it.

**Uncertainty.** $u_2 = -0.19 - (-1.9) = 1.71$. The upper bound is loose: it joins the reward of left with the value after right. The paper accepts this, because a bound that is too wide only makes the agent use the model less.

**Weights.** $e^0 = 1$ and $e^{-1.71} = 0.1809$. Divided by their sum, they are 0.8468 and 0.1532.

**Q update.** The old Q-value is 0. If the point rollout went right, the weighted target is $0.8468 \cdot (-1) + 0.1532 \cdot (-1.09) = -1.0138$ and the new Q-value is −0.10138. If it went left, both targets are −1 and the new Q-value is −0.1.

### Other horizons

The same transition with $H$ from 1 to 3. The bounds and the weights do not depend on the random choice of the point rollout.

| Target $i$ | Simulated steps | Positions in the box | Lower bound | Upper bound | $u_i$ | Weight, $H = 1$ | Weight, $H = 2$ | Weight, $H = 3$ |
|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 2 | −1 | −1 | 0 | 1 | 0.8468 | 0.7886 |
| 2 | 1 | 1 to 3 | −1.9 | −0.19 | 1.71 | | 0.1532 | 0.1426 |
| 3 | 2 | 0 to 4 | −2.71 | −0.271 | 2.439 | | | 0.0688 |

With $H = 1$ the new Q-value is −0.1, as in Q-learning. With $H = 3$ both actions stay in the set after the first simulated step, because the best value of each (1) reaches the lower bound (0). The box then grows by one position on each side.

These tests check the rules behind the table:

| Rule | Test in [`test_planning.py`](../tests/test_planning.py) |
|---|---|
| $H = 2$: both tied actions enter the box, $u_2 = 1.71$, target 2 is −1 or −1.09 | `test_bbi_starts_with_every_tied_greedy_action` |
| A single greedy action enters the box alone, and $u_2 = 0$ | `test_bbi_starts_with_only_the_unique_greedy_action` |
| $H = 1$ is Q-learning and never calls the model | `test_horizon_one_is_q_learning_without_predictions` |
| $H = 3$, on another example: uncertainties 0, 1.5 and 2.25 | `test_bbi_update_by_hand` |

No test has the row for $i = 3$. It comes from the script [below](#check-the-numbers).

### Temperature

A low $\tau$ trusts only targets with almost no uncertainty, which is close to Q-learning. A high $\tau$ is close to equal weights. For $u_2 = 1.71$:

| $\tau$ | Weight of target 1 | Weight of target 2 |
|---|---|---|
| 0.1 | 1.0000 | 0.00000004 |
| 1 | 0.8468 | 0.1532 |
| 10 | 0.5426 | 0.4574 |

## Variants

The hand-coded models are in [`src/bbi/models/`](../src/bbi/models/), and each variant has a file in [`configs/`](../configs/). The last column is the combined target for the step from position 8 to 9 [above](#how-a-mean-prediction-misleads-planning), with $H = 1$ for Q-learning and $H = 2$ for the others.

| Variant | Config | Simulated steps | Weights | Combined target |
|---|---|---|---|---|
| Q-learning | [`goright_qlearning`](../configs/goright_qlearning.gin) | None | Real target only | 6.2 |
| Perfect | [`goright_perfect`](../configs/goright_perfect.gin) | True next state. Gets the previous status | Equal | 14.3 |
| Expectation | [`goright_expected_h2`](../configs/goright_expected_h2.gin), [`h5`](../configs/goright_expected_h5.gin) | Mean next state | Equal | 2.15 |
| Sampling | [`goright_sampling_h2`](../configs/goright_sampling_h2.gin), [`h5`](../configs/goright_sampling_h5.gin) | Random status. On entry, each light is on with probability 1/3 | Equal | 14.3 if both lights are on (probability 1/9), else 2.15 |
| BBI | [`goright_bbi`](../configs/goright_bbi.gin) | Mean next state, plus the box | Softmin of the uncertainty | 6.2 |

- Equal weights are `uncertainty_type = "unselective"`: every uncertainty is 0.
- The perfect model gives 14.3 because the previous status at position 9 is 5 here, so the next step wins. For 0 or 10 its second target would be −1.9, which is then right.
- The sampling model gives too little chance to the prize: 1/9 instead of 1/3.
- [`goright_bbi_wo_status`](../configs/goright_bbi_wo_status.gin) and [`goright_qlearning_wo_status`](../configs/goright_qlearning_wo_status.gin) remove the status from the observation and the table.
- The sampling model can also return bounds ([tests](../tests/test_sampling_bounds.py)), but no config uses it with BBI. The perfect model does not support BBI.

## Differences from the paper

| Topic | Paper | This code |
|---|---|---|
| First action set, on a tie | §3.7 starts the sequence with one action, but its rule for the set gives every tied action | Every tied action, like the [authors' code](https://github.com/LACE-Lab/bounding-box/blob/6cdce2656bc595c069f67783e48022b7d9de1d5f/src/rl/QLearner.cpp#L555-L556) |
| Tie in the point rollout | Not stated | Random choice between exactly equal values |
| Discount of the last value in a target bound | §3.7 prints $\gamma^{t+i}$ | $\gamma^i$, as in the target of §2.2 |
| Lights that the expectation model predicts on entry | 1/3 | 0. Both are the same table state |
| Step size of Q-learning | 0.5 in Table 1 | 0.05. [F19 in the audit](review.md#f19-q-learning-step-size) gives the reason |
| Trials | 50 (§3.2) | 100 seeds in each config |
| Observation without the status | Not in the paper | Two configs |
| Other uncertainty measures (§3.4 to §3.6), Go-Right-10, learned models, Acrobot | Included | Not implemented |

## Check the numbers

Save this script as `example.py` in the repository root. It runs the update with the debug log of the agent, which prints every target, bound, uncertainty and weight.

```python
import logging

import numpy as np

from bbi.agents.agent import BoundingBoxPlanningAgent
from bbi.models import ExpectationModel, PerfectModel, SamplingModel

logging.basicConfig(format="%(message)s")
logging.getLogger("bbi").setLevel(logging.DEBUG)


def observation(position, status):
    return {
        "position": np.array([position]),
        "status_indicator": np.array([status]),
        "prize_indicators": np.array([0, 0]),
    }


def move_right(
    q_values, start, end, horizon, uncertainty_type="bbi", tau=1.0, seed=0,
    model_class=ExpectationModel, prev_status=None,
):
    print(f"\n{model_class.__name__}, {uncertainty_type}, H = {horizon}, tau = {tau}", flush=True)
    agent = BoundingBoxPlanningAgent(
        state_shape=(11, 3, 2, 2), num_actions=2, step_size=0.1, discount_rate=0.9, epsilon=1.0,
        horizon=horizon, seed=seed, uncertainty_type=uncertainty_type, tau=tau,
    )
    for index, value in q_values:
        agent.Q[index] = value
    model = model_class(seed=seed)
    model.reset()
    agent.update(observation(*start), 1, observation(*end), -1.0, model, prev_status)


# Position 8 to 9. The last index is the action: 0 is left and 1 is right.
prize = [((9, 1, 0, 0, 1), 8.0), ((10, slice(None), 1, 1, 1), 30.0)]
move_right(prize, (8, 5), (9, 5), horizon=2)
unselective = {"horizon": 2, "uncertainty_type": "unselective"}
move_right(prize, (8, 5), (9, 5), **unselective)
move_right(prize, (8, 5), (9, 5), **unselective, model_class=PerfectModel, prev_status=5)
for seed in (0, 14):  # The sampled lights are both on only with seed 14.
    move_right(prize, (8, 5), (9, 5), **unselective, model_class=SamplingModel, seed=seed)

# Worked example. With seed 0 the point rollout goes right, and with seed 2 it goes left.
tie = [((3, slice(None), 0, 0), 1.0)]
for horizon in (1, 2, 3):
    move_right(tie, (1, 0), (2, 0), horizon)
move_right(tie, (1, 0), (2, 0), horizon=2, seed=2)
for tau in (0.1, 10.0):
    move_right(tie, (1, 0), (2, 0), horizon=2, tau=tau)
```

```bash
PYTHONPATH=src uv run --no-sync python example.py
uv run --no-sync pytest tests/test_planning.py
```
