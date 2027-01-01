# Review against the paper

Compared: this repository at `a77f669`, the paper (Talvitie et al., 2024, arXiv v1 HTML and PDF, and the RLJ PDF), the authors' code at `6cdce26` and the environment `goright` at `808e769` (the commit in `uv.lock`). Paths under "Authors" are in [LACE-Lab/bounding-box](https://github.com/LACE-Lab/bounding-box). Paths that start with `goright/` are in [cruz-lucas/goright](https://github.com/cruz-lucas/goright).

## Result

- **Only the two BBI configurations run.** The other 7 of 9 stop with an error: `goright_perfect` when the model is created, the other six in the first update (F10).
- **The BBI update differs from the paper in four places**: number of targets (F1), temperature (F2), lower value (F3) and action set (F4). With F1, F3 and F4 corrected, it gives the same numbers as the authors' code in 400 of 400 random updates without ties (F18).
- **To match the authors with ties, F5 is also needed**, so correcting the horizon, the temperature and the bounds is not enough. When the actions of the real next state tie, the uncertainties match in 0 of 142 updates without F5 and in 142 of 142 with it (F18). Every state ties at the start of training.
- **The BBI agent still learns Go-Right.** On 3 seeds and 250 episodes it is no slower than with the authors' rules (F20). The differences matter for fidelity, and the temperature matters for the other problems.
- **What matches**: the environment (F17), the expectation model as the table sees it (F6) and the box model (F15).
- **Keep the Q-learning step size of 0.05.** The 0.5 in Table 1 looks like an error in the paper (F19).

## Components

"Differs" compares the code with the paper. Each has an example below.

| ID | Component | Paper | This repository | Authors | Verdict | Addressed by |
|---|---|---|---|---|---|---|
| | **Update rule and weights** | | | | | |
| F1 | Number of targets | 2.2: targets 1 to h, and target 1 is the real transition. h = 1 is Q-learning | `agent.py:155` and `agent.py:182`: the real target plus `max_horizon` simulated ones, so 5 means 6 targets and 1 is not Q-learning | `src/rl/QLearner.cpp:161`: h - 1 simulated steps. `src/planning.cpp:658-661`: h = 1 is Q-learning | differs | Horizon and temperature |
| | Target of one horizon | 2.2: discounted rewards plus γ^h max q | `agent.py:223-228` | `src/rl/QLearner.cpp:206-208` | matches | |
| | Table update | 2.2: step α toward the weighted average | `agent.py:283-287` | `src/rl/QLearner.cpp:236-256` | matches | |
| F2 | Weights | 2.3: softmin of the uncertainty with temperature τ, u₁ = 0 | `agent.py:282`: softmin without τ, so always 1. `train.py:137-147` does not pass `tau` | `src/rl/QLearner.cpp:322-332`: uses τ | differs | Horizon and temperature |
| F9 | Equal weights (unselective) | 2.2, 3.3: plain average | `agent.py:265`: equal weights, but `agent.py:256` uses the reward as the next state | `src/rl/QLearner.cpp:88-130` | differs | Runnable agents |
| | **Hand-coded models** | | | | | |
| F6 | Expectation model | 3.3.1: each light is 1/3 on entering, which the table reads as off | `expectation.py:140`: the environment's rule with status 5, so 0. The method with 1/3 (`expectation.py:78-95`) is never called | `src/rl/environments/GoRight.cpp:166-170`: 1/3 | differs, no effect | Hand-coded models |
| F7 | Sampling model | 3.3.2: each light is on with probability 1/3, independently | `sampling.py:89-116`: right distribution, but an old signature, so it fails | `src/rl/environments/GoRight.cpp:197-245` | differs | Runnable agents, hand-coded models |
| F8 | Perfect model | 3.3: knows the previous status | `perfect.py:36-45` fails in the constructor. Then `perfect.py:82` replaces the `prev_status` argument with `None` | `src/planning.cpp:655-656`: the environment itself, with the previous status in the state | differs | Runnable agents |
| F13 | Models without the status indicator | Not in the paper | `train.py:151` counts 1 light for the shape `(11,2,2)`, so the predicted light pattern is wrong | No such agent | differs | Light count |
| | **Bounding-box inference** | | | | | |
| F15 | Box model | 3.7: exact bounds of each variable and the reward | `expectation.py:143-180`: tries every state and action of the box | `src/rl/environments/GoRight.cpp:247-381`: misses a real state in one box | matches | |
| F16 | Status in the box | Not discussed | `expectation.py:151` passes the index (0, 1, 2) as an intensity. No prediction changes | `src/rl/environments/GoRight.cpp:275-278`: always the full range | matches | Bounds |
| F3 | Lower value | 3.7: max over actions of the min over states | `agent.py:321-326`: min over states of the max over actions | `src/rl/QLearner.cpp:629-679`: as the paper | differs | Bounds |
| | Upper value | 3.7: max over actions and states | `agent.py:329` | `src/rl/QLearner.cpp:652` | matches | |
| F4 | Greedy action set | 3.7: every action whose upper value reaches the lower value | `agent.py:327-332`: best actions of the lowest and the highest state only | `src/rl/QLearner.cpp:648-674`: as the paper | differs | Bounds |
| F5 | First action set, on a tie | 3.7: one a(t+1) in the sequence, but the rule for the set gives every tied action | `agent.py:165-168`: one random tied action | `src/rl/QLearner.cpp:555-556`: every tied action | unclear, differs from the authors | Initial ties |
| | Point rollout for the targets | 3.7: expectation model | `agent.py:196-228` | `src/rl/QLearner.cpp:496` | matches | |
| F26 | Second `q_bounding_box` | 3.7, as F3 and F4 | `bbi/utils/q_utils.py:9-38`: never imported. Same bounds as the agent, but its set has the best actions of every state (`q_utils` line in F3 and F4) | One version | differs | Bounds |
| | **Environment (Appendix A)** | | | | | |
| F17 | Position, status table, lights, rewards | A | `goright/env.py:24-34`, `295-396` | `src/rl/environments/GoRight.cpp:16-101` | matches | |
| | Offsets | A: position ±0.25, status ±1.25, each light ±0.25, fixed until the reset | `goright/env.py:201-218` | `src/planning.cpp:587-601`: no offset on the lights | matches | |
| | Start state | Position 0. The first statuses are not given | `goright/env.py:222-230`: both statuses uniform | `src/planning.cpp:597-598`: same | matches | |
| F14 | Go-Right-10 | 3.5.1, A: 10 lights | `expectation.py:132`, `perfect.py:90`, `sampling.py:165`: the models keep two lights. The environment has it (`goright/__init__.py`) | `gor_num_ind` option | missing | Scope |
| | **Setup (3.2, Appendix B)** | | | | | |
| | Interaction | 3.2: 500 steps, uniform-random behavior, then 500 greedy steps, reset not seen as a transition | `train.py:51-57`, `train.py:160-176` | `src/planning.cpp:573-626` | matches | |
| | Training length | Figures 1 and 2: 3·10⁵ steps | 600 episodes of 500 steps | `bin/generate_gor_cfgs.py:51`: 300,000 | matches | |
| | Table over discrete states | 3.2, 3.3.1: below 0.5 is off | `agent.py:335-374` | `src/planning.cpp:435-454` | matches | |
| | Ties between greedy actions | Not given | `agent.py:103`: random, exact equality | `src/rl/QLearner.cpp:76`: random, within 10⁻⁶ | unclear | |
| F10 | All agents of Figure 1 | 3.3 | 7 of 9 configurations stop with an error | | differs | Runnable agents |
| F11 | Training speed | Not discussed | `train.py:134` opens a window, which also limits it to 4 steps per second | | differs | Runnable agents |
| F12 | Failed seeds | Not discussed | `train.py:109-113` logs the error and ends normally | | differs | Runnable agents |
| F21 | Trials | 3.2: 50 | `n_seeds = 100` in all 9 files | `README.md`: 50, seeds 11 to 60 | differs | Results report |
| F22 | Parameter sweep | B: grid over α and τ, 10 trials, selection rule | None | `bin/generate_gor_cfgs.py`, `bin/best_gor_params.py` | missing | Deferred ([ADR 1](adr/0001-v1-scope.md)) |
| F24 | Smoothed curves with standard error | Figures 1 and 2 | None | `bin/gor_plots.py` | missing | Results report |
| | **Selected parameters (Appendix H, Table 1)** | | | | | |
| | Perfect, Expect, Sample, BBI | α 0.1; 0.1 and 0.2; 0.2 and 0.2; 0.1 with τ 1 | Same values in `configs/`. `max_horizon` means one target more (F1) | `bin/gor.params:60-64`, `69`: same | matches | Horizon and temperature |
| F19 | Q-learning step size | Table 1: 0.5 | `goright_qlearning.gin:3`: 0.05 | `bin/gor.params:59`: 0.05 | differs, the code is right | Results report |
| | Discount 0.85 | C, Table 7: α 0.2 for all, τ 10 for BBI | No configuration | `bin/gor.params:1-11`: same as the paper | missing | Results report |
| | **Scope** | | | | | |
| F23 | 1SPV, 1SPR, MCTV, MCTR, learned models, Acrobot | 3.4 to 3.6, 4, 5 | None | `src/rl/QLearner.cpp`, `src/rl/models/`, `src/rl/environments/Acrobot.cpp` | missing | Scope |
| F25 | README | | Names learned models, `requirements.txt`, `bbi/config/` and Docker. None of them exists | | differs | Scope |

`agent.py`, `expectation.py`, `perfect.py`, `sampling.py` and `train.py` are under `src/`.

## Where the paper and the authors' code disagree

1. **Q-learning step size, Go-Right, γ = 0.9.** Table 1 says 0.5, `bin/gor.params:59` says 0.05. 0.5 is not in the grid of Appendix B for this problem. In the authors' code 0.05 ends at 1.55, as in Figure 1, and 0.5 ends at 0.52 (F19). Follow the authors' code.
2. **Eleven other entries of Tables 1 to 16 differ from the authors' files**: seven from `bin/gor.params` (Tables 1 to 12) and four from `bin/acro.params` (Tables 13 to 16). Every entry of the 16 tables was compared. None of the eleven is used here today. The RLJ PDF has the same values as arXiv v1.

   | Table | Agent | Paper | Authors | File |
   |---|---|---|---|---|
   | 1 | MCTR (k = 10) | τ 0.01 | τ 0.1 | `bin/gor.params:65` |
   | 1 | MCTR (k = 40) | τ 0.1 | τ 1 | `bin/gor.params:67` |
   | 4 | MCTV (k = 40) | α 0.5 | α 0.05 | `bin/gor.params:97` |
   | 4 | MCTR (k = 40) | α 0.5 | α 0.05 | `bin/gor.params:96` |
   | 5 | Sufficient | α 0.5 | α 0.05 | `bin/gor.params:101` |
   | 9 | Sufficient | α 0.1 | α 0.01 | `bin/gor.params:22` |
   | 12 | BBI | α 0.05 | α 0.2 | `bin/gor.params:58` |
   | 13 | MCTR (k = 40) | α 0.1 | α 0.2 | `bin/acro.params:5` |
   | 16 | 1SPV | τ 0.01 | τ 0.1 | `bin/acro.params:31` |
   | 16 | MCTR (k = 40) | α 0.05 | α 0.5 | `bin/acro.params:28` |
   | 16 | BBI | α 0.2 | α 0.5 | `bin/acro.params:30` |

3. **Offsets of the lights.** Appendix A gives each light an offset. `src/planning.cpp:591-593` starts them at 0 without one. A lookup table sees no difference.
4. **Bounds of the box model.** Section 3.7 says they are exact. When the box has positions 9 and 10, the authors raise the upper light on arrival but not the lower one (`src/rl/environments/GoRight.cpp:322-326`), so one reachable box misses a real state (F15). This repository is exact there.
5. **Bound of the target.** The formula in 3.7 discounts the last value by γ^(t+i). The authors (`src/rl/QLearner.cpp:615-617`) and this repository (`agent.py:226-232`) use γ^i, which agrees with 2.2. The paper's exponent looks like a typing error.

<a id="claims-in-the-cards"></a>

## Claims checked

The task descriptions made these claims before the review. They are grouped by topic.

| Topic | Claim | Result |
|---|---|---|
| Runnable agents | 7 of 9 configurations fail, with the errors listed | Confirmed, all 7 (F10) |
| Runnable agents | The unselective branch uses the reward as the state | Confirmed (F9) |
| Runnable agents | `train.py` never passes a previous status, and the perfect model needs one | Confirmed (`train.py:54`, `agent.py:241-243`). Also, the model drops the argument (F8). The value is known: the status in `obs` is the previous status of `next_obs` |
| Runnable agents | Training draws a window | Confirmed. It also limits training to 4 steps per second, about 42 hours per seed (F11) |
| Runnable agents | A run where every seed fails ends normally | Confirmed (F12) |
| Runnable agents | Not in the claims | After the signature is corrected, the sampling model stops with the same `TypeError` as the expectation model (F7). `pytest` is not in `pyproject.toml` |
| Horizon and temperature | One target too many, and h = 1 still plans | Confirmed (F1) |
| Horizon and temperature | `tau` has no effect | Confirmed (F2) |
| Horizon and temperature | The BBI result is not affected | True for Table 1 only. BBI needs τ 10 for γ = 0.85 (Table 7, part of the results report) and 0.1 for Go-Right-10 (Table 4) |
| Bounds | The lower value is min-max and not max-min, so equal or higher | Confirmed (F3). The authors' code follows the paper |
| Bounds | The action set is too small | Confirmed (F4). The authors' code follows the paper |
| Bounds | `q_utils.py` is a second version, unused | Confirmed (F26) |
| Bounds | Status indexes are used as intensities | True, but it never changes a prediction: 0 of 1782 boxes (F16). Not a defect today |
| Hand-coded models | The method with 1/3 is never called | Confirmed. The result does not differ: 210 of 210 predictions have the same table entry and reward (F6) |
| Hand-coded models | The sampling method has an old signature | Confirmed. Its distribution is right once adapted (F7) |
| Hand-coded models | The perfect model needs a status that the observation lacks | Confirmed (F8). See the runnable-agents rows for where to get it |
| Hand-coded models | Acceptance: the box contains every next state | Already true for all 279 reachable boxes tested (F15) |
| Results report | Q-learning uses 0.05 and the table says 0.5 | Confirmed in both PDFs, but the table is wrong. Keep 0.05 (F19) |
| Results report | BBI above Q-learning, Expect and Sample failing | Confirmed for the figures. BBI is above during learning and equal within the error at the end, so compare whole curves (see "Reference values") |
| Results report | With γ = 0.85 the agents go left | Confirmed: Appendix C, and 0 return in the authors' code for Q-learning, Perfect, Expect (h = 5) and BBI, 10 seeds each |
| Scope | README and missing parts | Confirmed (F14, F23, F25) |

## Examples

Run them from the repository root. Lines that start with `authors` come from the authors' own classes. `docs/review_examples/authors.cpp` calls them without the neural-network part. Build it outside the repository:

```bash
A=$(mktemp -d)
git clone -q https://github.com/LACE-Lab/bounding-box "$A" && git -C "$A" checkout -q 6cdce2656bc595c069f67783e48022b7d9de1d5f
g++ -std=c++20 -O2 -w -I "$A/src/rl" -I "$A/src/rl/environments" -I "$A/src/util" \
  docs/review_examples/authors.cpp "$A"/src/rl/{QLearner,QFunction,TileCodingQFunction,Trajectory,PredictionModel}.cpp \
  "$A/src/rl/environments/GoRight.cpp" "$A"/src/util/{Params,RNG}.cpp -o "$A/authors"
export AUTHORS_BIN="$A/authors"
```

Then run `uv run --no-sync python docs/review_examples/examples.py <ID>`. Without `AUTHORS_BIN` only this repository's side runs.

### Historical outputs and current code

The outputs below are historical. They come from the scripts at `eab06df`, with the code of `a77f669`. To reproduce them, run that revision from a second worktree, with the environment of this checkout:

```bash
git worktree add --detach ../bbi-review eab06df
uv run --no-sync python ../bbi-review/docs/review_examples/examples.py <ID>
```

The script imports the code of its own revision. Run the shell commands of F21 and F25 inside `../bbi-review`. The same `AUTHORS_BIN` works for both revisions.

`uv run --no-sync python docs/review_examples/examples.py <ID>` checks the current code, so its output can differ from this file:

- **F1 to F7, F10, F14 to F16 and F18** check the current agent, models and configurations. F18 needs `AUTHORS_BIN` and says when it skips the comparison.
- **F20** compares the current agent with a reference version of the rules of F3, F4 and F5. Both use 5 targets and the same rules, so their returns must be equal.
- **F8, F9, F12 and F13** show defects that are now fixed. Use them only at `eab06df`. On the current code, F12 starts two full training runs.
- **F11, F17 and F19** test the environment and the authors' code, not the agent.

`uv run --no-sync pytest tests/test_review_examples.py` checks F2, F5, F7, F18 and F20 without the authors' code.

### F1: number of targets

Right is greedy everywhere and worth 0, and each step costs 1. The targets are -1, -1.9, -2.71 and so on. The code with `max_horizon=1` gives the paper's h = 2.

```console
$ uv run --no-sync python docs/review_examples/examples.py F1
max_horizon=1: 2 targets, new Q = -0.1450
max_horizon=2: 3 targets, new Q = -0.1870
max_horizon=5: 6 targets, new Q = -0.2972
Q-learning: 1 target, new Q = -0.1000
authors  h=1: targets -1 uncertainties 0 q -0.1
authors  h=2: targets -1 -1.9 uncertainties 0 0 q -0.145
authors  h=5: targets -1 -1.9 -2.71 -3.439 -4.0951 uncertainties 0 0 0 0 0 q -0.262882
```

### F2: temperature

```console
$ uv run --no-sync python docs/review_examples/examples.py F2
config.tau = 0.001, temperature used = 1.0
uncertainties = [0.   0.81], weights = [0.6921 0.3079]
weights of section 2.3 with tau = 0.001: [1. 0.]
```

### F3: lower value

Two states, and a different action is good in each.

```console
$ uv run --no-sync python docs/review_examples/examples.py F3
q(s, left), q(s, right) = [[0, 2], [2, 0]]
code     lower 2.0, upper 2.0, actions [0, 1]
q_utils  lower 2.0, upper 2.0, actions [0, 1]
paper    lower 0.0, upper 2.0, actions [0, 1]
authors  : 0 2 actions 0 1
```

### F4: action set

In the middle state left is greedy (2 against 1.5), but the code drops it.

```console
$ uv run --no-sync python docs/review_examples/examples.py F4
q(s, left), q(s, right) = [[0, 1], [2, 1.5], [1, 3]]
code     lower 1.0, upper 3.0, actions [1]
q_utils  lower 1.0, upper 3.0, actions [0, 1]
paper    lower 1.0, upper 3.0, actions [0, 1]
authors  : 1 3 actions 0 1
```

### F5: first action set on a tie

Both actions tie in the real next state, as in every state at the start of training. Position 3 has value. The code sees no uncertainty for any tie break. The authors see 1.71.

```console
$ uv run --no-sync python docs/review_examples/examples.py F5
code     seed 0: uncertainties = [0. 0.]
code     seed 1: uncertainties = [0. 0.]
code     seed 2: uncertainties = [0. 0.]
code     seed 3: uncertainties = [0. 0.]
authors  : targets -1 -1.09 uncertainties 0 1.71 q -0.101378
```

### F6: expectation model

```console
$ uv run --no-sync python docs/review_examples/examples.py F6
code     next state (status is an index): (10, 1, 0, 0)
unused method, lights: [0.33333333 0.33333333]
authors  position lights status reward: 10 0.333333 0.333333 5 -1
5-step rollouts: 210 predictions, 0 with another table entry or reward
```

### F7: sampling model

```console
$ uv run --no-sync python docs/review_examples/examples.py F7
code      SamplingModel._compute_next_prize_indicators() got an unexpected keyword argument 'next_status'
adapted  predict: unhashable type: 'numpy.ndarray'
adapted  P(light on) = [0.335 0.336], P(both on) = 0.111
authors  P(light on) = [0.332 0.332], P(both on) = 0.109
```

### F8: perfect model

```console
$ uv run --no-sync python docs/review_examples/examples.py F8
constructor: ModelBase.__init__() got an unexpected keyword argument 'has_state_offset'
predict(..., prev_status=0): Previous status must be int for the Perfect model prediction. Got: None
```

### F9: unselective branch

```console
$ uv run --no-sync python docs/review_examples/examples.py F9
IndexError: only integers, slices (`:`), ellipsis (`...`), numpy.newaxis (`None`) and integer or boolean arrays are valid indices
```

### F10: configurations

Each one runs the real `train_single_seed` for 2 episodes of 50 steps. Only the window is removed.

```console
$ uv run --no-sync python docs/review_examples/examples.py F10
goright_bbi: runs
goright_bbi_wo_status: runs
goright_expected_h2: TypeError at expectation.py:200: unhashable type: 'numpy.ndarray'
goright_expected_h5: TypeError at expectation.py:200: unhashable type: 'numpy.ndarray'
goright_perfect: TypeError at perfect.py:36: ModelBase.__init__() got an unexpected keyword argument 'has_state_offset'
goright_qlearning: ValueError at agent.py:273: uncertainty_type must be one of: unselective, bbi. Got: none.
goright_qlearning_wo_status: ValueError at agent.py:273: uncertainty_type must be one of: unselective, bbi. Got: none.
goright_sampling_h2: TypeError at env.py:269: SamplingModel._compute_next_prize_indicators() got an unexpected keyword argument 'next_status'
goright_sampling_h5: TypeError at env.py:269: SamplingModel._compute_next_prize_indicators() got an unexpected keyword argument 'next_status'
```

### F11: window

```console
$ uv run --no-sync python docs/review_examples/examples.py F11
render_mode=human: 4 steps/s, 42.2 hours of environment steps per seed
render_mode=None: 101391 steps/s, 0.00164 hours of environment steps per seed
```

### F12: failed seeds

```console
$ uv run --no-sync python docs/review_examples/examples.py F12 2>&1 | grep -E 'seed_training_failed|returned'
2026-12-29 14:20:51 [error    ] seed_training_failed           error='uncertainty_type must be one of: unselective, bbi. Got: none.' seed=1
2026-12-29 14:20:51 [error    ] seed_training_failed           error='uncertainty_type must be one of: unselective, bbi. Got: none.' seed=0
run_training returned without an error
```

### F13: lights without the status indicator

```console
$ uv run --no-sync python docs/review_examples/examples.py F13
environment: [(1, 0), (0, 1), (0, 0), (1, 0)]
model with num_prize_indicators=1: [(1, 0), (0, 0), (1, 0), (0, 0)]
```

### F14: Go-Right-10

```console
$ uv run --no-sync python docs/review_examples/examples.py F14
state with 12 values -> prediction with 4 values: (10, 1, 1, 0)
```

### F15: box model

States are (position, status index, light 1, light 2). The search starts at every real state and follows every action set for 4 steps.

```console
$ uv run --no-sync python docs/review_examples/examples.py F15
box ((9, 0, 0, 0), (10, 2, 0, 0)), actions [1]
  code    ((10, 0, 0, 0), (10, 2, 1, 1))
  authors ((10, 0, 1, 0), (10, 2, 1, 1))
  real states outside it: [(10, 0, 0, 0), (10, 1, 0, 0)]
279 boxes: 1 differ, code misses real states in 0, authors in 1
```

### F16: status in the box

```console
$ uv run --no-sync python docs/review_examples/examples.py F16
1782 boxes, status 0, 1, 2, 5 and 10: 0 predictions change
```

### F17: environment

```console
$ uv run --no-sync python docs/review_examples/examples.py F17
252 transitions, 0 differ
```

### F18: complete update

Random tables and transitions, with `max_horizon=4` so that both sides have 5 targets. "Paper bounds" changes only F3 and F4. Random tables show the difference more often than learned ones.

- **Without ties**: random real values. "Equal" means the same uncertainties and the same new Q.
- **With ties**: values -1, 0 and 1. "That tie" is between the actions of the real next state. Only the uncertainties are compared, because each side breaks ties at random in the rollout of the targets.

```console
$ uv run --no-sync python docs/review_examples/examples.py F18
without ties: 400 random updates, 5 targets each
code: equal to the authors in 0, uncertainty too small in 400
paper bounds: equal to the authors in 400, uncertainty too small in 0
with ties: 400 random updates, the real next state ties in 142
paper bounds: same uncertainties in 0 of 142 with that tie, 258 of 258 without it
paper bounds and F5: same uncertainties in 142 of 142 with that tie, 258 of 258 without it
```

### F19: Q-learning step size

Authors' code, 50 trials of 300,000 steps.

```console
$ uv run --no-sync python docs/review_examples/examples.py F19
step size 0.05: return of the last 100 episodes 1.55 (standard error 0.03)
step size 0.5: return of the last 100 episodes 0.52 (standard error 0.03)
```

### F20: effect on learning

About one minute. "Authors' rules" has the changes of F1, F3, F4 and F5. Three seeds are enough to see that both learn, and not to rank them.

```console
$ uv run --no-sync python docs/review_examples/examples.py F20
mean greedy return in each block of 50 episodes
code           seed 0: [0.   0.02 1.65 1.87 2.52]
code           seed 1: [0.   0.89 1.5  1.8  1.46]
code           seed 2: [0.   0.98 1.51 2.03 1.06]
authors' rules seed 0: [0.   0.   1.36 1.68 2.37]
authors' rules seed 1: [0.   0.65 1.5  1.8  1.58]
authors' rules seed 2: [0.   0.   0.3  2.03 1.15]
```

### F21: trials

```console
$ grep -h n_seeds configs/*.gin | sort | uniq -c
   9 run_training.n_seeds = 100
```

### F25: README

```console
$ grep -noE 'requirements.txt|bbi/config/|\*\*Docker\*\*|linear, tree, and neural' README.md; ls requirements.txt bbi Dockerfile
8:linear, tree, and neural
28:**Docker**
44:requirements.txt
66:bbi/config/
ls: bbi: No such file or directory
ls: Dockerfile: No such file or directory
ls: requirements.txt: No such file or directory
```

## Comparison harness

The harness is [`review_examples/authors.cpp`](review_examples/authors.cpp), built as in [Examples](#examples). It is neither the paper nor our measurements:

- **What it is.** The authors' own classes at `6cdce26` (agent, tabular Q-function, Go-Right and its hand-coded models) driven by our rewrite of their Go-Right loop, `src/planning.cpp:573-747`, without the light offsets and without learned models.
- **What it is not.** It is not the authors' complete program, which needs libtorch and cxxopts, and its random numbers differ from the authors' runs. It is not published data: the paper gives figures only.
- **What it gave.** The final-100 values below, the areas in the [protocol](experiments.md#reference-values-from-the-harness), F19 and the γ = 0.85 check. The protocol took its baseline ranges and boundaries from these values before any trial of this repository ran.
- **How the report uses it.** The [results](results.md) show harness values in their own columns, next to our trials, and never mix them into our statistics.

<a id="reference-values-for-bbi-6"></a>

## Reference values for the report

Mean discounted return of the last 100 episodes in the authors' code, for seeds 11 to 60, with the parameters of `bin/gor.params`. They agree with the end of the curves in Figures 1 and 2.

| Agent | Return | Standard error |
|---|---|---|
| Perfect | 1.75 | 0.03 |
| BBI | 1.56 | 0.03 |
| Q-learning (α 0.05) | 1.55 | 0.03 |
| Sample (h = 2) | 0.10 | 0.01 |
| Sample (h = 5), Expect (h = 2), Expect (h = 5) | 0.00 | 0.00 |

```bash
# planner alpha tau horizon discount seed. Planners: Q, P, IE (Expect), IS (Sample), ITR (BBI)
for s in $(seq 11 60); do echo "train ITR 0.1 1 5 0.9 $s"; done | "$AUTHORS_BIN" | awk '{t += $1} END {print t / NR}'
```

## Not verified

- **The authors' complete program.** It needs libtorch and cxxopts. The Go-Right loop in `authors.cpp` is a rewrite of `src/planning.cpp:573-747` without offsets and learned models, so its random numbers differ from the authors' runs.
- **The authors' result files.** They are not published, so the figures were compared by eye.
- **Why the other eleven table entries differ**, and which values made the figures. Only the Q-learning entry was tested.
- **Learning of Q-learning, Perfect, Expect and Sample in this repository.** They stop with an error (F10).
- **A full run of BBI in this repository**: 300,000 steps and 50 seeds. The [results report](results.md) has it.
- **Learned models and Acrobot in the authors' code.** They were not reviewed, because nothing here corresponds to them.
