"""Runnable examples for docs/review.md. Run from the repository root:

    uv run --no-sync python docs/review_examples/examples.py F1

They run the current code. docs/review.md says how to reproduce its historical outputs.
Set AUTHORS_BIN to the program built from authors.cpp to also run the authors' code.
"""

import itertools
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # no real window
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from bbi.agents import agent as agent_module  # noqa: E402
from bbi.agents.agent import BoundingBoxPlanningAgent  # noqa: E402
from bbi.models.expectation import ExpectationModel  # noqa: E402
from bbi.models.model_base import ModelBase  # noqa: E402
from bbi.models.perfect import PerfectModel  # noqa: E402
from bbi.models.sampling import SamplingModel  # noqa: E402
from bbi.utils import Prediction  # noqa: E402

SHAPE = (11, 3, 2, 2)  # position, status index, light 1, light 2
TARGETS = 5  # horizon of F18 and F20: the real target and 4 simulated ones


def authors(lines):
    """Send commands to the authors' code. Returns None when AUTHORS_BIN is not set."""
    if "AUTHORS_BIN" not in os.environ:
        return None
    done = subprocess.run(
        [os.environ["AUTHORS_BIN"]], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True
    )
    return done.stdout.splitlines()


def show_authors(label, lines):
    """Print the last answer of the authors' code."""
    out = authors(lines)
    print(f"authors  {label}: {out[-1] if out else '(set AUTHORS_BIN)'}")


def observation(state):
    """Turn a table state into an observation."""
    return {
        "position": np.array([state[0]]),
        "status_indicator": np.array([state[1] * 5.0]),
        "prize_indicators": np.array(state[2:]),
    }


def make_agent(horizon, kind="bbi", seed=0, tau=1.0):
    """Agent with an empty Q-table."""
    return BoundingBoxPlanningAgent(SHAPE, 2, 0.1, 0.9, 1.0, horizon, seed=seed, uncertainty_type=kind, tau=tau)


def make_model(cls=ExpectationModel, **kwargs):
    """Seeded model, ready to predict."""
    model = cls(seed=0, **kwargs)
    model.reset()
    return model


def update_and_record(agent, state, action, reward, next_state, model):
    """Run one real update and return the uncertainties and weights it used."""
    seen = {}
    original = agent_module.softmin

    def spy(x, tau=1.0):
        seen["u"], seen["tau"], seen["w"] = np.array(x), tau, original(x, tau)
        return seen["w"]

    agent_module.softmin = spy
    try:
        agent.update(observation(state), action, observation(next_state), reward, model)
    finally:
        agent_module.softmin = original
    return seen


def f1():
    """Number of targets, and h = 1 against Q-learning."""
    for horizon in (1, 2, 5):
        agent = make_agent(horizon)
        agent.Q[..., 0] = -1.0  # right is greedy everywhere and worth 0, so each step only adds -1
        seen = update_and_record(agent, (1, 0, 0, 0), 1, -1.0, (2, 0, 0, 0), make_model())
        print(f"max_horizon={horizon}: {len(seen['w'])} targets, new Q = {agent.Q[1, 0, 0, 0, 1]:.4f}")
    print(f"Q-learning: 1 target, new Q = {0.1 * (-1.0 + 0.9 * 0.0):.4f}")
    setq = [f"setq {p} {x} {y} {s * 5} 0 -1" for p, s, x, y in np.ndindex(SHAPE)]
    for horizon in (1, 2, 5):
        show_authors(f"h={horizon}", setq + [f"update {horizon} 1 1 0 0 0 1 -1 2 0 0 0"])


def f2():
    """Weights with the configured temperature, for one real and one simulated target."""
    import gin

    from bbi.utils import TrainingConfig

    gin.parse_config("TrainingConfig.tau = 0.001")
    config = TrainingConfig(seed=0)
    agent = make_agent(2, tau=config.tau)
    agent.Q[2, 0, 0, 0, 0] = 0.5  # left is greedy at position 2
    agent.Q[1, 0, 0, 0] = 1.0  # position 1 has value for one status only, so the box has a spread
    seen = update_and_record(agent, (3, 0, 0, 0), 0, 0.0, (2, 0, 0, 0), make_model())
    print(f"config.tau = {config.tau}, temperature used = {seen['tau']}")
    print(f"uncertainties = {seen['u']}, weights = {seen['w'].round(4)}")
    print(f"weights of section 2.3 with tau = {config.tau}: {agent_module.softmin(seen['u'], config.tau).round(4)}")


def paper_bounds(q):
    """Section 3.7. q has one row per state of the box and one column per action."""
    low = q.min(axis=0).max()
    return float(low), float(q.max()), [a for a in range(q.shape[1]) if q[:, a].max() >= low]


class PaperAgent(BoundingBoxPlanningAgent):
    """The agent of the code, with the value bounds and the action set of section 3.7."""

    def q_bounding_box(self, low_state, up_state):
        """Bounds of section 3.7."""
        box = tuple(slice(low, high + 1) for low, high in zip(low_state, up_state, strict=True))
        return paper_bounds(self.Q[box].reshape(-1, self.num_actions))


def value_bounds(rows):
    """Compare the value bounds and the action set for states at positions 3, 4, ..."""
    agent = make_agent(1)
    q = np.array(rows, dtype=float)
    agent.Q[3 : 3 + len(q), 0, 0, 0] = q
    last = 2 + len(q)
    low, high, actions = agent.q_bounding_box((3, 0, 0, 0), (last, 0, 0, 0))
    print(f"q(s, left), q(s, right) = {rows}")
    print(f"code     lower {low}, upper {high}, actions {sorted(map(int, actions))}")
    print("paper    lower {}, upper {}, actions {}".format(*paper_bounds(q)))
    setq = [f"setq {3 + i} 0 0 0 {a} {q[i, a]}" for i in range(len(q)) for a in (0, 1)]
    show_authors("", setq + [f"greedy 3 {last} 0 0 0 0 0 0"])


def f3():
    """Lower value of a box."""
    value_bounds([[0, 2], [2, 0]])


def f4():
    """Greedy action set of a box."""
    value_bounds([[0, 1], [2, 1.5], [1, 3]])


def f5():
    """First action set when the actions of the real next state tie, for one real and one simulated target."""
    for seed in (0, 1, 2, 3):
        agent = make_agent(2, seed=seed)
        agent.Q[3, :, 0, 0] = 1.0  # position 2 is a tie, position 3 has value
        seen = update_and_record(agent, (1, 0, 0, 0), 1, -1.0, (2, 0, 0, 0), make_model())
        print(f"code     seed {seed}: uncertainties = {seen['u'].round(3)}")
    setq = [f"setq 3 0 0 {s} {a} 1" for s in (0, 5, 10) for a in (0, 1)]
    show_authors("", setq + ["update 2 1 1 0 0 0 1 -1 2 0 0 0"])


def f6():
    """Expectation model on entering the prize location."""
    model = make_model()
    point = (9, 1, 0, 0)
    print("code     next state (status is an index):", tuple(map(int, model.predict(point, 1, (point, point), [1]).obs)))
    model.state.set_state(position=9, current_status_indicator=5, prize_indicators=np.array([0, 0]))
    print("unused method, lights:", model._compute_expected_next_prize_indicators(10))
    show_authors("position lights status reward", ["mean 9 0 0 5 1"])
    if "AUTHORS_BIN" not in os.environ:
        return
    # Roll out every action sequence from every real state, each model on its own predictions.
    pairs = [(s, [s[0], s[2], s[3], s[1] * 5]) for s in real_states()]
    compared = different = 0
    for _ in range(5):
        todo = [(mine, theirs, a) for mine, theirs in pairs for a in (0, 1)]
        answers = authors([f"mean {' '.join(map(str, theirs))} {a}" for _, theirs, a in todo])
        following = {}
        for (mine, _, a), answer in zip(todo, answers, strict=True):
            p = model.predict(mine, a, (mine, mine), [a])
            v = [float(x) for x in answer.split()]
            entry = (round(v[0]), round(v[3] / 5), int(v[1] >= 0.5), int(v[2] >= 0.5))
            compared += 1
            different += entry != p.obs or v[4] != p.reward
            following[p.obs, tuple(v[:4])] = (p.obs, v[:4])
        pairs = list(following.values())
    print(f"5-step rollouts: {compared} predictions, {different} with another table entry or reward")


def real_states():
    """Every table state that the environment can show."""
    lights = [(0, 0), (1, 0), (0, 1), (1, 1)]
    return [(p, s, *x) for p in range(11) for s in range(3) for x in (lights if p == 10 else lights[:1])]


def f7():
    """Sampling model: how often each light is on when the agent enters the prize location."""
    model, n = make_model(SamplingModel), 20000
    lights = np.array([model.predict((9, 1, 0, 0), 1).obs[2:] for _ in range(n)])
    print(f"code     P(light on) = {lights.mean(0).round(3)}, P(both on) = {lights.all(1).mean():.3f}")
    out = authors(["sample 9 0 0 5 1"] * n)
    if out:
        lights = np.array([line.split()[1:3] for line in out], dtype=float)
        print(f"authors  P(light on) = {lights.mean(0).round(3)}, P(both on) = {lights.all(1).mean():.3f}")


def f8():
    """Perfect model: the constructor, then the argument it drops."""
    try:
        PerfectModel(seed=0)
    except TypeError as error:
        print("constructor:", error)

    class Constructed(PerfectModel):
        def __init__(self, **kwargs):
            ModelBase.__init__(self, **kwargs)

    try:
        make_model(Constructed).predict((9, 1, 0, 0), 1, prev_status=0)
    except ValueError as error:
        print("predict(..., prev_status=0):", error)


def f9():
    """Unselective branch, with a model that returns a valid prediction."""

    class Stub:
        def predict(self, **_):
            return Prediction(obs=(2, 1, 0, 0), reward=-1.0)

    try:
        make_agent(1, "unselective").update(observation((0, 0, 0, 0)), 1, observation((1, 1, 0, 0)), -1.0, Stub())
    except IndexError as error:
        print("IndexError:", error)


def f10(name=None):
    """Every configuration through train_single_seed: 2 episodes of 50 steps, without the window."""
    if name is None:
        names = sorted(p.stem for p in (ROOT / "configs").glob("*.gin"))
        with tempfile.TemporaryDirectory() as folder:
            runs = [
                subprocess.Popen(
                    [sys.executable, __file__, "F10", n], cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
                )
                for n in names
            ]
            for run in runs:
                print(run.communicate()[0].splitlines()[-1])
        return
    import traceback

    import gin
    import gymnasium as gym

    import train
    from bbi.logging.batch import start_batch
    from bbi.utils import TrainingConfig

    make = gym.make
    train.gym.make = lambda **kwargs: make(**{**kwargs, "render_mode": None})
    gin.parse_config_file(str(ROOT / "configs" / f"{name}.gin"))
    config = TrainingConfig(seed=0)
    config.n_episodes, config.n_steps = 2, 50
    try:
        train.train_single_seed(config, start_batch(config, [config.seed]))
        print(f"{name}: runs")
    except Exception as error:
        frame = traceback.extract_tb(error.__traceback__)[-1]
        print(f"{name}: {type(error).__name__} at {Path(frame.filename).name}:{frame.lineno}: {error}")


def f11():
    """Speed of the environment as train.py creates it."""
    import goright  # noqa: F401
    import gymnasium as gym

    for mode, steps in (("human", 20), (None, 20000)):
        env = gym.make("GoRight-v0", render_mode=mode)
        env.reset(seed=0)
        start = time.time()
        for _ in range(steps):
            env.step(1)
        rate = steps / (time.time() - start)
        print(f"render_mode={mode}: {rate:.0f} steps/s, {600 * 2 * 500 / rate / 3600:.3g} hours of environment steps per seed")


def f12():
    """A run where every seed fails."""
    import gin

    from bbi.utils import TrainingConfig
    from train import run_training

    os.environ["PYTHONPATH"] = str(ROOT / "src")
    os.chdir(tempfile.mkdtemp())
    gin.parse_config_file(str(ROOT / "configs" / "goright_qlearning.gin"))
    run_training(TrainingConfig(seed=0), max_workers=2, n_seeds=2)
    print("run_training returned without an error")


def f13():
    """Light pattern in the configuration without the status indicator."""
    from goright.env import GoRight

    env = GoRight(has_state_offset=False, seed=0)
    env.reset()
    env.state.set_state(position=10, current_status_indicator=0, prize_indicators=np.array([0, 0]))
    print("environment:", [tuple(map(int, env.step(1)[0]["prize_indicators"])) for _ in range(4)])
    obs_shape = (11, 2, 2)  # configs/goright_bbi_wo_status.gin:12
    count = len(obs_shape[2:])  # src/train.py:151
    model = make_model(num_prize_indicators=count, show_status_ind=False)
    state, seen = (10, 0, 0), []
    for _ in range(4):
        state = model.predict(state, 1, (state, state), [1]).obs
        seen.append(tuple(map(int, state[1:])))
    print(f"model with num_prize_indicators={count}:", seen)


def f14():
    """Go-Right-10: the models keep only two lights."""
    state = (10, 1) + (0,) * 10
    p = make_model(num_prize_indicators=10).predict(state, 1, (state, state), [1])
    print(f"state with {len(state)} values -> prediction with {len(p.obs)} values: {tuple(map(int, p.obs))}")


def f15():
    """Box model of the code, of the authors and of the environment, from every reachable box."""
    from goright.env import GoRight

    model, env = make_model(), GoRight(has_state_offset=False, seed=0)
    env.reset()

    def next_states(box, actions):
        for s in itertools.product(*(range(low, high + 1) for low, high in zip(*box, strict=True))):
            if s[0] < 10 and (s[2] or s[3]):
                continue  # the lights are off outside the prize location
            for a, prev in itertools.product(actions, (0, 5, 10)):
                env.state.set_state(s[0], s[1] * 5, np.array(s[2:]), prev)
                o = env.step(a)[0]
                yield tuple(int(x) for x in (o["position"][0], o["status_indicator"][0] // 5, *o["prize_indicators"]))

    def inside(s, box):
        return all(low <= x <= high for x, low, high in zip(s, *box, strict=True))

    seen, frontier = set(), [(s, s) for s in real_states()]
    compared = different = code_misses = authors_miss = 0
    for _ in range(4):
        todo = [(b, a) for b in frontier for a in ([0], [1], [0, 1])]
        order = (0, 2, 3, 1)  # the authors put the status last
        scale = (1, 5, 1, 1)
        lines = [
            "box " + " ".join(f"{b[0][i] * scale[i]} {b[1][i] * scale[i]}" for i in order) + " " + " ".join(map(str, a))
            for b, a in todo
        ]
        frontier = []
        for (box, actions), line in zip(todo, authors(lines) or [None] * len(todo), strict=True):
            p = model.predict(box[0], actions[0], box, actions)
            mine = (tuple(map(int, p.lower_obs)), tuple(map(int, p.upper_obs)))
            real = set(next_states(box, actions))
            compared += 1
            code_misses += not all(inside(s, mine) for s in real)
            if line:
                v = [float(x) for x in line.split()]
                theirs = tuple((int(v[k]), int(v[6 + k] // 5), int(v[2 + k]), int(v[4 + k])) for k in (0, 1))
                rewards = (p.lower_reward, p.upper_reward) == (v[8], v[9])
                missed = sorted(s for s in real if not inside(s, theirs))
                authors_miss += bool(missed)
                if theirs != mine or not rewards:
                    different += 1
                    print(f"box {box}, actions {actions}\n  code    {mine}\n  authors {theirs}\n  real states outside it: {missed}")
            if mine not in seen:
                seen.add(mine)
                frontier.append(mine)
    print(f"{compared} boxes: {different} differ, code misses real states in {code_misses}, authors in {authors_miss}")


def f16():
    """Status index or intensity in the box: compare the prediction for several values."""
    model, boxes, changed = make_model(), 0, 0
    lights = ((0, 0), (0, 1), (1, 1))
    for (p0, p1), x, y, actions in itertools.product(
        itertools.combinations_with_replacement(range(11), 2), lights, lights, ([0], [1], [0, 1])
    ):
        results = set()
        for status in (0, 1, 2, 5, 10):
            low, high = (p0, status, x[0], y[0]), (p1, status, x[1], y[1])
            p = model.predict((p0, 0, x[0], y[0]), actions[0], (low, high), actions)
            results.add((p.lower_obs, p.upper_obs, p.lower_reward, p.upper_reward))
        boxes += 1
        changed += len(results) > 1
    print(f"{boxes} boxes, status 0, 1, 2, 5 and 10: {changed} predictions change")


def f17():
    """Environment against the authors' code, from every state."""
    from goright.env import GoRight

    env = GoRight(has_state_offset=False, seed=0)
    env.reset()
    cases, mine = [], []
    for state, prev, a in itertools.product(real_states(), (0, 5, 10), (0, 1)):
        p, s, x, y = state
        env.state.set_state(p, s * 5, np.array([x, y]), prev)
        reward = env.step(a)[1]
        mine.append([env.state.position, *env.state.prize_indicators, env.state.current_status_indicator, s * 5, reward])
        cases.append(f"step {p} {x} {y} {s * 5} {prev} {a}")
    out = authors(cases)
    if out:
        different = sum([float(v) for v in m] != [float(v) for v in o.split()] for m, o in zip(mine, out, strict=True))
        print(f"{len(cases)} transitions, {different} differ")
    else:
        print("needs AUTHORS_BIN")


def compare_updates(draw):
    """Run 400 random updates of the current agent and of the authors' code on random tables.

    Returns, per update: whether the real next state ties, whether the uncertainties are equal, and whether
    the new Q is equal.
    """
    model, rng = make_model(), np.random.default_rng(0)
    states, rows = real_states(), []
    for _ in range(10):
        table = draw(rng)
        setq = [f"setq {p} {x} {y} {s * 5} {a} {table[p, s, x, y, a]}" for p, s, x, y, a in np.ndindex(*SHAPE, 2)]
        cases = []
        for _ in range(40):
            s, a = states[rng.integers(len(states))], int(rng.integers(2))
            p = model.predict(s, a, (s, s), [a])
            cases.append((s, a, p.reward, (p.obs[0], int(rng.integers(3)), *p.obs[2:])))
        lines = list(setq)
        for s, a, r, n in cases:
            where = f"{s[0]} {s[2]} {s[3]} {s[1] * 5} {a}"
            lines += [f"update {TARGETS} 1 {where} {r} {n[0]} {n[2]} {n[3]} {n[1] * 5}", f"setq {where} {table[(*s, a)]}"]
        answers = [line.split() for line in authors(lines) if line.startswith("targets")]
        for case, words in zip(cases, answers, strict=True):
            theirs = np.array(words[words.index("uncertainties") + 1 : words.index("q")], dtype=float)
            agent = make_agent(TARGETS)
            agent.Q = table.copy()
            u = update_and_record(agent, *case, model)["u"]
            if not len(u) == len(theirs) == TARGETS:
                raise ValueError(f"expected {TARGETS} targets, got {len(u)} and {len(theirs)} from the authors")
            rows.append((
                table[case[3]][0] == table[case[3]][1],
                np.allclose(u, theirs, atol=1e-3),
                abs(agent.Q[(*case[0], case[1])] - float(words[-1])) < 1e-3,
            ))
    return np.array(rows).T


def f18():
    """Full update of the current agent against the authors' code, on tables without ties and with ties."""
    if "AUTHORS_BIN" not in os.environ:
        print("comparison skipped: set AUTHORS_BIN")
        return
    _, same_u, same_q = compare_updates(lambda rng: rng.normal(size=(*SHAPE, 2)).round(3))
    print(f"without ties: same uncertainties and new Q in {(same_u & same_q).sum()} of {len(same_u)} updates, {TARGETS} targets each")
    # Each side breaks ties at random in the rollout of the targets, so only the uncertainties are comparable.
    tied, same_u, _ = compare_updates(lambda rng: rng.integers(-1, 2, size=(*SHAPE, 2)).astype(float))
    for label, group in (("ties", tied), ("does not tie", ~tied)):
        print(f"with ties, real next state {label}: same uncertainties in {same_u[group].sum()} of {group.sum()} updates")


def f19():
    """Q-learning in the authors' code with both step sizes: 50 trials of 300,000 steps."""
    if "AUTHORS_BIN" not in os.environ:
        print("needs AUTHORS_BIN")
        return
    sizes = (0.05, 0.5)
    runs = [
        subprocess.Popen([os.environ["AUTHORS_BIN"]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        for _ in sizes
    ]
    for size, run in zip(sizes, runs, strict=True):
        run.stdin.write("".join(f"train Q {size} inf 5 0.9 {seed}\n" for seed in range(11, 61)))
        run.stdin.close()
    for size, run in zip(sizes, runs, strict=True):
        scores = np.array(run.stdout.read().split(), dtype=float)
        error = scores.std(ddof=1) / len(scores) ** 0.5
        print(f"step size {size}: return of the last 100 episodes {scores.mean():.2f} (standard error {error:.2f})")


class CachedModel:
    """Expectation model with a cache: it is deterministic, so the cache only saves time."""

    def __init__(self, tied_agent=None):
        self.model, self.cache, self.tied_agent = make_model(), {}, tied_agent

    def predict(self, obs, action, state_bb, action_bb, **_):
        """Predict. With tied_agent, the first action set has every tied action, as in the authors' code."""
        if self.tied_agent is not None and state_bb[0] is state_bb[1]:
            q = self.tied_agent.Q[obs]
            action_bb = np.flatnonzero(q == q.max()).tolist()
        key = (obs, action, state_bb, tuple(sorted(action_bb)))
        if key not in self.cache:
            self.cache[key] = self.model.predict(obs, action, state_bb, action_bb)
        return self.cache[key]


def learn(variant, seed, episodes):
    """Train "current code" or "reference". Returns the agent and the greedy return after each episode."""
    from goright.env import GoRight

    rng = np.random.default_rng(seed)
    settings = {"seed": int(rng.integers(2**30)), "uncertainty_type": "bbi"}
    cls = {"current code": BoundingBoxPlanningAgent, "reference": PaperAgent}[variant]
    agent = cls(SHAPE, 2, 0.1, 0.9, 1.0, TARGETS, **settings)
    model = CachedModel(agent if variant == "reference" else None)
    env, returns = GoRight(), []
    for _ in range(episodes):
        obs, _ = env.reset(seed=int(rng.integers(2**30)))
        for _ in range(500):
            action = agent.act(obs, 1.0)
            following, reward, *_ = env.step(action)
            agent.update(obs, action, following, float(reward), model)
            obs = following
        obs, _ = env.reset(seed=int(rng.integers(2**30)))
        total = 0.0
        for step in range(150):  # 0.9**150 < 1e-6
            obs, reward, *_ = env.step(agent.act(obs, 0.0))
            total += 0.9**step * reward
        returns.append(total)
    return agent, returns


def f20(variant=None, seed=None, episodes=250):
    """Learning of the BBI agent: the current code, and a reference with the rules of F3, F4 and F5 written here.

    Both have the same number of targets and now implement the same rules, so the returns must be equal.
    """
    if variant is None:
        runs = [
            subprocess.Popen([sys.executable, __file__, "F20", v, str(s)], stdout=subprocess.PIPE, text=True)
            for v in ("current code", "reference")
            for s in range(3)
        ]
        print(f"mean greedy return in each block of 50 episodes, {TARGETS} targets and the same rules in both variants")
        for run in runs:
            print(run.communicate()[0].strip())
        return
    _, returns = learn(variant, int(seed), int(episodes))
    print(f"{variant:12} seed {seed}:", np.array(returns).reshape(-1, 50).mean(axis=1).round(2))


if __name__ == "__main__":
    globals()[sys.argv[1].lower()](*sys.argv[2:])
