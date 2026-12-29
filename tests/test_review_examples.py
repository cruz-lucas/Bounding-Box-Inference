"""Examples of docs/review.md on the current code, without the authors' program."""

import importlib.util
import re
from pathlib import Path

import gin
import numpy as np
import pytest

from bbi.agents.agent import BoundingBoxPlanningAgent

SCRIPT = Path(__file__).resolve().parents[1] / "docs" / "review_examples" / "examples.py"


@pytest.fixture
def examples(monkeypatch):
    """The script as a module, without AUTHORS_BIN."""
    monkeypatch.delenv("AUTHORS_BIN", raising=False)
    gin.clear_config()
    spec = importlib.util.spec_from_file_location("review_examples", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    gin.clear_config()


@pytest.fixture
def updates(examples, monkeypatch):
    """The agent, uncertainties, temperature and weights of each update that an example records."""
    calls = []
    original = examples.update_and_record

    def record(agent, *args):
        calls.append((agent, original(agent, *args)))
        return calls[-1][1]

    monkeypatch.setattr(examples, "update_and_record", record)
    return calls


def test_f2_uses_the_configured_temperature(examples, updates):
    examples.f2()

    [(_, seen)] = updates
    assert seen["tau"] == 0.001
    np.testing.assert_allclose(seen["u"], [0, 0.81])
    np.testing.assert_allclose(seen["w"], [1, 0], atol=1e-6)


def test_f5_has_uncertainty_for_every_tie_break(examples, updates):
    examples.f5()

    assert len(updates) == 4
    for _, seen in updates:
        np.testing.assert_allclose(seen["u"], [0, 1.71])


def test_f7_reports_the_entry_frequencies(examples, capsys):
    examples.f7()

    [line] = capsys.readouterr().out.splitlines()
    first, second, both = map(float, re.findall(r"\d\.\d+", line))
    assert [first, second] == pytest.approx([1 / 3, 1 / 3], abs=0.015)
    assert both == pytest.approx(1 / 9, abs=0.01)


def test_f18_says_that_it_skips_the_comparison(examples, capsys):
    examples.f18()

    assert capsys.readouterr().out == "comparison skipped: set AUTHORS_BIN\n"


def answer_with(targets, sent):
    """A stand-in for the authors' program. Its answers are wrong: an uncertainty is never negative."""

    def authors(lines):
        updates = [line for line in lines if line.startswith("update")]
        sent.extend(updates)
        values = " -1" * targets
        return [f"targets{values} uncertainties{values} q 100"] * len(updates)

    return authors


def test_f18_compares_five_targets_of_the_current_agent(examples, updates, monkeypatch, capsys):
    sent = []
    monkeypatch.setenv("AUTHORS_BIN", "not used")
    monkeypatch.setattr(examples, "authors", answer_with(5, sent))

    examples.f18()

    assert len(sent) == len(updates) == 800
    assert all(line.startswith("update 5 ") for line in sent)
    assert {type(agent) for agent, _ in updates} == {BoundingBoxPlanningAgent}
    assert {len(seen["u"]) for _, seen in updates} == {5}
    # Wrong answers are not matches. The two groups with ties have all the other updates.
    counts = [tuple(map(int, c)) for c in re.findall(r"(\d+) of (\d+)", capsys.readouterr().out)]
    assert [equal for equal, _ in counts] == [0, 0, 0]
    assert counts[0][1] == counts[1][1] + counts[2][1] == 400


def test_f18_rejects_another_number_of_targets(examples, monkeypatch):
    monkeypatch.setenv("AUTHORS_BIN", "not used")
    monkeypatch.setattr(examples, "authors", answer_with(6, []))

    with pytest.raises(ValueError, match="expected 5 targets, got 5 and 6"):
        examples.f18()


def test_f20_variants_have_five_targets_and_the_same_rules(examples, monkeypatch):
    softmin = examples.agent_module.softmin
    results = []
    for variant in ("current code", "reference"):
        lengths = set()

        def record(x, tau, lengths=lengths):
            lengths.add(len(x))
            return softmin(x, tau)

        monkeypatch.setattr(examples.agent_module, "softmin", record)
        results.append(examples.learn(variant, seed=0, episodes=2))
        assert lengths == {5}

    (current, current_returns), (reference, reference_returns) = results
    assert type(current) is BoundingBoxPlanningAgent
    assert type(reference) is examples.PaperAgent
    np.testing.assert_array_equal(current.Q, reference.Q)
    assert current_returns == reference_returns
