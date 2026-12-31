import pytest

import pilot
import reproduce


@pytest.mark.parametrize("seeds", ["11", "60", "11-12", "8999-9001", "9999-10000", "9005-9001"])
def test_pilot_rejects_seeds_outside_its_range(seeds):
    with pytest.raises(SystemExit):
        pilot.parse_args(["--discount", "0.9", "--variant", "bbi", "--seeds", seeds])


def test_pilot_seeds_and_labels_never_overlap_the_matrix():
    matrix_seeds = set(reproduce.SEEDS)
    assert matrix_seeds.isdisjoint(pilot.PILOT_SEEDS)
    labels = {
        (t.parameters.get("experiment_name"), t.parameters.get("run_group"))
        for t in reproduce.TRIALS
    }
    assert ("BBI_pilot", "pilot") not in labels


def test_pilot_parses_a_seed_range():
    args = pilot.parse_args(
        ["--discount", "0.85", "--variant", "q_learning", "--seeds", "9301-9310"]
    )
    assert args.seeds == list(range(9301, 9311))
