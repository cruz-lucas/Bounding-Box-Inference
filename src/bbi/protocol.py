"""Trials of the Go-Right reproduction protocol. See docs/experiments.md."""

import json
from pathlib import Path
from typing import Any, Dict, List, NamedTuple

MATRIX_PATH = Path(__file__).resolve().parents[2] / "configs" / "experiment_matrix.json"


class Trial(NamedTuple):
    """One training run. Discount, variant and seed identify it."""

    discount: float
    variant: str
    seed: int
    parameters: Dict[str, Any]  # arguments of TrainingConfig


def load_trials() -> List[Trial]:
    """Expand the experiment matrix to one trial for each configuration and seed."""
    matrix = json.loads(MATRIX_PATH.read_text())
    common = {**matrix["common"], "obs_shape": tuple(matrix["common"]["obs_shape"])}
    seeds = range(matrix["seeds"]["first"], matrix["seeds"]["last"] + 1)

    trials = []
    for configuration in matrix["configurations"]:
        settings = {**common, **configuration}
        discount, variant = settings["discount"], settings["variant"]
        for seed in seeds:
            trials.append(Trial(discount, variant, seed, {**settings, "seed": seed}))
    return trials
