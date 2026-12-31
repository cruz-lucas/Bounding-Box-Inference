# Bounding-Box Inference for Error-Aware Model-Based Reinforcement Learning

A Python implementation of Q-learning and of planning agents with hand-coded models, for the Go-Right task in:

> **Talvitie et al. (2024). [Bounding-Box Inference for Error-Aware Model-Based Reinforcement Learning](https://arxiv.org/abs/2406.16006).**
> *Reinforcement Learning Journal, vol. 5, 2024, pp. 2440–2460.*

The agents run and are tested. The figures of the paper are not reproduced yet: see [Reproduction status](#reproduction-status).

## What is implemented

In [Go-Right](https://github.com/cruz-lucas/goright), an agent moves left or right on a line of 11 positions. Each step to the right costs 1. The last position pays 3 per step while both of its lights are on, and the agent turns both on by arriving when the status indicator is at its maximum. The next status depends on the last two, but the agent sees only the current one.

All agents learn a table of Q-values. The planning agents also use a model, written by hand, to simulate steps after each real transition. This gives h targets: 1 real and h - 1 simulated.

| File in [`configs/`](configs/) | Agent |
|---|---|
| `goright_qlearning` | Q-learning, without planning |
| `goright_perfect` | Perfect model, h = 5, equal weights |
| `goright_expected_h2`, `goright_expected_h5` | Expectation model, h = 2 or 5, equal weights |
| `goright_sampling_h2`, `goright_sampling_h5` | Sampling model, h = 2 or 5, equal weights |
| `goright_bbi` | Expectation model, h = 5. Bounding-box inference gives a lower weight to the targets that are less certain |
| `goright_qlearning_wo_status`, `goright_bbi_wo_status` | Q-learning and BBI without the status indicator. They are not in the paper and not part of the reproduction |

For a worked example, see [How bounding-box inference works](docs/algorithm.md).

## First run

You need Git and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/cruz-lucas/Bounding-Box-Inference.git
cd Bounding-Box-Inference
uv venv --python 3.13
uv sync --locked
```

## Quick start

Run a short example of the reproduction: two seeds of BBI, 5 episodes of 50 steps, in a few seconds and without a window:

```bash
uv run --no-sync python src/reproduce.py example
```

It validates the batch, checks that every value is finite, and ends with the line `Example data: logs/example/<batch_id>`. These data are an example, not a reproduction. This shows that the pipeline runs, not that the agent learns the task.

Preview the trials of the protocol at one discount, without training:

```bash
uv run --no-sync python src/reproduce.py full --discount 0.9 --variant all --dry-run
```

[Reproduction commands](docs/reproduction.md) explains the full command: discount, variant, seeds, workers, output directory, validation and resume.

## Full experiment

The trials of the protocol run with `src/reproduce.py full`: see [Reproduction commands](docs/reproduction.md). The Gin files in `configs/` are quick experiments, outside the protocol. This command is expensive. Run it from the repository root:

```bash
uv run --no-sync python src/main.py --config_file goright_bbi --max_workers 4
```

- `--config_file`: name of a file in `configs/`, without `.gin`. The default is `goright_bbi`.
- `--max_workers`: number of seeds that train at the same time. The default is all CPU cores.

**Cost.** Every configuration has 100 seeds of 600 episodes. An episode has 500 training steps with random actions and then 500 evaluation steps with greedy actions. One command therefore takes 60 million environment steps. To do less, lower `run_training.n_seeds` or `TrainingConfig.n_episodes` in a copy of the file in `configs/`. If the copy changes a parameter of the agent at the same discount, such as the step size, also give it its own `TrainingConfig.variant`: the discount, the variant and the seed identify a trial in the results.

**Output.** Git ignores both directories.

- `logs/<run_group>/<batch_id>/`: a new directory for each launch, so launches never mix. `run_group` is set in the configuration and can differ from the file name. The terminal shows the directory in the line `batch_started`.
  - `manifest.json`: configuration, planned trials, source revision, package versions and status.
  - `records.jsonl`: one line per seed and episode, and one for the start and the end of each seed.
- `mlruns/`: MLflow data, with one run per seed.

Use only the seeds that have an end record with the status `completed`. [Experiment records](docs/experiment_records.md) describes every field and shows how to select results.

Before an analysis of the protocol trials, check the batches with `src/validate.py`: see [Validation](docs/validation.md). `src/analyze.py` validates them again and makes the figures and tables without training: see [Analysis](docs/analysis.md).

## Reproduction status

| | Now | Planned for v1.0.0 |
|---|---|---|
| Agents | The seven with the status indicator | The same seven |
| Discount | 0.9 | 0.9 and 0.85 |
| Seeds | 100, from 0 | 50, from 11 to 60 |
| Evidence | Tests of the algorithms | 700 trials, with a report and figures |

The 700 trials have not been run, so this repository makes no claim about the results of the paper. The [scope decision](docs/adr/0001-v1-scope.md) says which figures v1.0.0 covers and what is deferred, such as learned models, Go-Right-10 and Acrobot.

**Parameter sources.** The values come from the paper and from the authors' configuration file, [`bin/gor.params`](https://github.com/LACE-Lab/bounding-box/blob/6cdce2656bc595c069f67783e48022b7d9de1d5f/bin/gor.params) in LACE-Lab/bounding-box. Q-learning at discount 0.9 uses the authors' step size of 0.05 in place of the 0.5 in Table 1: see [F19 in the review](docs/review.md#f19-q-learning-step-size). The parameter selection of Appendix B was not repeated.

## Contributing

[`CONTRIBUTING.md`](CONTRIBUTING.md) has the development setup, the checks and a map of the code.

## Citation

If you use this implementation in your research, please cite the original paper:

```bibtex
@article{talvitie2024bounding,
    title={Bounding-Box Inference for Error-Aware Model-Based Reinforcement Learning},
    author={Talvitie, Erin J and Shao, Zilei and Li, Huiying and Hu, Jinghan and Boerma, Jacob and Zhao, Rory and Wang, Xintong},
    journal={Reinforcement Learning Journal},
    volume={5},
    pages={2440--2460},
    year={2024}
}
```

## License

This project is licensed under the [MIT License](LICENSE).
