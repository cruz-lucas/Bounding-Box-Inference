# Bounding-Box Inference for Error-Aware Model-Based Reinforcement Learning

[![CI](https://github.com/cruz-lucas/Bounding-Box-Inference/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/cruz-lucas/Bounding-Box-Inference/actions/workflows/ci.yml)
[![Python 3.10 to 3.13](https://img.shields.io/badge/python-3.10%20to%203.13-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Research question.** A planning agent can learn a bad policy when its model is wrong. Does bounding-box inference (BBI), which gives less weight to the planned targets that are less certain, avoid this failure, and does it then learn faster than Q-learning?

This repository is an independent Python reproduction, on the Go-Right task, of:

> **Talvitie et al. (2024). [Bounding-Box Inference for Error-Aware Model-Based Reinforcement Learning](https://arxiv.org/abs/2406.16006).**
> *Reinforcement Learning Journal, vol. 5, 2024, pp. 2440–2460.*

The authors of the paper did not write this code. Their code is [LACE-Lab/bounding-box](https://github.com/LACE-Lab/bounding-box).

## Scope

Version 1.0.0 covers two-light Go-Right with the status indicator, and hand-coded models only ([scope decision](docs/adr/0001-v1-scope.md)):

| Part of the paper | What it shows | Here |
|---|---|---|
| Figure 1, right | Q-learning, Perfect, and Expect and Sample with h = 2 and 5, at γ = 0.9 | All six baselines |
| Figure 2, left | Q-learning, Perfect, BBI and other selective planners, at γ = 0.9 | **Only Q-learning, Perfect and BBI.** The other planners are not implemented |
| Appendix C | The same agents at γ = 0.85 | All seven agents |

**Deferred**, with no claim made about them: Go-Right-10, the uncertainty measures 1SPV, 1SPR, MCTV and MCTR, the parameter sweep of Appendix B, learned models and Acrobot. The runs without the status indicator are separate from the reproduction.

## Results

![Learning curves at γ = 0.9 for Q-learning, Perfect and BBI, from training step 50,000 to 300,000. Perfect rises first and levels near 1.78. BBI rises between steps 50,000 and 110,000 and levels near 1.55. Q-learning stays at 0 until about step 160,000, then rises and ends near 1.51, level with BBI.](docs/results/v1.0.0/figure2_left_gamma0.9.png)

*Figure 2 left, partial: Q-learning, Perfect and BBI at γ = 0.9.* Mean over 50 trials of the trailing mean of 100 greedy evaluations, with ±1 standard error across trials. The other curves of Figure 2 left are out of scope.

The evidence is 700 trials: 7 agents × 2 discounts × 50 seeds (11 to 60). All 700 completed and are valid. The [protocol](docs/experiments.md) fixed the decision rules before any trial ran, and the analysis applied them without change.

| Claim of the paper | Discount | Verdict |
|---|---|---|
| 1. Unselective planning (Expect and Sample, h = 2 and 5) performs poorly | 0.9 | Reproduced |
| 2. BBI recovers from this failure | 0.9 | Reproduced |
| 3. BBI learns faster than Q-learning | 0.9 | Reproduced |
| 4. With γ = 0.85 the agents learn to go left (Appendix C) | 0.85 | Reproduced |

- **γ = 0.9.** BBI learns faster than Q-learning: the mean return over all 600 episodes is 0.72 higher (95% interval 0.69 to 0.75). At the end they are equal within the error: 1.56 for BBI and 1.51 for Q-learning. BBI does not have a higher final return. Perfect is best, at 1.79. Expect (h = 2 and 5) and Sample (h = 5) never learn to go right and end at 0. Sample (h = 2) ends at 0.09.
- **γ = 0.85.** All 350 trials take only left actions in the final 100 evaluations, and every final return is 0. This control cannot rank the agents, because Q-learning also goes left. Three trials (one each of Perfect, Sample h = 5 and BBI) took right actions in their first evaluation only. The cause was not investigated.
- **Deviation.** Q-learning at γ = 0.9 uses the step size 0.05 of the authors' configuration file, not the 0.5 in Table 1 of the paper ([F19](docs/review.md#f19-q-learning-step-size)). All other parameters are as printed in the paper. Where the paper and the authors' code disagree on a detail of the algorithm, the [algorithm guide](docs/algorithm.md#differences-from-the-paper) says which one the code follows.
- **Limitations.** The comparison with the paper's figures is by eye: the authors did not publish result files. The paper gives no number for "fail" or "faster", so the protocol set the boundaries, and other boundaries could give other verdicts. The parameters were not tuned for this code. Each discount ran once, on one host. Our random streams differ from the authors'.

The [results report](docs/results.md) gives every number with its interval, the Figure 1 right and γ = 0.85 figures, the deviations and the limitations in full.

## Set up

You need Git and [uv](https://docs.astral.sh/uv/getting-started/installation/). Python 3.10 to 3.13 work.

```bash
git clone https://github.com/cruz-lucas/Bounding-Box-Inference.git
cd Bounding-Box-Inference
uv venv --python 3.13
uv sync --locked
```

`uv sync --locked` installs the exact packages of `uv.lock` and stops if the lockfile does not match `pyproject.toml`. Run every command below from the repository root.

## Short example

Train BBI at γ = 0.9 with seeds 11 and 12, for 5 episodes of 50 steps, and validate the batch. It takes a few seconds, about half a minute on the first run after an install, and opens no window:

```bash
uv run --no-sync python src/reproduce.py example
```

After the training log, it ends with:

```text
Validation: VALID, example mode, discounts 0.9, 1 variants
Trials: 2 expected, 2 valid, 0 declared missing, 0 missing, 0 invalid
Episode rows: 10 of 10. Failed attempts: 0
EXAMPLE: these data are not a reproduction and never enter the analysis.
Example data: logs/example/<batch_id>
```

The batch is in `logs/example/<batch_id>/` (`manifest.json` and `records.jsonl`) and its MLflow runs are in `mlruns/`. Git ignores both. **These are example data, not evidence.** The episodes are too short, so the validator in full mode and the analysis reject them. The example shows that the pipeline runs, not that an agent learns. The validator needs a clean checkout: with local changes the command exits with 1.

## Preview the protocol

List every trial of the protocol, and train nothing:

```bash
uv run --no-sync python src/reproduce.py full --discount all --variant all --dry-run
```

```text
Plan: 14 configurations, 700 trials
Episodes: 420000. Steps: 210000000 training and 210000000 evaluation. Workers: <CPU cores>
0.9/q_learning: 50 trials in logs/0.9/q_learning
  0.9/q_learning/11
  ...
  0.85/bbi/60
Dry run: nothing was trained.
```

It lists 700 distinct trial identities, `<discount>/<variant>/<seed>`: 7 variants × 2 discounts (0.9 and 0.85) × seeds 11 to 60. The trials come from [`configs/experiment_matrix.json`](configs/experiment_matrix.json), and the command cannot change their settings. [Reproduction commands](docs/reproduction.md) explains every option.

## Check the evidence

This route checks and remakes the reported figures and tables without training.

**In this repository.** [`docs/results/v1.0.0/`](docs/results/v1.0.0/) holds the four PNG figures, `summary.json` (every contrast and outcome) and `metrics.csv`. `analysis-outputs.sha256` has the SHA-256 of all 14 analysis outputs. Check the committed ones:

```bash
(cd docs/results/v1.0.0 && shasum -a 256 -c --ignore-missing analysis-outputs.sha256)
```

On Linux, use `sha256sum -c --ignore-missing`.

**The evidence bundle.** The episode-level data of the 700 trials, with the validation reports, identities, protocol and analysis outputs, form one bundle, `bbi-evidence-v1.0.0.tar.gz` (about 19 MiB, 223 MiB unpacked, under CC BY 4.0). It is staged and checked, but **not yet published**: the v1.0.0 release will publish it with its SHA-256. The [bundle record](docs/results/evidence-bundle.md) gives the staged bundle and its checks. With the archive:

1. [Verify the bundle](docs/reproduction.md#verify-the-bundle): `shasum -a 256 -c` on the archive and on its `SHA256SUMS`, then `src/bundle.py verify`.
2. [Regenerate offline](docs/reproduction.md#regenerate-offline): rerun the validator and `src/analyze.py` on the bundled batches, without network, in less than a minute. Every output, the figures included, must equal the bundled one byte for byte.

[Bundle layout](docs/reproduction.md#bundle-layout) describes each file, and [ADR 6](docs/adr/0006-package-the-evidence-bundle.md) the format and the license.

## Train from scratch

This route reruns the 700 trials. Run it on purpose, from a clean checkout:

```bash
uv run --no-sync python src/reproduce.py full --discount all --variant all --max_workers 10
```

Then [validate](docs/reproduction.md#validate) each discount and run the [analysis](docs/analysis.md). An interrupted run continues with `--resume`: see [Resume](docs/reproduction.md#resume). Our random streams are NumPy's, so a rerun gives new samples of the same distributions, not the same numbers.

**Cost.** Measured on one host: an Apple M4 Pro, 12 cores (8 performance, 4 efficiency), 24 GiB, macOS, Python 3.13.7.

| | Value | Source |
|---|---|---|
| Recommended workers | 10 (`--max_workers 10`): 5 full waves of 50 seeds, and 2 cores left for the system | [Cost pilots](docs/benchmarks/cost-pilots.md#projection-for-the-full-protocol) |
| Wall time, projected | About 3.3 h: 1.7 h for γ = 0.9 and 1.6 h for γ = 0.85 | Estimate from one seed of each configuration |
| Wall time, measured | 1.60 h for γ = 0.9 and 1.64 h for γ = 0.85, with 10 workers | Run records, [γ = 0.9](docs/results/gamma-090.md#durations) and [γ = 0.85](docs/results/gamma-085.md#durations) |
| CPU time | About 23 CPU hours at one-worker speed, about 29 under the load of 10 workers | Estimate, cost pilots |
| Memory | At most about 2.1 GiB with 10 workers | Upper-bound estimate, cost pilots |
| Disk | About 0.5 GiB and 31,000 files, most of the files from MLflow | Estimate, cost pilots |

BBI takes 38% of the CPU time. Keep the host awake and on power during the run. On other hardware, time the one-seed pilots first: see the [cost pilots](docs/benchmarks/cost-pilots.md).

## Quick experiments with Gin

The Gin files in [`configs/`](configs/) and `src/main.py` are quick experiments, **outside the protocol**. They use 100 seeds from 0 and only γ = 0.9, and their runs are never trials of the protocol:

```bash
uv run --no-sync python src/main.py --config_file goright_bbi --max_workers 4
```

- `--config_file`: a file of `configs/`, without `.gin`. The default is `goright_bbi`.
- `--max_workers`: seeds that train at the same time. The default is all CPU cores.

One file takes 100 seeds × 600 episodes × 1,000 steps: 60 million environment steps. To do less, lower `run_training.n_seeds` or `TrainingConfig.n_episodes` in a copy. If the copy changes a parameter of the agent, also give it its own `TrainingConfig.variant`. The output is a new batch in `logs/<run_group>/<batch_id>/`, as [Experiment records](docs/experiment_records.md) describes.

| File in `configs/` | Agent |
|---|---|
| `goright_qlearning` | Q-learning, without planning |
| `goright_perfect` | Perfect model, h = 5, equal weights |
| `goright_expected_h2`, `goright_expected_h5` | Expectation model, h = 2 or 5, equal weights |
| `goright_sampling_h2`, `goright_sampling_h5` | Sampling model, h = 2 or 5, equal weights |
| `goright_bbi` | Expectation model, h = 5, with bounding-box inference |
| `goright_qlearning_wo_status`, `goright_bbi_wo_status` | Q-learning and BBI without the status indicator. Not in the paper and not part of the reproduction |

## Documentation

| Guide | Content |
|---|---|
| [Algorithm](docs/algorithm.md) | Go-Right, how a mean prediction misleads planning, and one BBI update by hand |
| [Protocol](docs/experiments.md) | The frozen trials, measurements and decision rules of version 1.0.0 |
| [Reproduction](docs/reproduction.md) | `src/reproduce.py`, the evidence bundle, its verification and offline regeneration |
| [Experiment records](docs/experiment_records.md) | The format of `manifest.json` and `records.jsonl`, and how to select results |
| [Recovery](docs/recovery.md) | Resuming interrupted batches |
| [Validation](docs/validation.md) | What makes a trial valid, and the validator report |
| [Analysis](docs/analysis.md) | `src/analyze.py`: measurements, outputs and offline regeneration |
| [Results](docs/results.md) | The report of version 1.0.0 |
| [Review](docs/review.md) | The code compared with the paper and the authors' code |
| [Decisions](docs/adr/) | Architecture decision records |

## Contributing

[`CONTRIBUTING.md`](CONTRIBUTING.md) has the development setup, the tests, the lint checks and a map of the code. [`CHANGELOG.md`](CHANGELOG.md) lists the changes that can alter results.

## Citation

Cite the software and the paper separately.

- **This software.** [`CITATION.cff`](CITATION.cff) has its metadata, and GitHub shows it under "Cite this repository". Give the version or the Git commit that you used.
- **The original paper**, for the method and the Go-Right task:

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

When you reuse the evidence bundle, also credit it by name, as [Reuse and attribution](docs/reproduction.md#reuse-and-attribution) says.

## License

The code is under the [MIT License](LICENSE). The evidence bundle's data are under CC BY 4.0.
