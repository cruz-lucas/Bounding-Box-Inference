# Reproduction commands

`src/reproduce.py` has two commands. `example` makes a short run of the real pipeline. `full` runs the trials of the [protocol](experiments.md) that you select. Both use the same training loop as `src/main.py`, the same [validator](validation.md) and the same [recovery](recovery.md). The Gin files in `configs/` and `src/main.py` stay as quick experiments: see the [README](../README.md#full-experiment).

Run every command from the repository root, after `uv sync --locked`.

## Short example

```bash
uv run --no-sync python src/reproduce.py example
```

It trains BBI at discount 0.9 with seeds 11 and 12, for 5 episodes of 50 steps, without a window. This takes a few seconds. It then validates the batch in [short-example mode](validation.md#short-example-mode), which checks among others that every metric is finite, and prints the summary and the batch directory:

```text
Validation: VALID, example mode, discounts 0.9, 1 variants
Trials: 2 expected, 2 valid, 0 declared missing, 0 missing, 0 invalid
Episode rows: 10 of 10. Failed attempts: 0
EXAMPLE: these data are not a reproduction and never enter the analysis.
Example data: logs/example/20270105T101500Z-1a2b3c4d
```

**Example data.** The batch is in `logs/example/`, its `run_group` is `example`, its `notes` say "Example data: not a reproduction", and its MLflow experiment is `BBI_example`. Its episodes are short, so the validator in full mode and the analysis reject it.

The exit status is 0 when the validation passes, and 1 when training fails or the validation does not pass. The validator needs a clean checkout: with local changes it reports a `provenance` issue, and the command asks you to commit or stash them.

| Option | Effect |
|---|---|
| `--output DIR` | Directory of the batches. The default is `logs`. The batch goes to `DIR/example/` |
| `--max_workers N` | Maximum number of parallel workers. The default is one per seed, at most the number of CPU cores |

## Full command

The selection is required: give `--discount` and `--variant`. `all` selects every discount or every variant.

Preview first. A dry run lists each trial and the totals, and trains nothing:

```bash
uv run --no-sync python src/reproduce.py full --discount 0.9 --variant bbi --seeds 11-13 --dry-run
```

```text
Plan: 1 configurations, 3 trials
Episodes: 1800. Steps: 900000 training and 900000 evaluation. Workers: 8
0.9/bbi: 3 trials in logs/0.9/bbi
  0.9/bbi/11
  0.9/bbi/12
  0.9/bbi/13
Dry run: nothing was trained.
```

Then run it without `--dry-run`. The whole matrix is 700 trials: 420,000 episodes and 210 million training steps plus as many evaluation steps. On a 12-core Apple M4 Pro it takes about 3.3 hours with 10 workers and 0.5 GiB of disk: see the [cost pilots](benchmarks/cost-pilots.md). Only run it on purpose:

```bash
uv run --no-sync python src/reproduce.py full --discount all --variant all --max_workers 10
```

| Option | Effect |
|---|---|
| `--discount D` | Required: `0.9`, `0.85` or `all` |
| `--variant V` | Required: a variant of the matrix, or `all`. Repeat it for more |
| `--seeds S` | Seeds, such as `11-20` or `11,15,20-25`, within 11 to 60. Each part is a seed or an ascending range: `12-11`, `11,x` or `11,` stops the command. The default is 11 to 60 |
| `--max_workers N` | Maximum number of parallel workers. The default is the number of CPU cores |
| `--output DIR` | Directory of the batches. The default is `logs` |
| `--dry-run` | List the trials and the totals, and train nothing |
| `--resume` | Run only the selected trials that have no completed attempt. See [Resume](#resume) |

Each trial takes its settings from [`configs/experiment_matrix.json`](../configs/experiment_matrix.json): 600 episodes, each with 500 training steps with random actions and 500 evaluation steps with the greedy policy. The command cannot change them. The configurations run one after the other, in the order of the matrix, each with up to `--max_workers` seeds at the same time.

An invalid selection, such as a seed outside 11 to 60, a descending range, an unknown variant or `--max_workers 0`, stops the command with status 2 before anything runs.

### Output

| Path | Content |
|---|---|
| `DIR/<discount>/<variant>/<batch_id>/` | One batch for each configuration and launch: `manifest.json` and `records.jsonl`, as in [Experiment records](experiment_records.md). The terminal shows each one in a line `Batch:` |
| `mlruns/` | MLflow data, in the current directory, in the experiment `BBI_matrix` |

Git ignores both.

### Exit status and failures

The status is 0 when every selected trial completed. When a seed fails, the other seeds and configurations still run. The command then names the failed configurations and exits with 1. It is 2 when the selection is invalid, or when a resume is refused.

### Resume

Run the same command again with `--resume`:

```bash
uv run --no-sync python src/reproduce.py full --discount all --variant all --max_workers 10 --resume
```

For each selected configuration, it reads the batches in `DIR/<discount>/<variant>/` and runs, in a new batch, only the selected trials without a completed attempt: the failed and interrupted ones, those not started, and those that no batch planned (`not planned`). It uses `src/resume.py` underneath, with its [rules and refusals](recovery.md#refusals): a clean checkout with the same code and packages as the batches, no other issue in the data, and one resume at a time. It also refuses, with status 2 and also with `--dry-run`, when a batch in the directory has another `discount`, `variant`, `n_episodes` or `n_steps` than the selected trials of the protocol, such as a short example or a batch copied from another configuration. A configuration without batches starts normally. With `--dry-run`, it shows the plan of each configuration.

Without `--resume`, the command starts new batches even when batches already exist. Two completed attempts of a trial make it invalid, so resume an interrupted run, and do not launch it again.

### Validate

After the run, validate the batches of each discount, as [Validation](validation.md) describes:

```bash
uv run --no-sync python src/validate.py logs/0.9/*/*/ --discount 0.9 --report validation-0.9.json
uv run --no-sync python src/validate.py logs/0.85/*/*/ --discount 0.85 --report validation-0.85.json
```

A selection of fewer seeds or variants is not a matrix run. Validate it with `--variant`, and expect `missing` for the seeds that it did not run.

## CI

The tests in [`tests/test_reproduce.py`](../tests/test_reproduce.py) run the example, and test the selection, the worker limit, the failure status, the dry runs of both discounts, the resume and the trials of the full matrix. They replace the training of the full command with a stub, so CI never runs the full workload.
