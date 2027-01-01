# Reproduction commands

`src/reproduce.py` has two commands. `example` makes a short run of the real pipeline. `full` runs the trials of the [protocol](experiments.md) that you select. Both use the same training loop as `src/main.py`, the same [validator](validation.md) and the same [recovery](recovery.md). The Gin files in `configs/` and `src/main.py` stay as quick experiments: see the [README](../README.md#quick-experiments-with-gin).

Run every command from the repository root, after `uv sync --locked`.

## Short example

```bash
uv run --no-sync python src/reproduce.py example
```

It trains BBI at discount 0.9 with seeds 11 and 12, for 5 episodes of 50 steps, without a window. This takes a few seconds, about half a minute on the first run after an install. It then validates the batch in [short-example mode](validation.md#short-example-mode), which checks among others that every metric is finite, and prints the summary and the batch directory:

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

## Evidence bundle

The evidence bundle holds the episode-level data of the 700 trials of a matrix run, with everything needed to audit them and to make the figures and tables again without training. [ADR 6](adr/0006-package-the-evidence-bundle.md) gives the format and the license. The [bundle record](results/evidence-bundle.md) identifies the staged bundle of protocol 1.0.0, its size and its checks.

A bundle is a directory `bbi-evidence-<version>/` and its archive `bbi-evidence-<version>.tar.gz`, with the SHA-256 of the archive in `bbi-evidence-<version>.tar.gz.sha256`.

### Bundle layout

All paths are relative to `bbi-evidence-<version>/`.

| Path | Content |
|---|---|
| `README.md` | What the bundle is, how to check it, reuse terms |
| `identity.json` | Bundle name and format, protocol version, number of trials, the training and analysis identities below, and the `batch_id` of each discount and variant |
| `data/gamma-<γ>/batches/<γ>/<variant>/<batch_id>/manifest.json` | Resolved config, trials, source revision, lockfile digest, Python and package versions of the batch. See [Experiment records](experiment_records.md#manifestjson) |
| `data/gamma-<γ>/batches/<γ>/<variant>/<batch_id>/records.jsonl` | Every attempt start, episode and attempt end: 600 episodes for each trial. See [Experiment records](experiment_records.md#recordsjsonl) |
| `data/gamma-<γ>/validation-<γ>.json` | The [validator](validation.md) report of the run. `trials[].attempt` names the attempt to analyze |
| `data/gamma-<γ>/failures-and-retries.json` | Every launch and attempt with its status, the resumes and the failed or interrupted attempts |
| `data/gamma-<γ>/durations.json` | Start and end of the run and of each batch, UTC |
| `data/gamma-0.85/left-actions-and-returns.json` | Left actions and returns of γ = 0.85 by variant, from the [run record](results/gamma-085.md#greedy-left-actions-and-discounted-returns) |
| `configs/<γ>/<variant>.json` | The `config` of the manifest of each configuration, as resolved for training |
| `protocol/` | At the training revision: the protocol (`experiments.md`), the matrix (`experiment_matrix.json`), the record format and the validation rules. At the analysis revision: `analysis.md` |
| `environment/uv.lock` | The lockfile of the training revision |
| `analysis/` | The outputs of `src/analyze.py` on the bundled batches: figures, `summary.json`, the CSV tables and the validation report it used. See [Analysis](analysis.md#outputs) |
| `REPRODUCTION.md` | This page, at the analysis revision |
| `LICENSE-DATA`, `LICENSE-CODE`, `CITATION.cff` | Reuse terms and citation |
| `SHA256SUMS` | SHA-256 of every other file |

The links inside the files under `protocol/` point to the repository and do not resolve in the bundle.

`identity.json` separates the two versions:

| Field | Content |
|---|---|
| `training` | From the manifests, equal in all of them: `source` (revision, `dirty`, lockfile SHA-256), `python`, `packages`, `package_commits` (the `goright` commit) and `environment_id` |
| `analysis` | The checkout that built the bundle and ran the analysis: `revision`, `dirty` and the `changed` paths, lockfile SHA-256, Python, NumPy and Matplotlib versions |

The bundle leaves out the MLflow store and the console logs of the run: they hold the user name and absolute paths, and the batch files are the reference.

### Units

| Quantity | Unit |
|---|---|
| `discount` | γ, no unit |
| `episode` | Training episode number, from 1 to 600 |
| `env_step`, `train/steps`, `eval/steps` | Environment steps. `env_step` = 500 × `episode` |
| `train/left_actions`, `eval/left_actions` | Count of actions in an episode |
| `*/total_reward`, `*/discounted_return` | Go-Right reward, summed over an episode, without or with discount γ |
| `train/avg_td_error`, `train/max_td_error` | Reward units |
| `*_utc` | UTC time, ISO 8601, to the second |
| `wall_s` | Seconds |
| `analysis/` figures and tables | As in [Measurements](analysis.md#measurements): trailing means of `eval/discounted_return` plotted against `env_step` |

### Verify the bundle

Check the archive, then unpack it into an empty directory and check every file:

```bash
shasum -a 256 -c bbi-evidence-v1.0.0.tar.gz.sha256
mkdir -p "$WORK" && tar -xzf bbi-evidence-v1.0.0.tar.gz -C "$WORK"
cd "$WORK/bbi-evidence-v1.0.0" && shasum -a 256 -c --quiet SHA256SUMS && cd -
```

`shasum -c` reports a modified or missing file, and exits with 1. It does not see a file that the inventory does not list. From a checkout of the repository, `src/bundle.py verify` checks all three:

```bash
uv run --no-sync python src/bundle.py verify "$WORK/bbi-evidence-v1.0.0"
```

```text
Bundle: OK, 75 files
```

On a modified, missing or unlisted file it prints `modified: <path>`, `missing: <path>` or `unlisted: <path>`, then `Bundle: REJECTED`, and exits with 1. Do not use a rejected bundle.

### Regenerate offline

This reruns the validation and the analysis on the bundled batches. It trains nothing and needs no network after the first `uv sync`. It takes less than a minute.

1. Clone the repository and check out `analysis.revision` of `identity.json`. Install the locked packages: `uv sync --locked`.
2. From the repository root, with `B="$WORK/bbi-evidence-v1.0.0"` and `R` the `training.source.revision`:

```bash
for d in 0.9 0.85; do
  uv run --no-sync python src/validate.py "$B"/data/gamma-$d/batches/$d/*/*/ \
    --discount $d --revision "$R" --report "$WORK/validation-$d.json"
  cmp "$WORK/validation-$d.json" "$B/data/gamma-$d/validation-$d.json"
done
uv run --no-sync python src/analyze.py "$B"/data/gamma-*/batches/*/*/*/ --revision "$R" --out "$WORK/analysis"
diff -r "$B/analysis" "$WORK/analysis" && echo "Outputs identical"
```

The outputs depend only on the batches, the code and the locked packages ([Analysis](analysis.md#regenerate-offline)). So each validation report and every file of `analysis/`, the figures included, must be identical byte for byte. A difference means other data, code or packages: compare `identity.json` with your checkout.

### Reuse and attribution

The data and the analysis outputs (`data/`, `configs/`, `analysis/`, `identity.json`) are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files from the repository (`protocol/`, `environment/`, `REPRODUCTION.md`, `CITATION.cff`) are under its MIT license. When you reuse the data, credit the bundle by its name, cite the software as [`CITATION.cff`](../CITATION.cff) says, and cite the paper of the method and the Go-Right task: Talvitie et al. (2024). The bundle holds no credentials, e-mail addresses, host names, user names or home paths: the build refuses them.

### Build the bundle

The build reads the staging directory of a matrix run, `$BBI_ARTIFACTS/<version>/gamma-0.9/` and `gamma-0.85/`, as the [run records](results/gamma-090.md#locate-the-data) describe. Run it from a clean checkout at the analysis revision, after `uv sync --locked`:

```bash
uv run --no-sync python src/bundle.py build "$BBI_ARTIFACTS/v1.0.0" --out "$BBI_ARTIFACTS/v1.0.0/bundle"
```

```text
Bundle: bbi-evidence-v1.0.0.tar.gz, <bytes> bytes, SHA-256 <digest>
```

It writes the directory, the archive and its `.sha256` in `--out`. It takes about a minute. It stops with status 1, and leaves nothing, when:

- a staged file is missing, or its digest differs from the staged `SHA256SUMS`;
- the manifests differ in revision, lockfile, Python, packages or environment, or come from a dirty checkout;
- the [analysis refuses](analysis.md#refused-evidence) the batches;
- a file holds a credential, an e-mail address, a home path, or the user or host name of the build machine;
- the checkout has local changes. `--allow-dirty` builds anyway and records the changed paths in `analysis.changed`: use it only for a trial build;
- the bundle already exists in `--out`.

The same files give the same archive: the entries are sorted and carry no times, owners or host names.

### Release verification

Before a release publishes the bundle, rebuild it from a clean checkout of the release commit and check it:

1. `src/bundle.py verify` accepts it, and `analysis.dirty` is `false` in `identity.json`.
2. The lines of its `SHA256SUMS` are those of the [staged bundle](results/evidence-bundle.md) except `identity.json` and the files that come from the analysis revision (`REPRODUCTION.md`, `protocol/analysis.md`, `CITATION.cff`, `LICENSE-CODE`), if they changed.
3. [Regenerate offline](#regenerate-offline) in a new directory gives identical outputs.
4. The release publishes the archive with its `.sha256`, and names the bundle, its size and its SHA-256.

## CI

The tests in [`tests/test_reproduce.py`](../tests/test_reproduce.py) run the example, and test the selection, the worker limit, the failure status, the dry runs of both discounts, the resume and the trials of the full matrix. They replace the training of the full command with a stub, so CI never runs the full workload. The tests in [`tests/test_bundle.py`](../tests/test_bundle.py) build bundles from small staged runs with a stub analysis, and test the refusals, the rejection of a modified, missing or unlisted file, the private-content scan and the reproducible archive.
